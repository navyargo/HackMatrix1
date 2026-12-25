"""Payment reconciliation entry point: ``decide(observation, state)``.

Pipeline: parse -> per-payment option probabilities -> exact joint marginals
with verified answers clamped -> VOI query or thresholded one-to-one links ->
posting -> independent validation.

Safety ladder (never raises): verified investigation results claim their
invoices before any prediction; links that break a per-link hard rule are
removed individually; the posting must pass the independent validator, else
verified links only, else all-suspense. Any pipeline error falls back to the
verified links only (errors re-raised when DEV_MODE=1).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from recon_feed import normalize
from recon_joint import Marginals, Probs, condition, marginals
from recon_model import load_weights, option_probs
from recon_parse import parse
from recon_post import build_posting
from recon_query import Costs, best_link, costs_from_rules, pick_query
from recon_types import ACCOUNT_FIELDS, IntegrityError, InvoiceId, PaymentId, World
from recon_validate import check_action, infeasible_links

WEIGHTS = load_weights()
MAX_QUERIES = 4
# Development override for threshold sweeps; None = loss-optimal m/(1+m) from rules.
THRESHOLD: float | None = None


def _probs(world: World) -> Probs:
    raw = {p.payment_id: option_probs(world, p, WEIGHTS) for p in world.payments}
    return condition(raw, dict(world.verified))


def _verified_links(obs: Mapping[str, Any]) -> dict[str, str]:
    """Purchased non-null answers straight from the raw observation."""
    out: dict[str, str] = {}
    for q in obs.get("investigations") or []:
        if isinstance(q, Mapping) and q.get("verified_invoice_id") is not None:
            out[str(q["payment_id"])] = str(q["verified_invoice_id"])
    return out


def _links(world: World, m: Marginals, costs: Costs) -> dict[str, str]:
    """Expected-utility-maximising one-to-one links.

    Verified answers are authoritative and claim their invoice first. A
    prediction p -> i gains g_p * ((1+m) * q - m) over suspense in expectation
    (positive iff q > m/(1+m)). Each payment has at most one invoice above that
    threshold, so the max-weight matching decomposes per invoice: the highest
    gain wins. With exact marginals at most one payment can clear the threshold
    per invoice anyway; the ordering matters only on fallback components.
    """
    verified = dict(world.verified)
    gross = {p.payment_id: int(p.totals.captured) for p in world.payments}
    out: dict[str, str] = {}
    claimed: set[str] = set()
    for pid, inv in sorted(verified.items()):
        if inv is not None and inv not in claimed:
            out[pid] = inv
            claimed.add(inv)
    mult = costs.wrong_mult
    proposals: list[tuple[float, PaymentId, InvoiceId]] = []
    for cand in m:
        if cand in verified:
            continue
        best, q = best_link(m[cand])
        if best is not None and q > costs.threshold:
            proposals.append((gross[cand] * ((1.0 + mult) * q - mult), cand, best))
    for _gain, cand, best in sorted(proposals, key=lambda t: (-t[0], t[1])):
        if best not in claimed:
            out[cand] = best
            claimed.add(best)
    return out


def _post(obs: Mapping[str, Any], links: Mapping[str, str], verified: set[str]) -> dict[str, Any]:
    """First valid posting of: feasible links, feasible verified links, all-suspense.

    Links breaking a per-link hard rule are removed individually, so a verified
    link is only ever omitted when posting it would itself be invalid.
    """
    bad = infeasible_links(obs, links)
    feasible = {p: i for p, i in links.items() if p not in bad}
    tiers: tuple[dict[str, str], ...] = (feasible, {p: i for p, i in feasible.items() if p in verified}, {})
    for mapping in tiers:
        action = build_posting(obs, mapping)
        try:
            check_action(obs, action)
            return action
        except IntegrityError:
            continue
    raise IntegrityError("no valid posting exists for this observation")


def _next_query(obs: Mapping[str, Any], world: World, probs: Probs, costs: Costs) -> dict[str, Any] | None:
    asked = {pid for pid, _ in world.verified}
    if len(asked) >= MAX_QUERIES or world.queries_remaining <= 0:
        return None
    gross = {p.payment_id: int(p.totals.captured) for p in world.payments}
    pid = pick_query(probs, asked, gross, costs)
    if pid is None:
        return None
    action = {"op": "query", "payment_id": pid}
    try:
        check_action(obs, action)
    except IntegrityError:
        return None  # an invalid query scores zero; submitting instead is always safe
    return action


def _decide(obs: Mapping[str, Any]) -> dict[str, Any]:
    world = parse(obs)
    costs = costs_from_rules(obs.get("rules"), THRESHOLD)
    probs = _probs(world)
    query = _next_query(obs, world, probs, costs)
    if query is not None:
        return query
    links = _links(world, marginals(probs), costs)
    return _post(obs, links, {pid for pid, inv in world.verified if inv is not None})


def _fallback(obs: Mapping[str, Any]) -> dict[str, Any]:
    """Verified links only, then all-suspense; a schema-shaped submit as last resort."""
    try:
        verified = _verified_links(obs)
        return _post(obs, verified, set(verified))
    except Exception:  # noqa: BLE001 - malformed input: no valid posting exists
        zero = dict.fromkeys(ACCOUNT_FIELDS, 0)
        return {"op": "submit", "matches": [], "ledger": [], "suspense": zero, "bank_total": 0}


def decide(observation: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"action": ..., "state": ...}`` for one step of one batch."""
    calls = int(state.get("calls", 0)) if isinstance(state, dict) else 0
    obs: Mapping[str, Any] = observation
    try:
        obs = normalize(observation)  # twist raw_feed -> original shape (no-op otherwise)
        action = _decide(obs)
    except Exception:
        if os.environ.get("DEV_MODE") == "1":
            raise
        action = _fallback(obs)
    return {"action": action, "state": {"calls": calls + 1}}


__all__ = ["decide"]
