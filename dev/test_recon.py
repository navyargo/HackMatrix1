"""Regression tests for the submission modules. Run: python -m pytest dev -q"""
from __future__ import annotations

import copy
import itertools
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "packet"))  # after ROOT: packet/ also has a starter solution.py
sys.path.append(str(ROOT / "dev"))

import solution

assert Path(solution.__file__).parent == ROOT, "must test the submission, not the starter"
from local_check import expected_posting

from recon_feed import normalize
from recon_joint import marginals
from recon_query import costs_from_rules
from recon_validate import check_action

SMOKE = json.loads((ROOT / "packet" / "smoke.json").read_text())


def _brute(probs):
    pids = sorted(probs)
    acc = {p: dict.fromkeys(probs[p], 0.0) for p in pids}
    z = 0.0
    for combo in itertools.product(*[list(probs[p].items()) for p in pids]):
        invs = [o for o, _ in combo if o is not None]
        if len(invs) != len(set(invs)):
            continue
        w = 1.0
        for _, x in combo:
            w *= x
        z += w
        for p, (o, _) in zip(pids, combo, strict=True):
            acc[p][o] += w
    return {p: {o: v / z for o, v in acc[p].items()} for p in pids}


def test_marginals_exact_against_brute_force():
    rng = random.Random(0)
    for _ in range(200):
        invs = [f"i{k}" for k in range(rng.randint(1, 5))]
        probs = {}
        for p in range(rng.randint(1, 6)):
            opts = [*rng.sample(invs, rng.randint(0, len(invs))), None]
            w = [rng.random() + 0.01 for _ in opts]
            probs[f"p{p}"] = {o: x / sum(w) for o, x in zip(opts, w, strict=True)}
        got, want = marginals(probs), _brute(probs)
        for p in want:
            for o in want[p]:
                assert got[p][o] == pytest.approx(want[p][o], abs=1e-12)


def test_costs_follow_rules_with_safe_defaults():
    assert costs_from_rules({"query_cost": 180, "wrong_loss_multiplier": 4}).threshold == pytest.approx(0.8)
    c = costs_from_rules({"query_cost": 500, "wrong_loss_multiplier": 9})
    assert (c.query_cost, c.threshold) == (500.0, pytest.approx(0.9))
    d = costs_from_rules({"query_cost": True, "wrong_loss_multiplier": "x"})
    assert (d.query_cost, d.wrong_mult) == (180.0, 4.0)
    assert costs_from_rules(None, threshold=0.7).threshold == 0.7


def _play(item, answers=None):
    """Run one world; ``answers`` overrides what queries return."""
    obs = copy.deepcopy(item["observation"])
    truth = answers or item["matches"]
    for _ in range(6):
        action = solution.decide(obs, {})["action"]
        check_action(normalize(obs), action)  # twist feeds: money lives in raw_feed
        if action["op"] == "submit":
            return obs, action
        pid = action["payment_id"]
        obs["queries_remaining"] -= 1
        obs["investigations"].append({"payment_id": pid, "verified_invoice_id": truth[pid]})
    raise AssertionError("no submit")


@pytest.mark.parametrize("item", SMOKE)
def test_posting_matches_official_expected_posting(item):
    obs, action = _play(item)
    mapping = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
    expected = expected_posting(obs, mapping)
    key = lambda r: r["invoice_id"]
    assert sorted(action["ledger"], key=key) == sorted(expected["ledger"], key=key)
    assert all(action[k] == expected[k] for k in ("op", "matches", "suspense", "bank_total"))


def test_verified_answers_always_win_and_links_are_one_to_one():
    item = SMOKE[0]
    obs = copy.deepcopy(item["observation"])
    # Take a link from a normal run, then feed it back as a purchased answer.
    _, action = _play(item)
    linked = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
    pid, inv = next(iter(sorted(linked.items())))
    obs["investigations"] = [{"payment_id": pid, "verified_invoice_id": inv}]
    obs["queries_remaining"] = 0
    final = solution.decide(obs, {})["action"]
    got = {m["payment_id"]: m["invoice_id"] for m in final["matches"]}
    assert got[pid] == inv
    assert len(set(got.values())) == len(got)
    # A verified null is never linked.
    obs["investigations"] = [{"payment_id": pid, "verified_invoice_id": None}]
    final = solution.decide(obs, {})["action"]
    assert pid not in {m["payment_id"] for m in final["matches"]}


def test_never_raises_and_keeps_verified_links_on_pipeline_error(monkeypatch):
    item = SMOKE[0]
    obs = copy.deepcopy(item["observation"])
    pid, inv = next((p, i) for p, i in sorted(item["matches"].items()) if i is not None)
    obs["investigations"] = [{"payment_id": pid, "verified_invoice_id": inv}]
    obs["queries_remaining"] = 3
    monkeypatch.delenv("DEV_MODE", raising=False)

    def boom(_world):
        raise RuntimeError("model failure")

    monkeypatch.setattr(solution, "_probs", boom)
    action = solution.decide(obs, {})["action"]
    check_action(obs, action)
    assert action["matches"] == [{"payment_id": pid, "invoice_id": inv}]
    broken = copy.deepcopy(obs)
    broken["transactions"][0]["gross"] = 1.5
    out = solution.decide(broken, {})
    assert out["action"]["op"] == "submit" and isinstance(out["state"], dict)


def test_no_query_when_value_below_cost():
    obs = copy.deepcopy(SMOKE[0]["observation"])
    obs["rules"] = {**obs["rules"], "query_cost": 10**12}
    assert solution.decide(obs, {})["action"]["op"] == "submit"


def _payment(pid, gross):
    from recon_types import Money, Payment, Totals

    totals = Totals(Money(gross), Money(0), Money(0), Money(gross))
    return Payment(pid, "m", "INR", "wallet", "x", "x", "0000", None, 1, totals, ())


def _world(gross, verified=()):
    from recon_types import World

    return World(invoices=(), payments=tuple(_payment(p, g) for p, g in gross.items()),
                 verified=tuple(verified), queries_remaining=0)


def test_verified_answer_beats_confident_prediction_for_same_invoice():
    world = _world({"pay_x": 1000, "pay_y": 1000, "pay_z": 1000, "pay_w": 1000}, [("pay_y", "inv_a")])
    m = {  # independent (fallback) marginals can over-claim an invoice
        "pay_x": {"inv_a": 0.97, None: 0.03},
        "pay_y": {"inv_a": 1.0},
        "pay_z": {"inv_b": 0.9, None: 0.1},
        "pay_w": {"inv_b": 0.95, None: 0.05},
    }
    links = solution._links(world, m, costs_from_rules(None))
    assert links == {"pay_y": "inv_a", "pay_w": "inv_b"}


def test_links_maximise_expected_money_not_raw_confidence():
    # Gains g((1+m)q - m): big 100000*0.5 = 50000 beats small 1000*0.75 = 750.
    world = _world({"pay_big": 100_000, "pay_small": 1000})
    m = {"pay_big": {"inv_b": 0.9, None: 0.1}, "pay_small": {"inv_b": 0.95, None: 0.05}}
    assert solution._links(world, m, costs_from_rules(None)) == {"pay_big": "inv_b"}


def _infeasible_target(obs, pid):
    """An invoice of another merchant: linking ``pid`` to it is always illegal."""
    merchant = next(p["merchant"] for p in obs["payments"] if p["payment_id"] == pid)
    return next(i["invoice_id"] for i in obs["invoices"] if i["merchant"] != merchant)


def test_post_drops_only_the_infeasible_link_and_keeps_verified():
    item = SMOKE[0]
    obs = item["observation"]
    good = [(p, i) for p, i in sorted(item["matches"].items()) if i is not None]
    (pv, iv), (px, _), (pk, ik) = good[0], good[1], good[2]
    links = {pv: iv, px: _infeasible_target(obs, px), pk: ik}
    action = solution._post(obs, links, verified={pv})
    check_action(obs, action)
    assert {m["payment_id"]: m["invoice_id"] for m in action["matches"]} == {pv: iv, pk: ik}
    # An infeasible *verified* link cannot be posted legally: it alone is omitted.
    links = {pv: _infeasible_target(obs, pv), pk: ik}
    action = solution._post(obs, links, verified={pv})
    assert {m["payment_id"]: m["invoice_id"] for m in action["matches"]} == {pk: ik}


def test_null_is_never_pruned_so_verified_exclusion_cannot_break_inference():
    probs = {"pay_x": {"inv_a": 1 - 1e-9, None: 1e-9}, "pay_y": {"inv_a": 1.0}}
    m = marginals(probs)
    assert m["pay_x"][None] == pytest.approx(1.0) and m["pay_x"]["inv_a"] == 0.0
    assert m["pay_y"]["inv_a"] == pytest.approx(1.0)


def test_long_component_is_numerically_stable():
    probs = {f"p{k:03d}": {f"i{k}": 0.01, f"i{k + 1}": 0.01, None: 1e-6} for k in range(150)}
    m = marginals(probs)
    for dist in m.values():
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in dist.values())
        assert sum(dist.values()) == pytest.approx(1.0)


def test_large_ambiguous_batch_is_bounded_valid_and_deterministic():
    import time

    from synth import make_world

    item = make_world(random.Random(3), n_pay=22, n_inv=30)
    start = time.perf_counter()
    _, action = _play(item)
    assert time.perf_counter() - start < 60  # 5 calls; official limit is 120 s per call
    links = [m["invoice_id"] for m in action["matches"]]
    assert len(links) == len(set(links))
    assert _play(item)[1] == action


# --- twist feed (packet_twist/RECORDS.md) ---------------------------------

def _migrated(k=0, erp_lag=5, seed=0, **kw):
    from migrate import migrate

    return migrate(SMOKE[k], random.Random(seed), erp_lag, **kw)


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("in_feed", [True, False])
def test_twist_feed_posts_original_money_exactly(k, in_feed):
    """Replays, stale revisions, decimal rupees, clock offsets, shuffled order."""
    world = _migrated(k, snapshot_in_feed=in_feed)
    obs, action = _play(world)
    orig = copy.deepcopy(world["original"])
    orig["investigations"] = obs["investigations"]
    check_action(orig, action)
    mapping = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
    expected = expected_posting(orig, mapping)
    key = lambda r: r["invoice_id"]
    assert sorted(action["ledger"], key=key) == sorted(expected["ledger"], key=key)
    assert all(action[f] == expected[f] for f in ("matches", "suspense", "bank_total"))
    assert action["matches"], "roster identity must be recovered from receipts"


def test_twist_normalize_is_order_independent_and_exact():
    from decimal import Decimal

    from recon_feed import normalize, to_minor

    world = _migrated(0)
    a = normalize(world["observation"])
    shuffled = copy.deepcopy(world["observation"])
    shuffled["raw_feed"]["events"].reverse()
    b = normalize(shuffled)
    key = lambda r: json.dumps(r, sort_keys=True)
    for f in ("transactions", "bank_credits", "remittance_documents"):
        assert sorted(map(key, a[f])) == sorted(map(key, b[f]))
    assert to_minor(0.29, Decimal(100)) == 29 and to_minor("-1234.57", Decimal(100)) == -123457
    assert to_minor(1001, Decimal(1)) == 1001


def test_twist_snapshot_hides_late_documents_but_not_money():
    from recon_feed import normalize

    world = _migrated(0, erp_lag=10**6)  # ERP advice never arrives
    obs = normalize(world["observation"])
    assert not any(d["source"] == "erp_advice" for d in obs["remittance_documents"])
    orig = world["original"]
    assert len(obs["transactions"]) == len({t["transaction_id"] for t in orig["transactions"]})
    assert sum(b["amount"] for b in obs["bank_credits"]) == \
        sum(b["amount"] for b in {x["bank_id"]: x for x in orig["bank_credits"]}.values())


def test_original_format_is_untouched_by_normalize():
    from recon_feed import normalize

    obs = SMOKE[0]["observation"]
    assert normalize(obs) is obs


def test_twist_payment_without_receipt_keeps_its_family_and_candidates():
    """Twist roster identity is null; with no receipt the family must come from the
    payment's ERP/bank documents, or every candidate is excluded (found on practice)."""
    from recon_features import candidates
    from recon_parse import parse

    item = copy.deepcopy(SMOKE[0])
    obs = item["observation"]
    pid, inv = next((p, i) for p, i in sorted(item["matches"].items())
                    if i is not None and any(d["payment_id"] == p and d["source"] != "processor_receipt"
                                             for d in obs["remittance_documents"]))
    obs["remittance_documents"] = [d for d in obs["remittance_documents"]
                                   if not (d["payment_id"] == pid and d["source"] == "processor_receipt")]
    world = parse(normalize(_migrated_from(item)["observation"]))
    pay = next(p for p in world.payments if p.payment_id == pid)
    assert pay.family and pay.source_ref is None and pay.tax_suffix == ""
    assert inv in {i.invoice_id for i in candidates(world, pay).invoices}


def _migrated_from(item):
    from migrate import migrate

    return migrate(item, random.Random(0), 5, fallback_receipts=False)


def test_validator_verdicts_and_packaging_checks():
    from validate import bootstrap_ci, check_zip, verdict

    assert verdict(0.1, 0.5) == "BETTER" and verdict(-0.5, -0.1) == "WORSE" and verdict(-0.1, 0.1) == "NOT PROVEN"
    assert bootstrap_ci([0.0] * 20, 200) == (0.0, 0.0)
    lo, hi = bootstrap_ci([1.0] * 19 + [-30.0], 2000)  # one bad world must keep the CI below a clear win
    assert lo < 0 < hi or hi < 0
    z = check_zip(ROOT / "dist" / "submission_v6.zip")
    assert z["flat"] and z["allowed_types"] and z["decide"]
    assert z["sha256"] == "e9b2e308fe0a3696c36b0cb4d1b1706a4a50dec39b0b4dee8c0fea63707928ae"


@pytest.mark.parametrize("where", ["raw_feed", "top", "nested"])
def test_future_documents_never_change_the_decision(where):
    """RECORDS.md: a document delivered at/after the snapshot is absent and changing it
    cannot affect current evidence -- wherever the snapshot minute is placed."""
    world = _migrated(0, erp_lag=8)
    obs = world["observation"]
    snap = obs["raw_feed"].pop("snapshot_business_minute")
    if where == "raw_feed":
        obs["raw_feed"]["snapshot_business_minute"] = snap
    elif where == "top":
        obs["snapshot_business_minute"] = snap
    else:
        obs["raw_feed"]["meta"] = {"timing": {"snapshot_business_minute": snap}}
    base = solution.decide(copy.deepcopy(obs), {})["action"]
    perturbed = copy.deepcopy(obs)
    offsets = {s: v["clock_offset_minutes"] for s, v in perturbed["raw_feed"]["sources"].items()}
    invoices = {i["invoice_id"]: i for i in perturbed["invoices"]}
    truth = world["matches"]
    changed = 0
    for ev in perturbed["raw_feed"]["events"]:
        pid = ev[7].get("payment_id")
        if ev[1] == "document" and ev[6] - offsets[ev[0]] >= snap and truth.get(pid):
            # Adversarial future advice: names a real same-amount sibling of the truth.
            true_inv = invoices[truth[pid]]
            decoy = next((i for i in sorted(invoices.values(), key=lambda i: i["invoice_id"])
                          if i["amount"] == true_inv["amount"] and i["invoice_id"] != true_inv["invoice_id"]
                          and i["merchant"] == true_inv["merchant"]
                          and i["customer_name"].split()[0] == true_inv["customer_name"].split()[0]), None)
            if decoy is not None:
                ev[7] = {**ev[7], "reference": decoy["reference"], "tax_suffix": decoy["tax_suffix"],
                         "status": "active"}
                changed += 1
    assert changed > 0
    assert solution.decide(perturbed, {})["action"] == base
