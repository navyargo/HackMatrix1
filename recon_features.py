"""Candidate generation and per-(payment, option) feature vectors.

Invariants: candidates share merchant and currency with the payment (hard rule,
never relaxed); amount/family/cancellation filters fall back to a relaxed set
only when nothing passes. IDs and input order are never used as features.
Option ``None`` is the explicit NULL (unrelated receipt) alternative.
"""

from __future__ import annotations

from dataclasses import dataclass

from recon_types import DocStatus, Evidence, Invoice, Payment, Source, World

FEATURES: tuple[str, ...] = (
    "null_bias",
    "null_no_tax_anywhere",
    "null_no_ref",
    "tax_eq",
    "ref_eq",
    "ref_other_cand",
    "ref_missing",
    "erp_ref_eq",
    "erp_ref_eq_tr",
    "erp_ref_other",
    "bank_ref_eq",
    "bank_ref_eq_tr",
    "proc_ref_eq",
    "doc_inactive_ref_eq",
    "doc_tax_eq",
    "bank_ref_other",
    "tax_ref_conflict",
    "tax_erp_agree",
    "name_eq",
    "gap_in_0_3",
    "abs_gap",
    "relaxed",
)
_IDX = {name: k for k, name in enumerate(FEATURES)}


@dataclass(frozen=True, slots=True)
class Options:
    """A payment's candidate invoices (sorted) plus whether filters were relaxed."""

    invoices: tuple[Invoice, ...]
    relaxed: bool


def _strict_ok(p: Payment, inv: Invoice) -> bool:
    if inv.amount != p.totals.captured or inv.family != p.family:
        return False
    return not inv.cancelled or p.totals.captured == p.totals.refunded


def _capacity_ok(p: Payment, inv: Invoice) -> bool:
    if p.totals.captured > inv.amount or p.totals.refunded > p.totals.captured:
        return False
    return not inv.cancelled or p.totals.captured == p.totals.refunded


def candidates(world: World, p: Payment) -> Options:
    """Strict candidates; if none, every capacity-feasible same-family invoice."""
    same = [i for i in world.invoices if (i.merchant, i.currency) == (p.merchant, p.currency)]
    strict = tuple(i for i in same if _strict_ok(p, i))
    if strict or p.totals.captured == 0:
        return Options(strict, False)
    loose = tuple(i for i in same if _capacity_ok(p, i) and i.family == p.family)
    return Options(loose, True)


def _is_copy(ev: Evidence, p: Payment) -> bool:
    """Correlated evidence: a bank memo copying an ERP advice, or a receipt
    reference identical to the raw payment's (same captured origin)."""
    if ev.source == Source.BANK:
        return any(
            e.source == Source.ERP and (e.reference, e.tax_suffix) == (ev.reference, ev.tax_suffix)
            for e in p.evidence
        )
    return ev.source == Source.PROCESSOR and ev.reference == p.source_ref


def _doc_feats(vec: list[float], ev: Evidence, inv: Invoice, others: set[str]) -> None:
    hit = ev.reference is not None and ev.reference == inv.reference
    if ev.tax_suffix and ev.tax_suffix == inv.tax_suffix and ev.source != Source.PROCESSOR:
        vec[_IDX["doc_tax_eq"]] += 1.0
    if ev.status != DocStatus.ACTIVE:
        vec[_IDX["doc_inactive_ref_eq"]] += float(hit)
        return
    reused = bool(ev.template_reused)
    if ev.source == Source.ERP:
        vec[_IDX["erp_ref_eq_tr" if reused else "erp_ref_eq"]] += float(hit)
        vec[_IDX["erp_ref_other"]] += float(ev.reference in others)
    elif ev.source == Source.BANK:
        vec[_IDX["bank_ref_eq_tr" if reused else "bank_ref_eq"]] += float(hit)
        vec[_IDX["bank_ref_other"]] += float(ev.reference in others)
    else:
        vec[_IDX["proc_ref_eq"]] += float(hit)


def pair_vector(p: Payment, inv: Invoice, opts: Options) -> list[float]:
    """Feature vector for linking ``p`` to ``inv``."""
    vec = [0.0] * len(FEATURES)
    others = {i.reference for i in opts.invoices if i.invoice_id != inv.invoice_id}
    vec[_IDX["tax_eq"]] = float(p.tax_suffix == inv.tax_suffix)
    vec[_IDX["ref_eq"]] = float(p.source_ref == inv.reference)
    vec[_IDX["ref_other_cand"]] = float(p.source_ref in others)
    vec[_IDX["ref_missing"]] = float(p.source_ref is None)
    for ev in p.evidence:
        if not _is_copy(ev, p):
            _doc_feats(vec, ev, inv, others)
    tax = vec[_IDX["tax_eq"]]
    vec[_IDX["tax_ref_conflict"]] = tax * vec[_IDX["ref_other_cand"]]
    vec[_IDX["tax_erp_agree"]] = tax * float(vec[_IDX["erp_ref_eq"]] > 0)
    vec[_IDX["name_eq"]] = float(p.sender.casefold() == inv.customer.casefold())
    gap = p.day - inv.issued_day
    vec[_IDX["gap_in_0_3"]] = float(0 <= gap <= 3)
    vec[_IDX["abs_gap"]] = float(min(abs(gap - 1), 10))
    vec[_IDX["relaxed"]] = float(opts.relaxed)
    return vec


def null_vector(world: World, p: Payment) -> list[float]:
    """Feature vector for the NULL option (payment belongs to no ledger invoice)."""
    vec = [0.0] * len(FEATURES)
    taxes = {i.tax_suffix for i in world.invoices}
    vec[_IDX["null_bias"]] = 1.0
    vec[_IDX["null_no_tax_anywhere"]] = float(p.tax_suffix not in taxes)
    vec[_IDX["null_no_ref"]] = float(p.source_ref is None)
    return vec
