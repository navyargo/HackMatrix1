"""Simulate the twist (staged-operations-v1) format from labelled original worlds.

Follows packet_twist/RECORDS.md. Money and labels are unchanged; only transport
and evidence timing change:
- roster source_ref / tax_suffix / sender_name -> null; compatibility lists empty;
- processor_ledger money in decimal rupees (factor 100), bank_clearing in paise;
- every record gets replayed deliveries, plus a stale lower revision with wrong
  money/fields that must be superseded; event list shuffled;
- per-source clock offsets; documents delivered at midday of received_day + lag
  (receipt 0, bank memo 1, ERP 5 routine / 8 demanding); late ones are dropped
  from evidence by the snapshot (the solution must apply it itself).
"""
from __future__ import annotations

import copy
import random
from decimal import Decimal
from typing import Any

LAG = {"processor_receipt": 0, "bank_memo": 1, "erp_advice": 5}
OFFSET = {"processor_ledger": 37, "bank_clearing": -90, "processor_receipt": 11,
          "bank_memo": -45, "erp_advice": 300}
COLUMNS = ["source", "kind", "record_id", "revision", "delivery_id",
           "event_clock_minute", "received_clock_minute", "payload"]


def _rupees(paise: int) -> float | str:
    value = Decimal(paise) / 100
    return float(value)  # JSON number with <= 2 decimals, the risky representation


def _poison_future(events: list[list[Any]], invoices: list[dict], truth: dict, snapshot: int) -> None:
    by_id = {i["invoice_id"]: i for i in invoices}
    for ev in events:
        payload = ev[7]
        pid = payload.get("payment_id")
        if ev[1] != "document" or ev[6] - OFFSET[ev[0]] < snapshot or not truth.get(pid):
            continue
        t = by_id[truth[pid]]
        decoy = next((i for i in sorted(invoices, key=lambda i: i["invoice_id"])
                      if i["invoice_id"] != t["invoice_id"] and i["amount"] == t["amount"]
                      and i["merchant"] == t["merchant"]
                      and i["customer_name"].split()[0] == t["customer_name"].split()[0]), None)
        if decoy is not None:
            ev[7] = {**payload, "reference": decoy["reference"], "tax_suffix": decoy["tax_suffix"],
                     "status": "active"}


def migrate(item: dict[str, Any], rng: random.Random, erp_lag: int = 5,
            snapshot_in_feed: bool = True, erp_missing_rate: float = 0.0,
            fallback_receipts: bool = True, snapshot_nested: bool = False,
            adversarial_future: bool = False) -> dict[str, Any]:
    """``erp_missing_rate``: each ERP advice independently never arrives with this probability.
    ``fallback_receipts=False`` reproduces the older, harsher simulation (no fallback receipts).
    ``snapshot_nested`` moves the snapshot minute into raw_feed.meta.timing; ``adversarial_future``
    rewrites documents delivered at/after the snapshot to name a same-family, same-amount sibling of
    the truth (RECORDS.md: future documents must not affect current evidence)."""
    obs = copy.deepcopy(item["observation"])
    as_of = obs["as_of_day"]
    snapshot = (as_of + 1) * 1440  # exclusive: everything delivered on as_of_day is visible
    pday = {p["payment_id"]: p["day"] for p in obs["payments"]}
    lag = {**LAG, "erp_advice": erp_lag}
    events: list[list[Any]] = []

    def emit(source: str, kind: str, rid: str, payload: dict, business_minute: int, replays: int) -> None:
        clock = business_minute + OFFSET[source]
        stale = copy.deepcopy(payload)
        for k in ("gross", "fee", "net", "amount"):
            if k in stale:
                stale[k] = stale[k] * 3
        for k in ("reference", "tax_suffix"):
            if k in stale:
                stale[k] = "INV-0000000" if k == "reference" else "0000"
        events.append([source, kind, rid, 1, f"dlv_{rng.getrandbits(48):012x}", clock - 60, clock - 60, stale])
        for _ in range(1 + replays):
            events.append([source, kind, rid, 2, f"dlv_{rng.getrandbits(48):012x}", clock, clock, copy.deepcopy(payload)])

    seen_t: dict[str, int] = {}
    for t in obs["transactions"]:
        seen_t[t["transaction_id"]] = seen_t.get(t["transaction_id"], 0) + 1
    done: set[str] = set()
    for t in obs["transactions"]:
        if t["transaction_id"] in done:
            continue
        done.add(t["transaction_id"])
        payload = {**t, "gross": _rupees(t["gross"]), "fee": _rupees(t["fee"]), "net": _rupees(t["net"])}
        emit("processor_ledger", "transaction", t["transaction_id"], payload,
             pday[t["payment_id"]] * 1440 + 720, seen_t[t["transaction_id"]] - 1 + rng.randrange(2))
    seen_b: dict[str, dict] = {}
    for b in obs["bank_credits"]:
        seen_b.setdefault(b["bank_id"], b)
    for bid, b in seen_b.items():
        emit("bank_clearing", "bank_credit", bid, dict(b), pday[b["payment_id"]] * 1440 + 720, rng.randrange(3))
    # RECORDS.md: "Fallback receipt documents only re-express provided captured fields":
    # a payment without a frozen receipt gets one carrying its roster identity.
    has_receipt = {d["payment_id"] for d in obs["remittance_documents"] if d["source"] == "processor_receipt"}
    for p in obs["payments"]:
        if fallback_receipts and p["payment_id"] not in has_receipt:
            doc_id = f"{p['payment_id']}-fallback-receipt"
            obs["remittance_documents"].append({
                "document_id": doc_id, "lineage": doc_id, "payment_id": p["payment_id"],
                "source": "processor_receipt", "status": "active", "revision": 1,
                "event_day": p["day"], "received_day": p["day"], "reference": p["source_ref"],
                "tax_suffix": p["tax_suffix"], "sender_name": p["sender_name"],
                "ocr_confidence": None, "manual_entry": None, "template_reused": None})
    for doc in obs["remittance_documents"]:
        src = doc["source"]
        never = src == "erp_advice" and erp_missing_rate > 0 and rng.random() < erp_missing_rate
        delivery = (doc["received_day"] + (10**6 if never else lag[src])) * 1440 + 720
        emit(src, "document", doc["document_id"] + f"#r{doc.get('revision')}", dict(doc), delivery, rng.randrange(2))
    rng.shuffle(events)
    sources = {s: {"minor_units_per_money_unit": 100 if s == "processor_ledger" else 1,
                   "clock_offset_minutes": OFFSET[s]} for s in OFFSET}
    feed = {"columns": COLUMNS, "events": events, "sources": sources}
    if adversarial_future:
        _poison_future(events, obs["invoices"], item["matches"], snapshot)
    if snapshot_nested:
        feed["meta"] = {"timing": {"snapshot_business_minute": snapshot}}
    elif snapshot_in_feed:
        feed["snapshot_business_minute"] = snapshot
    else:
        obs["snapshot_business_minute"] = snapshot
    for p in obs["payments"]:
        p["source_ref"] = p["tax_suffix"] = p["sender_name"] = None
    obs.update(transactions=[], bank_credits=[], remittance_documents=[], raw_feed=feed)
    obs.pop("as_of_day", None)
    return {"observation": obs, "matches": item["matches"], "original": item["observation"]}
