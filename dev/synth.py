"""Deterministic synthetic worst-case batches for stress/performance tests.

Every payment and invoice shares one merchant, payer family and amount, so all
payments compete for all invoices: one giant ambiguous component. Identity hints
(tax suffix, reference, day) are noisy copies of the truth. Accounting is valid.

Usage: python dev/synth.py OUT.json [--worlds 5] [--payments 22] [--invoices 30] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

RULES = {
    "accounting": "unique transaction_id only; all money posted to invoices or suspense",
    "assignment": "at most one payment per invoice; at most one invoice per payment",
    "money": "integer minor units; INR; no FX", "query_budget": 4, "query_cost": 180,
    "reference_authority": "noisy remittance field", "wrong_loss_multiplier": 4,
}


def make_world(rng: random.Random, n_pay: int, n_inv: int, amount: int = 18000) -> dict:
    invoices = []
    for k in range(n_inv):
        invoices.append({
            "invoice_id": f"inv_{rng.getrandbits(64):016x}", "merchant": "merchant-1", "currency": "INR",
            "customer_name": f"Lotus {k:05d}", "tax_suffix": f"{rng.randrange(10000):04d}",
            "reference": f"INV-{rng.randrange(10**7):07d}", "issued_day": rng.randrange(1, 20),
            "amount": amount, "status": "open",
        })
    truth_inv = rng.sample(invoices, min(n_pay - 2, n_inv))
    payments, txns, credits, matches = [], [], [], {}
    for k in range(n_pay):
        inv = truth_inv[k] if k < len(truth_inv) else None
        decoy = rng.choice(invoices)
        hint = inv if inv is not None and rng.random() < 0.6 else decoy
        pid = f"pay_{rng.getrandbits(64):016x}"
        matches[pid] = inv["invoice_id"] if inv else None
        payments.append({
            "payment_id": pid, "merchant": "merchant-1", "currency": " inr ", "channel": "wallet",
            "sender_name": f"Lotus {rng.randrange(10**5):05x}",
            "tax_suffix": hint["tax_suffix"] if rng.random() < 0.7 else f"{rng.randrange(10000):04d}",
            "source_ref": hint["reference"] if rng.random() < 0.5 else None,
            "day": (inv or decoy)["issued_day"] + rng.randrange(0, 3),
        })
        # Split capture (two transactions), one duplicated delivery, optional partial refund.
        half = amount // 2
        parts = [half, amount - half]
        tids = []
        for j, gross in enumerate(parts):
            tid = f"txn_{rng.getrandbits(64):016x}"
            tids.append(tid)
            fee = gross // 100
            row = {"event_id": f"evt_{rng.getrandbits(64):016x}", "transaction_id": tid, "payment_id": pid,
                   "kind": "capture", "gross": gross, "fee": fee, "net": gross - fee, "parent_transaction_id": None}
            txns.append(row)
            if j == 0:
                txns.append({**row, "event_id": f"evt_{rng.getrandbits(64):016x}"})
        net_total = sum(g - g // 100 for g in parts)
        if rng.random() < 0.2:
            tid = f"txn_{rng.getrandbits(64):016x}"
            txns.append({"event_id": f"evt_{rng.getrandbits(64):016x}", "transaction_id": tid, "payment_id": pid,
                         "kind": "refund", "gross": -1000, "fee": 0, "net": -1000, "parent_transaction_id": tids[0]})
            net_total -= 1000
        bid = f"bank_{rng.getrandbits(64):016x}"
        credits.append({"bank_id": bid, "payment_id": pid, "amount": net_total})
        credits.append({"bank_id": bid, "payment_id": pid, "amount": net_total})  # retry duplicate
    obs = {"as_of_day": 24, "bank_credits": credits, "data_quality": {}, "investigations": [],
           "invoices": invoices, "payments": payments, "queries_remaining": 4, "remittance_documents": [],
           "rules": RULES, "schema_version": "synthetic", "transactions": txns}
    return {"observation": obs, "matches": matches}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--worlds", type=int, default=5)
    ap.add_argument("--payments", type=int, default=22); ap.add_argument("--invoices", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    Path(a.out).write_text(json.dumps([make_world(rng, a.payments, a.invoices) for _ in range(a.worlds)]))


if __name__ == "__main__":
    main()
