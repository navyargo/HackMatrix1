"""Score a solution on simulated twist worlds against the ORIGINAL world's money.

Usage: python dev/twist_eval.py SOLUTION_DIR DATA.json [--erp-lag 5] [--original]
Integrity = posting equals local_check.expected_posting on the original (complete,
deduplicated) observation and passes recon_validate.check_action on it.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("solution"); ap.add_argument("data")
    ap.add_argument("--erp-lag", type=int, default=5)
    ap.add_argument("--original", action="store_true", help="score the unmigrated worlds")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sol_dir = Path(a.solution).resolve()
    sys.path.insert(0, str(sol_dir)); sys.path.append(str(ROOT / "packet")); sys.path.append(str(ROOT / "dev"))
    spec = importlib.util.spec_from_file_location("sol", sol_dir / "solution.py")
    sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
    from local_check import expected_posting
    from migrate import migrate

    from recon_validate import check_action

    rng = random.Random(a.seed)
    items = json.loads(Path(a.data).read_text())
    rows, integrity, tmax = [], 0, 0.0
    for item in items:
        world = {"observation": item["observation"], "matches": item["matches"], "original": item["observation"]} \
            if a.original else migrate(item, rng, a.erp_lag)
        obs, truth, q = copy.deepcopy(world["observation"]), world["matches"], 0
        for _ in range(6):
            t = time.perf_counter(); action = sol.decide(obs, {})["action"]; tmax = max(tmax, time.perf_counter() - t)
            if action["op"] != "query":
                break
            q += 1; pid = action["payment_id"]; obs["queries_remaining"] -= 1
            obs["investigations"].append({"payment_id": pid, "verified_invoice_id": truth[pid]})
        orig = copy.deepcopy(world["original"]); orig["investigations"] = obs["investigations"]
        mapping = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
        exp = expected_posting(orig, mapping)
        try:
            check_action(orig, action)
            ok = sorted(action["ledger"], key=lambda r: r["invoice_id"]) == sorted(exp["ledger"], key=lambda r: r["invoice_id"]) \
                and all(action[k] == exp[k] for k in ("op", "matches", "suspense", "bank_total"))
        except Exception:
            ok = False
        integrity += not ok
        uniq = {t["transaction_id"]: t for t in orig["transactions"]}
        val = {p: sum(max(0, t["gross"]) for t in uniq.values() if t["payment_id"] == p) for p in truth}
        V = sum(val[p] for p, i in truth.items() if i is not None)
        C = sum(val[p] for p, i in truth.items() if i is not None and mapping.get(p) == i)
        W = 4 * sum(val[p] for p, i in mapping.items() if truth[p] != i)
        score = max(0.0, 100 * (1 - (V - C + W + 180 * q) / V)) if ok else 0.0
        rows.append(dict(score=score, U=V - C, W=W, R=180 * q))
        if os.environ.get("PER_WORLD"):
            print(len(rows) - 1, round(score, 2), W, sorted((p, i) for p, i in mapping.items() if truth[p] != i), file=sys.stderr)
    s = [r["score"] for r in rows]
    print(json.dumps(dict(data=Path(a.data).name, mode="original" if a.original else f"twist_erp{a.erp_lag}",
                          n=len(s), mean=round(statistics.mean(s), 3), min=round(min(s), 2),
                          U=sum(r["U"] for r in rows), W=sum(r["W"] for r in rows), R=sum(r["R"] for r in rows),
                          integrity_failures=integrity, max_call_s=round(tmax, 3))))


if __name__ == "__main__":
    main()
