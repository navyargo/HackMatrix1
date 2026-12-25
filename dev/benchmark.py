"""Benchmark one or more solution folders on labelled datasets, each in its own process.

Usage: python dev/benchmark.py DATA.json [DATA2.json ...] --solutions DIR [DIR ...] [--limit-s 120]

Per solution and dataset: mean / median / min score, correct (C), unresolved (U),
wrong-match loss (W), query cost (R), integrity failures (posting differs from the
official expected_posting or breaks a hard rule), slowest call and peak memory.
A call slower than --limit-s is counted as a timeout and the world scores 0.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

WORKER = r"""
import copy, importlib.util, json, resource, signal, statistics, sys, time
sys.path.append(sys.argv[3])                      # packet/ for local_check
from local_check import expected_posting
spec = importlib.util.spec_from_file_location("sol", sys.argv[1] + "/solution.py")
sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
from recon_validate import check_action          # resolved from the solution folder
items = json.load(open(sys.argv[2])); limit = float(sys.argv[4])

class Timeout(BaseException): pass
def alarm(*_): raise Timeout()
signal.signal(signal.SIGALRM, alarm)

rows, tmax, timeouts, integrity = [], 0.0, 0, 0
for item in items:
    obs = copy.deepcopy(item["observation"]); truth = item["matches"]; q = 0
    try:
        for _ in range(6):
            signal.setitimer(signal.ITIMER_REAL, limit)
            t = time.perf_counter(); action = sol.decide(obs, {})["action"]; dt = time.perf_counter() - t
            signal.setitimer(signal.ITIMER_REAL, 0); tmax = max(tmax, dt)
            if action["op"] == "query":
                q += 1; pid = action["payment_id"]; obs["queries_remaining"] -= 1
                obs["investigations"].append({"payment_id": pid, "verified_invoice_id": truth[pid]}); continue
            break
    except Timeout:
        timeouts += 1; rows.append(None); continue
    mapping = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
    exp = expected_posting(obs, mapping)
    try:
        check_action(obs, action)
        ok = sorted(action["ledger"], key=lambda r: r["invoice_id"]) == sorted(exp["ledger"], key=lambda r: r["invoice_id"]) \
            and all(action[k] == exp[k] for k in ("op", "matches", "suspense", "bank_total"))
    except Exception:
        ok = False
    uniq = {t["transaction_id"]: t for t in obs["transactions"]}
    val = {p: sum(max(0, t["gross"]) for t in uniq.values() if t["payment_id"] == p) for p in truth}
    V = sum(val[p] for p, i in truth.items() if i is not None)
    C = sum(val[p] for p, i in truth.items() if i is not None and mapping.get(p) == i)
    W = 4 * sum(val[p] for p, i in mapping.items() if truth[p] != i)
    R = 180 * q
    if not ok:
        integrity += 1
    score = max(0.0, 100 * (1 - (V - C + W + R) / V)) if ok else 0.0
    rows.append(dict(score=score, C=C, U=V - C, W=W, R=R, V=V))
done = [r for r in rows if r]
scores = [r["score"] if r else 0.0 for r in rows]
print(json.dumps(dict(
    n=len(rows), mean=round(statistics.mean(scores), 3), median=round(statistics.median(scores), 3),
    min=round(min(scores), 2), **{k: sum(r[k] for r in done) for k in ("C", "U", "W", "R", "V")},
    integrity_failures=integrity, timeouts=timeouts, max_call_s=round(tmax, 3),
    peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))))
"""


def run(solution: Path, data: Path, limit: float) -> dict:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", WORKER, str(solution), str(data), str(ROOT / "packet"), str(limit)],
        capture_output=True, text=True, check=False, cwd=solution,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip().splitlines()[-1:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--solutions", nargs="+", required=True)
    ap.add_argument("--limit-s", type=float, default=120.0)
    a = ap.parse_args()
    for data in a.data:
        for sol in a.solutions:
            res = run(Path(sol).resolve(), Path(data).resolve(), a.limit_s)
            print(json.dumps({"data": data, "solution": Path(sol).name, **res}), flush=True)


if __name__ == "__main__":
    main()
