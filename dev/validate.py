"""Paired, held-out validation of a candidate submission ZIP against a baseline ZIP.

Usage: python dev/validate.py BASELINE.zip CANDIDATE.zip [--data packet/practice.json]
                              [--boot 10000] [--json OUT.json]

What is verified (each line of the report says which check it is):
1. Packaging: flat archive, only .py/.json files, solution.py defines decide, SHA-256.
2. Integrity: every final posting equals packet/local_check.expected_posting on the
   ORIGINAL complete observation and passes recon_validate.check_action. Any failure
   makes the verdict FAIL regardless of score.
3. Determinism: every scenario is played twice; actions must be identical.
4. Score, paired per world: delta = candidate - baseline on the same world and
   scenario, with a percentile bootstrap 95% CI over worlds (fixed seed).
   Verdict per scenario: BETTER if CI low > 0, WORSE if CI high < 0, else NOT PROVEN.
   Overall: PROMOTE only if no scenario is WORSE, the pooled CI low > 0, and integrity
   and determinism pass. Otherwise KEEP BASELINE.

Scenarios: original format; simulated twist feed (dev/migrate.py) with ERP advice
delayed 5 / 8 days, never delivered, and independently missing for 50% of advices.
erp_missing50 was not used to design any change. future_nested moves the snapshot
into a sub-object and makes future documents name a sibling invoice: a correct
solution must be unaffected (RECORDS.md). Simulated scenarios are proxies,
not the official cases.

Default data is practice.json: no shipped model was fitted on it. Passing a
training file measures in-sample behaviour and is reported as such.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {  # name -> migrate kwargs (None = original format)
    "original": None,
    "erp_late5": {"erp_lag": 5},
    "erp_late8": {"erp_lag": 8},
    "erp_absent": {"erp_lag": 10**6},
    "erp_missing50": {"erp_lag": 5, "erp_missing_rate": 0.5},
    # Robustness: snapshot moved into a sub-object, future documents adversarial.
    "future_nested": {"erp_lag": 8, "snapshot_nested": True, "adversarial_future": True},
}

WORKER = r"""
import copy, json, random, sys, time
sol_dir, data, scenarios = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, sol_dir); sys.path.append(sys.argv[4] + "/packet"); sys.path.append(sys.argv[4] + "/dev")
import solution
from local_check import expected_posting
from migrate import migrate
from recon_validate import check_action
items = json.load(open(data)); out = {}
def play(world, truth):
    obs = copy.deepcopy(world); actions = []; slow = 0.0
    for _ in range(6):
        t = time.perf_counter(); a = solution.decide(obs, {})["action"]; slow = max(slow, time.perf_counter() - t)
        actions.append(a)
        if a["op"] != "query": return obs, actions, slow
        obs["queries_remaining"] -= 1
        obs["investigations"].append({"payment_id": a["payment_id"], "verified_invoice_id": truth[a["payment_id"]]})
    raise RuntimeError("no submit within 6 calls")
for name, kw in scenarios.items():
    rows = []
    rng = random.Random(1234)  # same transport/missingness draws for every solution
    for k, item in enumerate(items):
        world = item["observation"] if kw is None else migrate(item, rng, **kw)["observation"]
        truth = item["matches"]
        obs, actions, slow = play(world, truth)
        _, again, _ = play(world, truth)
        action = actions[-1]
        orig = copy.deepcopy(item["observation"]); orig["investigations"] = obs["investigations"]
        mapping = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
        exp = expected_posting(orig, mapping)
        try:
            check_action(orig, action)
            key = lambda r: r["invoice_id"]
            ok = sorted(action["ledger"], key=key) == sorted(exp["ledger"], key=key) and \
                all(action[f] == exp[f] for f in ("op", "matches", "suspense", "bank_total"))
        except Exception:
            ok = False
        uniq = {t["transaction_id"]: t for t in orig["transactions"]}
        val = {p: sum(max(0, t["gross"]) for t in uniq.values() if t["payment_id"] == p) for p in truth}
        V = sum(val[p] for p, i in truth.items() if i is not None)
        C = sum(val[p] for p, i in truth.items() if i is not None and mapping.get(p) == i)
        W = 4 * sum(val[p] for p, i in mapping.items() if truth[p] != i)
        R = 180 * (len(actions) - 1)
        rows.append({"score": max(0.0, 100 * (1 - (V - C + W + R) / V)) if ok else 0.0, "U": V - C, "W": W, "R": R,
                     "ok": ok, "deterministic": json.dumps(actions, sort_keys=True) == json.dumps(again, sort_keys=True),
                     "slowest_s": slow})
    out[name] = rows
print(json.dumps(out))
"""


def check_zip(path: Path) -> dict:
    """Packaging facts; raises on a malformed archive."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        flat = all("/" not in n for n in names)
        allowed = all(n.endswith((".py", ".json")) for n in names)
        has_decide = "solution.py" in names and b"def decide(" in zf.read("solution.py")
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "files": len(names),
            "flat": flat, "allowed_types": allowed, "decide": has_decide}


def run(zip_path: Path, data: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        proc = subprocess.run(
            [sys.executable, "-c", WORKER, tmp, str(data), json.dumps(SCENARIOS), str(ROOT)],
            capture_output=True, text=True, check=False, cwd=tmp,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{zip_path.name}: {proc.stderr.strip().splitlines()[-1:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def bootstrap_ci(deltas: list[float], n: int, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(deltas)
    means = sorted(statistics.fmean(rng.choices(deltas, k=k)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def verdict(lo: float, hi: float) -> str:
    return "BETTER" if lo > 0 else "WORSE" if hi < 0 else "NOT PROVEN"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline"); ap.add_argument("candidate")
    ap.add_argument("--data", default=str(ROOT / "packet" / "practice.json"))
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--json")
    a = ap.parse_args()
    base_zip, cand_zip, data = Path(a.baseline), Path(a.candidate), Path(a.data)
    if data.name != "practice.json":
        print(f"NOTE: {data.name} may be in-sample for shipped models; scores are not held-out evidence.")
    zb, zc = check_zip(base_zip), check_zip(cand_zip)
    for name, z in (("baseline", zb), ("candidate", zc)):
        print(f"[packaging] {name}: sha256 {z['sha256'][:16]}… files {z['files']} flat {z['flat']} "
              f"types-ok {z['allowed_types']} decide {z['decide']}")
    rb, rc = run(base_zip, data), run(cand_zip, data)
    report, pooled, failures = {}, [], []
    print(f"\n{'scenario':14s} {'baseline':>9s} {'candidate':>9s} {'delta':>7s} {'95% CI':>17s} "
          f"{'W base→cand':>17s} {'U base→cand':>17s} {'+/-/=':>8s}  verdict")
    for name in SCENARIOS:
        b, c = rb[name], rc[name]
        d = [y["score"] - x["score"] for x, y in zip(b, c, strict=True)]
        pooled += d
        lo, hi = bootstrap_ci(d, a.boot)
        wins, losses = sum(v > 1e-9 for v in d), sum(v < -1e-9 for v in d)
        for who, rows in (("baseline", b), ("candidate", c)):
            if not all(r["ok"] for r in rows):
                failures.append(f"{who}/{name}: {sum(not r['ok'] for r in rows)} integrity failures")
            if not all(r["deterministic"] for r in rows):
                failures.append(f"{who}/{name}: non-deterministic actions")
        mb, mc = statistics.fmean(x["score"] for x in b), statistics.fmean(y["score"] for y in c)
        wb, wc = sum(x["W"] for x in b), sum(y["W"] for y in c)
        ub, uc = sum(x["U"] for x in b), sum(y["U"] for y in c)
        print(f"{name:14s} {mb:9.3f} {mc:9.3f} {mc - mb:+7.3f} [{lo:+7.3f},{hi:+7.3f}] "
              f"{wb:>8d}→{wc:<8d} {ub:>8d}→{uc:<8d} {wins:>2d}/{losses:<2d}/{len(d) - wins - losses:<2d} {verdict(lo, hi)}")
        report[name] = {"baseline": mb, "candidate": mc, "ci": [lo, hi], "verdict": verdict(lo, hi),
                        "W": [wb, wc], "U": [ub, uc], "wins": wins, "losses": losses}
    lo, hi = bootstrap_ci(pooled, a.boot)
    slow = max(r["slowest_s"] for rows in (*rb.values(), *rc.values()) for r in rows)
    print(f"{'pooled':14s} {'':9s} {'':9s} {statistics.fmean(pooled):+7.3f} [{lo:+7.3f},{hi:+7.3f}]  {verdict(lo, hi)}")
    print(f"\n[integrity+determinism] {'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}")
    print(f"[runtime] slowest single call {slow:.3f} s (limit 120 s)")
    promote = not failures and lo > 0 and all(r["verdict"] != "WORSE" for r in report.values()) \
        and zc["flat"] and zc["allowed_types"] and zc["decide"]
    print(f"[decision] {'PROMOTE candidate' if promote else 'KEEP BASELINE'}")
    if a.json:
        Path(a.json).write_text(json.dumps({"baseline": zb, "candidate": zc, "scenarios": report,
                                            "pooled_ci": [lo, hi], "failures": failures,
                                            "promote": promote}, indent=1))


if __name__ == "__main__":
    main()
