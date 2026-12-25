"""Replay labelled worlds through solution.decide like local_check.py and score.

Usage: python dev/evaluate.py DATA.json [--params P.json] [--thr T] [--quiet]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV_MODE", "1")


def run_world(mod, item):
    """Play one labelled world; return score parts plus the step trace, final action and final obs."""
    obs = copy.deepcopy(item["observation"]); state = {}; queries = []; times = []; steps = []
    for _ in range(6):
        t0 = time.perf_counter(); resp = mod.decide(obs, state); times.append(time.perf_counter() - t0)
        action, state = resp["action"], resp["state"]
        json.dumps(state)
        steps.append({"op": action["op"], "sec": round(times[-1], 4)})
        if action["op"] == "query":
            pid = action["payment_id"]
            assert pid in item["matches"] and pid not in queries and len(queries) < 4
            queries.append(pid); obs["queries_remaining"] -= 1
            obs["investigations"].append({"payment_id": pid, "verified_invoice_id": item["matches"][pid]})
            steps[-1].update(payment_id=pid, answer=item["matches"][pid])
            continue
        mapping = {m["payment_id"]: m["invoice_id"] for m in action["matches"]}
        uniq = {t["transaction_id"]: t for t in obs["transactions"]}
        val = {p: sum(max(0, t["gross"]) for t in uniq.values() if t["payment_id"] == p) for p in item["matches"]}
        V = sum(val[p] for p, i in item["matches"].items() if i is not None)
        C = sum(val[p] for p, i in item["matches"].items() if i is not None and mapping.get(p) == i)
        W = 4 * sum(val[p] for p, i in mapping.items() if item["matches"][p] != i)
        R = 180 * len(queries)
        return dict(score=max(0.0, 100 * (1 - (V - C + W + R) / V)), U=V - C, W=W, R=R, V=V,
                    q=len(queries), nwrong=sum(item["matches"][p] != i for p, i in mapping.items()),
                    nlinks=len(mapping), tmax=max(times), steps=steps, action=action, obs=obs)
    raise AssertionError("no submit")


def evaluate(items, params=None, thr=None):
    import recon_model
    import solution
    if params is not None:
        recon_model._PARAMS_PATH = Path(params)
        solution.WEIGHTS = recon_model.load_weights()
    if thr is not None:
        solution.THRESHOLD = thr
    return [run_world(solution, it) for it in items]


def summary(res):
    n = len(res)
    agg = {k: sum(r[k] for r in res) for k in ("U", "W", "R", "V", "q", "nwrong", "nlinks")}
    return dict(mean=round(sum(r["score"] for r in res) / n, 3), min=round(min(r["score"] for r in res), 2),
                tmax=round(max(r["tmax"] for r in res), 3), **agg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--params")
    ap.add_argument("--thr", type=float); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    res = evaluate(json.loads(Path(a.data).read_text()), a.params, a.thr)
    if not a.quiet:
        for k, r in enumerate(res):
            print(k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in r.items()
                      if x not in ("steps", "action", "obs")})
    print(json.dumps(summary(res)))
