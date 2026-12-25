"""Fit the conditional-logit weights on labelled worlds; write params.json.

Usage: python dev/train.py OUT.json TRAIN.json [MORE.json ...] [--l2 X] [--augment A]
                           [--calibrate]

--calibrate fits one softmax temperature on grouped out-of-fold posteriors
(dataset_info group_index) and stores it as "temperature" in params.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recon_features import FEATURES, candidates, null_vector, pair_vector
from recon_parse import parse


def build(items, augment=0.0, seed=0):
    rng = np.random.default_rng(seed)
    groups = []
    for item in items:
        obs = item["observation"]
        if augment > 0:
            obs = json.loads(json.dumps(obs))
            for p in obs["payments"]:
                rate = augment * (2.0 if p.get("channel") == "wallet" else 1.0)
                if rng.random() < rate:
                    p["source_ref"] = None
        w = parse(obs)
        for p in w.payments:
            opts = candidates(w, p)
            rows = [null_vector(w, p)] + [pair_vector(p, i, opts) for i in opts.invoices]
            ids = [None] + [i.invoice_id for i in opts.invoices]
            truth = item["matches"][p.payment_id]
            if truth not in ids:
                continue
            groups.append((np.array(rows), ids.index(truth)))
    return groups


def fit(groups, l2=1.0):
    d = len(FEATURES)

    def f(w):
        loss, grad = 0.0, np.zeros(d)
        for X, y in groups:
            s = X @ w
            s -= s.max()
            e = np.exp(s); pr = e / e.sum()
            loss -= np.log(pr[y] + 1e-300)
            grad -= X[y] - pr @ X
        return loss + 0.5 * l2 * w @ w, grad + l2 * w

    res = minimize(f, np.zeros(d), jac=True, method="L-BFGS-B")
    return res.x


def group_ids(data_path: str, n: int) -> list:
    """Source-group id per example from dataset_info.json (example index if absent)."""
    info_path = Path(data_path).parent / "dataset_info.json"
    if not info_path.exists():
        return list(range(n))
    rows = json.loads(info_path.read_text())["group_index"].get(Path(data_path).name)
    if not rows:
        return list(range(n))
    return [r["group_id"] for r in sorted(rows, key=lambda r: r["example_index"])]


def fold_of(groups: list, k: int) -> list[int]:
    uniq = sorted(set(groups))
    return [uniq.index(g) % k for g in groups]


def fit_temperature(items, groups, augment=0.0, l2=1.0, k=5) -> float:
    """Temperature T minimising NLL of out-of-fold softmax(score / T), grouped folds."""
    fold = fold_of(groups, k)
    oof = []
    for f in range(k):
        w = fit(build([it for it, g in zip(items, fold) if g != f], augment), l2)
        oof += [(X @ w, y) for X, y in build([it for it, g in zip(items, fold) if g == f])]

    def nll(log_t):
        t = float(np.exp(log_t[0])); total = 0.0
        for s, y in oof:
            z = s / t; z = z - z.max()
            total -= z[y] - np.log(np.exp(z).sum())
        return total

    res = minimize(nll, np.zeros(1), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4})
    return float(np.exp(res.x[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("data", nargs="+")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--augment", type=float, default=0.0)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    items, gids, h = [], [], hashlib.sha256()
    for path in a.data:
        raw = Path(path).read_bytes(); h.update(raw); part = json.loads(raw)
        items += part; gids += [(Path(path).name, g) for g in group_ids(path, len(part))]
    w = fit(build(items, a.augment), a.l2)
    temp = fit_temperature(items, gids, a.augment, a.l2) if a.calibrate else 1.0
    out = {"version": 1, "features": list(FEATURES), "coef": dict(zip(FEATURES, map(float, w))),
           "temperature": temp, "l2": a.l2, "augment": a.augment,
           "data_sha256": h.hexdigest(), "data": [Path(p).name for p in a.data]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["coef"].items():
        print(f"{k:22s} {v:+.3f}")
    print(f"{'temperature':22s} {temp:.3f}")


if __name__ == "__main__":
    main()
