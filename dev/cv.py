"""Grouped k-fold CV over dataset_info group_index; sweeps threshold and augmentation.

Usage: python dev/cv.py TRAIN.json [--folds 5] [--augment A] [--l2 X] [--thr t1,t2,...] [--calibrate]

--calibrate nests temperature fitting: each outer fold fits T on inner grouped
out-of-fold posteriors of its own training part only.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate, summary
from train import FEATURES, build, fit, fit_temperature, fold_of, group_ids


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("data")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--augment", type=float, default=0.0)
    ap.add_argument("--l2", type=float, default=1.0); ap.add_argument("--thr", default="0.8")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    items = json.loads(Path(a.data).read_text())
    gids = group_ids(a.data, len(items))
    fold = fold_of(gids, a.folds)
    thrs = [float(t) for t in a.thr.split(",")]
    res: dict[float, list] = {t: [None] * len(items) for t in thrs}
    for f in range(a.folds):
        tr = [it for it, g in zip(items, fold) if g != f]
        tr_g = [gid for gid, g in zip(gids, fold) if g != f]
        te_idx = [i for i, g in enumerate(fold) if g == f]
        w = fit(build(tr, a.augment), a.l2)
        temp = fit_temperature(tr, tr_g, a.augment, a.l2, a.folds - 1) if a.calibrate else 1.0
        print(f"fold {f}: temperature {temp:.3f}", file=sys.stderr)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"coef": dict(zip(FEATURES, map(float, w))), "temperature": temp}, fh)
        for t in thrs:
            for i, r in zip(te_idx, evaluate([items[i] for i in te_idx], fh.name, t)):
                res[t][i] = r
    for t in thrs:
        print(json.dumps({"thr": t, "augment": a.augment, "l2": a.l2, "calibrate": a.calibrate,
                          **summary(res[t])}))


if __name__ == "__main__":
    main()
