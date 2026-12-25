"""Replay grouped CV and explain losses in the worst worlds (dev only).

Usage: python dev/diagnose.py DATA.json [--augment A] [--worst 3]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate
from train import FEATURES, build, fit, fold_of, group_ids

import recon_model
import solution
from recon_features import candidates, pair_vector
from recon_joint import marginals
from recon_parse import parse


def final_obs(item):
    obs = copy.deepcopy(item["observation"]); state = {}
    while True:
        r = solution.decide(obs, state); a, state = r["action"], r["state"]
        if a["op"] == "submit":
            return obs, a
        obs["queries_remaining"] -= 1
        obs["investigations"].append({"payment_id": a["payment_id"],
                                      "verified_invoice_id": item["matches"][a["payment_id"]]})


def explain(item, w):
    obs, action = final_obs(item)
    world = parse(obs); truth = item["matches"]
    probs = solution._probs(world); m = marginals(probs)
    links = {x["payment_id"]: x["invoice_id"] for x in action["matches"]}
    asked = [q["payment_id"] for q in obs["investigations"]]
    for p in world.payments:
        t, got = truth[p.payment_id], links.get(p.payment_id)
        if got == t:
            continue
        kind = "WRONG" if got is not None else "SUSPENSE-ELIGIBLE"
        opts = candidates(world, p)
        print(f"  {kind} {p.payment_id} gross={p.totals.captured} ch={p.channel} sender='{p.sender}' "
              f"tax={p.tax_suffix} src_ref={p.source_ref} day={p.day} linked={got} truth={t}")
        for i in opts.invoices:
            x = dict(zip(FEATURES, pair_vector(p, i, opts)))
            on = {k: v for k, v in x.items() if v and k not in ("abs_gap",)}
            tag = "TRUTH" if i.invoice_id == t else ("LINK" if i.invoice_id == got else "")
            print(f"    {tag:5s} {i.invoice_id} post={m[p.payment_id].get(i.invoice_id, 0):.3f} "
                  f"prior={probs[p.payment_id].get(i.invoice_id, 0):.3f} cust='{i.customer}' tax={i.tax_suffix} "
                  f"ref={i.reference} issued={i.issued_day} gap={p.day - i.issued_day} feats={on}")
        print(f"    NULL post={m[p.payment_id].get(None, 0):.3f}")
        for e in p.evidence:
            print(f"    doc {e.source.value}/{e.status.value} ref={e.reference} tax={e.tax_suffix} "
                  f"tr={e.template_reused} manual={e.manual_entry} ocr={e.ocr_confidence} copies={e.copies}")
        sib = [q for q in world.payments if q.family == p.family and q.payment_id != p.payment_id
               and q.totals.captured == p.totals.captured]
        print(f"    same-family same-amount payments: {[(q.payment_id, truth[q.payment_id], links.get(q.payment_id)) for q in sib]}")
    print(f"  queried: {[(a, truth[a]) for a in asked]}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data")
    ap.add_argument("--augment", type=float, default=0.4); ap.add_argument("--worst", type=int, default=3)
    a = ap.parse_args()
    items = json.loads(Path(a.data).read_text()); fold = fold_of(group_ids(a.data, len(items)), 5)
    res, wts = [None] * len(items), [None] * len(items)
    for f in range(5):
        w = fit(build([it for it, g in zip(items, fold) if g != f], a.augment), 1.0)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"coef": dict(zip(FEATURES, map(float, w)))}, fh)
        idx = [i for i, g in enumerate(fold) if g == f]
        for i, r in zip(idx, evaluate([items[i] for i in idx], fh.name, 0.8)):
            res[i], wts[i] = r, fh.name
    print("mean", round(sum(r["score"] for r in res) / len(res), 3))
    for i in sorted(range(len(items)), key=lambda i: res[i]["score"])[: a.worst]:
        r = res[i]
        print(f"WORLD {i} score={r['score']:.2f} U={r['U']} W={r['W']} R={r['R']} V={r['V']}")
        recon_model._PARAMS_PATH = Path(wts[i]); solution.WEIGHTS = recon_model.load_weights()
        explain(items[i], solution.WEIGHTS)


if __name__ == "__main__":
    main()
