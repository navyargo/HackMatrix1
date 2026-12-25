"""Re-derive candidate-filter and evidence statistics from labelled worlds."""
import json, sys
from collections import Counter
sys.path.insert(0, ".")
from recon_parse import parse

def cands(w, p, used=()):
    out = []
    for i in w.invoices:
        if (i.merchant, i.currency) != (p.merchant, p.currency): continue
        if i.amount != p.totals.captured: continue
        if i.family != p.family: continue
        if i.cancelled and p.totals.captured != p.totals.refunded: continue
        out.append(i)
    return out

c = Counter()
for path in sys.argv[1:]:
    for item in json.load(open(path)):
        w = parse(item["observation"]); truth = item["matches"]
        for p in w.payments:
            t = truth[p.payment_id]; cs = cands(w, p); ids = [i.invoice_id for i in cs]
            c["pay"] += 1; c[f"ncand={min(len(cs),4)}"] += 1
            if t is None:
                c["null"] += 1; c["null_tax_hit_any_inv"] += any(i.tax_suffix == p.tax_suffix for i in w.invoices)
                c["null_ncand>0"] += bool(cs); continue
            c["truth_in_cands"] += t in ids
            inv = {i.invoice_id: i for i in w.invoices}[t]
            c["tax_eq"] += inv.tax_suffix == p.tax_suffix
            c["ref_present"] += p.source_ref is not None
            c["ref_eq"] += p.source_ref == inv.reference
            tax_hits = [i for i in cs if i.tax_suffix == p.tax_suffix]
            c["uniq_tax"] += len(tax_hits) == 1
            c["uniq_tax_correct"] += len(tax_hits) == 1 and tax_hits[0].invoice_id == t
            for e in p.evidence:
                k = f"{e.source.value}/{e.status.value}/tr={e.template_reused}"
                c[k + " n"] += e.reference is not None; c[k + " ok"] += e.reference == inv.reference
for k in sorted(c): print(k, c[k])
