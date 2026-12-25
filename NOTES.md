# NOTES — decision log

## Contract (from SCHEMA.md / local_check.py)
decide(observation, state) -> {action, state}; ≤4 distinct queries then one submit.
Posting must equal local_check.expected_posting exactly (ledger order free).

## Conflicts and resolutions
- local_check loads solution.py by file path and does not put its folder on sys.path:
  solution.py inserts its own directory into sys.path before importing helpers.
- Local Python is 3.12.7 (grader 3.12.14); all package versions match the pins.
- Master prompt suggests a rule scorer for v1; went straight to a conditional-logit
  scorer + exact joint enumeration because it took about as long to write.

## Decisions
- Candidates: same merchant+currency (never relaxed); amount == captured, same family
  token, cancelled only if fully reversed. Relaxed (capacity-feasible, same family)
  only when nothing passes; flagged by feature `relaxed`.
- NULL is an explicit option per payment; key feature `null_no_tax_anywhere`.
- Model: conditional logit (softmax over candidates + NULL), L2=1, fitted with scipy
  L-BFGS in dev/train.py; coefficients in params.json (no pickles).
- Joint: union-find components over shared candidate invoices; exact one-to-one
  marginals by a forward/backward pass over used-invoice-set states, levels rescaled
  (no underflow). Work (state x option expansions) is checked before each level and
  capped at 200,000 per pass; above it, options are pruned at 1e-6/1e-4/1e-3/1e-2
  (NULL never pruned, so verified exclusions can never make inference infeasible);
  last resort is independent probabilities with verified invoices removed.
  Real-data maximum per pass: 33,548 (no pruning or fallback ever triggered).
- Queries: VOI = expected component loss before minus expected loss after the
  hypothetical answer (answers weighted by joint marginals, so competing claims are
  included); buy iff VOI > query_cost. Exact VOI only for the 8 payments with the
  largest own expected loss (chosen query ranked <= 4th in all 559 public decisions),
  within a deterministic budget of 20M expansions per call (real max 727k); beyond it a
  candidate is scored by its own expected loss, a proven lower bound on VOI.
- Decision: link argmax-marginal invoice iff marginal > m/(1+m) (0.8 for m = 4).
  Links ordered by expected gain g((1+m)q - m); each payment has at most one invoice
  above the threshold, so this greedy is the exact max-weight (expected-money) matching.
  query_cost and m come from observation.rules (BRIEF constants if missing/invalid).
- Posting: links breaking a per-link hard rule (merchant, currency, capacity, refund,
  cancelled) are removed individually (recon_validate.infeasible_links); the posting must
  then pass check_action; else verified links only; else all-suspense. A verified link is
  omitted only if posting it would itself be illegal.
- Verified answers: claimed before any prediction; a verified null is never linked. On any
  pipeline exception decide() posts only the verified links (validated), never raises.
- Unknown document source/status values are skipped instead of failing the batch.
  Non-int money raises (no valid posting exists); decide then emits all-suspense
  unless DEV_MODE=1.

## Signal table (analysis/signals.py, training, lineage-collapsed)
- truth in strict candidates 1200/1200; nulls 120, all have candidates; null tax hits any
  ledger invoice 0/120.
- tax_eq 1057/1200; exactly one candidate shares tax 1198; correct 1057.
- source_ref present 1126, correct 836.

## Open items
- Grouped CV in dev/cv.py; ruff + mypy clean on submission files; regression tests in
  dev/test_recon.py (`python -m pytest dev -q`).
- v2 trains with reference augmentation 0.4 (see RESULTS.md).

## Diagnosis — 3 worst worlds, stressed grouped CV, v2 config (augment 0.4, thr 0.8)
Command: `python dev/diagnose.py <scratch>/stress/training.json` (stress = training with 85% of
wallet source_ref + their processor-receipt refs removed, seed 7). CV mean reproduced: 96.683.
Full dump: dev/diag_stress_v2.txt. Each world lost exactly ONE wrong link; no eligible payment was
left in suspense apart from that same payment's U.

| world | score | U | W | R | wrong payment | gross | posterior of wrong link | truth posterior |
|---|---|---|---|---|---|---|---|---|
| 19 | 70.64 | 18,000 | 72,000 | 720 | wallet, 'Lotus TRDG' (alias) | 18,000 | 0.992 | 0.008 |
| 50 | 72.65 | 12,000 | 48,000 | 720 | wallet, src_ref removed by stress | 12,000 | 0.964 | 0.030 |
| 45 | 74.35 | 7,500 | 30,000 | 720 | card_settlement | 7,500 | 0.886 | 0.109 |

What misled the model (3 same-amount, same-family candidates in every case):
- W19: payment tax_suffix + active ERP advice (manual entry) + superseded bank memo (a copy of the
  ERP: same ref and tax) all point at sibling inv_f9a9…; raw source_ref and processor receipt
  pointed at the TRUTH. Bank memo was counted twice (doc_tax_eq=2, doc_inactive_ref_eq).
- W50: same structure, tax + ERP + copied bank memo on a sibling; the raw ref that might have
  disagreed was removed by the stress test, so nothing contradicted it.
- W45: tax + raw source_ref + processor receipt (one origin) on a sibling; the bank memo's
  ref and tax pointed at the TRUTH; the ERP (template_reused) pointed at a third invoice already
  claimed by a queried payment.
None of the three was queried: posteriors looked confident, so VOI ranked them low.

Supporting counts on ordinary training (no code change; one-off script):
- payment tax-candidate ≠ source_ref-candidate: 363 cases → truth = tax 248 (68%), = ref 100 (28%).
- tax = ERP ≠ source_ref: 114 → truth = tax/ERP 101 (89%), = ref 11. Model said 0.992 in W19.
- bank memo shares the ERP reference in 187/450 payments that have both (correlated copy).

Common failure pattern: the payer's own tax suffix and the documents correlated with it (copied
bank memo, ERP advice, or the same-origin processor receipt) point at a same-amount sibling
invoice. The model adds these as independent votes, so the posterior reaches 0.89–0.99 when the
empirical rate for that evidence pattern is about 0.68–0.89. Overconfidence both lets the link
through the 0.8 threshold and keeps VOI from spending a query on it.

Proposed fixes (both implemented in v3, 13:04–13:15 IST; see RESULTS.md):
1. Collapse correlated evidence and add an explicit conflict feature: count a bank memo whose
   ref/tax equals the ERP's as one vote; don't count a processor-receipt ref equal to the raw
   source_ref again; add `tax_ref_conflict` (tax candidate ≠ ref candidate) and
   `doc_disagrees` (some active document points at another candidate). Expected effect:
   posteriors in conflict cases move toward the observed 0.68–0.89, so W45-type cases (0.886)
   drop under 0.8 (loss 5g → g) and W19/W50-type cases gain VOI and are more likely to be queried.
   Risk: a few more abstentions on correct tax-only links (more U).
2. Out-of-fold calibration: fit one temperature (or reliability bins) on grouped-CV out-of-fold
   posteriors and apply it before the joint step. Expected effect: removes systematic
   overconfidence in both the threshold decision and the VOI ranking. Smaller, global effect;
   cannot fix the double counting on its own.
Neither effect is measured yet; each must beat v2 on grouped CV (ordinary and changed) first.

## v3 decisions (13:15 IST)
- Fix 1 kept: correlated-evidence collapse (`_is_copy`) + `tax_ref_conflict`, `tax_erp_agree`,
  `bank_ref_other`. Beat v2 on ordinary and stress grouped CV at thr 0.8.
- Fix 2 kept: one softmax temperature fitted on grouped out-of-fold NLL (dev/train.py
  --calibrate; nested inside dev/cv.py). Applied at load time as w/T, so inference unchanged.
  Finding: after fix 1 the model is slightly UNDER-confident (T ≈ 0.88–0.90 in every fold),
  so calibration sharpens; the overconfidence diagnosed in v2 was double counting, which fix 1
  removed. Threshold kept at 0.8 (loss algebra); 0.85 scored marginally higher in the same CV
  but choosing it there would be tuning on ~1 wrong link of noise.

## v4 decisions (audit fixes)
- Exact joint changes exactly one stress-CV world (14): a payment at independent 0.567 rose to
  0.951 after a query took its runner-up invoice, and was wrong (truth had 0.019). Kept, because
  such constraint-promoted links (independent <= 0.8, joint > 0.8) are correct 29/30 ordinary and
  32/35 stress (in-sample), well above the 80% break-even; v3 avoided this case only because its
  enumeration cap skipped the constraint.
- Candidate audit: truth is in strict candidates for 100% of eligible payments in training,
  practice and smoke; no relaxed, partial or zero-capture cases occur. Relaxed fallback kept for
  hidden data (capacity-feasible, same family, flagged by feature `relaxed`, weight 0).

## Loss diagnosis after v5 (no code change shipped)
Out-of-fold (grouped CV, nested temperature) loss classification; practice used for diagnosis only.
- Candidate generation: truth among candidates in 100% of losses (0 recall failures).
- Assignment / posting: 0 failures.
- Wrong links are most of the loss (ordinary 220,000 of 255,500; stress 342,500 of 398,000;
  practice 190,000 of 227,500). Typical case: payer's own source_ref + tax_suffix agree on a
  same-amount sibling; the truth has weaker or no distinguishing evidence. None was queried
  (own-loss rank 4-16 at the first decision).
- Pattern rates: ref+tax agree on one sibling and no active ERP/bank doc contradicts → 0.989 /
  0.997 correct (training / stress); contradicted by an active ERP/bank doc → 0.960 / 0.959.
- Rejected fix: feature payer_agree_contradicted (ref_eq * tax_eq * other-doc contradiction).
  CV ordinary 97.595 → 95.866 (one world fell to 0, W 176k → 416k); stress 96.772 → 96.917.
  Only ~12 positive errors; the weight overshoots and moves confidence onto another sibling.
- Calibration is not biased: OOF expected vs actual wrong links by band are 9.8 vs 8 (ordinary)
  and 11.9 vs 11 (stress). Remaining wrong links are the calibrated tail; the VOI query rule
  already targets highest expected loss. v5 retained.

## v6 — twist (staged-operations-v1) compatibility, 2026-11-05
- Spec: packet_twist/RECORDS.md. Money/transactions/documents only in `raw_feed.events`; roster identity null.
- Verified defect: v5 on simulated migrated worlds posts empty ledgers -> 80/80 integrity failures, score 0.
- Fix: `recon_feed.normalize` (highest revision per (source,kind,record_id), replay-safe, order-independent;
  Decimal money x minor_units_per_money_unit; clock offset + exclusive snapshot for documents only;
  roster fields filled from processor receipt). Called first in `solution.decide`; no-op for the original format.
- `recon_parse._parse_payment`: null sender_name -> "" (was the string "None").
- Retrained on original + simulated-migrated training (dev/migrate.py, ERP lag 5/8 alternating),
  augment 0.4, l2 1, T=0.930. Grouped CV (fixed T): migrated 93.794 -> 95.984; original 97.499 -> 97.728.
- Simulator assumptions (unverified, no labelled post-twist data exists): snapshot = (as_of_day+1)*1440,
  stale revisions differ in money/refs, sources dict keyed by name.

## Stage T feedback on v6 (sha e9b2e308…): ordinary 95.821 (W 190k), changed 92.636 (W 496k, U 289k)
- Changed V == ordinary V: same worlds migrated. W/V: 1.8% ordinary vs 4.6% changed.
- Reproduction (grouped CV, training only): ERP 5/8-day lag sim W/V 1.7% (does not reproduce);
  ERP never delivered W/V 3.9% (reproduces). Hypothesis: on official changed cases most ERP advice is
  absent at the snapshot; remaining evidence is the payer's own receipt (same origin as roster) + bank memo,
  so same-amount siblings are separated by the payer's own ref/tax only (the known v5 failure pattern).
- Rejected: add ERP-absent worlds to training (never-ERP W 552k->624k, lag-8 248k->152k: inconsistent).
- Rejected: global temperature 1.2 / 1.5 (never-ERP 93.99->94.23/92.86 but ordinary 97.70->96.96/95.13).
- No v7 packaged; v6 remains the submission.

## Final ambiguity attribution (v6 params, held-out practice migrated; ERP absent and ERP lag 8)
- Both scenarios: W 200k = 4 wrong links (worlds 11:150k, 8:60k, 5:20k, 10:20k). All in 3-candidate
  same-amount sibling groups; truth always among candidates; none queried (first-decision own-loss rank 4-12).
- Wrong target always carries the payer's own ref+tax (receipt = same origin). Worlds 5/10: the bank memo
  points at the truth but loses to ref+tax; worlds 11/8: the bank memo also agrees with the wrong sibling.
- p_link 0.94-0.999: a best-vs-second gap rule would need a margin >= 0.96 to touch 3 of 4, which would
  also abstain many correct links; not testable with fold consistency before the cutoff. Not implemented.
- Decision: v6 retained (sha e9b2e308…).

## Post-feedback experiments (18:00), per-fold grouped CV vs v6 recipe (T=0.93)
| variant | original | ERP lag 8 | ERP absent |
|---|---|---|---|
| v6 recipe | 97.702 (W158k) | 95.889 (W248k) | 93.987 (W504k) |
| + practice (orig+migrated) in training | 97.113 | 95.775 | 93.717 |
| + feature bank_vs_payer (bank memo names inv, payer ref names sibling) | 97.664 | 95.365 (W320k) | 92.853 (W624k) |
Both rejected (worse in every scenario). Harness bug found and fixed in scratch xcvf.py: dev/evaluate.py
puts project root first on sys.path, so alternate code trees must be imported before it.
v6 retained.
| orphan ERP-copy bank memo scored as ERP (lineage names another doc, no ERP member) | 97.087 (W248k) | 96.501 (W170k) | 92.702 (W624k) |
Rejected: helps ERP-lag-8 but hurts original and ERP-absent; inconsistent across scenarios.
Data fact kept for future work: 886 of 1,075 non-self lineages are bank memos naming an ERP advice id.
| F: missing-ERP regime interactions (noerp x ref_eq / tax_eq / bank_ref_eq) | 97.321 | 95.957 | 94.020 |
| F + ERP-absent worlds in training | 97.992 | 96.846 | 92.855 |
F rejected (no gain beyond noise; original -0.38). F+never rejected: ERP-absent -1.13, driven by one
fold (92.96 -> 87.23 = one extra wrong high-value link). Recurring observation: adding ERP-absent training
worlds consistently lowers ERP-absent CV (also seen 93.99 -> 92.84), so differences of ~1 point here are
single-world flips. v6 retained.

## v7 — contested memo references (dist/submission_v7.zip, sha 76515cf4…d5f7)
Traced failure: ERP-absent training world 46 (v6 score 0, W 240k): pay 86a179 and pay 2c43fd both carry the
SAME bank memo ref INV-3087579/6465; v6 counted it as full independent support for both -> confident swap
(joint 0.969/0.990), so neither was queried. With ERP present v6 queries both and is right.
Mechanism stats (active ERP/bank refs also cited by another payment's active ERP/bank doc):
correct 0.403 vs 0.657 unique (training), 0.412 vs 0.631 (ERP-absent), 0.321/0.500 vs 0.676/0.724 (practice).
G (full refit + doc_ref_shared): CV 97.58 / 95.77 / 95.29; practice 94.95/93.07/93.02/93.07 -> rejected
  (weight shift broke world 19 via tax + superseded memo).
H (v6 coefficients frozen, only doc_ref_shared fitted; nested per fold, coef -0.54..-0.66; final -0.615):
  CV original 98.109 (W118k) / lag8 96.295 (W208k) / absent 95.680 (W254k) vs v6 97.702 / 95.889 / 93.987.
  Practice held out: original 95.262 (v6 95.344), lag5 92.947 (93.772), lag8 92.903 (92.986), absent 92.986 (92.903).
  Practice lag5 drop = world 8 query reallocation (identical probabilities for the lost payment; v6 had queried it).
Code: recon_features.Options.contested, _memo_refs, _contested_refs, feature doc_ref_shared. v6 kept in dist.
v7 final: _contested_refs now uses a per-world citation Counter (identity-cached) instead of an O(n^2)
rescan; 1200/1200 actions byte-identical to the first v7 build (training+practice x original/ERP5/absent).
Worst synthetic call 3.79 s (v6 3.87 s). Test checks fast path == brute-force definition and that it fires.
First v7 build kept as dist/submission_v7_initial.zip.

## Correction (19:05): v7 is NOT better than v6 — keep v6
dev/validate.py (paired per-world, held-out practice, bootstrap 95% CI, integrity vs expected_posting on the
original observation, double-play determinism, packaging checks) — v6 vs v7:
original -0.082 [-0.247,0], erp_late5 -0.825 [-2.394,0], erp_late8 -0.082, erp_absent +0.082,
erp_missing50 (never used for design) -0.661 [-2.229,+0.247]; pooled -0.314 [-0.776,+0.016]. Decision: KEEP v6.
Claims withdrawn: "upload v7" recommendation; v7's grouped-CV gains (training-derived, hypothesis chosen after
seeing training world 46) did not transfer to held-out data. Lesson: promotion now requires dev/validate.py.

## v8 = v6 + two verified feed-robustness fixes (dist/submission_v8.zip, sha cab3d328…)
1. recon_feed._snapshot: breadth-first search for snapshot_business_minute anywhere in the observation.
   v6 only looked at raw_feed / top level; with the minute nested, v6 read 16 future documents (14 ERP) as
   current evidence in smoke world 0. Practice, nested snapshot + adversarial future docs: v6 92.74 -> v8 95.31
   (ERP lag 5), 92.74 -> 94.52 (lag 8). Test: test_future_documents_never_change_the_decision.
2. recon_feed._fill_roster: no receipt -> sender_name from ERP advice / bank memo (document family == roster ==
   truth family in 100% of labelled docs). Test fails on v6 (0 candidates), passes on v8.
Validator (dev/validate.py, practice held out): identical to v6 in original/erp_late5/erp_late8/erp_absent/
erp_missing50 (0 world changes); future_nested +1.783 [+0.054,+4.994] 4/0/16; pooled +0.297 [+0.009,+0.844].
Model, features and params unchanged from v6. Validation fix: simulator now adds spec fallback receipts
(older sim invented ~1.9 pts of twist loss); with them v6 sim drop is 0-1 pt vs 3.2 official, so the
official changed-case loss is mostly NOT reproduced by delay-only simulation. v6's score in the nested-snapshot
scenario (92.74) is close to its official changed score (92.64): consistent with, not proof of, that cause.
