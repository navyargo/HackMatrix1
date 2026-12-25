# RESULTS

## v1 (2026-11-05 12:48 IST) — dist/submission_v1.zip sha256 fb9a706f…92e1
Commands: `python dev/evaluate.py packet/{training,practice}.json --quiet`,
`python local_check.py ../solution.py {smoke,training,practice}.json`.

| Set | Mean | Min | U | W | R | V | wrong links | queries |
|---|---|---|---|---|---|---|---|---|
| training (in-sample, not CV) | 97.12 | 70.64 | 127,000 | 222,000 | 43,200 | 14,080,000 | 7 | 240 |
| practice (held out, run 1) | 94.95 | 40.43 | 88,500 | 152,000 | 14,400 | 5,135,000 | 3 | 80 |
| starter baseline | train 49.99 / practice 44.86 | | | | | | | 0 |

local_check: smoke, training, practice all PASS (no assertion errors).
Max per-call time 0.28 s (laptop). Clean-room: import 0.10 s, first call 0.009 s, `python -I`,
cwd elsewhere, read-only unzip folder.

## Grouped 5-fold CV (dataset_info group_index), training, 4-query cap — 12:50–12:53 IST
`python dev/cv.py packet/training.json --thr 0.7,0.75,0.8,0.85,0.9 [--augment A]`

| thr | mean | wrong links | U | W |
|---|---|---|---|---|
| 0.70 | 97.12 | 9 | 106,000 | 242,000 |
| 0.75 | 97.00 | 9 | 121,500 | 242,000 |
| 0.80 | 96.99 | 8 | 133,000 | 232,000 |
| 0.85 | 96.69 | 8 | 181,000 | 232,000 |
| 0.90 | 95.56 | 8 | 265,000 | 270,000 |
Kept 0.8 (theory optimum; curve flat 0.7–0.8; differences are within ~1 wrong link).

Reference augmentation (training drops source_ref at rate A, 2A for wallet). Stress set =
training with 85% of wallet source_ref and their processor-receipt refs removed (seed 7).

| augment | ordinary CV | stress CV | stress min |
|---|---|---|---|
| 0.0 | 96.99 | 95.96 | 45.62 |
| 0.2 | 97.01 | 96.31 | 45.62 |
| 0.4 | 97.05 | 96.68 | 70.64 |

## v2 (12:54 IST) — params retrained on all training, augment 0.4
dist/submission_v2.zip sha256 51034d9d…22c3. local_check smoke/training/practice PASS.
Clean-room: import 0.24 s, call 0.05 s. Practice not re-run (1 of 2 practice runs used).

## Practice run 2 of 2 (last) — v2 ZIP, 12:57 IST
SHA-256 re-verified: 51034d9daeb4e2d4317e381e76eeff741cc59650ec3b73ef6e487edc876b22c3.
Command (ZIP unzipped to an empty scratch folder, run from packet/):
`python3 -I local_check.py <tmp>/solution.py practice.json` → exit 0, 20 worlds.
Raw output saved in dev/practice_v2_run2.txt.

| mean | min | U | W | R | reviews | integrity failures | all-suspense submits |
|---|---|---|---|---|---|---|---|
| 95.24 | 40.43 (world 11) | 73,500 | 152,000 | 14,400 | 80 | 0 (no assertion) | 0 (no world has correct_value 0) |

Next-worst: world 10 = 90.32, world 5 = 93.66. Gap to CV (~97.0): 1.8 points; world 11 alone
(W = 120,000) accounts for most of it. Partial link-drop retries inside the validator loop are
not instrumented, so only full all-suspense fallbacks are counted.
Practice is now spent for this stage; it will not be used for tuning.

## v3 (13:15 IST) — fix 1 (evidence collapse + conflict features) + fix 2 (OOF temperature)
dist/submission_v3.zip sha256 ae6569d89f2e7b25b02d0caedfd3b27c4cc8583a9f29cd56f9f3e9341c5d4ef5
Params: `python dev/train.py params.json packet/training.json --augment 0.4 --thr 0.8 --calibrate`
(T = 0.897); copy in dist/params_v3.json.
Grouped 5-fold CV, augment 0.4: `python dev/cv.py <data> --augment 0.4 --thr 0.7,0.8,0.85 [--calibrate]`

| config | ordinary CV (thr 0.8) | wrong | stress CV (thr 0.8) | wrong |
|---|---|---|---|---|
| v2 | 97.05 | 8 | 96.68 | — |
| fix 1 | 97.37 | 7 | 97.15 | 8 |
| fix 1 + 2 (v3) | **97.56** | 8 | **97.20** | 10 |
Same-CV other thresholds, v3: 0.7 → 97.59 / 96.93; 0.85 → 97.57 / 97.19.
Training in-sample: 98.01 (min 69.99), 7 wrong links, 239 queries, max call 0.64 s.
Clean-room (`python3 -I`, read-only unzip): local_check smoke/training/practice exit 0;
import 0.12 s, first call 0.29 s. Practice was run only as an integrity check after v3 was
frozen; it played no part in any choice.

## v4 (audit fixes) — dist/submission_v4.zip
sha256 418053bb503ef71b27f4bc1d07aeb2317f2d5295df5acc9e895b959661b86324. Same params as v3
(coefficients and T = 0.897 identical; stored `threshold` key removed, now derived from rules).
Backups: dist/submission_v3.zip, dist/v3_src/.

| set | v3 | v4 | notes |
|---|---|---|---|
| practice (comparison only, no tuning) | 95.305 | 95.305 | min 40.43 (world 11), 3 wrong links |
| ordinary grouped CV, thr 0.8, calibrated | 97.557 | 97.595 | |
| stress grouped CV | 97.198 | 96.772 | all of it is world 14, one 18,000 link; see NOTES |
| training in-sample | 98.010 | 98.048 | world 14 now 99.78 |
| smoke | 99.688 | 99.688 | |
Official local_check on the unzipped ZIP (`python3 -I`, read-only, cwd elsewhere): smoke, training,
practice exit 0, so 0 integrity failures over 82 worlds. Max call 0.41 s; import 0.05 s.
pytest 8 passed; ruff and mypy clean on submission files.

## v5 (reliability + bounded runtime) — dist/submission_v5.zip
sha256 ad243ca5a64880bdf615117d8e822a989109e7da6ebdbf345ce13c00db2c61df. params.json identical to v4.
Benchmark: `python dev/benchmark.py <data...> --solutions <v4 dir> .` (own process each; integrity =
posting equals official expected_posting and passes every hard rule). Synthetic worst cases from
`dev/synth.py` (all payments compete for all invoices), per-call limit 30 s for this run.

| set | ver | mean | median | min | C | U | W | R | integrity | timeouts | max call s | peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| training (60) | v4 | 98.048 | 99.667 | 69.99 | 14,010,000 | 70,000 | 128,000 | 43,020 | 0 | 0 | 0.763 | 29.0 |
| | v5 | 98.048 | 99.667 | 69.99 | 14,010,000 | 70,000 | 128,000 | 43,020 | 0 | 0 | 0.191 | 29.1 |
| practice (20) | v4 | 95.305 | 99.604 | 40.43 | 5,059,500 | 75,500 | 152,000 | 14,400 | 0 | 0 | 0.039 | 18.1 |
| | v5 | 95.305 | 99.604 | 40.43 | 5,059,500 | 75,500 | 152,000 | 14,400 | 0 | 0 | 0.017 | 18.0 |
| stress (60) | v4 | 97.196 | 99.638 | 69.32 | 13,955,500 | 124,500 | 210,000 | 43,200 | 0 | 0 | 0.449 | 29.4 |
| | v5 | 97.196 | 99.638 | 69.32 | 13,955,500 | 124,500 | 210,000 | 43,200 | 0 | 0 | 0.218 | 29.4 |
| synth 12x14 (3) | v4 | 0 | 0 | 0 | — | — | — | — | 0 | 3 | >30 | 25.5 |
| | v5 | 42.93 | 29.60 | 29.60 | 378,000 | 162,000 | 144,000 | 2,160 | 0 | 0 | 3.626 | 21.1 |
| synth 22x30 (3) | v4 | 0 | 0 | 0 | — | — | — | — | 0 | 3 | >30 | 108.2 |
| | v5 | 31.47 | 29.80 | 19.80 | 558,000 | 522,000 | 216,000 | 2,160 | 0 | 0 | 5.082 | 29.8 |
Synthetic scores measure completion/validity only (out-of-distribution noise; not tuned on).
v4 single decide() on synth 12x14 profiled at >100 s (VOI re-ran a 0.5 s exact pass ~180 times).

Grouped CV (augment 0.4, calibrated, thr 0.8): v5 = v4 exactly (ordinary 97.595, stress 96.772).
Hyper-parameter checks, not adopted: l2 0.3 → 97.661 / 96.719 (mixed, noise); l2 3 → 95.535 /
94.271; augment 0.6 → 97.429 / 96.769. Official local_check on unzipped v5 (`python3 -I`,
read-only): smoke, training, practice exit 0. pytest 13 passed; ruff + mypy clean.

## v6 (dist/submission_v6.zip, sha256 e9b2e308fe0a3696c36b0cb4d1b1706a4a50dec39b0b4dee8c0fea63707928ae)
| set | v5 | v6 |
|---|---|---|
| practice original | 95.305 | 95.344 |
| training original (in-sample) | 98.048 | 98.074 |
| practice simulated twist ERP5 / ERP8 | 0 / 0 (20/20 integrity fail) | 93.772 / 92.986 (0 fail) |
| grouped CV migrated (fixed T) | 93.794 (v5 recipe) | 95.984 |
| grouped CV original (fixed T) | 97.499 | 97.728 |
Synthetic worst case: max call 4.8 s, 28.8 MB. 20/20 pytest pass.
