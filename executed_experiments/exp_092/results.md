# exp_092 v1 — candidate-aware compact cross encoder

Author: J. Reviewed 2026-11-17.

**Hypothesis:** joint attention between measured peaks and candidate fingerprint tokens improves same-formula discrimination.

**Run:** `ckpts/exp_092/v1/20261117-0326`, Colab GPU, casmi code v29 / `72c3dff`, RDKit 2026.03.3. Best tier: seeds 42/1337, 2,000 steps, 64-candidate shortlist from union run `ckpts/exp_089/v1/20261115-2121`. Cells executed in order, no errors, `TRAINED_EVALUATED`. Elapsed 1,548 s (training 454 s / 349 s). Best step 700 for both seeds; 4,270 / 4,176 distinct training molecules seen. Evidence came from J's `exp092_review_bundle.zip`; the executed notebook stays on Drive.

**Numbers** (all C2 proxy; C1/C3 n=0):

| | seed 42 | seed 1337 |
|---|---|---|
| Best calibration MRR (128) | 0.1377 | 0.1351 |
| Non-train MRR / top1 / recall25 (256) | 0.1123 / 0.043 / 0.578 | 0.1246 / 0.047 / 0.602 |
| Report MRR / top1 / recall25 (128) | 0.0869 / 0.016 / 0.563 | 0.1141 / 0.031 / 0.523 |

Same 128 report molecules and shortlist: random order about 0.08–0.09, 076 candidate-blind models 0.642 / 0.668 / 0.697 / 0.705, public baseline 0.7571 (top1 0.633, recall25 0.984). Imported baseline exposure unknown.

**Verdict: REJECTED at this budget.** The candidate-aware ranker barely beats random on the shortlist and is about 0.55 MRR below the existing 076 models. It is not degenerate (scores vary, about 4.2k molecules seen). As in exp_091, 2,000 steps × 4 molecules is far below 076's budget, so this rejects the configuration, not joint attention in general.

**Eligibility:** competition data, registered COCONUT, public-baseline candidates/ranks under J's v9 working assumption. No pretrained weights.

**Next:** no rerun at this budget. The candidate-aware idea stays open only behind a 076-scale budget with shortlist-matched training (idea_190).
