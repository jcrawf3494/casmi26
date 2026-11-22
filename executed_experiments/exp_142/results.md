# exp_142 v1 — own delta-fingerprint model (judge top relative corrected toward the truth)

Author: J. Reviewed 2026-11-22.

**Hypothesis (idea_201):** starting from the judge's top relative's Morgan-4096 bits and learning the correction from the judge's fingerprint head and z beats exp_104's adapted MIST Tanimoto on report absent molecules (paired CI above zero).

**Run:** `ckpts/exp_142/v1/20261122-2144`, Colab GPU, casmi code v36 / `51e4ccb`, RDKit 2026.03.3, 11.1 min (plan 5–10). 3,935 adaptation molecules, 595 benchmark molecules. Chosen on calibration: epoch 4 of 40, threshold 0.2.

| absent role | n | model | relative top-1 | MIST L2 (exp_104) |
|---|---|---|---|---|
| calibration | 139 | 0.384 | 0.371 | 0.477 |
| report | 141 | 0.351 | 0.336 | 0.437 |

Report: model − MIST −0.090 [−0.121, −0.059] (35 better, 96 worse, n=132); model − relative +0.014 [+0.006, +0.022] (110 better, 26 worse).

**Verdict: DELTA_FP_NOT_BETTER_THAN_MIST (pre-registered).** The correction is real but small (early stop at epoch 4) and starts from a fingerprint that is 0.11 below MIST, so it cannot catch up. exp_141's `delta_fp` arm is skipped. C1 not measured; absent cohort is a C3 proxy.
