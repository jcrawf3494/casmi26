# exp_141 v1 — FRIGID as published: token-length model and per-spectrum decoding (Good tier)

Author: J. Reviewed 2026-11-24.

**Hypothesis (idea_204, idea_201):** our own NGBoost token-length model and per-spectrum decoding raise gated-absent recall above the `base` arm (exp_104 settings, one hypothesis) at a cost a Kaggle run can afford.

**Run:** `ckpts/exp_141/v1/20261123-0601`, Colab GPU, casmi code v36 / `51e4ccb`, RDKit 2026.03.3, 453 min. Tier Good with `blend25` removed by J's decision (arms `base`, `token`, `per_spectrum`). An earlier attempt (`20261123-0445`) stopped at the first decode with "CUDA error: no kernel image is available" because FRIGID's torch 2.6 / CUDA 12.4 venv does not support the GPU that Colab assigned. On a supported GPU it ran clean. Gate: 310 molecules (share 0.5), report C3 captured 0.78; 283 decoded. Token model: valid MAE 3.11 tokens vs 14.66 formula-blind.

| arm | s/mol | hidden h (T4 ×2.5) | fp Tanimoto | recall | Δ recall [95% CI] | promotion MRR [95% CI] | rank-1 lost |
|---|---|---|---|---|---|---|---|
| base (ref) | 41.5 | 5.76 | 0.375 | 0.080 | — | −0.0023 [−0.0107, 0.0062] | 3 |
| token (chosen) | 15.8 | 2.20 | 0.375 | 0.080 | 0.000 [−0.030, 0.030] | +0.0028 [−0.0011, 0.0084] | 0 |
| per_spectrum | 29.5 | 4.10 | 0.360 | 0.104 | +0.025 [−0.010, 0.060] | +0.0076 [−0.0010, 0.0175] | 0 |

**Verdict: NO_ARM_BEATS_REFERENCE (pre-registered).** `token` was chosen as the best calibration promotion arm within the 4 h hidden budget, but its recall is identical to `base`. `per_spectrum` has the best recall (+0.025) and promotion, but its CI crosses zero and it is just over the budget at 4.10 h.

**Caveat, not measured:** `base` and `token` produced the same 2,826 unique structures and the same fingerprint Tanimoto to every printed digit, so the token-length model probably did not change sampling at all. The 2.6× speed difference is then more likely first-arm setup cost in `base` than a token-model effect. Check the driver's length path before crediting the token model with anything.

**Read:** FRIGID at one hypothesis finds the answer for 8–10% of gated absent molecules. That caps the board value at about +0.003. FRIGID stays off the submission path. C3 needs a stronger generator, not a better-tuned FRIGID. Refinement (idea_205) stays gated on `iceberg_cleared`. C1/C2 not applicable (gated absent molecules only).
