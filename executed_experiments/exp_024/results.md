# exp_024 v1 executed review — 2026-10-18

- Author: J · notebook `exp_024_candidate-window-recall__20261018-0440.ipynb` · casmi stamp `8da2c238649b` (= main after PR #64) · Colab CPU, tier Better (1,000 report molecules per class), 30.7 min wall including a failed first pass of cell 04 and the pause to add the patch.
- Hypothesis: widening the Layer B window from ±10 to ±20 ppm recovers more than 0.010 C2 recall (paired 95% CI lower bound ≥ 0.010).
- Run state: first pass of cell 04 stopped on the 1% missing-mass guard (78/3000). Drop-in cell 04b (byte-identical to `exp_024/cell_04_adduct_dropin.py`, same logic as PR #65) patched `ownweights.neutral_mass`, then cell 04 was re-run under the patch: 0/3000 report and 0/3000 calibration molecules without a mass; the guard passed. All recall numbers come from the patched state.
- Recall (in-pool = unconditional for C1/C2), median slate: C2 10 ppm 0.982 / 49 · 20 ppm 0.985 / 81 · 5 ppm 0.975 / 30 · 50 ppm 0.987 / 206. C1 10 ppm 0.990, 20 ppm 0.992. C3 0 by construction (train-only pool).
- |ppm error| quantiles: p50 1.29, p90 3.07, p95 3.58, p99 67.1, p99.9 125,438.
- Paired C2 gain 10→20 ppm: +0.003, CI95 [0.000, 0.007]; upper bound below 0.010.
- Eligibility: competition data only; RDKit BSD-3; no external asset, no NIST, no competitor artifact.
- **Verdict: REJECTED — a real result.** 95% of mass errors are under 3.6 ppm, so ±10 ppm already holds nearly every answer the window can hold; the remaining ~1.5% miss by >50 ppm (adduct or label errors) and no sensible window recovers them. Widening costs 1.65× slate for +0.003 recall. Keep ±10 ppm.
- Next: idea_077 (test ±5 ppm: −0.007 C2 recall for 39% fewer candidates); idea_079 (find what drives the >50 ppm tail). PR #65 should land so the patch stops being a notebook drop-in.
