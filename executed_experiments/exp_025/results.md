# exp_025 v1 executed review — 2026-10-18

- Author: J · notebook `exp_025_slate-shrinking__20261018-0423.ipynb` · casmi stamp `8da2c238649b` (= main after PR #64, so the discrete ±1 H shifts and calibration-fold selection fixes ran) · Colab CPU, tier Better, 6.1 min.
- Hypothesis: a subformula filter removes ≥ 50% of the ±20 ppm slate while losing ≤ 0.010 C2 true-answer recall (paired 95% CI).
- Execution: cells 1–10 ran once, in order, no errors; every cell matches `notebooks/exp_025_slate-shrinking.ipynb` on main byte for byte. Config as pre-registered: 20 ppm, tol 0.01 Da, H shifts [−1, 0, +1].
- Calibration (fold 4, 422 C2 truths): retention tracks slate fraction at every threshold (τ 0.1: recall 0.972 / retained 0.971; τ 0.5: 0.891 / 0.888; τ 0.9: 0.685 / 0.666). Only τ = 0 is admissible.
- Report (fold 3) at the frozen τ = 0: retained 1.000; paired C2 recall change 0.000, CI [0, 0], n = 965. The report curve shows the same pattern (C2 τ 0.5: recall 0.863 / retained 0.861).
- WARNING: ran before the adduct patch; 78 report molecules with no usable mass were dropped silently (exp_025 does not call the 1% guard). Recall is conditional on the slate, so this does not move the verdict.
- NOTE: τ = 0 keeps everything, so it is always admissible and the header's "no admissible threshold → INCONCLUSIVE" branch can never fire. REJECTED and INCONCLUSIVE read the same way here: no non-trivial threshold passes.
- Eligibility: competition data only; RDKit BSD-3; no external asset, no NIST, no competitor artifact.
- **Verdict: REJECTED — a real result about this filter, not caused by the 20 ppm window.** Retained ≈ recall means the score does not separate true answers from decoys. Isomers score identically by construction. For other formulas, the full sub-composition table at ±0.01 Da × 3 H shifts is so dense that unrelated formulas explain nearly every peak: an offline check had decoys 4–12 Da away explaining 94–98% of a C20H25N3O5 molecule's own fragments. The window only sets how many candidates there are, not whether the score can tell them apart, so a rerun at 10 ppm would give the same curve.
- Next: retire composition-only explanation at this tolerance as a slate filter (idea_057 stays open as a goal); idea_078 if revisited.
