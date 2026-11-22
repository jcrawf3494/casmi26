# exp_136 v1 — can class 3 take slot 1? Router precision and relative fingerprints

Author: J. Reviewed 2026-11-22.

**Hypothesis (idea_200, idea_201):** (1) a "nothing fits" router on Kaggle-computable features reaches the precision where slot 1 (π·g > (1 − π)·L1) or slot 2 (π·g/2 > (1 − π)·L2) pays; (2) the judge's top allowed relative is closer to the truth (Morgan-4096 Tanimoto) than MIST on absent molecules.

**Run:** `ckpts/exp_136/v1/20261122-2143`, Colab CPU, casmi code v36 / `51e4ccb`, RDKit 2026.03.3, 5.0 min (plan 5–15). Cells in order, no errors. Published `casmi26-router-gate-v1` (PUBLICATION_REQUESTED; integer version to record before exp_137).

**Router:** report AUC 0.802 [0.751, 0.849], calibration out-of-fold AUC 0.734. Benchmark C3 rate 0.47. Assumed shares give L1 0.384, L2 0.014 (implied non-C3 MRR 0.792). Best-proposal hit rate on all class 3 molecules 0.092 (report), 0.094 (calibration): far below the 0.24 assumed in the discussion (that was any-rank recall).

| split | K | π [95% CI] | g [95% CI] | slot 1 break-even / board / verdict | slot 2 break-even / board / verdict |
|---|---|---|---|---|---|
| report | 20 | 1.000 [1.00, 1.00] | 0.056 [0.00, 0.20] | 0.874 / +0.003 / PAYS | 0.342 / +0.001 / PAYS |
| report | 50 | 0.937 [0.81, 1.00] | 0.095 [0.00, 0.21] | 0.801 / +0.008 / PAYS | 0.233 / +0.005 / PAYS |
| report | 100 | 0.844 [0.76, 0.92] | 0.079 [0.03, 0.14] | 0.830 / +0.002 / MAYBE | 0.268 / +0.008 / PAYS |
| calibration OOF | 20 | 0.759 [0.53, 1.00] | 0.154 [0.00, 0.40] | 0.714 / +0.001 / MAYBE | 0.158 / +0.003 / PAYS |
| calibration OOF | 50 | 0.843 [0.70, 0.96] | 0.108 [0.03, 0.24] | 0.781 / +0.004 / MAYBE | 0.211 / +0.005 / PAYS |
| calibration OOF | 100 | 0.718 [0.63, 0.82] | 0.095 [0.03, 0.17] | 0.801 / −0.010 / NO | 0.233 / +0.008 / PAYS |

**Relative fingerprints (absent molecules, Morgan-4096 Tanimoto to truth, mean):** all n=280: relative top-1 0.353, top-3 mean 0.334, top-3 majority 0.374, best of 10 (label-chosen ceiling) 0.488; MIST L2 exp_103 0.414, exp_104 adapted 0.457 (n=261). Relative top-1 − adapted MIST −0.112 [−0.138, −0.087], relative better on 26%.

**Verdict: ROUTER_WORTH_BOARD_READS; RELATIVE_CONDITIONING_WEAK (pre-registered).** Slot 2 pays at every K on both splits, but small (+0.005 at K 50, +0.008 at K 100) because g is 0.06–0.10. Slot 1 "PAYS" on report at K 20/50 rests on few flagged molecules (K 20 π CI degenerate) and calibration says MAYBE, so slot 1 is not trusted. Relatives are worse than MIST, so relative-conditioned FRIGID is closed. Benchmark C3 is a deleted-answer proxy; C1 is not measured.

**Next:** exp_137 at K 50 slot 2 (as built, predicted 0.483) once the gate Dataset is processed. exp_141 Good tier without blend25.
