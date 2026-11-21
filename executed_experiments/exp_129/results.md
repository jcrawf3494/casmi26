# exp_129 v1 — Mined edits on the 0.481 baseline, leader open (Kaggle submission)

Author: J. Reviewed 2026-11-21.

**Hypothesis:** exp_121 mined-edit proposals, inserted into the reproduced 0.481 lists with the tail rule exp_128 chose on calibration (leader open), raise hidden MRR@25 above 0.481; the gain comes from class 3 molecules.

**Run:** `ckpts/exp_129/v1/20261120-2007`, Kaggle T4 x2, internet off, casmi code `21560f7` (built 2026-11-20T19:53Z), RDKit 2026.03.3, `casmi26-mined-edits-v1` (174,664 library rows), rule `protect_leader_False`: δ 2.0, λ 0.0, formula floor −10.0 (exp_128 report replay +0.0278 [0.0138, 0.0422], 269/296 lists and 42/296 leaders changed, 1 correct leader lost). The files J uploaded are snapshots taken about 80 seconds in (log ends at 78.9 s inside the baseline), so the mined-edits block is not in them. A saved version's Output tab holds the visible run on copies of library spectra, not the scored rerun, so the hidden changed-leader count cannot be recovered from Kaggle. The canary passed in the scored rerun, since a submission was scored: at least 5% of lists changed and the proposer reached at least half of the molecules.

**Score:** public LB **0.463** (J-reported), −0.018 against the 0.481 control, about 7 reciprocal-rank units over 400 molecules (the same as 14 correct leaders pushed to slot 2). Predicted 0.487 (0.476–0.500); the score is below the range. CV C1/C2/C3/all unavailable (hidden labels).

**Eligibility:** exp_113 v3 baseline inputs under the v9 working assumption, registered COCONUT, J's own exp_100 judge and exp_121 library. Same 13 Dataset versions plus the competition source (datasetVersion ids 20444841, 21021253, 21057797, 21146315, 21147023, 21320784, 21343139, 21543924, 21884303, 21891944, 22123236, 22479661, 22517976).

**Verdict: REJECTED for the open leader.** Most likely cause, not measured: δ 2.0 was chosen on the judge's own lists, where the bar to slot 1 is the judge's own top pick. On the 0.481 lists the bar is the best-judged candidate of a list the judge did not choose, and mined proposals are close relatives of the judge's best pool seeds, so they clear it more easily and displaced leaders the 0.481 pipeline had right. This is the calibration mismatch recorded for exp_118, in the other direction: Qwen's lower judge scores gated almost everything out, while mined proposals let leaders through. The prediction named the mismatch as a discount but did not correct for it.

**Next:** exp_129 v2, `protect_leader` True (exp_128's protected rule, δ 1.0), as the board read of the tail alone. Its read: 0.486 or above the tail pays; 0.477–0.485 no effect; 0.476 or below judge-scored insertion into the 0.481 lists is closed. Any future slot-1 rule must be calibrated on the 0.481 lists themselves.
