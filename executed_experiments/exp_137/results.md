# exp_137 v1 — Router board read: mined edits into slot 2 on the 50 most likely class 3 molecules (Kaggle submission)

Author: J. Reviewed 2026-11-24.

**Hypothesis (idea_200):** on the K = 50 hidden molecules that the exp_136 gate scores most likely to be class 3, placing the best-judged fresh mined-edit proposal at slot 2 of the reproduced 0.481 list raises hidden MRR@25.

**Run:** `ckpts/exp_137/v1/20261124-0236`, Kaggle T4 x2, internet off, casmi code v36 / `51e4ccb`, RDKit 2026.03.3. Baseline 2.64 h, judge 1.4 min, proposals 20.8 min; 3.01 h in all. Two earlier attempts stopped at cell 00 because `casmi26-edit-pilot-v1` and `casmi26-mined-edits-v1` were not attached. Visible run: 400/400 scored, 384 with fresh proposals, 50/50 promoted (gate p 0.514–0.895; hidden p median 0.31, 90th percentile 0.54). No tail insertions. The canary passed in the scored rerun, since a submission was scored.

**Score:** public LB **0.481** (J-reported), equal to the control. Predicted 0.483 (0.476–0.492); exp_136 expected +0.005 at K 50, slot 2. CV C1/C2/C3/all unavailable (hidden labels).

**Verdict: no effect; the router is closed as a lever.** The pre-registered read for 0.479–0.485 is "stop at slot 2". With the board shown to three decimals, the 50 promotions moved hidden MRR by less than about ±0.0005, which is at most one net correct slot-2 answer. The gate's precision may have held, but a proposal that is the answer (g, 0.06–0.10 on the benchmark) is too rare to show. This is the fourth neutral-or-worse read for judge-scored proposals on the 0.481 lists (exp_113, exp_118, exp_129 v1/v2).

**Next:** no slot 1 read (K 20). The direction decision is pending with J.
