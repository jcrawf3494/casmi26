# exp_144 v1 — Duel board read: swap ranks 1 and 2 on the 25 most confident 0.481 lists (Kaggle submission)

Author: J. Reviewed 2026-11-24.

**Hypothesis (idea_206):** swapping ranks 1 and 2 on the K = 25 reproduced 0.481 lists where exp_143's duel model is most confident that rank 2 is right raises hidden MRR@25.

**Run:** `ckpts/exp_144/v1/20261123-0604`, Kaggle T4 x2, internet off, casmi code v36 / `51e4ccb`, RDKit 2026.03.3. Baseline 2.65 h, duel 1.6 min; 161 min in all. A first submission failed at cell 00 because `casmi26-edit-pilot-v1` was not attached. Visible run: 400/400 scored, 25/25 swapped, p from 0.733 (hidden p median 0.02, 90th percentile 0.60, 99th 0.94). The canary passed in the scored rerun, since a submission was scored.

**Score:** public LB **0.481** (J-reported), equal to the control. Predicted 0.483 (0.477–0.489). CV C1/C2/C3/all unavailable (hidden labels).

**Verdict: no effect; the duel is closed (pre-registered read 0.479–0.483: stop).** Each swap moves the board by ±0.5/400 = ±0.00125 when the truth is in the top two. A board unchanged at three decimals means helped and hurt swaps roughly cancelled, against 12 helped and 4 hurt on the exp_143 report split. The duel's 0.971 pair AUC on judge lists does not carry over to the 0.481 top two.

**What this closes:** every board read that used our judge or models trained on its lists has now been neutral or negative on the 0.481 lists: exp_113, exp_118, exp_129 v1/v2, exp_137, exp_144. Judge-derived signals are closed as levers on these lists.
