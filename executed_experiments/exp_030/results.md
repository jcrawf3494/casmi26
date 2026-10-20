# exp_030 v1 executed review — 2026-10-20

- Author: J · Colab, Better tier (300 molecules per class per half), 28.4 min (plan T4 ~2–3 h) · casmi stamp `06111cebc739` · inputs: competition train/test, exp_004 v3 keys + folds, exp_005 v2 COCONUT pool, `casmi26-ranker-b`. Eligibility: competition data, COCONUT (register 2026-10-17), own exp_027 weights; no NIST, no competitor assets.
- Hypothesis: a gate chosen on fold 4's calibration half beats exp_028 v1's (tau 0.7, leads 3/3) by >= 0.005 class-share-weighted MRR@25 (0.16 in-library + 0.45 not-in-library) on the report half.
- Execution: 14 cells, in order, no errors. Rows per half: in-library 261/258, not-in-library 900/900.
- Sweep (cell 10, 252 settings): chosen tau 0.7, lead_a 1, lead_ranker 5, objective 0.1871 vs baseline 0.1852.
- Report half (cell 11), MRR@25 chosen / baseline / Layer A alone / ranker alone:
  in-library 0.8927 / 0.8949 / 0.8864 / 0.5487; not-in-library 0.1054 / 0.1018 / 0 / 0.1115.
  Weighted 0.1903 / 0.1890 / 0.1418 / 0.1380. Per class (not-in-library, chosen) C1 0.1129, C2 0.0952, C3 0.1081.
  Paired gain +0.0013, CI [0.0004, 0.0022]. tau 0.7 routes 87% of in-library and 7% of not-in-library rows to Layer A.
- Cell 12 test routing 400/400 at any tau (top similarity q10 1.000): the visible test is a copy of enveda-180 train spectra (exp_009), so this says nothing about the hidden test.
- **Verdict: REJECTED.** Upper bound 0.0022 < 0.005. Keep exp_028 v1's gate (tau 0.7, leads 3/3) for the path-B submission; tau 0.7 already separates the scenarios on CV.
- Caveat: the ranker alone beats every fused setting on not-in-library rows (0.1115 vs 0.1054), and the grid stopped at lead_ranker 5; a ranker-only list below tau is worth about +0.003, still under the bar.
- Next: submit exp_028 path B with the v1 gate. CV-weighted prediction 0.189 vs 0.142 for Layer A alone (LB 0.148); honest-pool ranker MRR on class-2 stand-ins is only ~0.10, which exp_029 v2 should explain (coverage vs ranking).
