# exp_120 v1 — where class 3 answers are lost

Author: J. Reviewed 2026-11-25.

**Hypothesis (idea_195):** the absent-cohort answers no proposer recovers split into a few dominant causes, and the split says which proposer to build next. Prediction: most misses are `no_close_relative_in_pool` or `close_relative_large_change`.

**Run:** `ckpts/exp_120/v1/20261125-0314`, Colab CPU, casmi code v37 / `7768232`, RDKit 2026.03.3, 10.7 min (plan 10–40). Stages used: edits, derivatives, mined_edits, frigid, frigid_adapted, qwen; `qwen_scaled` missing (exp_123 never ran). 280 absent molecules (calibration 139, report 141).

| scope | n | recovered top 25 | generated, ranked out | judge would rank out | no close relative in pool | relative not retrieved | close, small change | close, large change |
|---|---|---|---|---|---|---|---|---|
| all | 280 | 0.289 | 0.050 | 0.014 | 0.421 | 0.136 | 0.029 | 0.061 |
| calibration | 139 | 0.266 | 0.072 | 0.022 | 0.396 | 0.151 | 0.029 | 0.065 |
| report | 141 | 0.312 | 0.028 | 0.007 | 0.447 | 0.121 | 0.028 | 0.057 |
| close relative | 118 | 0.373 | 0.076 | 0.017 | 0.000 | 0.322 | 0.068 | 0.144 |
| no close relative | 162 | 0.228 | 0.031 | 0.012 | 0.728 | 0.000 | 0.000 | 0.000 |

Judge rank of the true answer if proposed, against the database window: top-1 0.768, top-25 0.979. True formula among the hypotheses 0.664 (top-1 0.504).

**Verdict: SUPPORTED.** Of the 71% of absent answers not recovered, 59% have no pool relative at Tanimoto ≥ 0.7 and 19% have one the judge's 50 relatives miss; a close relative with no edit made is 9% of molecules and a judge that would rank the truth out is 1.4%. Edits from better seeds are capped near 0.14 + 0.09 of absent molecules; the largest bucket needs generation without a close seed. `recovered_top25` pools all six stages including FRIGID and Qwen, which the Kaggle class 3 path does not run, so it overstates exp_147's reach; the per-proposer split is in `exp120_reach.parquet`.

**Next:** exp_146 tests the ranking half (judge-best mined proposal is the answer for 0.06–0.10 of flagged class 3; here the answer reaches the merged top 25 for 0.289). Seed retrieval beyond the judge's top relatives is idea_208.
