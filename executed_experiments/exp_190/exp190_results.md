# Exp_190 · The four-model blend on held-out Enveda natural products

Author J. Run December 7, 2026 on Colab GPU in 19.5 minutes. casmi code v48 (commit eb7c338), RDKit 2026.03.3. Outputs are in Drive `ckpts/exp_190/v1/20261207-0041`. [Executed notebook](exp_190_np-holdout-four-model__20261207-0041.ipynb) · [Configuration](../../configs/exp_190.json)

**Hypothesis.** The exp_077 blend scores far lower on natural products the split held out than its 0.812, and lower again when an answer counts only if the external pool holds it. That gap explains the distance from 0.8 locally to the board.

**Result (cell 04, blend of the four exp_076 v2 checkpoints, 0.25 each).**

| Cohort | Read | n | MRR@25 [95% CI] | Top-1 | Recall@25 | C2 n / MRR | C3 n / MRR |
|---|---|---|---|---|---|---|---|
| exp_077 report | as scored | 1000 | 0.8118 [0.792, 0.830] | 0.722 | 0.963 | 1000 / 0.8118 | 0 / n/a |
| exp_077 report | honest | 1000 | 0.0462 [0.035, 0.058] | 0.033 | 0.086 | 101 / 0.4576 | 899 / 0 |
| Enveda NP | as scored | 46 | 0.4482 [0.341, 0.558] | 0.283 | 0.870 | 46 / 0.4482 | 0 / n/a |
| Enveda NP | honest | 46 | 0.4410 [0.332, 0.554] | 0.283 | 0.848 | 45 / 0.4508 | 1 / 0 |

Singles on Enveda NP as scored: compact 42 0.355, compact 1337 0.406, Qwen 1337 0.445, Qwen 42 0.448. The report row reproduces exp_077 exactly. C1 is not defined for this split.

**Eligibility.** Our own exp_076 models trained on competition train data. COCONUT is a registered external asset, and the ranker-b pool is our own. No NIST.

**Caveats.** 22 of the 46 natural products sat in the exp_077 calibration role, though the selected weights are equal. With 46 molecules the interval is wide.

**Verdict.** SUPPORTED, except the honest-pool part. Natural-product chemistry, not pool reachability, takes the blend from 0.81 to 0.45. Report molecules that COCONUT holds score 0.458, almost the same as the Enveda set. The blend adds nothing over Qwen 42 on natural products. The four-model line does not earn a solo submission: about 0.45 expected, against 0.520 already on the board, and exp_079 fused it with the baseline for no lift (0.481).

**Next.** Recall@25 is 0.87 but top-1 is 0.28, so the points are in ordering the top of the list (the target of Exp_186/187).
