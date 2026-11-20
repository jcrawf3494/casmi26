# exp_126 v1 — one calibrated reranker over the candidate union

Author: J. Reviewed 2026-11-20.

**Hypothesis:** a seed-bagged LambdaRank model over the exp_089 union, with a calibrated leader rule (the reranker takes slot 1 only where it beats the baseline leader by tau), beats the baseline order on report; and its MRR given reach falls more slowly per window doubling than exp_048 v2's −0.0493.

**Run:** `ckpts/exp_126/v1/20261120-0547`, Colab CPU, casmi code v34 / `f538aab`, RDKit 2026.03.3, 0.6 min. Cells in order, no errors. Rerun with `include_legacy` False: exp_098's run `ckpts/exp_098/v1/20261117-0525` holds only `code_version.json`, `config.json` and `raw/` (its tables were never written), so the legacy columns are absent. Union `ckpts/exp_089/v1/20261115-2121`: 512 molecules, 67,048 candidate rows. The union's `inputs.json` marks **no** 076 model identity-disjoint on this cohort.

**Numbers (report n=128, all C2; C1 and C3 empty on this cohort):**

| arm | features | rounds | tau | report MRR@25 | baseline | delta [95% CI] | leaders gained/lost | verdict |
|---|---|---|---|---|---|---|---|---|
| clean | 5 (mass error, corrected mass error, mass source, window size, formula multiplicity) | 100 | 2.0 | 0.6485 | 0.7571 | −0.1086 [−0.1415, −0.0774] | 0/1 | REJECTED |
| **public** | 17 (clean + baseline rank and reciprocal rank + 10 neural_/outsider_ columns) | 100 | 0.5 | **0.8008** | 0.7571 | **+0.0437 [0.0131, 0.0758]** | 9/2 | **SUPPORTED** |

Density (MRR given reach, windows thinned to 1/8 … 1): clean 0.220 → 0.140, slope −0.0497 per doubling (matches exp_048 v2's −0.0493); public 0.804 → 0.804, slope −0.0008.

**Verdict: public SUPPORTED on exposed C2 evidence; clean is not a test of our models.**
- The clean arm had no own model scores (none is identity-disjoint here), so −0.109 measures a mass-and-window-only ranker, not 076.
- The public gain is on training identities the public pipeline's scorers may have seen. exp_114 showed how far exposed evidence can mislead (core43 0.947 vs 0.751 exposed, 0.376 vs 0.481 on the board). The board is the only valid test.
- The public arm's flat density slope is most likely the same exposure (memorised features do not care about window size); it is not evidence for the pool-expansion build. The clean slope reproduces exp_048.

**Eligibility:** competition data, registered COCONUT, the public baseline's features under J's v9 working assumption. The public arm's 12 non-own features are the 0.481 pipeline's final rank and 10 neural_/outsider_ prediction columns from its trained networks (competitor checkpoints, including the fold-safe FPNet). A submission would train our model on competitor-model predictions, which needs an explicit waiver of the no-competitor-weights rule (CLAUDE.md), not an extension of the Nov 8 exp_072–080 scope; put to J 2026-11-20.

**Next:** only if J waives the rule for it, a Kaggle notebook: baseline, union features on the hidden set, the public reranker refit on all 512 molecules, tau 0.5, as a board read.
