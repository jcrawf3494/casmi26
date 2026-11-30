# exp_146 v1 results

Author J. Executed download exp_146_class3_ranker.ipynb. Run 2026-11-28 at ckpts/exp_146/v1/20261128-0907 on Drive. Best, seed 42, Colab CPU with eight workers, 7.4 minutes versus 15-30 estimated. Code dataset v39 at b33ec9d and RDKit 2026.03.3. Cells 00-04 completed in order with zero worker errors. Inputs were competition data and project-derived artifacts, registered COCONUT and the exp_145 v2 LOTUS package (CC BY 4.0, verified 2026-11-26).

The full model tests fragment localization, seed similarity and taxonomy for picking the right mined-edit candidate. Cell 03 scored 15,055 proposals for 572 molecules. On the report class-3 proxy, the top-30 candidate sets contained 33/141 true answers. Among the 134 absent molecules with proposals, the full ranker picked 15 correctly versus 13 for the judge. The top-pick delta was +1.5 percentage points (95% CI -1.5 to +4.5).

**Verdict RANKER_NOT_BETTER / PROMOTION_PAYS.** The ranker advantage is inconclusive. The uncapped promotion simulation on the previously used proxy estimated +0.0198 MRR (95% CI +0.0085 to +0.0323), versus +0.0121 for the judge-feature model. It assumes non-class-3 rank losses and extrapolates to about 230 promotions, while exp_147 defaults to a maximum of 100. Class-level and overall measured MRR@25 and public score remain unmeasured.

Run artifacts include exp146_proposal_features.parquet, exp146_safety_grid.parquet, exp146_metrics.json and package/exp146_class3_ranker.json. Kaggle accepted the publication request for casmi26-class3-ranker-v1. A processed version is unverified. Match the offline replay to exp_147's cap and resolve mixed-polarity scoring before using the class-3 arm.
