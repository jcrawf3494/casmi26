# exp_147 v2 taxonomy board read

Author J. Source exp-147.ipynb, run 2026-11-28 at ckpts/exp_147/v2/20261128-0929. Kaggle T4 x2 with internet off, seed 42, RDKit 2026.03.3, casmi26-code commit f255b3f. Cells 00-04 completed in order in 158.2 minutes. All 400 visible rows had 25 parseable slots and passed the final validator. Inputs were the existing baseline under J's recorded v9 working assumption, registered COCONUT and LOTUS (CC BY 4.0 verified 2026-11-26), and project packages.

The Enveda taxonomy term was expected to improve the reproduced 0.481 lists by reranking the top five at lambda 0.02. Cell 03 confirms that setting and the taxonomy-only arm. The visible baseline matched the output identifier logged by exp_137. Taxonomy reordered 18/400 visible lists and changed two leaders. LOTUS covered 2.75% of the top-five entries.

**Verdict REJECTED.** J reported public MRR@25 0.463 on November 29, down 0.018 from the 0.481 control and below the 0.478 stop threshold and 0.485 forecast. Hidden list changes, receipt and C1/C2/C3 scores are unverified. The tested Enveda reranker is closed. Exp_146 class-3 promotions were outside this run.
