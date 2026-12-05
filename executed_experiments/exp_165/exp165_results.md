# Exp_165 · Recover leaders from ranks 6–25

Author J. Public leaderboard score reported December 4, 2026.

**Hypothesis.** A listed structure below fifth can win the existing fragment comparison for molecules left unresolved by Exp_164.

The fallback excludes family winners and any molecule with a measured lock or any offer from the catalogue-stage comparison. Each promotion must beat the current contenders on the learned contrast and the distinct-fragment checks. The configuration allows up to 24 additional promotions. [Source notebook](../../notebooks/exp_165_apex-deep-fallback.ipynb) · [Configuration](../../configs/exp_165.json)

**Result.** Public MRR@25 **0.509**, tied with Exp_164 at displayed precision. Class-wise MRR, full-precision score and the number of changed hidden predictions are unavailable.

**Saved Kaggle preview.** `exp-165-recover-leaders-from-ranks-6-25.ipynb` ran December 03 at 18:41 Eastern for 228.4 seconds from the first to the last executed cell, with GPU disabled in preview metadata. It completed 33 code cells in order with no error outputs. All 45 inherited Apex cells match the downloaded Exp_164 by source. The competition input and 21 non-code dataset versions match Exp_164. Both project overlays use the existing catalogue and mined edits. [Input versions](../../scored_notebooks.md) · [Deployment notes](../../docs/EXP163_164_KAGGLE.md)

```text
[cell 01 done] exp_165 · deep_fallback
[cell 00 done] casmi code · commit fa82a48a15813fb1b4897fb9a9f50afd1216abc5 · built 2026-12-03T23:18Z · attached: casmi26-code, casmi26-edit-pilot-v1, casmi26-mined-edits-v1
[cell 03 done] {'status': 'fast_commit_preflight', 'changed': None}
```

Kaggle mounted `casmi26-code` datasetVersion ID 23412992. The preview checks the package and never enters the final overlay. On a scoring rerun the code writes `exp165_comparison.json` and `exp165_report.json`, including `leaders_changed_vs_exp164`. The available artifacts contain no reports from that rerun. [Overlay and report writer](../../src/casmi/apex_variants.py)

**Verdict.** No public lift measured. The preview cannot distinguish zero changes from gains offset by losses. Use Exp_164 as the comparison for the next experiment.
