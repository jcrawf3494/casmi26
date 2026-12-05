# Exp_166 · Run the catalogue before family assignment

Author J. Public leaderboard score reported December 4, 2026.

**Hypothesis.** A catalogue correction can seed a related molecule when the catalogue runs first and the family solver holds measured leaders fixed.

The comparison reverses the two overlays and passes measured-reference locks to the family solver. It reuses the catalogue and family settings from Exp_164. [Source notebook](../../notebooks/exp_166_apex-catalogue-first.ipynb) · [Configuration](../../configs/exp_166.json)

**Result.** Public MRR@25 **0.509**, tied with Exp_164 at displayed precision. Class-wise MRR, full-precision score and the number of changed hidden predictions are unavailable.

**Saved Kaggle preview.** `exp-166-run-the-catalogue-before-family-assignme.ipynb` ran December 03 at 18:46 Eastern for 237.5 seconds from the first to the last executed cell, with GPU disabled in preview metadata. It completed 33 code cells in order with no error outputs. All 45 inherited Apex cells match the downloaded Exp_164 by source. The competition input and 21 non-code dataset versions match Exp_164. Both project overlays use the existing catalogue and mined edits. [Input versions](../../scored_notebooks.md) · [Deployment notes](../../docs/EXP163_164_KAGGLE.md)

```text
[cell 01 done] exp_166 · target_first
[cell 00 done] casmi code · commit fa82a48a15813fb1b4897fb9a9f50afd1216abc5 · built 2026-12-03T23:18Z · attached: casmi26-code, casmi26-edit-pilot-v1, casmi26-mined-edits-v1
[cell 03 done] {'status': 'fast_commit_preflight', 'changed': None}
```

Kaggle mounted `casmi26-code` datasetVersion ID 23412992. The preview checks the package and never enters the final overlay. On a scoring rerun the code writes `exp166_comparison.json` and `exp166_report.json`, including `leaders_changed_vs_exp164`. The available artifacts contain no reports from that rerun. [Overlay and report writer](../../src/casmi/apex_variants.py)

**Verdict.** No public lift measured. The preview cannot distinguish zero changes from gains offset by losses. Use Exp_164 as the comparison for the next experiment.
