# exp_078 — production refit packaged

Author: J · Reviewed 2026-11-10.

Supplied exp_078_production_refit_package.ipynb completes Workflow and LOG & PERSIST with REFIT_PACKAGED, no exception outputs. Execution counts are null and widget progress snapshots are incomplete; final scalar training histories reach every requested budget. Colab A100 High-RAM metadata, CUDA true, RDKit 2026.03.3, code v16/8380b91043ee. Exact source selection ckpts/exp_077/v1/20261110-1702, existing full 074 cache/pool.

| Model | Completed steps | Distinct training identities encountered | Final training loss |
|---|---:|---:|---:|
| compact1337 | 30,000 | 273,826 | .623235 |
| compact42 | 23,000 | 273,743 | .697618 |
| Qwen1337 | 38,000 | 273,833 | .490447 |
| Qwen42 | 37,000 | 273,832 | .495579 |

All 273,833 identities are eligible in refit; stochastic fixed-budget sampling need not encounter each identity in each model. calibration_mrr=None is intentional. No fresh clean CV overall/C1/C2/C3 or LB is measured after full-data refit. The .811771 report result belongs to development weights. Initial staging completed in 15:14; complete training/runtime unavailable from the downloaded timing metadata.

Verdict SUPPORTED production refit/package execution. Package path: /content/drive/MyDrive/casmi26/ckpts/exp_078/v1/20261110-1934/package. Remote package files/weights have not been independently opened; completion is supported by the notebook's final outputs and packaging code path. Existing competition/COCONUT eligibility and credits retained; no new external assets.

Next:080 Colab CPU internet ON, package=ckpts/exp_078/v1/20261110-1934/package, publish=True, dataset_ref=jcrawf1077/casmi26-transformer-winner. Declare external_data=True/external_assets=[coconut] for the package derived from path B; leave submit_baseline=False and submission_ref=None. Wait for dataset processing. Before079, correct fresh prediction identities/deduplication and verify offline load/output/runtime. No publication, submission, or new score performed during this review.
