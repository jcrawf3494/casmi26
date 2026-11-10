# exp_075 — completed corrected candidate comparison

Author: J · Reviewed 2026-11-10.

Supplied notebook: exp_075_candidate_failure_report.ipynb, original retained in Downloads. Hypothesis: a common candidate table distinguishes missing answers, screening losses, ranking losses and fusion regressions.

Visible workflow and final archive outputs complete with COMPARISON_COMPLETE; no error outputs. Downloaded execution counts are null, so execution order cannot be independently established. Colab CPU, RDKit2026.03.3, code v16/8380b91043ee. Original CONFIG placeholder is overridden by the repair workflow before comparison and persisted to config.json. Saved progress widget is stale (1%); it cannot establish duration, while subsequent completion outputs establish that the workflow reached its end.

159,390 unique prediction SMILES were scheduled for official-key reconciliation. Each model reports51 changed key rows and3 collapsed duplicate rows; these are scored rows, not a count of distinct affected molecules. Existing official validation and cross-model coverage checks pass before final completion. Answers/scopes and model weights retained; no retraining.

| Model | Report MRR@25 | Top1 | Top3 | Recall25 |
|---|---:|---:|---:|---:|
| compact42 | .766871 | .663 | .858 | .957 |
| compact1337 | .770542 | .663 | .867 | .960 |
| Qwen42 | .798467 | .707 | .876 | .964 |
| Qwen1337 | .793308 | .699 | .876 | .967 |

All report rows n1000. MRR unchanged to printed six-decimal precision versus supplied original pair_results; exact equality is not established by the rendered table. All are C2 in-pool proxies, overall=C2; C1/C3 n0/null per source query definition. Mean Qwen advantage remains approximately .02718. Pool includes held-out structures; this does not measure independent database reach or hidden LB. Legacy/public models were not included, and aggregate outputs do not reveal error overlap or establish blending benefit.

Outputs: /content/drive/MyDrive/casmi26/ckpts/exp_075/v1/20261110-1352. Corrected pair: /content/drive/MyDrive/casmi26/workflow/exp076_metric_reconciled_v1, containing query table, four corrected score tables, copied model files/scopes and updated pair_results.json. Remote files not independently opened. Eligibility unchanged: competition data and registered COCONUT (CC0/CC BY4.0, host clearance recorded2026-10-17); no new external assets. Credits preserved in supplied notebook.

Verdict: SUPPORTED comparison execution/identity repair; Qwen advantage survives at displayed precision. Additional evidence/blend gain remains unmeasured; preserve0.481 control. Next077 on Colab CPU High-RAM, pair_run=workflow/exp076_metric_reconciled_v1, optional legacy/forward inputs unset; select on calibration and evaluate report. No074/075/076 rerun required. Future authored075 must version the manual repair rather than silently changing an executed v1.
