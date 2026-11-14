# exp_114 v1 — pre-fusion scored review

Author: J. Reviewed 2026-11-14.

## Result

J reports public MRR@25 **0.376**, versus the previously reported exp073/079 **0.481**: difference **-0.105**, about **21.8% lower**. The proposed replacement failed its leaderboard comparison. Retain the full 0.481 baseline. No per-class hidden metrics, submission receipt, submission/kernel version or hidden-run artifacts were supplied; the exact attachment parity of these submissions is unverified. This does not isolate any single fusion/rescoring/overlay component.

## Reviewed execution

- User download: `exp114-hard-baseline-replay.ipynb`; preserved unchanged as `exp_114_prefusion-submission_v1__20261114-0516.ipynb` alongside this file.
- All six cell sources match authored `notebooks/exp_114_prefusion-submission.ipynb`. Five code cells execute in order (counts 1–5), no error outputs, final `READY_FOR_SCORING` and LOG & PERSIST complete.
- Code commit printed by the attached Dataset: `fc74ad95f95e359c04663bf1eb9b3ed02f35817a`, built 2026-11-14T04:37Z. Dataset version integer is not printed; do not assign a guessed v23/v24. Metadata contains Dataset version IDs but no slug mapping.
- Preflight compiles 34 original stages, stopping at cell43. Fresh inference reports 400 molecules, all25 slots, original metric-unique prefixes preserved. Short-list completion counts and individual predictions are not printed.
- Papermill duration **8942.609645s (2h29m03s)**, 2026-11-14 05:15:23–07:44:26 UTC. This is the supplied saved run, not confirmed hidden scoring runtime. Faster than the provisional4–6.5h estimate for roughly512molecules; it is a different cohort size. Cell32 stays the last log line through46min, then execution progresses and completes.
- Python3.13.16, torch2.11.0+cu130, metric RDKit2026.03.3, Internet OFF. Accelerator metadata names TeslaT4 but isGpuEnabled=false; actual GPU count is not established by this download. Inherited isolated simulator retains2025.3.6 as previously documented.
- Config: Best, seed42, CPUthreads2, heartbeat60s, runtime limit28800s, predicted_lb0.481 as the prior control reference. CV C1/C2/C3/all unavailable.

## Interpretation and next evidence

The earlier exposed512-molecule C2 diagnostic favored core43, but this scored experiment does not reproduce that direction. It cannot justify removing all subsequent processing in production. Imported training/reference exposure and distribution differences remain plausible reasons for the discrepancy; the score alone cannot establish the cause. Nor does this score measure Class3 prevalence or a missing-structure fraction.

Keep the full baseline and inspect saved evidence before another long run. To distinguish implementation/coverage effects from an ordinary ranking regression, recover `execution_receipt.json`, `completion_audit.parquet`, `prefusion_raw.csv`, `validated_predictions.csv`, `input_record.json`, `stages.json`, `forward_health.json`, `prefusion_pipeline.log`, `code_version.json` and `resolved_assets.json`, plus the submission receipt connecting the successful saved version to0.376. If available, use predictions and matching receipts from the0.481 run for a molecule-level comparison. The visible notebook's completed validation is not an independent inspection of hidden predictions. No rerun requested or new implementation proposed here.

## Inputs and eligibility

No new external source or asset was adopted in this review, and downloaded notebook code was not executed. The run declares the existing public-baseline attachment set: casmi26-code, casmi26-baseline-source, casmi26-wheels, casmi26-attributed-v4g-reproduction-assets, casmi26-pubchem-popularity-prior, casmi26-natural-product-panel-benchmark, casmi26-natural-product-knowledge-table, casmi-spectrum-model-v1, casmi26-fold-safe-fpnet, casmi26-lotus-candidates, casmi26-scorer-train-v80, and the competition. Existing component licences/provenance and J's original v9 working assumption are retained as registered in PROJECT_STATE.md and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md; no new independent licence clearance is asserted. No087 benchmark or088 answer/prediction inputs are read by the authored inference path.

Artifacts announced at `/kaggle/working/ckpts/exp_114/v1/20261114-0516`; final `/kaggle/working/submission.csv`. Those output files were not supplied and no permanent Drive copy is confirmed.

## Completion evidence supplied — 2026-11-14

Inspected completion_audit.parquet and pasted execution_receipt.json without executing any supplied code. Both cover the same400 IDs. All400 leaders and prefixes preserved; zero duplicates removed.375 original lists already had25 candidates;25 short lists received257 total appended guesses, with minimum original length3. All lists finish at25. Receipt reports complete=true, stop_cell43, processed400, no missing PubChem IDs, Engine2 fusion=false and later overlays=false. Appending these tails did not displace existing answers and cannot worsen their reciprocal ranks relative to the raw prefix. These files contain no correctness labels or per-candidate spectral evidence, so they cannot establish which first guesses should change. Their correspondence to the hidden scored rerun remains unverified without a submission/run receipt.

J notes0.376 exceeds earlier own systems (e.g.0.244/0.248). Rejection applies to replacing the full0.481 baseline wholesale; selective protection of strong core43 leaders remains an open hypothesis. Evaluate a gate on paired labeled validation: keep when library evidence, calibrated margin and multi-spectrum agreement support the earlier leader; replace only when challenger evidence predicts a larger reciprocal-rank gain. Compare always-keep, full baseline and gated policy on held-out molecules, recording correct leaders lost/gained and fullMRR25. Aggregate0.376/0.481 does not prove complementary errors or a gain from mixing. Existing exposed088 cohort is development evidence, not fresh confirmation. No new notebook/run or arbitrary thresholds selected.
