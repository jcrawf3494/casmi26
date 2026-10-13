# results.md — experiment index (rules §3.2)

One line per executed experiment, newest last. Full write-ups live in
`executed_experiments/<exp_id>/results.md`, with any audit beside them as `review.md`.

| exp | executed notebook | CV | LB | verdict |
|-----|-------------------|----|----|---------|
| exp_001 | exp_001_eda__20261004-1949.ipynb | n/a (EDA) | n/a | SUPPORTED — heterogeneity + instrument gap both large; 0.127 flagged as a pessimistic floor pending idea_021 |
| exp_003 | exp_003_similarity-ceiling__20261007-0147.ipynb | none usable (cell 07 MRR 0.9250 is INVALID-SETUP, see review.md B1) | n/a | REJECTED on the primary claim (modified cosine 0.1296, not materially above 0.127) — decision CONFIRMED: idea_015 stays critical-path |
| exp_004 | exp_004_cv-harness_v2__20261007-0327.ipynb | n/a (harness); blind floor C1 0.137 | n/a | SUPPORTED, harness TRUSTWORTHY (Best v2, full 275k) — 4,370 raw!=canonical, cell 07 5/5, full canonical_keys.parquet cache built. 10-11 re-run (`__20261011-1903`) INVALID-SETUP as a rebuild: resumed old cache, 0 recomputed. v3 re-run (`__20261012-0238`) SUPPORTED: all 275,810 keys rebuilt post-stereo-fix, every number identical to 10-07, so the fix is a no-op on train |
| exp_006 | exp_006_kaggle-offline-dryrun_v6__20261008-2324.ipynb | n/a (dummy predictor) | not submitted | SUPPORTED — offline Kaggle path works end to end; pinned RDKit from casmi26-wheels; 400/400 full-25 rows; 5.0 min |
| exp_008 | exp_008_eda-checks__20261008-2343.ipynb | n/a (EDA); C1 ceiling MRR@25 0.8772 | n/a | Mixed — ceiling REJECTED (0.877 ≫ 0.30, Layer-A tuning now) · class mix INCONCLUSIVE (test saturates at 1.000, idea_038) · census SUPPORTED (8,909 ≥ 5,000) |
| exp_009 | exp_009_test-train-twins_v2__20261010-0258.ipynb | n/a (diagnostic) | n/a | SUPPORTED — all 1,213 visible test spectra are exact copies of enveda-180 train spectra; visible test is a smoke test only |
| exp_002 | exp_002_layerA_submission_v3__20261011-0358.ipynb | C1-proxy 0.8976 (C2/C3 0 by construction) | **0.127** (sub-1011-1; predicted 0.25) | SUPPORTED — Layer A clears a high C1 floor; offline Kaggle path runs in 13 min |
| exp_012 | exp_012_pair-census-recount__20261011-0412.ipynb | n/a (census) | n/a | REJECTED — honest C1 cross-instrument keys 1,812 vs bar 5,000 (exp_008's 8,909 was 80% inflated); exp_013 NO-GO as designed |
| exp_014 | exp_014_analog-propagation__20261012-2058.ipynb | C2 **0.5444** vs mass-only 0.2426 (C1 0.6942/n=36 · C3 0 by construction · all 0.2893) | n/a (no LB claim) | SUPPORTED — analog propagation reaches C2 molecules with no reference spectrum, +0.3018 over the blind baseline, recall 0.982. Absolute level inflated by a 246k train-only pool (~4 candidates per ±10 ppm window); mechanism supported, level not |
| exp_010 | exp_010_layerA-sweep_v3__20261012-2122.ipynb | C1 0.8840 → **0.9202** (lift +0.0362; C2/C3 n/a) | n/a | SUPPORTED — entropy similarity carries +0.0281 of the +0.0362 and needs no matchms, so **exp_011 is off the critical path**; retrieval@25 flat at 0.9792 across all 14 configs, so every gain is reordering, not recall |
