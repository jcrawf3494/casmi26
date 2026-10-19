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
| exp_002 | exp_002_layerA_submission_v6__20261013-0420.ipynb (v3–v6 archived; **v7 has no executed copy**) | C1-proxy 0.9306 (C2/C3 0 by construction) | **0.149** (sub-1013-1 … sub-1014-1; 0.127 at v3) | **CLOSED at its ceiling.** entropy + ppm 20 took it 0.127 → 0.149; then the cap (v5), ppm 30 (v6) and the library filter (v7) each scored 0.149 again. 0.9306 × 16.01% share = 0.149, and a perfect Layer A scores 0.1601 — no further Layer A slots |
| exp_012 | exp_012_pair-census-recount__20261011-0412.ipynb | n/a (census) | n/a | REJECTED — honest C1 cross-instrument keys 1,812 vs bar 5,000 (exp_008's 8,909 was 80% inflated); exp_013 NO-GO as designed |
| exp_014 | exp_014_analog-propagation__20261012-2058.ipynb | C2 **0.5444** vs mass-only 0.2426 (C1 0.6942/n=36 · C3 0 by construction · all 0.2893) | n/a (no LB claim) | SUPPORTED — analog propagation reaches C2 molecules with no reference spectrum, +0.3018 over the blind baseline, recall 0.982. Absolute level inflated by a 246k train-only pool (~4 candidates per ±10 ppm window); mechanism supported, level not |
| exp_010 | exp_010_layerA-sweep_v3__20261012-2122.ipynb | C1 0.8840 → **0.9202** (lift +0.0362; C2/C3 n/a) | n/a | SUPPORTED — entropy similarity carries +0.0281 of the +0.0362 and needs no matchms, so **exp_011 is off the critical path**; retrieval@25 flat at 0.9792 across all 14 configs, so every gain is reordering, not recall |
| exp_015 | exp_015_spectrum-fingerprint__20261013-0133.ipynb | C2 **0.7387** vs mass-only 0.2590 (C1 0.7932/n=44, seen structures · C3 0 by construction · all 0.4018) | n/a (no LB claim) | SUPPORTED — two-view learned ranker, +0.4797 over blind, recall 0.9865, selection and report folds disjoint. **Beats exp_014's 0.5444 on the same pool at a matched blind baseline**, so the learned ranker leads Layer B. Absolute level still a 246k sparse-pool property, and the pre-registered 63 decoys were ~3 distinct negatives resampled |

## Reviewed runs, 2026-10-14

| exp_017 v1 | calibrated-fingerprint | C1 0.4470261238761239; C2 0.38749067218471245; C3 0.0; all 0.2781722653536121 | LB not run | PROVISIONAL: calibration reported on selection fold; no-metadata train/eval mismatch. Original recorded SUPPORTED. v2 repaired, unrun. |
| exp_018 v1 | formula-hypotheses | C1 ; C2 ; C3 ; all  | LB not run | REJECTED: enumeration retention 5/300; top5 4/300; truncation 295/300. Formula-only MRR not applicable. v2 repaired, unrun. |
| exp_019 v1 | error-aware-decoder | C1 0.06; C2 0.0; C3 0.0; all 0.02 | LB not run | REJECTED: deployable generation empty for 300/300; fused result equals Layer A, zero incremental MRR. v2 repaired, unrun. |

| exp_017 v2 | exp_017_calibrated-fingerprint_v2__20261016-0411.ipynb | C1/C2/C3/all 0.327177/0.261226/0/0.196134 | n/a | REJECTED primary MLP guardrail (C2 -0.032415); peak arm exploratory positive; broad approach inconclusive |
| exp_020 resume | exp_020_analog-graph-edits__20261016-0409.ipynb | C1/C2/C3/all 0.023269/0.010000/0.052500/0.028590 | n/a | REJECTED target: 9/200 versus 10 proposal hits; 8/100 C3; cached repeat, broad viability inconclusive |
| exp_021 v2 | exp_021_pool-excluded-bit-labels_v2__20261016-0411.ipynb | C1/C2/C3/all 0.391907/0.434583/0/0.275497 | n/a | No observed auxiliary-label gain; formal REJECTED with infeasible ECE threshold; measured candidate masses limit retrieval interpretation |
| exp_024 v1 | exp_024_candidate-window-recall__20261018-0440.ipynb | C2 recall 0.982 @10 / 0.985 @20 ppm (recall-only run; no MRR) | n/a | REJECTED: paired gain +0.003 CI [0, 0.007]; keep ±10 ppm. Ran with adduct drop-in (= PR #65) |
| exp_025 v1 | exp_025_slate-shrinking__20261018-0423.ipynb | C2 recall tracks retained slate at every τ; frozen τ=0 retains 1.000 (recall-only; no MRR) | n/a | REJECTED: the subformula filter cannot separate truth from decoys; not caused by the 20 ppm window |
| exp_026 v1 | exp_026_masked-peak-pretraining__20261018-1937.ipynb | pretrained C1/C2/C3/all 0.6710/0.6669/0/0.4460 vs scratch all 0.4442 (3 seeds) | n/a | INCONCLUSIVE: C2 delta +0.0053 CI [-0.012, 0.023] vs 0.020 bar; no useful gain, SSL init not adopted |
| exp_005 v2 | exp_005_candidate-db_v2__20261018-2355.ipynb | np-examples coverage 0.983 (236/240, Wilson [0.958, 0.994]); all-train 0.091; pool 454,845 keys (coverage-only run; no MRR) | n/a | SUPPORTED: COCONUT is enough as the first path-B pool; no PubChem slice yet |
