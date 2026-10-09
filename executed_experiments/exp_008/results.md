# results.md — exp_008 (Layer-A ceiling re-run, test class mix, encoder pair census)

- notebook: `exp_008_eda-checks__20261008-2343.ipynb` (source identical to `notebooks/exp_008_eda-checks.ipynb`)
- date/time: 2026-10-08 23:43:58 · elapsed: 3.7 min (header est. 25-45 min) · Colab CPU · tier=`Best`
- rdkit 2026.03.3 · matchms 0.33.1 (`ModifiedCosineGreedy`) · upstream exp_004 v2 caches
- eligibility: competition data only. No external assets.

## Hypotheses (decision thresholds set before the run)
1. Cross-instrument MRR@25 on np-examples, all timsTOF libraries excluded, is below 0.30.
2. A dev-calibrated best-score threshold gives a usable estimate of the test set's C1 share.
3. At least 5,000 C1 keys have spectra on both timsTOF and non-timsTOF libraries.

## Key numbers (as printed)
- cell 05, n=240: cross-instrument retrieval 0.971 · **MRR@25 0.8772** (reachable 0.9035) · exp_003 setting 0.8840 · no-timsTOF-sibling subset (n=24) 0.7812
- cell 06: threshold 0.94 (TPR 0.826, FPR 0.323) · test best-score p10..p90 **all 1.000** · raw share 1.000 · C1 estimate **1.000** · best hit from a timsTOF library for 100% of molecules
- cell 07: **8,909** C1 cross-instrument keys · 4,500,926 C1 cross pairs · 400,739 CE-matched (±5 eV) · 5,194 C1 keys with a CE-matched pair

## Verdicts
1. **REJECTED** (MRR 0.877, far above 0.30) → Layer-A tuning pays now. Removing the other timsTOF libraries barely moves exp_003's number (0.884 → 0.877), so B1 in exp_003's review overstated the instrument effect on ranking.
2. **INCONCLUSIVE — estimator saturated.** All 400 test molecules have a 1.000 match in a train timsTOF library, while only 32% of dev molecules have even a wrong match ≥0.94. Test is not behaving like dev. Leading suspect: the visible test spectra (or exact copies) are in train. Not usable as a fusion prior until checked (idea_038).
3. **SUPPORTED** (8,909 ≥ 5,000) → the idea_015 encoder run is justified on pair supply. The margin is large, but the timsTOF flag is library-based (WARNING below).

## Caveats (one line each)
- `is_tims` is set by library, not instrument: ~90k spectra in the "timsTOF" libraries are Orbitrap/QTOF/QQ/NA by `instrument_type` (cell 07 crosstab). Recount the census on `instrument_type == 'timsTOF'` (idea_039).
- Ranks tie-break on key name; with many 1.000 scores, ties may decide some ranks. Untested.
- Ceiling is a C1-only number (the structure is in the library by construction). It says nothing about C2/C3.
- 33,631 train spectra (1.3%) had no exp_004 canonical key and were dropped.
- Runtime was ~10x under the header estimate; candidate pools are small (79k distinct library spectra touched for 240 molecules).

## Next action
Before any fusion weighting: check whether visible test spectra have exact or near-exact twins in train (idea_038). Then start Layer-A tuning (verdict 1) and the encoder run (verdict 3).
