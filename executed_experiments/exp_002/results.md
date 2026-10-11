# results.md — exp_002 (Layer A baseline, binned cosine, Kaggle offline)

- notebook: `exp_002_layerA_submission_v3__20261011-0358.ipynb` (source identical to `notebooks/exp_002_layerA_submission_v3.ipynb`; cell 11 still prints a `_v2` filename)
- date/time: 2026-10-11 03:58:16 · elapsed: 13.3 min · Kaggle CPU, internet off · tier=`Good` (cand_cap 3000)
- rdkit 2026.03.3 from `casmi26-wheels` · casmi stamp b83923d1579b · exp_004 keys from `casmi26-exp004-keys`
- eligibility: competition data only. No external assets.

## Hypothesis
Precursor-filtered binned-cosine library matching gives a substantially non-zero MRR@25 on in-library (C1-proxy)
molecules and runs end to end on the offline Kaggle path. C2/C3 are ~0 by construction.

## Key numbers (as printed)
- cell 03: pypi.org unreachable · metric self-test OK
- cell 04: library 2,420,094 spectra after the |ppm|≤20 filter · 1,693 structures canonicalized on the fly (not in the exp_004 cache)
- cell 07: **C1-proxy MRR@25 = 0.8976** (150 np-examples molecules, own library held out) · C2 = C3 = 0 by construction
- cell 07 grid: predicted LB 0.27 / 0.45 / 0.63 at a 30% / 50% / 70% Class-1 share
- cell 09: `validate()` passed · 400/400 rows with 25 slots
- cell 10: 13.3 min → projected 0.27 h on ~1,500 spectra (limit 9 h)

## Verdict — SUPPORTED
Layer A alone clears a high C1 floor (0.898, vs exp_004's spectrum-blind C1 0.137) and the offline submission path works
in 13 min. The C1 number is about the same as exp_008's modified cosine (0.877 / 0.884), so on C1 the matcher choice
barely matters; the precursor window and adduct filter do most of the work. The Class-1 share of the hidden test, and
so the real LB, can only come from a leaderboard score (idea_002).

## Caveats (one line each)
- CV keeps the other timsTOF libraries in the pool; exp_008 found removing them costs ~0.01, and molecules with no timsTOF sibling score lower (0.78).
- The local `submission.csv` is built on the visible test, which is copied from train (exp_009). Any local score on it is meaningless; Kaggle rescores on the hidden test.
- CV n=150 and exp_008 n=240 are different samples; treat 0.898 vs 0.877 as equal within noise.
- Cell 11 hardcodes `_v2` in the printed notebook name; the run is v3.

## Next action
If J chooses to submit: this is the idea_002 library-only LB probe. **Predicted LB 0.25 (range 0.10-0.40).** The cell 07 grid (0.45 at a 50% share) was revised down because the public LB top is 0.484 (2026-10-11) and every team runs library matching first, so the in-library share is likely well under 50%. LB / 0.9 ≈ hidden in-library share.

## LB result (2026-10-11)
Submitted as `sub-1011-1`: **public LB 0.127** (predicted 0.25, range 0.10–0.40). With C1 recovery 0.78–0.90 and C2/C3 ≈ 0,
this implies only **~14–16% of hidden molecules are in the library**. Layer A is close to its LB ceiling; the gap to the
leaderboard top (0.484) has to come from C2/C3 (Layers B and C).
