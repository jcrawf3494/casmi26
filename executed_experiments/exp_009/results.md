# results.md — exp_009 (idea_038: are the visible test spectra copies of train?)

- notebook: `exp_009_test-train-twins_v2__20261010-0258.ipynb` (source identical to `notebooks/exp_009_test-train-twins_v2.ipynb`)
- date/time: 2026-10-10 02:58:56 · elapsed: 6.1 min · Colab CPU High-RAM · tier=`Best`
- rdkit 2026.03.3 · matchms 0.33.1 (`ModifiedCosineGreedy`) · casmi stamp e9360e0d0300
- eligibility: competition data only. No external assets.

## Hypothesis
At least 50% of visible test molecules have an exact train twin (same peak list rounded to 3 dp, precursor within 5 ppm),
while dev spectra matched against the other libraries almost never do.

## Key numbers (as printed)
- cell 06: detector self-check 100.0% (200/200 train spectra find themselves)
- cell 07: **1,213/1,213** test spectra have an exact twin, nearest at **0.000 ppm**, median 1 twin each, **all in `enveda-180`**
- cell 08 (dev control, 1,184 spectra vs other libraries): exact twin 0.0% · near-exact 1.0% (3.6% of molecules)
- cell 09: exact-twin molecule share **1.000** (bar 0.50) · every twin points to exactly one structure for 400/400 molecules
- cell 04: train already holds 42,823 peak lists copied across 2+ libraries (mostly gnps/mona/riken/pluskal)
- cell 03: library-based vs instrument-based timsTOF flag disagree on 92,350 rows (idea_039)

## Verdict — SUPPORTED
The visible test file is the `enveda-180` train spectra, copied byte for byte, so its answers can be read straight from train.
`enveda-180` is the drug-like library, while the hidden test is described as natural-product-like, so the visible test is a
placeholder for checking that the pipeline runs, not a sample of what gets scored. No local score, threshold, class-mix
prior or runtime estimate may be calibrated on it. exp_008 cell 06's 1.000 matches are explained.

## Caveats (one line each)
- Execution counts start at 4: the kernel carried state from the failed v1 attempt, but cells 00 and 01 re-ran first, so state was rebuilt.
- Whether the hidden test overlaps train can only be learned from a leaderboard score, not locally.
- The dev control's 1% near-exact rate is the base rate for a genuine re-measurement reaching cos ≥ 0.999.

## Next action
Redesign idea_036 (C1-share estimate) without the visible test, e.g. on held-out np-examples. The visible test plus its twin
labels can serve as an end-to-end smoke test with known answers.
