# results.md — exp_006 (Kaggle offline dry-run, dummy predictor)

- notebook: `exp_006_kaggle-offline-dryrun_v6__20261008-2324.ipynb` (source identical to `notebooks/exp_006_kaggle-offline-dryrun_v6.ipynb`; Kaggle's notebook title still says v3)
- date/time: 2026-10-08 23:24:53 · elapsed: 5.0 min wall clock · Kaggle CPU · tier=`Better` (full train)
- eligibility: competition data + own code (`casmi26-repo`) + RDKit wheel (`casmi26-wheels`, BSD). No NIST, no external weights.

## Hypothesis
The submission path works under Kaggle's real constraints (internet off, attached Datasets only, ≤9h)
and scores with RDKit behaviour identical to the pinned 2026.03.3.

## Key numbers (as printed)
- cell 02: rdkit **2026.03.3** installed offline from `casmi26-wheels` (applied=True); env=kaggle; casmi loaded from `casmi26-repo`
- cell 03: pypi.org:443 **unreachable** → rehearsal faithful
- cell 04: metric self-test PASS · 0/3 tautomer pairs failed to collapse
- cell 05: train 2,539,608 rows · test 1,213 spectra / 400 molecules
- cell 07: `validate()` passed · 400/400 rows with all 25 slots
- cell 08: 5.0 min → projected 0.10 h on ~1,500 spectra (floor, not estimate)

## Verdict — SUPPORTED
The offline path works end to end: pinned RDKit installs from a Dataset with no network, code and data
come only from `/kaggle/input`, and a valid 25-slot `submission.csv` is written. RDKit parity is solved by
shipping the wheel (the base image has no RDKit at all), so `casmi26-wheels` must be attached to every
submission notebook. Do NOT submit this file (dummy predictor).

## Caveats (one line each)
- Sum of per-cell times is ~1.9 min; the other ~3 min of the 5.0 min is gaps between cells, so cell 08 overstates even the dummy's runtime.
- cell 07 build+validate costs ~72 s for 10k SMILES — a fixed cost every real submission will pay.
- cell 06 dedupes on raw `inchikey14`; any real predictor ported from here must key on the canonical key (exp_004).
- `casmi26-repo` on Kaggle may still hold the pre-fix `paths.py`; cell 02's forced paths hid that. Re-upload it from current `src/`.

## Next action
Run exp_002 (Layer A baseline) on this exact Kaggle path, with `casmi26-wheels` + a fresh `casmi26-repo` attached.
