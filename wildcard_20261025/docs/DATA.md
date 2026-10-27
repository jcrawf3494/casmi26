# DATA.md

This file is the authoritative data reference for the CASMI 2026 competition files. Verified by reading the files on 2026-10-04; it supersedes the competition doc where the two differ.

## TRAIN parquet schema
One row per spectrum. There is no `spectrum_id` column and no `molecule_id` column in train. Molecules are keyed by `inchikey14`.

Columns:
- `ingest_lib` — string — source library / provenance for the spectrum.
- `normalized_smiles` — string — canonical structure string for the training label.
- `inchikey` — string — full InChIKey.
- `inchikey14` — string — InChIKey14; the molecule-level identity used for grouping and deduping.
- `molecular_formula` — string — molecular formula for the candidate molecule.
- `ionization_mode` — string — ionization mode label used for matching.
- `instrument_type` — string — instrument family / configuration.
- `adduct` — string — normalized adduct label for matching.
- `adduct_orig` — string — original adduct annotation as provided in source data.
- `precursor_mz` — float — precursor m/z.
- `precursor_error_ppm` — float — precursor mass error in ppm.
- `ms2_mzs` — list[float] — aligned m/z peak list for the spectrum.
- `ms2_normalized_intensities` — list[float] — aligned intensity list; intensities are scaled so the base peak is normalized to 1.0.
- `num_peaks` — int — number of peak pairs in the spectrum.
- `base_peak_intensity` — float — raw or normalized peak height of the strongest fragment; in this dataset the fragment intensities are base-peak normalized to 1.0.
- `collision_energy_ev` — list[float] — collision energy values associated with the spectrum; this is stored as a list (for example `[20]` or `[20, 40, 60, 80]` for merged multi-energy spectra).
- `collision_energy_orig` — string — original collision energy string as read from source metadata.
- `collision_energy_orig_units` — string — unit annotation for the original collision-energy field.

## TEST parquet schema
One row per spectrum. Test contains `molecule_id` and `spectrum_id`, but none of the train label columns.

Columns:
- `molecule_id` — string / identifier — molecule-level key for aggregation in test; one molecule has multiple spectra.
- `spectrum_id` — string / identifier — per-spectrum identifier in test.
- `ms2_mzs` — list[float] — aligned m/z peak list.
- `ms2_normalized_intensities` — list[float] — aligned intensity list; the base peak is normalized to 1.0.
- `base_peak_intensity` — float — base peak intensity for the spectrum.
- `adduct` — string — normalized adduct label.
- `ionization_mode` — string — ionization mode label.
- `instrument_type` — string — instrument family / configuration.
- `precursor_mz` — float — precursor mass.
- `collision_energy_orig` — string — original collision energy annotation.
- `collision_energy_ev` — list[float] — energy values for the spectrum as a list.
- `collision_energy_orig_units` — string — units for the original collision energy field.

## Important facts and rules
- `ms2_mzs` and `ms2_normalized_intensities` are aligned lists: the i-th m/z pairs with the i-th intensity.
- Base peak normalization is part of the dataset contract: the strongest fragment is normalized to 1.0.
- Train is keyed by `inchikey14`; test is keyed by `molecule_id` for per-molecule aggregation.
- Label columns are train-only: `normalized_smiles`, `inchikey`, `inchikey14`, `molecular_formula`, `num_peaks`, `precursor_error_ppm`, `adduct_orig`, and related metadata are not present on test.
- Collision energy is stored as a list in `collision_energy_ev`, with companion string metadata in `collision_energy_orig` and `collision_energy_orig_units`.

## Gotchas
- No `spectrum_id` in train; train has no `molecule_id` either.
- Test has no label columns; do not read them from a test dataframe.
- `collision_energy_ev` is a list, not a scalar, and it is accompanied by two string columns for provenance and units.
- The train/test identity keys differ by design: `inchikey14` for train, `molecule_id` for test.
