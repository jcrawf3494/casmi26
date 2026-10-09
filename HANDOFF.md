# HANDOFF — read this first in a new chat
> Drop this whole repo into a new Claude Project (or attach the key files to a new chat)
> and point the assistant here. This file orients a fresh session to where the project
> stands and how it's organized.

## What this project is
Kaggle competition **enveda-CASMI26-molecule-id-mass-spectra**: predict molecular
structures from MS/MS spectra, up to 25 ranked SMILES per molecule. Metric MRR@25 on
InChIKey14 (tautomer-canonicalized, RDKit pinned 2026.03.3). Final deadline 2026-12-14.
5 submissions/day.

## Read these in order to get oriented
1. **PROJECT_STATE.md** — current status, strategy (3-layer ensemble A/B/C), decisions,
   experiment log. The single source of truth for "where are we."
2. **rules.md** — the binding working rules (notebooks, experiments, submissions,
   hardware, crash-resilience, dataset eligibility, resources-as-idea-fuel).
3. **docs/DATA.md** — VERIFIED parquet schemas (see Gotchas: train has no spectrum_id,
   keyed by inchikey14; test has molecule_id; no labels in test). Trust this over the
   competition doc.  *(create if missing — see note below)*
4. **ideas.md** — the idea ledger (what's tried, valid/invalid + why, revisit-when).
5. **docs/SETUP.md** — environment bring-up (GitHub, Colab, Drive, Kaggle token).

## How the project is organized (the workflow)
Author notebooks in VS Code (Claude Code) → push to GitHub → open in Colab via GitHub
→ run → download executed .ipynb into `executed_experiments/<exp_id>/` → review with the
`notebook-review` skill. Code/data/outputs live on Google Drive at
`/content/drive/MyDrive/casmi26/`. Reproducibility via git history.

## Skills (in .claude/skills/, auto-loaded by Claude Code)
- **notebook-authoring** — rules for writing any notebook (hypothesis header, per-tier
  time estimates, seeds, outputs-every-cell, Drive crash-saves, log-and-persist).
- **notebook-precheck** — static pre-run check (undefined names, missing imports, AND the
  runtime contract, rules.md §1.3a). Run before executing any notebook.
- **notebook-review** — post-run analysis (hypothesis verdict, setup validity, leakage,
  secondary findings, ledger updates). Run on downloaded executed notebooks.
- **kaggle-submission** — pre-submit checklist + the 5/day discipline.

## Current status (as of session 2)
- Infrastructure built and hardened. The hard-won fixes this session:
  - **Environment detection: SUPERSEDED.** Session 2's "Colab first via `import google.colab`"
    broke on Kaggle (exp_006), and the 10-08 "Kaggle first via `/kaggle/input`" broke on Colab
    (exp_009). The current rule is rules.md §1.3a: each notebook declares one platform and
    checks it with the guard in docs/ENV.md "Runtime contract".
  - **Drive-only setup** — notebooks read the casmi package from
    `/content/drive/MyDrive/casmi26/src`; no GitHub clone in notebooks. Deps still pip
    install (RDKit pinned). Kaggle branch reads from an attached dataset.
  - **Verified data schema** differs from the competition doc (no spectrum_id in train).
- **exp_001 (EDA)** — written, prechecked clean, and RUN. Next: download executed copy
  into `executed_experiments/exp_001/` and review it; feed its instrument-gap number and
  |ppm| p99 into exp_002 and idea_015 priority.
- **exp_002 (Layer A + first submission)** — updated for Drive-only setup and the
  verified schema (docs/DATA.md column lists + asserts). Next: precheck, run, submit.

## Immediate next actions
1. Review the executed exp_001 (`executed_experiments/exp_001/`, notebook-review skill) → fill results.md, update ideas.md
   (idea_005/015/016) and PROJECT_STATE.md with the EDA findings.
2. Precheck exp_002, run it, make first
   submission (it doubles as the idea_002 Class-1 probe).
3. Keep the end-of-session ritual: update PROJECT_STATE.md + ideas.md, commit, push.

## Known loose ends / TODO
- Licenses in rules.md §7 register still need verification (DreaMS/DiffMS weights).

## Verified data schema (authoritative — mirror into docs/DATA.md)
TRAIN cols: ingest_lib, normalized_smiles, inchikey, inchikey14, molecular_formula,
ionization_mode, instrument_type, adduct, adduct_orig, precursor_mz, precursor_error_ppm,
ms2_mzs, ms2_normalized_intensities, num_peaks, base_peak_intensity, collision_energy_ev,
collision_energy_orig, collision_energy_orig_units. (NO spectrum_id, NO molecule_id.)
TEST cols: molecule_id, spectrum_id, ms2_mzs, ms2_normalized_intensities,
base_peak_intensity, adduct, ionization_mode, instrument_type, precursor_mz,
collision_energy_orig, collision_energy_ev, collision_energy_orig_units. (NO labels.)
Facts: ms2_mzs & ms2_normalized_intensities are aligned lists, base peak = 1.0;
collision_energy_ev is a LIST; train molecules keyed by inchikey14, test by molecule_id.
