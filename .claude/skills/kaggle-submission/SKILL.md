---
name: kaggle-submission
description: Pre-submission checklist and packaging rules for the CASMI 2026 Kaggle competition. Always use this skill whenever the user mentions submitting, a leaderboard run, building submission.csv, packaging model weights or candidate databases as Kaggle Datasets, or preparing the offline inference notebook — even for "quick" submissions.
---

# Kaggle Submission Rules (CASMI 2026)

We have 5 submissions/day. Every one must be deliberate. Never help produce a submission
that skips this checklist.

## Before writing submission.csv
1. **Hypothesis logged.** The experiment row in `experiments/experiments.csv` exists, with
   local CV (per class + overall) filled in, plus a predicted LB score. No prediction → no submit.
2. **Validate the file** with `casmi.submission.validate()`:
   - columns exactly `molecule_id,smiles`; header present; no nulls; no duplicate molecule_id;
   - every test molecule_id appears exactly once;
   - ≤25 semicolon-separated SMILES per row; all parse in RDKit 2026.03.3;
   - candidates deduped by InChIKey14 (duplicates waste slots);
   - all 25 slots filled (no penalty for wrong guesses — never submit short lists).
3. **Offline check.** The notebook makes zero network calls; every input comes from
   attached Kaggle Datasets; estimated runtime with the full hidden test size (~1,500
   spectra / ~400 molecules) fits comfortably inside 9h — target ≤6h for safety margin.
   - **Kaggle-only, no Colab.** A submission notebook has no Colab branch and never mounts
     Drive. `casmi` comes from the attached `casmi26-code` Dataset via the loader cell 00
     (`python tools/casmi_code.py cell <nb> --attach ...`, rules.md §1.3b); older submission
     notebooks with an embedded stamped cell 00 run `python -m casmi.stamp --check <nb>` instead.
     Before submitting, check cell 00's printed commit is the main commit you meant to submit —
     Kaggle keeps the Dataset version you attached until you update it. Cell 02 asserts
     `casmi.paths.ENV == 'kaggle'`. `CONFIG['runs_on']='kaggle'`, and cell 02 opens with the
     runtime guard (rules.md §1.3a, docs/ENV.md "Runtime contract"). Never use
     `/kaggle/input` or `import google.colab` to decide the platform.
   - **Only our own Datasets attached.** Every attached Dataset is one we built (`casmi26-*`) or the
     competition data. No other competitor's Dataset, model, checkpoint or output is attached
     (rules.md §0.7).
4. **Determinism.** Same notebook + same datasets → same file. Seeds fixed, no
   time-dependent logic.

## Packaging discipline
- New experiment artifacts use `expNNN_<description>.<extension>` filenames, including
  logs, reports, receipts, checkpoints and project-controlled bundle members (rules.md §1c).
  A required name such as Kaggle's `submission.csv` may stay fixed: document the filename,
  consumer and technical reason in the notebook header or output manifest/runbook. Apply
  the prefix to surrounding exports/bundles where supported. Existing notebooks/artifacts,
  shared repository records and already-published Dataset interfaces are not renamed.
- Model weights, candidate DB parquets (COCONUT / PubChem mass-indexed), and any lookup
  tables are uploaded as VERSIONED Kaggle Datasets the same day they're built.
  Naming: `casmi26-<asset>-vN`.
- The submission notebook pins exact dataset versions. Record the mapping
  (exp_NNN → dataset versions → git tag) in the experiment log row.
- Tag the commit: `git tag sub-MMDD-N && git push --tags`.

## After the score comes back
- Fill LB into the experiment row; compare to the prediction; one line in
  `PROJECT_STATE.md` if the CV↔LB gap changes what we believe.
- End of competition: final 2 submissions chosen by CV robustness across classes,
  NOT by best public LB.
