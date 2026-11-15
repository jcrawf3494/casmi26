---
name: notebook-authoring
description: Rules for creating or editing ANY Jupyter/Colab notebook (.ipynb) in this project. Always use this skill whenever the user asks for a notebook, an experiment, EDA, training code, a Colab cell, or any .ipynb file is being created or modified — even if they don't say the word "notebook". Also use it when converting scratch code into an experiment.
---

# Notebook Authoring Rules (CASMI 2026)

Every notebook in this repo is an experiment record. It must be reproducible from a fresh
Colab runtime with zero manual steps. Follow ALL rules below; if a user request conflicts
with them, flag the conflict instead of silently breaking the rules.

## Naming & placement
- One experiment per notebook: `notebooks/exp_NNN_short-slug.ipynb` (e.g. `exp_014_entropy-sim.ipynb`).
- `NNN` = next free ID in `experiments/experiments.csv`. Never reuse an ID.
- Exploratory scratch work goes in `notebooks/scratch/` and is exempt from logging,
  but still uses the setup cell and seed.
- **New output artifacts:** follow rules.md §1c. Filenames start with the producing
  experiment's compact ID: `expNNN_<description>.<extension>` (e.g.
  `exp088_baseline_audit_evidence.zip`, `exp089_candidate_scores.parquet`,
  `exp115_metrics.json`, `exp115_results.md`). This includes logs, receipts, checkpoints
  and project-controlled bundle contents; the parent directory alone is insufficient.
  Keep producer paths, readers, headers and download instructions consistent. Generic
  output names in older templates/examples must receive the prefix for new outputs.
  Leave existing notebooks/artifacts unchanged. Document technical fixed-name exceptions
  such as `submission.csv`; shared repository ledgers keep their canonical names.

## Versioning an updated notebook (bump on every material change)
When you change an existing notebook (a bug fix, a tier change, new cells — anything more
than a typo), do BOTH of these in the same edit:
1. **Bump the filename to the next `_vN`.** First revision of `exp_NNN_slug.ipynb` becomes
   `exp_NNN_slug_v2.ipynb`, the next `_v3`, and so on. Keep the same `exp_NNN` and slug —
   the version tracks revisions of that notebook, it is not a new experiment. Rename the
   file (git mv), don't leave the old name behind. This is independent of the executed-copy
   archive naming, which stays timestamped (`exp_NNN_slug__YYYYMMDD-HHMM.ipynb`, rules §3.3).
2. **Record the change in the first cell (the header markdown).** Add a `## Changelog` block
   (create it on the first bump) with a one-line entry per version, newest first, e.g.
   `- v2 (2026-10-07): fixed the C3 scaffold leak in cell 06; default tier → Best`.
   The header is where a reader learns what changed without diffing.

## Authorship (never get this wrong)
The **Author** field is always `J`, in the header, in any byline, and in the `results.md`
author line. Never write `Claude`, `OpenAI`, or `<model> (for J review)` there: these
notebooks are J's work, and an agent that writes or edits one is a tool J used, not the
author (J, 2026-10-13). Agent authorship belongs in the commit trailer and the pull
request, nowhere inside the notebook. Existing notebooks are not retrofitted.

## Mandatory cell structure (in this order)
- **Drive is mounted FIRST in every new Colab notebook (rules.md §1.3d, J 2026-11-04).** All of
   J's clicks — the Drive authorisation and the Colab Secrets grant — happen in the first seconds
   of Run All so J can look away. The generated cell 00 does this before any install, download or
   data read; never add a later cell that opens a new prompt (`input()`, another mount path, a new
   secret, an OAuth flow). Exempt only for a technical reason stated in the Runtime plan (Kaggle
   notebooks have no Drive). Do not retrofit notebooks that are already made or already run.
- **Cell 00 (between the header and Config) — the casmi loader (generated).** Never write or edit it
   by hand, and never paste casmi code into a notebook. After creating the notebook, and whenever you
   add or remove a `casmi` import, run `python tools/casmi_code.py cell <notebook>` (rules.md §1.3b).
   The loader (~50 lines) gets the code from the private Kaggle Dataset `casmi26-code`, which the
   GitHub Action publishes automatically when a PR touching `src/casmi/` merges to main:
   - **Colab** (`runs_on='colab'`): downloads it with the `KAGGLE_API_TOKEN` Colab Secret.
     `CASMI_CODE_VERSION = None` = latest; `--pin N` pins a version. Header: `Attach on Kaggle: none`.
   - **Kaggle** (`runs_on='kaggle'`): pass `--attach <slug> ...` for every Dataset the notebook needs
     (`casmi26-code` is added first automatically). Put the SAME list on the header's
     `Attach on Kaggle:` line; the precheck fails if they differ, and cell 00 stops at run time
     naming any Dataset that is not attached.
   - The LOG & PERSIST cell writes `CASMI_CODE_INFO` to `code_version.json` (the template does).
   - New code and the notebook that uses it go in the **same PR**; it runs after J merges and the
     Action publishes (~1 min). `src/casmi/README.md` is the inventory of modules.
   - Do NOT run `python -m casmi.stamp` on a new notebook, and do not convert old stamped notebooks.
1. **Header (markdown).** Experiment ID, date, author, one-sentence hypothesis,
   inputs (data + upstream exp IDs), expected outputs, and an empty `Verdict:` line
   to fill in after the run.
2. **Config.** ONE `CONFIG` dict holding every tunable (paths via `casmi.paths`, ppm windows,
   model hparams, `SEED=42`). No magic numbers anywhere else. Set seeds for `random`,
   `numpy`, and `torch` (+ cudnn deterministic) right here.
3. **Setup.** Mount Drive (data and outputs only), verify the `casmi` import, and `pip install` pinned third-party deps
   only (`rdkit==2026.03.3` always). Do not clone or pull the repo in the notebook;
   Git/GitHub stays in the local VS Code workflow only.
   - **Submission notebooks are the exception: Kaggle-only, offline, Datasets only.** They
     do NOT import `google.colab` or mount Drive — `casmi` comes from cell 00 and they assert
     `casmi.paths.ENV == 'kaggle'`.
   - **One platform per notebook (rules.md §1.3a).** Put `runs_on='colab'` or `'kaggle'` in
     CONFIG and a matching `Runs on:` line in the header. Open cell 02 with the runtime guard
     from docs/ENV.md "Runtime contract", copied verbatim. It uses `/var/colab/hostname` for
     Colab and `KAGGLE_KERNEL_RUN_TYPE` for Kaggle. Never use `/kaggle/input` or
     `import google.colab` to decide the platform: Colab has `/kaggle/input`, and Kaggle ships
     `google.colab`. Right after `from casmi import paths`, assert
     `paths.ENV == CONFIG['runs_on']`. Start from `notebooks/templates/exp_template.ipynb`,
     which already does all of this.
4. **Body.** Thin. Import from `src/casmi/`; the notebook orchestrates, the package computes.
   If you find yourself writing a function >15 lines in a cell, move it to `src/casmi/`
   and import it.
5. **Evaluation.** Report MRR@25 overall AND per novelty-class proxy (C1/C2/C3) using
   `casmi.metric`. Never report a single blended number alone.
6. **Log & persist (last cell).** Write `expNNN_results.md` for new outputs (§1c) to
   `DRIVE_ROOT/executed_experiments/exp_NNN/`; save artifacts to
   `DRIVE_ROOT/ckpts/exp_NNN/` (never into another experiment's directory); print a
   3-line summary; remind the user to download the executed notebook for review.
   **Never append to `experiments/experiments.csv` from a notebook** — that row is added
   at review time, from the executed run (rules.md §3.4).

## Universal rules
- Use column names from [docs/DATA.md](docs/DATA.md) (the verified schema), not the competition doc. Train is keyed by `inchikey14` (no `spectrum_id` / `molecule_id`); test uses `molecule_id`. Never access label columns on test.
- Check [docs/ENV.md](docs/ENV.md) before importing a third-party API (the verified runtime +
  library quirks), not the library's docs. It records the pins, what Colab's Python version
  actually resolves, and the import shims a notebook needs — e.g. matchms renamed
  `ModifiedCosine` to `ModifiedCosineGreedy` in 0.32.0, so import it through the alias there.
- All paths through `casmi.paths` constants — never hardcode `/content/...` or personal paths.
- Deterministic: fixed seeds, no unseeded shuffles, `sort=True` on groupbys that feed rankings.
- Any candidate list destined for a submission: strip stereo → tautomer-canonicalize →
  dedupe by InChIKey14 → exactly ≤25 per molecule.
- Every code cell produces output when it runs. If a cell has nothing meaningful to
  show, its last line is still a print, minimum `print("cell 04 ran successfully")`.
  A cell with no output is indistinguishable from one that never ran (rules.md §2).
- Every cell is labelled: it opens with a comment giving its number and title, e.g.
  `# [cell 04] Body — library match`, and its completion print echoes the same number,
  e.g. `print("[cell 04 done] ...")`. Numbers run in execution order.
- Any calculation that takes real time (loops over spectra/candidates, training,
  similarity sweeps) wraps its loop in `tqdm`. The bar must appear the moment the work
  starts and refresh on an interval between every 5 and every 20 iterations (e.g.
  `tqdm(..., miniters=5)`), so a crashed run shows exactly how far it got.
- Runtime awareness: print elapsed time at the end. Anything intended for the Kaggle
  rerun must also satisfy the `kaggle-submission` skill.
- GPU choice: note in the header whether the notebook needs A100 (training) or runs on T4/L4
  (EDA, similarity, inference).
- Start from `notebooks/templates/exp_template.ipynb` — copy it, don't build from scratch.
- **Kaggle API = KGAT token (rules §1.3c).** A notebook that calls the Kaggle API/CLI sets
  `os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')` before `import kaggle`, takes
  the owner from `api.get_config_value('username')`, and never touches `kaggle.json`, `KAGGLE_KEY`
  or `KAGGLE_USERNAME`. Copy the cell from docs/ENV.md "Kaggle API authentication".
- **Two paths (rules §0.8).** CONFIG sets `external_data` (False = competition data only, True = registered external assets) and `external_assets`; Setup calls `casmi.external_pool.check_external_policy(CONFIG)` (on Kaggle pass `attached=xp.kaggle_attached()`). The template already does this.
