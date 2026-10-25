# CASMI 2026 — Molecule ID from Mass Spectra (Kaggle)

## What this project is
Predict molecular structures from MS/MS spectra. Up to 25 ranked SMILES per molecule_id.
Metric: MRR@25 on InChIKey14 after RDKit tautomer canonicalization. Final deadline 2026-12-14.
Full current state, decisions, and experiment history: read `PROJECT_STATE.md` FIRST in every session.

## Binding rules
ALL work follows `rules.md` — read it before writing any notebook or submission.
Key ledgers: `ideas.md` (§3b), `scored_notebooks.md` (§7), `resources_index.md` (§9 — idea fuel only).

## Hard constraints (never violate)
- **NO MERGES by agents.** Claude and any other AI agent only push to a branch and open or update a pull request. Never merge a PR, push directly to `main`, or enable auto-merge, even when asked to "push to GitHub". J reviews and merges every PR (decided 2026-10-10).
- **NO COMPETITOR WEIGHTS.** Never use weights, checkpoints, embeddings, precomputed predictions or candidate lists from other competitors' notebooks, Datasets or repos. Their code is read for ideas only; we reimplement and train our own (rules.md §0.7, §9.6; decided 2026-10-11).
- RDKit pinned at **2026.03.3** everywhere (matches the competition metric).
- **NO HASHING OR ENCRYPTION.** Never add hashing, content digests, checksums, fingerprinting
  or encryption of data files, model files, run directories, artifacts or notebook outputs —
  no `hashlib` over files, no digest-named run folders, no digest-match assertions, no
  `print('hashing', ...)` passes. Name runs `ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>` and
  record input paths. Not open to re-argument on reproducibility or run-identity grounds: raise
  it and stop instead (rules.md §0.9; decided 2026-10-25). Carve-outs, only these three:
  `InChIKey14` (the competition metric), Morgan fingerprints (model features), and the two
  code-version stamps — `casmi.stamp`'s cell-00 version (§1.3b) and `external_pool.key_fingerprint`.
  Already executed notebooks are left as they are.
- Kaggle submission notebooks run with **internet DISABLED, <= 9h runtime**. All weights/DBs
  must come from attached Kaggle Datasets. Never add a download call to a submission path.
- Predictions are per **molecule**, not per spectrum. Always aggregate across a molecule's spectra.
- Always dedupe candidates by InChIKey14 and fill all 25 slots.
- Licensing: every external dataset/model must permit **redistribution of derivatives,
  model weights included** — that is the operative test, not commercial use of the dataset,
  so a noncommercial licence is not a disqualifier on its own (rules.md §0.2, §5.2).
  **NIST is banned**, tested on the gradient path to the weights, with GNPS-NIST14-MATCHES
  grandfathered by the host (rules.md §5.4). Log every external asset in
  PROJECT_STATE.md §7 before using it.
- No secrets in the repo. The Kaggle `KAGGLE_API_TOKEN` (KGAT token) and any GitHub PAT live in Colab Secrets / local env only.
- Notebooks authenticate to Kaggle with `os.environ['KAGGLE_API_TOKEN']` (the KGAT token) set before
  `import kaggle`. Never `kaggle.json`, `KAGGLE_KEY` or `KAGGLE_USERNAME` (rules.md §1.3c; decided 2026-10-21).

## Architecture (three layers, fused per molecule)
- Layer A: spectral library matching vs train spectra (precursor filter + similarity).
- Layer B: formula inference → COCONUT/PubChem candidates → learned ranking.
- Layer C: de novo generation (spectrum+formula-conditioned).
- Fusion: confidence-gated merge into one 25-slot list.

## Repo conventions
- Logic lives in `src/casmi/`; notebooks are thin orchestrators.
- Notebooks: ALWAYS follow the `notebook-authoring` skill. No exceptions.
- **Author is always `J`** — in a notebook header, a byline, or a results.md author line.
  Never `Claude`, `OpenAI`, or `<model> (for J review)`: the notebooks are J's work and an
  agent that writes one is a tool, not the author (decided 2026-10-13). Agent authorship goes
  in the commit trailer and the PR, nowhere else. Old notebooks are left as they are.
- Submissions: ALWAYS follow the `kaggle-submission` skill before any submit.
- Experiments: one ID per experiment (`exp_NNN`), a row in `experiments/experiments.csv`,
  a config in `configs/`, outputs under the Drive root `casmi26/ckpts/exp_NNN/`.
- Commits: `exp_NNN: <what changed>`. Tag every leaderboard submission `sub-MMDD-N`.
- Report CV per novelty class (C1/C2/C3) plus overall, never overall alone.

## Workflow
1. Author in VS Code; use Git only for local version history and repo state, not for runtime setup in notebooks.
2. Shared code lives in `src/casmi/` and is changed only there. Every notebook carries a generated copy of it in
   **cell 00**: after any change to `src/casmi/`, run `python -m casmi.stamp <notebooks>` and commit the
   re-stamped notebooks in the same PR (rules.md §1.3b). The precheck fails a missing or stale cell 00.
   **Stamp every NEW notebook `--minimal`** so cell 00 carries only the modules it imports, not all
   of `src/casmi/` (decided 2026-10-25). Notebooks written before that keep the whole-package copy
   and are not converted; a re-stamp without the flag keeps a notebook in its current mode.
   `src/casmi/README.md` is the generated module inventory — read it to see what else is available,
   add the import, and re-stamp.
3. Open the notebook in Colab or Kaggle and run it. Nothing to sync: code comes from cell 00, data and outputs
   stay on Drive (Colab) or attached Datasets / `/kaggle/working` (Kaggle).
4. Download the executed notebook into `executed_experiments/` for review and archiving once the run is complete.
5. GitHub is version control only; notebooks do not clone, pull, or authenticate to GitHub during execution.

## Commands
- Tests: `pytest tests/ -q`
- Metric sanity check: `python -m casmi.metric --self-test`

## End-of-session ritual
Before ending any working session: update `PROJECT_STATE.md` (status, experiment log,
decisions, next actions) and commit it.
