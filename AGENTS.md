# AGENTS.md

This workspace is the CASMI 2026 Kaggle project for molecule identification from mass spectra.

## Start here
- Read [PROJECT_STATE.md](PROJECT_STATE.md) first in every session; it is the live project ledger.
- Follow [CLAUDE.md](CLAUDE.md) and [rules.md](rules.md) for the binding operating rules.
- Use [README.md](README.md) for repo-level setup and orientation.
- Check [ideas.md](ideas.md) and [scored_notebooks.md](scored_notebooks.md) before starting or closing a task.

## Core constraints
- **NO MERGES by agents.** Claude and any other AI agent only push to a branch and open or update a pull request. Never merge a PR, push directly to `main`, or enable auto-merge, even when asked to "push to GitHub". J reviews and merges every PR (decided 2026-10-10).
- **NO COMPETITOR WEIGHTS.** Never use weights, checkpoints, embeddings, precomputed predictions or candidate lists from other competitors' notebooks, Datasets or repos. Their code is read for ideas only; we reimplement and train our own (rules.md §0.7, §9.6; decided 2026-10-11).
- RDKit is pinned to 2026.03.3 everywhere.
- Competition notebooks run with internet disabled and within the Kaggle runtime budget; submission assets must come from attached Kaggle datasets.
- All predictions are per molecule, aggregated across that molecule's spectra, then deduped by InChIKey14 with 25 slots filled.
- External datasets/models are only allowed if they are commercially usable and redistributable; NIST is banned.
- No secrets or credentials should be committed to the repo.

## Project layout
- [src/casmi](src/casmi) contains reusable logic and helpers.
- [notebooks](notebooks) holds experiment notebooks; they are the required execution record.
- [configs](configs) contains one config per experiment.
- [experiments/experiments.csv](experiments/experiments.csv) records experiment metadata.
- [docs](docs) contains setup and supporting documentation.

## Required workflow
- Treat notebooks as the primary deliverable for experiments and submission work.
- Keep logic in [src/casmi](src/casmi) and keep notebooks thin orchestration layers.
- Every notebook should follow the project notebook conventions: hypothesis header first, CONFIG block, setup block, progress prints, and a final logging/archive cell.
- New output artifacts must use `expNNN_<description>.<extension>` filenames, even inside experiment-specific directories or bundles (rules.md §1c). Existing notebooks/artifacts stay unchanged. Document technical exceptions such as Kaggle's `submission.csv`; shared repository ledgers keep their canonical names.
- End-of-session work should update [PROJECT_STATE.md](PROJECT_STATE.md), then commit the repo state.

## Common validation commands
- `pytest tests/ -q`
- `python -m casmi.metric --self-test`

## Important references
- [rules.md](rules.md) — non-negotiable working rules for notebooks, end-of-run archival, and eligibility checks.
- [CLAUDE.md](CLAUDE.md) — repo-specific guidance and submission conventions.
- [docs/SETUP.md](docs/SETUP.md) — local environment and project setup details.
- [docs/DATA.md](docs/DATA.md) — the verified parquet schemas and data gotchas; authoritative over the competition doc.
- [docs/ENV.md](docs/ENV.md) — verified runtime versions, pins, and third-party library quirks (read before importing a third-party API).

## Guidance for AI agents
- Prefer small, targeted edits that preserve the project’s notebook-first workflow.
- Do not add internet downloads to any Kaggle submission path.
- Before using any external asset, verify its license and record it in [PROJECT_STATE.md](PROJECT_STATE.md) if it is allowed.
- If a notebook or submission would break the competition rules, stop and call out the conflict instead of silently proceeding.
