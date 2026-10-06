# CASMI 2026 — Molecule ID from Mass Spectra

Kaggle: enveda-CASMI26-molecule-id-mass-spectra · Metric: MRR@25 (InChIKey14) · Deadline: 2026-12-14

## Start here
1. `PROJECT_STATE.md` — current state, decisions, experiment history (read first, update last).
2. `CLAUDE.md` — always-on rules for Claude Code.
3. `.claude/skills/` — notebook-authoring + kaggle-submission rulebooks (auto-loaded by Claude Code).

## One-time setup
```bash
git init && git add -A && git commit -m "exp_000: scaffold"
git remote add origin <your-github-url> && git push -u origin main
```
VS Code: install the "Claude Code" extension (Anthropic), sign in, open this folder, run `/init`.

## Each Colab session (first cell of every notebook does this)
- Mount Drive → add `/content/drive/MyDrive/casmi26/src` to `sys.path` → `pip install rdkit==2026.03.3` (no GitHub clone in notebooks; see rules.md §1)
- Kaggle API token (`KGAT_...`) lives in Colab Secrets as `KAGGLE_API_TOKEN` (never in the repo).

## Layout
```
src/casmi/        logic (metric, submission, paths — notebooks stay thin)
notebooks/        exp_NNN_slug.ipynb (from templates/exp_template.ipynb)
experiments/      experiments.csv — one row per experiment
configs/          one yaml per experiment
.claude/skills/   rules Claude Code follows when writing notebooks/submissions
```
