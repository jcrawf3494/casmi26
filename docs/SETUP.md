# SETUP.md — CASMI 2026: Zero to First Submission, Step by Step
> Follow in order. Estimated total: ~1.5–2 hours of setup, then exp_001 and exp_002 runs.
> `<you>` = your GitHub username. Nothing here requires encryption — secrets stay in
> Colab Secrets / Kaggle settings, never in the repo (rules.md §0.5).

## Part A — Assemble the repo locally (10 min)
1. Unzip `casmi26_complete.zip` somewhere permanent (e.g., `~/projects/casmi26`).
2. Confirm the layout:
   ```
   casmi26/
   ├── CLAUDE.md  rules.md  ideas.md  scored_notebooks.md  resources_index.md  PROJECT_STATE.md
   ├── .claude/skills/{notebook-authoring, kaggle-submission, notebook-review, notebook-precheck}/
   ├── src/casmi/{metric.py, submission.py, paths.py}
   ├── notebooks/{exp_001_eda.ipynb, exp_002_layerA_submission.ipynb, templates/exp_template.ipynb}
   ├── experiments/experiments.csv · configs/ · docs/{SETUP,DATA,ENV}.md · README.md · pyproject.toml · .gitignore
   ```
3. Open `notebooks/exp_001_eda.ipynb` and `exp_002_layerA_submission.ipynb`; in each
   setup cell replace `https://github.com/<you>/casmi26.git` with your real repo URL
   (created in Part B). Same placeholder exists in `notebooks/templates/exp_template.ipynb`.

## Part B — Version control (10 min)
4. Create an empty GitHub repo named `casmi26` (private is fine; if private, you'll use a
   fine-grained Personal Access Token for Colab cloning — store it ONLY in Colab Secrets).
5. In the local folder:
   ```bash
   git init
   git add -A
   git commit -m "exp_000: scaffold, rules, ledgers, skills, first two notebooks"
   git branch -M main
   git remote add origin https://github.com/<you>/casmi26.git
   git push -u origin main
   ```
6. Conventions from here on (rules.md §8.5, §7.4): commit as `exp_NNN: <what changed>`,
   tag every Kaggle submission `sub-MMDD-N`, commit `PROJECT_STATE.md` + `ideas.md` at
   the end of every session.

## Part C — VS Code + Claude Code (10 min)
7. Open the folder in VS Code (1.94.0+). Extensions view (Ctrl/Cmd+Shift+X) → search
   "Claude Code" (publisher: Anthropic) → Install → sign in with your Claude account.
8. In the Claude Code panel run `/init` — it analyzes the repo and merges its findings
   into CLAUDE.md. Keep the "All work follows rules.md" line near the top.
9. Sanity test the skills: ask Claude Code to "precheck notebooks/exp_001_eda.ipynb".
   It should invoke the `notebook-precheck` skill and report READY TO RUN. The four
   project skills live in `.claude/skills/` and travel with the repo.

## Part D — Google Drive layout (5 min)
10. In MyDrive create:
    ```
    MyDrive/casmi26/
    ├── data/competition/      <- train.parquet, test.parquet, sample_submission.csv
    ├── ckpts/                 <- per-experiment artifacts (exp_001/, exp_002/, ...)
    ├── executed_experiments/  <- frozen run copies + results.md (rules.md §3)
    ├── candidates/            <- COCONUT/PubChem mass-indexed parquets (later)
    └── resources/             <- paper PDFs (resources_index.md downloader fills this)
    ```
    These paths match `src/casmi/paths.py` — don't rename them.

## Part E — Kaggle account plumbing (10 min)
11. On Kaggle: open the competition page → **Join Competition** → accept rules
    (entry deadline Dec 7; do this now, not later).
12. Kaggle → Settings → API → **Create New API Token** → copy the generated token (a
    string beginning `KGAT_…`). This is the current method; the older `kaggle.json`
    username/key file is now labelled "Legacy API Credentials" — don't use it.
13. In Colab: the 🔑 Secrets sidebar → add a secret named exactly **`KAGGLE_API_TOKEN`**
    with the `KGAT_…` string as its value, and toggle notebook access on. (It's a
    credential — it lives only in Colab Secrets, never in the repo. Nothing to add to
    `.gitignore`: there's no file anymore, just the secret.)

## Part F — First Colab session: data download + metric self-test (20 min)
14. New Colab notebook (CPU is fine), run. Set the env var from the secret BEFORE any
    `import kaggle` — the Kaggle client auto-authenticates on import and then clears the
    variable, so set it first and don't call `authenticate()` yourself:
    ```python
    from google.colab import drive, userdata
    import os
    drive.mount('/content/drive')
    os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')  # the KGAT_... token
    dest = '/content/drive/MyDrive/casmi26/data/competition'
    os.makedirs(dest, exist_ok=True)
    !pip -q install kaggle
    !kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p "$dest"
    !cd "$dest" && unzip -o '*.zip' && rm -f *.zip && ls -la
    print('ran data download cell')
    ```
    (If `kaggle competitions download` ever misbehaves after import quirks, the modern
    alternative is `import kagglehub; kagglehub.competition_download(...)`, which reads
    the same `KAGGLE_API_TOKEN` secret directly.)
15. Metric self-test (non-negotiable before anything else — this validates the
    measuring instrument, rules.md §0.3):
    ```python
    !git clone https://github.com/<you>/casmi26.git /content/casmi26
    %cd /content/casmi26
    !pip -q install -e . 'rdkit==2026.03.3'
    !python -m casmi.metric --self-test   # expect: "metric self-test OK"
    ```
16. Also submit `sample_submission.csv` unchanged on the Kaggle site once — submission
    #1 of the day, proves the account/entry mechanics work.

## Part G — claude.ai side (optional but recommended, 5 min)
17. Create a Claude Project "CASMI 2026"; add `PROJECT_STATE.md`, `rules.md`, `ideas.md`
    to project knowledge. Update `PROJECT_STATE.md` there after each session.
18. Save the `notebook-precheck` and `notebook-review` .skill files via their Save-skill
    cards, so uploading a notebook in any chat triggers the right skill.

## Part H — Run the first two experiments (the actual work)
19. **exp_001 (EDA)** — open `notebooks/exp_001_eda.ipynb` in Colab, runtime **CPU +
    High-RAM**. Precheck it (Part C step 9 or upload to claude.ai), then Run All.
    ~30–60 min. Afterwards: fill the Verdict line, File→Save, copy the executed .ipynb
    into `MyDrive/casmi26/executed_experiments/exp_001/`, update `ideas.md`
    (idea_005/015/016 Why lines) and `PROJECT_STATE.md`, commit.
    Feed its two outputs forward: the |ppm| p99 → exp_002's `ppm_window`; the
    instrument-gap medians → idea_015 priority.
20. **exp_002 (Layer A baseline + submission)** — CPU + High-RAM. Precheck → Run All
    (~45–90 min). It produces a C1-proxy CV on np-examples, a predicted-LB grid, and a
    validated `submission.csv`. Before submitting (kaggle-submission skill): add the
    scored_notebooks.md row (the final cell prints it pre-filled), tag `sub-MMDD-2`,
    then upload `submission.csv` — submission #2. The returning LB score is the
    idea_002 Class-1 probe: LB ÷ CV ≈ the Class-1 fraction of the hidden test.
21. **Kaggle rerun packaging** (same week): push the repo, upload it as a Kaggle Dataset
    `casmi26-repo`, and re-run exp_002 as a Kaggle notebook with internet OFF (its setup
    cell auto-detects Kaggle). This is the offline dry-run rules.md §7.3 requires.
22. End-of-session ritual every time (rules.md §8.5): sweep new ideas into `ideas.md`,
    update `PROJECT_STATE.md`, commit.

## Daily loop from here
precheck → run → review (notebook-review on the executed copy) → ledgers
(results.md / experiments.csv / ideas.md / scored_notebooks.md) → commit → next idea.