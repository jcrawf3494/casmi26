# rules.md — CASMI 2026 Working Rules
> Binding rules for all work in this project. If a request conflicts with these rules,
> flag the conflict — do not silently break them. Referenced by CLAUDE.md and the
> notebook-authoring skill. "MUST" means no exceptions.

---

## Scoped authorization — 2026-11-08

For exp_072–080, J has explicitly authorized eligible public notebook/model/candidate reuse. This overrides §0.7 and the corresponding own-artifacts-only submission instruction for this workflow. It does not waive exact asset eligibility, no-NIST provenance, or no-agent-merges. The supplied already-executed foreign source is retained verbatim (including its existing checks) as an attributed reference; new project artifact code follows §0.9. See docs/CONVERSATION_DECISIONS_2026-11-08.md.

J explicitly extends this scoped reuse and the recorded v9 working assumption to the requested baseline diagnostics exp_081–086 (2026-11-09). The original attributed source/checks remain preserved; diagnostic adaptations and upstream exposure are recorded. No new external dataset/model is introduced.

## 0. Non-negotiables (read every session)
1. **Everything produced is a notebook.** Every experiment, EDA, training run, data-prep
   job, and submission builder MUST be delivered as an `.ipynb`. Standalone `.py` scripts
   are not acceptable deliverables. Reusable helpers may live in `src/casmi/`, but every
   RUN happens through a notebook so there is always an executed record.
2. **Every dataset, model, or tool used MUST be eligible:** publicly available, equally
   accessible to all participants, and licensed so that **derivatives — model weights
   included — may be redistributed**. **That, not commercial use of the upstream dataset,
   is the operative test**, and this clause was corrected to say so on 2026-10-18: it
   previously demanded commercial use and contradicted §5.2, which the host rulings settled
   in the other direction. The reconciliation is that the organizers require the *winning
   solution* to be licensable commercially; a dataset carrying a noncommercial provision
   does not prohibit that, so long as the derivative weights may be redistributed. **A
   noncommercial licence is therefore not a disqualifier on its own.**
   **NIST is banned**, tested on the **gradient path** to the weights: a model is barred when
   NIST-derived data trained it, not merely because a distribution bundle contains a
   NIST-derived file. One grandfathered exception, host-granted: GNPS-NIST14-MATCHES
   (745832). §5.4 is the full statement; this is the summary. No asset is touched before it
   passes the eligibility check in §5.
3. RDKit is pinned at **2026.03.3** everywhere (matches the competition metric).
4. Kaggle submission notebooks assume **no internet and ≤9h runtime**, and run **only on
   Kaggle** — no Colab branch, no Drive mount; every input comes from an attached Dataset
   (see §1.3). Every notebook runs on exactly one platform and checks it with the §1.3a runtime guard.
5. No secrets in the repo, ever (the Kaggle `KAGGLE_API_TOKEN` and any tokens → Colab Secrets only, plus the `KAGGLE_API_TOKEN` GitHub Actions secret that publishes `casmi26-code`, §1.3b; Actions secrets are encrypted and never in the repo).
6. **NO MERGES by agents.** Claude and any other AI agent only push to a branch and open or update a pull request. Never merge a PR, push directly to `main`, or enable auto-merge, even when asked to "push to GitHub". J reviews and merges every PR (decided 2026-10-10).
7. **NO COMPETITOR WEIGHTS.** Never use model weights, checkpoints, embeddings, precomputed predictions, candidate lists or other trained artifacts from other competitors' Kaggle notebooks, Datasets, discussion posts or repos, even when their license would allow it. Competitors' code is read for ideas only: anything we adopt enters as an `ideas.md` entry (source cited) and is reimplemented and trained by us (§9.6). Applies to every thread and agent (decided 2026-10-11 by J).
8. **TWO PATHS, KEPT APART** (decided 2026-10-18 by J). The external-data hold is lifted as a
   *second* path. **Path A** uses competition data only and is pushed as far as it goes; **path B**
   may use registered external assets (§5, PROJECT_STATE §7). Every new or newly versioned notebook
   sets `CONFIG['external_data']` (`False` = path A, `True` = path B) and lists what it reads in
   `CONFIG['external_assets']`, and its setup cell calls `casmi.external_pool.check_external_policy`
   (passing `kaggle_attached()` on Kaggle). A path-A run refuses any external asset or foreign Kaggle
   input, so its result is provably competition-only; a path-B run refuses any asset missing from
   `REGISTERED_ASSETS`. Path-A outputs never feed a path-B artifact and vice versa unless the consuming
   notebook is path B. Plan: `docs/TWO_PATH_PLAN_2026-10-18.md`.
9. **NO HASHING, DIGESTS, CHECKSUMS OR ENCRYPTION OF OUR OWN FILES AND RUNS**
   (decided 2026-10-25 by J). No agent adds hashing, content digesting, checksumming,
   fingerprinting or encryption of data files, model files, run directories, artifacts or
   notebook outputs. Concretely banned: `hashlib` over any file we read or write, SHA/MD5
   "content identity" or "input identity" records, run directories named by a content digest,
   assertions that an upstream run's digests still match, and `print('hashing', ...)` passes
   over inputs. **Instead:** name a run directory `ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>`,
   record input **paths** in `run_identity.json`, and verify an upstream run by its path —
   plus size and mtime if a check is genuinely wanted. **This is not open to re-argument on
   reproducibility, provenance or run-identity grounds:** if an agent believes a run cannot be
   identified without a digest, it says so in the thread and stops, and J decides. Already
   executed notebooks are left exactly as they are — this rule does not trigger a re-stamp or a
   `_vN` bump of anything that has already run (same treatment as §0.4 and the 2026-10-13
   author decision).
   **Three carve-outs, because the competition and §1.3b define them, and nothing else:**
   (a) `InChIKey14` in `casmi.metric` — the competition metric is scored on it;
   (b) Morgan / count fingerprints in the rankers — model features, not integrity checks;
   (c) the two **code-version stamps**: the 12-character version `casmi.stamp` writes into cell 00,
   whose removal would break the §1.3b staleness check the precheck depends on, and
   `external_pool.key_fingerprint`, which stamps the metric function's source plus the RDKit version
   into `canonical_keys.meta.json` and every `ranker_meta.json` already on Drive and in the Kaggle
   Datasets. None of the three reads a data file's contents for provenance, which is what this rule
   is about: (a) and (b) are chemistry, (c) stamps our own source code.
   **Enforced automatically, not by review** (added 2026-11-01 after exp_042 wrote
   `ckpts/exp_042/v1/7f289755124310a3ed44` and printed four `hashing input` lines eight days
   after this rule was decided — J: "just make sure it is a rule. THAT IS FOLLOWED"):
   `tests/test_no_hashing_rule.py` fails `pytest tests/ -q` if any `src/casmi/` module imports a
   hash module, calls a digest function, or names a run directory from a digest, and it asserts
   that the only modules importing one are the two carve-out (c) stamps; `notebook-precheck`
   raises the same thing as an ERROR on the notebook about to be run, so a notebook with it is
   not run. Both skip cell 00, which carries the carve-outs, and neither fires on a comment or a
   docstring that describes the rule. A run directory is `<YYYYMMDD-HHMM>`: `casmi.next72.make_run`
   and `casmi.experiment_validation.prepare_run` both produce one, and neither hashes an input.

---

## 1. Notebook structure (every .ipynb, no exceptions)
1. **Cell 1 — Hypothesis header (markdown), MUST be first.** It states:
   - `exp_id`, date, author
   - **Author is always `J`.** Every notebook in this repo is J's work; an agent that writes
     or edits one is a tool J used, not the author. Never put `Claude`, `OpenAI`,
     `Claude (for J review)` or any model or agent name in the Author field, in a header
     byline, or in a `results.md` author line (decided 2026-10-13 at J's instruction).
     Agent authorship is recorded where it belongs: the commit trailer and the PR.
   - **Hypothesis: why are we running this notebook** — one or two sentences stating what
     we expect to happen and what decision the result will drive. A notebook without a
     hypothesis does not get written.
   - Inputs (datasets + upstream exp_ids), expected outputs
   - Idea link: which `idea_NNN` from `ideas.md` this notebook executes (§3b)
   - **Runtime plan (required): how this notebook should be run.** Hardware tier
     (CPU / T4 / L4 / A100, + High-RAM if memory-bound), a **time estimate for every
     viable tier** (§1b.2 — rough is fine), and **Good / Better / Best** options per
     §1b with a stated recommendation. Example:
     `Est: CPU infeasible · T4 ~8h · L4 ~3.5h · A100 ~1.5h (±50%)`
     `Good: T4 ~2h (top-64 peaks subset — trades peak detail) · Better: L4 ~3.5h (full data) · Best: A100 ~1.5h (full data, large batch) — recommend A100: 8h on T4 risks a session timeout (§4)`
   - **Dataset eligibility line:** list every dataset/model this notebook touches and its
     license status from the licensing register (§5). Example:
     `Data: train.parquet (competition, OK) · COCONUT v2026.1 (open, verified 10-02) · DreaMS weights (PENDING — do not run until verified)`
   - An empty `Verdict:` line, filled in after execution.
2. **Cell 2 — CONFIG.** One `CONFIG` dict with every tunable; `SEED=42` set for
   `random`/`numpy`/`torch` (+ cudnn deterministic). No magic numbers elsewhere.
3. **Cell 3 — Setup.** Mount Drive (data and outputs), verify the `casmi` import (the code
   itself comes from the cell 00 loader, §1.3b), install the pinned third-party dependencies (`rdkit==2026.03.3`), and print the
   runtime environment. No notebook should clone or pull from GitHub or read a
   token-based auth flow; Git/GitHub remains local VS Code version control only.
   - **Submission notebooks are the exception: they run ONLY on Kaggle** — offline,
     inputs from attached Datasets only (§0.4). They MUST NOT import `google.colab` or
     mount Drive. `casmi` comes from the attached `casmi26-code` Dataset via the cell 00 loader (§1.3b), and they
     assert `casmi.paths.ENV == 'kaggle'`.
   - Platform detection follows §1.3a, and nothing else.
3a. **Runtime contract — every notebook runs on exactly ONE platform.** (Added 2026-10-09 after
   the "which platform am I on" check flipped twice and broke a run each time: exp_006 on Kaggle,
   exp_009 on Colab.)
   1. **Declare it.** `CONFIG['runs_on']` is `'colab'` or `'kaggle'`, and the header's Runtime
      plan has a matching `Runs on:` line. A notebook never branches on platform; if work needs
      both, it is two notebooks.
   2. **Verify it with the two platform-unique markers only.** Cell 02 opens with the runtime
      guard from docs/ENV.md "Runtime contract", copied verbatim:
      Colab = the file `/var/colab/hostname` · Kaggle = the env var `KAGGLE_KERNEL_RUN_TYPE`.
      **Never** use `/kaggle/input`, `/kaggle/working`, `/content` or `import google.colab` as a
      platform signal: Colab mounts Kaggle datasets at `/kaggle/input`, and the Kaggle image
      ships `google.colab`. Import `google.colab` only after the guard has passed.
   3. **`casmi.paths` uses the same two markers**, and cell 02 asserts
      `paths.ENV == CONFIG['runs_on']` right after importing it, so a wrong or out-of-date `paths.py`
      stops the run instead of silently using the wrong paths.
   4. **Kaggle paths are found by search, never hardcoded** (glob under `/kaggle/input`, as in
      docs/ENV.md). Searching `/kaggle/input` for a Dataset is fine; using it to decide the
      platform is not.
   5. **The precheck enforces 1–3** (`notebook-precheck`, pass 5). A notebook with any of those
      ERRORs is not run.
   6. **One place to change it.** The guard's text lives in docs/ENV.md and the template. Any
      change to it updates docs/ENV.md, `src/casmi/paths.py`, the template and the precheck in
      the same commit.
3b. **Code comes from the `casmi26-code` Dataset — cell 00 is a short loader.** (Revised
   2026-11-04, J: the embedded copy had reached ~220 KB even `--minimal` and ~690 KB whole-package,
   and Colab froze rendering it. History: 2026-10-10 retired a Drive `src/` copy that went stale
   (exp_009) and a `casmi26-repo` Dataset that needed a manual re-upload after every change; this
   design keeps both of those fixed — publishing is automatic and every version is immutable.)
   1. `src/casmi/` in GitHub is the only place shared code is edited and tested.
   2. **Publishing is automatic.** When a PR that touches `src/casmi/` is merged to main, the
      GitHub Action `.github/workflows/publish-code.yml` runs `python tools/casmi_code.py publish`:
      it packs the package into `casmi.zip` (+ `code_info.json`: commit, build time, modules) and
      publishes a new version of the **private** Kaggle Dataset `<owner>/casmi26-code`. It needs
      one repository secret, `KAGGLE_API_TOKEN` (the KGAT token; GitHub Actions secrets are
      encrypted and never in the repo). Nobody uploads code by hand. If the Action is unavailable,
      `KAGGLE_API_TOKEN=... python tools/casmi_code.py publish` from a checkout of main does the same.
   3. **Cell 00 is GENERATED by `python tools/casmi_code.py cell <notebook>`** — ~50 lines, no code
      copy. Never edit it by hand; re-run the command after adding or removing a `casmi` import.
      It is platform-specific (§1.3a), chosen from `CONFIG['runs_on']`:
      - **Colab:** downloads `casmi26-code` with the `KAGGLE_API_TOKEN` Colab Secret —
        `CASMI_CODE_VERSION = None` takes the latest version, an int pins one (to re-run an old
        experiment on its own code). Nothing to attach or upload.
      - **Kaggle:** internet stays off. `CASMI_ATTACH` lists every Dataset the notebook needs,
        `casmi26-code` first; the cell stops and names any that are not attached.
      Both extract the package to local disk, put it on `sys.path`, check that every module in
      `CASMI_MODULES` (the notebook's own `casmi` imports) is in that version, and leave
      `CASMI_CODE_INFO` (version, commit, build time).
   4. **Every Kaggle notebook's header carries an `Attach on Kaggle:` line** naming the same
      Datasets as `CASMI_ATTACH`, so J knows what to attach before pressing Run. Colab notebooks
      write `Attach on Kaggle: none`.
   5. **Record which code ran.** The LOG & PERSIST cell writes `CASMI_CODE_INFO` to
      `code_version.json` in the run folder and its version + commit into `results.md`.
   6. **Code and notebook ship in the same PR.** A notebook that needs new code runs once that PR
      is merged and the Action has published (~1 min); cell 00 names any module it cannot find.
   7. The precheck runs `tools/casmi_code.py check`: no loader, a loader that is not the first code
      cell, a loader for the wrong platform, an import `CASMI_MODULES` does not list, a listed
      module missing from `src/casmi/`, and on Kaggle a missing `casmi26-code` or a header
      `Attach on Kaggle:` line that differs from `CASMI_ATTACH` are ERRORs.
   8. **Old notebooks keep their embedded cell 00 and are FROZEN** (J, 2026-11-04: only new notebooks use the
      loader). `casmi.stamp` stays only so those still pass the precheck; nothing new is stamped,
      and a code change no longer re-stamps anything. Do not convert old notebooks. Frozen means
      they run the code they carry: the precheck judges cell 00 only against itself (a hand edit,
      or an import cell 00 does not carry), never against today's `src/casmi/`.
   9. No hashing (§0.9): the version is Kaggle's own version integer; commit and build time are
      recorded as references.
3c. **Kaggle API authentication — KGAT access token only, never kaggle.json.** (Added 2026-10-21
   after exp_011's Dataset upload failed with 401 Unauthorized: cell 06 passed the KGAT token as a
   legacy `KAGGLE_KEY` and wrote a `kaggle.json`, so the client sent username:key Basic auth, which
   Kaggle rejects for a KGAT token.)
   1. Any notebook that calls the Kaggle API or CLI (Dataset create/version, competition download,
      submit) reads the `KAGGLE_API_TOKEN` Colab Secret (the `KGAT_…` token, docs/SETUP.md Part E)
      and sets `os.environ['KAGGLE_API_TOKEN']` to it **before** `import kaggle` or
      `KaggleApi()`. The client then uses Bearer auth.
   2. Never set `KAGGLE_USERNAME` / `KAGGLE_KEY`, never write `~/.kaggle/kaggle.json`, never ask for
      a `KAGGLE_USERNAME` secret. The owner name comes from the token:
      `api.get_config_value('username')` after `api.authenticate()`.
   3. Create vs. new version is decided by an existence check (`api.dataset_list(mine=True, ...)`),
      not by catching every exception from `dataset_create_new`: a blanket `except` hides a 401.
   4. The canonical cell is in docs/ENV.md "Kaggle API authentication". The precheck flags
      `kaggle.json`, `KAGGLE_KEY` and `KAGGLE_USERNAME` in a notebook's own code as ERROR.
   5. Submission notebooks never call the Kaggle API (internet is off); this rule is for Colab
      build and download notebooks.
3d. **Every new Colab notebook mounts Drive FIRST — before anything else runs.** (J, 2026-11-04:
   "that way I can get it done and look away without risking it not going.") Every prompt that
   needs J — the Drive authorisation and the Colab Secrets access grant — happens in the first
   seconds of Run All, so nothing later stalls waiting on a click after J has walked away.
   1. The generated loader cell 00 (§1.3b) is the first code cell, and its first actions are the
      platform assert, `drive.mount('/content/drive')`, then the `KAGGLE_API_TOKEN` secret read.
      No install, download, import of heavy libraries or data read comes before them.
   2. No later cell may open a NEW interactive prompt (another `drive.mount` with a different
      path, `input()`, an OAuth flow, a new `userdata.get` for a secret not read in cell 00). A
      re-mount of the same path in the setup cell is fine — it is a no-op.
   3. **Exemption only for a technical reason**, stated in the header's Runtime plan: Kaggle
      notebooks (no Drive exists; offline submissions), and a Colab notebook that genuinely cannot
      mount (say why). Convenience is not a reason.
   4. Applies to notebooks created from 2026-11-04 on. **Already-made and already-run notebooks are
      not changed** (J, 2026-11-04). `tools/casmi_code.py check` enforces 1 on loader notebooks.
4. **Body cells** — thin orchestration; functions >15 lines move to `src/casmi/`.
5. Every cell must have an output even it if is just "cell 15 ran" . 
6. If it is running an epoch or training or things that take time it needs to have a tdqm bar. For training loops no less than per 5 and no more than per 20 to where it updates. 
7. **Final cell — Log & archive.** Runs the end-of-experiment protocol in §3
   (results.md + executed copy). The notebook does NOT write `experiments/experiments.csv` —
   that row is added when the executed notebook is reviewed (§3.4).
8. **Version on every update.** When an existing notebook is changed (bug fix, tier change,
   added cells — anything beyond a typo), bump its filename to the next `_vN`
   (`exp_NNN_slug.ipynb` → `exp_NNN_slug_v2.ipynb` → `_v3` …; same `exp_NNN` and slug — the
   version tracks revisions, not a new experiment) AND add a one-line entry to a `## Changelog`
   block in the header cell, newest first, saying what changed. Rename the file (git mv); don't
   leave the old name behind. This is separate from the timestamped executed-copy archive (§3.3).
   See the `notebook-authoring` skill for the detail.

## 1b. Hardware selection — balance time and accuracy
1. **Accuracy first, economy second.** Never shrink the data, model, or batch size just to
   avoid a bigger GPU when the experiment's conclusion depends on full scale. If accurate
   results need an A100, use the A100. Subject to that, always pick the **cheapest tier
   that produces a decision-grade result** — do not use A100 unnecessarily.
2. **Per-tier time estimates are MANDATORY.** Every runtime plan estimates wall time on
   EACH viable tier — at minimum T4, L4, and A100, plus CPU/High-RAM when relevant — so
   the move-up/move-down decision is visible at a glance:
   `T4 ~8h · L4 ~3.5h · A100 ~1.5h → recommend A100`.
   Estimates are for orientation, NOT precision: order-of-magnitude / ±50% is fine, and
   a rough number beats no number — never omit a tier because the estimate is uncertain,
   just mark the uncertainty. If a tier cannot run the job at all (OOM, guaranteed >9h),
   write `infeasible (reason)` instead of a number.
3. **How to estimate.** Time a small slice first — ~1–2% of the data or ~50 training
   steps — on whatever GPU is at hand, extrapolate linearly, then convert across tiers
   with the multipliers in 1b.4. Print the micro-benchmark result in the notebook so the
   extrapolation is auditable.
4. **Rough conversion multipliers** (rules of thumb, not promises — replace with our own
   measured ratios as actuals accumulate in results.md):
   - **CPU** — 10–50× slower than T4 for tensor work; competitive only for I/O-bound or
     RAM-bound jobs (parquet crunching, index building).
   - **T4** (16 GB) — baseline, 1×.
   - **L4** (24 GB) — ~1.5–2.5× T4; the extra memory often also allows ~2× batch size.
   - **A100** (40 GB) — ~4–8× T4 for training (large batches, TF32/AMP), ~3–5× T4 for
     inference/similarity sweeps.
   - **High-RAM** — changes the memory ceiling, not the speed; pair with the cheapest
     compute that fits (e.g., CPU High-RAM for building the PubChem mass index).
5. **Good / Better / Best definitions** (used in every notebook header):
   - **Good** — cheapest configuration that still yields a result we can act on. May
     subsample or truncate, but MUST state exactly what is traded away. If the trade
     could change the conclusion, Good is not allowed for this experiment — say so.
   - **Better** — full-fidelity result on a mid tier; slower but nothing traded.
   - **Best** — full fidelity at maximum speed/scale (largest batches, full data).
6. **Default ladder** (start low, justify each step up):
   - **CPU** — file ops, metric checks, submission validation, light EDA.
   - **CPU + High-RAM** — memory-bound, compute-light jobs: loading the full 2.5M-spectra
     parquet, building the COCONUT/PubChem mass-indexed candidate DB.
   - **T4** — EDA on samples, matchms similarity on subsets, small-model inference.
   - **L4** — full-data similarity sweeps, medium training runs, batch inference.
   - **A100** — encoder/generative training on the full training set, large-batch
     contrastive learning, and any job estimated >6h on a lesser GPU.
7. **Crash-safety counts as a reason (§4).** Long runs on weak GPUs are the most likely
   to hit a timeout and lose work. The per-tier estimates make this decision explicit:
   if T4 reads ~8h and A100 reads ~2h, say exactly that and recommend the move up — a
   shorter run is also a safer run, and 8h on a free-tier GPU is a coin-flip.
8. **Close the loop.** The final cell prints the tier actually used and the real elapsed
   time; results.md records estimate vs actual for that tier. When actuals diverge from
   the 1b.4 multipliers by more than ~2×, update our own measured ratios in
   PROJECT_STATE.md so every future estimate gets sharper.

## 1c. Output artifact names — experiment prefix (J, 2026-11-15)
1. **New experiment output filenames MUST identify the producing experiment.** Use
   `expNNN_<description>.<extension>`, with at least three zero-padded digits and the
   experiment number from CONFIG (`exp_088` → `exp088`). Examples:
   `exp088_baseline_audit_evidence.zip`, `exp089_candidate_scores.parquet`,
   `exp115_metrics.json`, `exp115_results.md`, `exp115_pipeline.log`,
   `exp115_execution_receipt.json`, and `exp115_best.pt`. Revision/timestamp suffixes
   may follow the description when needed.
2. **Applies to every saved experiment artifact**, including reports, tables, metrics,
   configuration/provenance records, logs, checkpoints, predictions, exports, downloadable
   bundles and project-controlled files inside those bundles. An experiment-named parent
   directory does not replace the filename prefix. Keep the existing
   `ckpts/exp_NNN/<revision>/<timestamp>` run-directory convention. Source and archived
   notebooks retain their established `exp_NNN_...ipynb` naming, which already identifies
   the experiment.
3. **Forward only.** Applies to newly authored experiments and newly designed output
   artifacts from this decision onward. Do not rename existing artifacts, revise already-made
   notebooks, migrate old runs, or break their readers just to adopt this rule. When adding
   a new producer/consumer pair, use the same prefixed filename in both; headers, CONFIG,
   runbooks and printed download instructions must agree. New callers of shared helpers
   must arrange prefixed outputs rather than silently inherit generic output defaults.
4. **Technical exceptions are allowed and must be documented.** A name required by Kaggle
   or another consuming tool/format can stay fixed, for example `submission.csv` or required
   model-package metadata. Record the exact filename, consumer and reason in the notebook
   header or output manifest/runbook. Use an experiment-prefixed export/bundle or directory
   around such files where the interface permits it. Convenience alone is not an exception.
   Unmodified upstream input files keep their original names and provenance.
5. **Shared repository records keep their canonical names:** `PROJECT_STATE.md`,
   `ideas.md`, `scored_notebooks.md`, `experiments/experiments.csv`, and the root `results.md`
   index span many experiments. Older generic output examples elsewhere in these rules or
   templates (`metrics.json`, per-experiment `results.md`, etc.) must be interpreted with
   the prefix above for new outputs, unless a documented technical exception applies.

## 2. Every cell MUST produce output
1. Every code cell ends with a visible output. If a cell has nothing meaningful to show,
   its last line is still a print, minimum: `print("ran cell 07")`.
2. Preferred convention — start each code cell with a numbered banner and end with a
   completion print including elapsed time:
   ```python
   # [cell 07] build candidate index
   ...
   print(f"[cell 07 done] {time.time()-_t0:.1f}s · {len(df):,} rows")
   ```
3. Why this is a rule: the executed notebook is the experiment's audit trail. A cell with
   no output is indistinguishable from a cell that never ran. Long loops MUST print
   progress (tqdm or a heartbeat print every N iterations) so a crashed run shows exactly
   how far it got.
4. Never clear outputs before archiving. The archived copy (§3) keeps all outputs.

## 3. End-of-experiment protocol (runs after EVERY experiment)
When an experiment notebook finishes, items 1–3 are the final cell's job; items 4–6 happen
when the executed notebook is reviewed:
1. **Write the experiment-prefixed results report** (e.g. `exp115_results.md`) to
   `executed_experiments/<exp_id>/` for new outputs under §1c. Existing notebooks/runs keep
   their original `results.md`. The report contains:
   - the **notebook file name** (the executed copy's exact name)
   - date/time and CONFIG summary
   - the hypothesis (copied from cell 1) and the **results**: MRR@25 per novelty-class
     proxy (C1/C2/C3) AND overall — never overall alone — plus any other metrics
   - artifacts produced, with their permanent Drive paths
   - hardware tier actually used + real wall time, vs the header's estimate (§1b.5)
   - **dataset eligibility attestation**: every dataset/model used, its license, and
     verification date (copied from the licensing register). If anything used is not in
     the register, the experiment is invalid — fix the register first.
   - verdict (hypothesis supported / rejected / inconclusive) and next action
2. **Append one summary line** to the root `results.md` index:
   `| exp_014 | exp_014_entropy-sim__20261012-1430.ipynb | CV all 0.31 (C1 .62/C2 .18/C3 .02) | LB pending | verdict |`
3. **Archive the executed notebook**: save a copy WITH ALL OUTPUTS to the permanent folder
   `DRIVE_ROOT/executed_experiments/<exp_id>/`, named
   `<exp_id>_<slug>__YYYYMMDD-HHMM.ipynb`. If the notebook has been versioned (§1.8), keep
   the `_vN` suffix in the archived name too — `<exp_id>_<slug>_vN__YYYYMMDD-HHMM.ipynb` —
   so the executed copy carries the version it was run at (this happens for free: you run
   the `_vN` working copy, so the download already has `_vN`; archiving only appends the
   timestamp). The working copy in `notebooks/` may keep evolving; the archived copy is
   frozen and never edited.
4. **The `experiments/experiments.csv` row** (id, date, approach, CV C1/C2/C3/all, LB,
   predicted LB, notes) is added **at review time, not by the notebook** — the row is
   written while reviewing the executed notebook, where the verdict and the real numbers
   are known. Notebooks never append to it.
5. **Update `ideas.md`** (§3b): mark the executed idea's status (`executed → exp_NNN`),
   set `Valid path?` from the verdict, and write the WHY in one line. If the experiment
   spawned new ideas, add them as fresh entries now, while they're fresh.
6. Remind the user to update `PROJECT_STATE.md` and commit (results.md files,
   experiments.csv, and ideas.md are committed to git; the heavy executed .ipynb lives
   on Drive).

## 3b. ideas.md — the idea ledger (nothing gets lost, nothing stays wrongly dead)
1. A root-level `ideas.md` (committed to git) holds EVERY idea this project generates —
   from brainstorming, papers, leaderboard observations, or failed experiments. Capture
   an idea the moment it comes up; the end-of-session ritual includes sweeping the
   conversation for new ideas.
2. Each entry has: `idea_NNN` · one-line idea · date added · **Status**
   (`not-executed` / `executed → exp_NNN` / `blocked` / `superseded by idea_MMM`) ·
   **Valid path?** (`yes` / `no` / `unknown`) · **Why** · **Revisit when**.
3. **Why is mandatory in both directions.** If valid: what evidence (CV/LB delta, which
   class improved). If invalid: what exactly killed it — license, wrong assumption,
   missing dependency, compute cost, data leak. "Didn't work" is not a reason.
4. **Revisit-when is mandatory for every `no`/`blocked` idea**: the concrete condition
   that would make it usable later ("if weights license verified", "once formula model
   exists", "if we get A100 hours to spare"). This is the whole point of the ledger —
   an idea that is invalid at the beginning but becomes usable later must be noticed,
   not forgotten.
5. **Ideas are never deleted.** Status changes, reasons accumulate; the history stays.
6. **Weekly review**: at the first session of each week, re-read every `not-executed`
   and `blocked` entry and check whether any revisit-condition has been met.
7. Two-way links: a notebook's header cites the `idea_NNN` it executes (§1.1); the
   idea's row cites the `exp_NNN` and verdict once run.

## 4. Crash-resilience: write to permanent Drive DURING execution
Colab runtimes die. Assume every run can be killed at any moment; design so nothing is lost.
1. **All durable outputs go to `DRIVE_ROOT` (MyDrive) — never only to `/content`**, which
   evaporates with the runtime. `/content` may be used as a fast scratch cache, but
   anything worth keeping is copied to Drive as soon as it exists.
2. **Stage-gated pipelines.** Split long jobs into stages; each stage writes its output to
   Drive (`.../exp_NNN/stage_02_filtered.parquet`) and the next stage reads from Drive.
   On restart, the notebook checks which stage outputs already exist and **resumes**
   instead of recomputing (`if path.exists(): skip`).
3. **Periodic checkpoints.** Training loops save model + optimizer state to
   `DRIVE_ROOT/ckpts/<exp_id>/` at least every 15–30 minutes AND every epoch, keeping
   `last.ckpt` plus the best-so-far. Loops over many molecules flush partial results
   (e.g., append to a parquet/csv on Drive) every N items.
4. **Atomic writes.** Write to `<name>.tmp` then rename — a crash mid-write must not
   corrupt the only copy. After important saves, call `os.sync()`; Drive writes can lag.
5. **Never buffer results only in memory** past the point they became expensive to
   recompute. If a cell took >10 minutes to produce something, the next line saves it.
6. Log files (metrics per epoch, similarity scores) stream to Drive as they are produced,
   not at the end.

## 5. Dataset & external-asset eligibility (checked EVERY time — this decides if we can win)
> Rewritten 2026-10-17 against the hosts' own answers on the competition forum. The previous
> version of this section required a licence to permit **commercial use** and barred NC clauses.
> That is stricter than the competition and it was costing us assets we were always allowed to
> use. Sources for every clause below are in `docs/COMPLIANCE_HOST_RULINGS.md`.

A dataset, pretrained model, or tool is **valid for this project only if ALL of these hold**:
1. **Publicly available and equally accessible to all participants** (no private data,
   no paid-access data, nothing behind an application wall others can't pass).
2. **License permits redistribution of derivatives, including model weights.** This — not
   commercial use — is the operative test. David Healey, discussion 741857: "The main question
   with model weights is whether the license for the data in question allows redistribution
   (even noncommercial redistribution) of derivatives like model weights. If so, then you should
   be fine to use it." Marie Killian, discussion 744556: "Open datasets with noncommercial
   provisions are permitted. Datasets that are proprietary, paywalled, or have restrictive
   licensing terms that prohibit their use or the required redistribution of derived artifacts
   are not permitted." **A non-commercial licence is therefore NOT a disqualifier on its own.**
3. **Aggregate licence governs, not record-level upstream terms.** Settled twice: for
   MassSpecGym despite CC BY-NC MassBank records and HMDB imports (742991), and for COCONUT
   despite FooDB being CC BY-NC — "Yes, COCONUT's own license is sufficient" (743234). We do not
   have to filter an approved aggregate by source collection.
4. **Not NIST and not derived from NIST — tested on the GRADIENT PATH to the weights.** Marie
   Killian, 744556: "The relevant question is whether NIST-derived data was used to train the
   weights," quoting David in 748799: "If the model weights aren't a derivative of NIST then they
   are not in violation of the NIST license so should be fine." A distribution bundle that merely
   *contains* a NIST-derived file does not taint a model whose training split excluded it. Also
   banned: METLIN and the instrument-vendor libraries (Thermo, Bruker, SciEx), and any **newly
   created** NIST-derived dataset. Exception, grandfathered by the host: **GNPS-NIST14-MATCHES**
   is allowed for library matching *and* training (745832).
5. **REPRODUCIBILITY — every weight we ship needs published training code plus accessible
   permitted training data.** Marie Killian, 744556: "A winning team must provide the training
   code actually used to produce the weights in the solution, using permitted training data...
   If the training code needed to reproduce those weights is unavailable, the weights would not
   meet the reproducibility requirement for a prize-eligible solution." And 742265: "citing or
   linking the weights alone is not sufficient." We do not have to retrain them ourselves, but we
   must be able to point at the recipe. **A third-party derivative whose recipe is unpublished and
   whose artifact carries no training record is not permitted**, however clean its base model is.
6. **Code license ≠ weights license.** Verify BOTH for any pretrained model.
7. **Logged in the licensing register** (`PROJECT_STATE.md` §7) with: asset, type,
   license, source URL, what it was trained on (for weights), whether its training code is
   published, and verification date. The register entry MUST exist before the asset is used in
   any notebook — and every notebook re-states its assets' status in its header (§1.1) and its
   results.md (§3.1).

**The approved list is not a ceiling.** Competitors "are not limited to the external datasets
that have been explicitly approved by name"; anything else public that passes 1–7 is usable.

Host-cleared by name (see `docs/COMPLIANCE_HOST_RULINGS.md` for the quote and thread for each):
`train.parquet` and anything trained on it, `enveda-np-examples`, **PubChem** (including a
formula-filtered subset packaged as a Kaggle Dataset for offline use), **COCONUT**, MassSpecGym,
**GLACIER and ICEBERG** official MassSpecGym checkpoints, **DreaMS `ssl_model.ckpt`**
(Zenodo 10997887), **ChemBERTa**, **DiffMS** and HMDB-pretrained decoders, FRIGID official
checkpoints, NPAtlas, HMDB, ChEBI, LIPID MAPS, CFM-ID 4 (including spectra it generates from
COCONUT structures), and GNPS/MassBank/MoNA releases as distributed.

Known-bad: NIST (banned, per §5.4's gradient-path test); SIRIUS/CSI:FingerID — needs internet,
which alone disqualifies it from a submission notebook (§0.4), and its licence has not been
checked against §5.2's redistribution-of-derivatives test. **The reason recorded here until
2026-10-18 was "commercial-use restrictions likely", which is not the operative test** and is
struck; the verdict stands on the internet requirement and on the unverified redistribution
terms. Treat as ineligible unless explicitly re-verified. When in doubt: do not use it until
verified. An ineligible asset anywhere in the pipeline makes the entire solution ineligible to win.

**Competition data is exempt from 2–4** (decided 2026-10-11 by J; clause numbering updated
2026-10-17). The hosts have since put this beyond doubt: `train.parquet` "can be treated
effectively as open-source and any model trained on it is fine, redistributed artifacts are fine"
(David Healey, 745841), because "the noncommercial provision on the kaggle data license was
intended to cover the test data". `enveda-np-examples` is open source too (742193). Releasing our
own `train.parquet`-trained weights with the solution is **not** a breach of the no-redistribution
rule 2.4.b — asked directly, David answered "Yes those are all fine" (748363). The competition's own files
(`train.parquet`, `test.parquet`, `sample_submission.csv`) are used under the competition rules,
whatever licence label they carry, so models trained on them are fine. §5 applies to everything
**external**. The organizers' statement, verbatim: "Per the competition rules, the winning solution
cannot include any licenses that would otherwise prohibit commercial use or redistribution. When
you submit a winning solution, you grant us, the Competition Sponsor, a license to that solution
and represent that you have the unrestricted right to grant it. Any external data, models, or
tools you rely on must be compatible with that license." Competition data still may not be
redistributed outside the competition, so never publish it in a public Kaggle Dataset.

## 6. Data-integrity requirements (also part of "valid")
1. Raw competition files are **immutable** — never edited in place; all curation produces
   new, versioned files (`train_curated_v3.parquet`) with the producing exp_id recorded.
2. Every derived dataset records: source file(s), producing notebook, row counts in/out,
   and the filters applied — in the notebook AND in its results.md.
3. External downloads record URL, download date, version, and file checksum in the
   licensing register, so the pipeline is reproducible if the source changes.
4. Anything a submission depends on is uploaded as a **versioned Kaggle Dataset**
   (`casmi26-<asset>-vN`) the day it is built, and the submission notebook pins exact
   versions.

## 7. Submissions (see also .claude/skills/kaggle-submission)
1. 5/day budget: no submission without a logged hypothesis and a predicted LB score.
2. `casmi.submission.validate()` passes before any submit: exact columns, no nulls, no
   duplicate molecule_ids, ≤25 guesses, all SMILES parse, deduped by InChIKey14, all 25
   slots filled.
3. Offline-safe: zero network calls; inputs only from attached (license-verified, §5)
   Kaggle Datasets; target ≤6h runtime for safety margin.
4. **Every submission gets a row in `scored_notebooks.md` at submit time** — sub tag,
   label, exp_id, executed notebook name, pinned dataset versions, CV per class, and the
   predicted LB. Tag the commit (`sub-MMDD-N`). When the score returns, fill the Public
   LB into scored_notebooks.md (and its calibration log), experiments.csv, and the root
   results.md index.
5. Final two submissions are chosen by CV robustness across classes, not public LB.

## 8. Reporting & hygiene
1. Metrics are always reported per novelty-class proxy (C1/C2/C3) + overall.
2. Determinism: fixed seeds, no unseeded shuffles, stable sorts on anything feeding a ranking.
3. All paths via `casmi.paths` — no hardcoded `/content/...` or personal paths.
4. One experiment per notebook; `exp_id`s never reused.
5. Commit messages: `exp_NNN: <what changed>`. At session end: sweep the session for new
   ideas into `ideas.md`, update `PROJECT_STATE.md`, commit both.

## 9. Resources & literature — idea fuel, NOT law
1. `resources_index.md` and the `resources/` PDFs exist **for idea generation only**.
   Nothing in any paper, article, or external codebase is a rule, required practice, or
   standard of this project. Our binding practices come ONLY from rules.md, CLAUDE.md,
   and the project skills.
2. **Consult them when we hit a dead end** — a plateaued metric, an exhausted approach,
   a blocked idea, a class scoring zero — not as a default step in every experiment.
   `resources_index.md` ends with a "reading order when stuck" map for exactly this.
3. **Papers enter through the front door.** Anything we want to adopt from the
   literature becomes a new `ideas.md` entry (source cited) → eligibility check
   (§5) for any code/weights/data involved → an experiment with its own hypothesis.
   Never port a paper's method, preprocessing choice, or hyperparameters straight into
   the pipeline because "the paper did it".
4. **Published numbers do not transfer.** Different data, splits, instruments, and
   metrics — a paper's reported gain is `unknown` on our CV until reproduced here. A
   paper's SOTA claim is a hypothesis, not a result we own.
5. Many strong papers benchmark or train on **NIST** (banned, §5.4). Their ideas remain
   usable; their pretrained weights are presumed ineligible unless provenance proves
   otherwise. The index flags these with ⚠ NIST.
6. **Other competitors' notebooks and repos are idea fuel only (§0.7).** Read them to learn
   how to improve our own models: candidate sources, features, ranking setups, runtime tricks.
   Never attach, download or load their weights, checkpoints, embeddings, precomputed
   predictions, candidate tables or other trained outputs, and never copy their notebook as
   a submission. A useful idea becomes an `ideas.md` entry citing the notebook, then our own
   implementation trained on eligible data (§5).
