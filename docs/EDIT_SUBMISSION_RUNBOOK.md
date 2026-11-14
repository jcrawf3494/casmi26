# exp101-only submission pilot: exp112 → exp113

Author: J. Built 2026-11-13. No competition submission or real-data packaging run has been performed while authoring.

## Run order

1. Merge the code/notebook PR and wait for the automatic `casmi26-code` Dataset publication. Both loaders require `casmi.edit_pilot`, which is absent from code v20. Agents do not merge PRs.
2. Open `notebooks/exp_112_edit-pilot-package.ipynb` in **Colab T4** (High-RAM if available), then Run All. No training. It mounts Drive first and uses the existing KGAT secret.
3. Keep the existing 099 benchmark completion pointer. The default judge is `ckpts/exp_100/v1/20261112-1852`, edits `ckpts/exp_101/v1/20261113-0508`. If the benchmark pointer has moved, set `benchmark_run` to that original 099 folder. The notebook checks every benchmark embedding against the saved judge and exactly replays the saved exp101 evaluation, refusing a mismatched cohort.
4. The new insertion policy is replayed on the saved benchmark. Publication stops unless its report MRR change has a positive lower 95% bound and zero correct leaders lost. These previously examined molecules are development evidence, not fresh confirmation. Read the full printed `replay` if it stops; do not bypass the gate.
5. On success, exp112 requests private publication of **`casmi26-edit-pilot-v1`**. Wait for Kaggle processing to finish, then record/select its integer version. `PUBLICATION_REQUESTED` is not a processed Dataset. The package includes Linux wheels for **Python 3.13**, following the recorded 072/096 target; exp113 checks the actual interpreter and stops if it differs.
6. Open `notebooks/exp_113_edit-pilot-submission_v3.ipynb` in Kaggle. Select **GPU T4 x2, Internet OFF**. Attach the processed edit package, updated code, and the same original baseline assets/versions used for successful exp073 (full list in its first cell). The 078/079 transformer-winner attachment is not needed.
7. Run All / Save Version. V1 failed because it forced the outer wrapper into full mode but the baseline's separate child runner still used its 12-molecule fast path; the CSV therefore had 400 rows but only12 full candidate lists. V2 propagates the full-visible flag into that child runner (since 2026-11-14 by setting `KAGGLE_IS_COMPETITION_RERUN=1` in the environment the child inherits, after cell 5 records the real mode; the first V2 code edited the supplied `runner.py` and the supplied source check stopped it with `AssertionError: runner.py`), verifies it processed every test molecule, then checks all25 candidates before edit scoring. It never pads or guesses missing candidates. V2 passed the visible run (400 full lists, ~169 min) but threw in the hidden scoring rerun; V3 (2026-11-14) keeps those receipt and 25-slot checks as visible-run stops but only warns on them in the hidden rerun, because the supplied pipeline legitimately allows 1–25 entries on hidden chemistry. This deliberately performs full visible inference as well as full hidden scoring inference. No SETUP_ONLY shortcut. A CPU/GPU runtime fixture is not a measured full-Kaggle runtime: forecast baseline3–7h plus edits10–60min, unmeasured; aim below6h, hard failure above8h. A long baseline may exceed the competition limit; inspect actual visible runtime before submitting.
8. After successful Save Version, submit **`submission.csv`** to the competition. The notebook does not submit automatically. Record the submission receipt, notebook version, all attached integer versions and actual score in `scored_notebooks.md`; add the sub tag then, not while authoring.

## What the pilot changes

The control is the reproduced public baseline associated with user-reported0.481 (exp073), rerun on the same queries and attachments. It is saved as `baseline_current.csv`. This pilot does not include the exp079 .25 scratch-model blend or exp102 derivatives.

The four **evaluated development076** models supply the same mean-logit judge as exp100. They are random-init compact/Qwen architectures trained on competition data, not pretrained Qwen weights. Original half-precision pool embeddings and full-precision query/individual-candidate scoring are retained. Every accepted spectrum of a molecule contributes. The unblocked original074 pool supplies allowed production relatives; no research held-out answer list is used at inference.

For each molecule, score relatives within ±150Da, take20, apply unchanged exp020v2 single edits at10ppm and cap at1000 after mass filtering. Predict top5 formula hypotheses with the **same 099 formula scorer**, using reconstructed cached-peak features as in development. Formula is a soft prior, not a hard filter.

The existing baseline order is not on the judge's score scale. Therefore the production rule is explicitly different from native exp101 full reranking:

- Keep the baseline leader fixed and preserve the relative order of surviving baseline candidates.
- Adjust each new edit by `judge_score − 1 + predicted_formula_log_prior`, using floor−10 for unlisted formulas.
- Insert it before a baseline tail only if its adjusted score is strictly greater than **every** baseline judge score in that tail. Ties prefer the baseline.
- Deduplicate with the official RDKit2026.03.3 metric key and retain exactly25 candidates. Empty/unsupported queries keep the validated baseline list, with the reason printed in execution records. Since v3 a per-molecule model error, short list or broken invariant also keeps that molecule's baseline list and is counted by status (`ERROR_<type>`, `SHORT_BASELINE`, `FALLBACK_INVARIANT`, `TIME_BUDGET`) in `fallback_counts`. A failure of the edit stage as a whole still aborts the visible run; in the hidden scoring rerun it installs the validated baseline lists with verdict `BASELINE_FALLBACK_HIDDEN`, so an LB of exactly the baseline score may mean the edits did not run.

The final first answer is protected, so any gain in this pilot must come from ranks2–25. No matched integrated public-baseline CV has been measured. The exp101 native report +.022997 CI[.009508,.038917] is research-judge evidence and must not be relabelled as production gain or added to0.481. Predicted LB0.481 is a conservative planning reference, not a calibrated forecast. C1 was not measured; C2/C3 proxies and overall appear in the replay.

## Saved evidence

Exp112 prints full native and insertion replay metrics and saves `replay.json` plus per-query records. The private package contains evaluated model weights/config/scope, the pool, formula weights/config, offline wheels and source paths. It does not contain the benchmark answer or spectral tables.

Exp113 saves baseline and pilot predictions separately, `generated_edits.parquet`, `edit_execution.parquet` (models completed, accepted spectra, fallbacks, inserted edits and changed lists), `edit_participation.json`, and `submission_manifest.json`. A valid final `submission.csv` is installed only after full coverage and official-key uniqueness validation. Baseline lists are first deduped by official key in order (`sprint_baseline.repair_lists`, recorded in `baseline/list_repair.json`). Edits stop at `maximum_seconds` minus `reserve_seconds` (default 600) and remaining molecules keep their baseline lists. Any baseline exception removes the file, including a baseline-created placeholder/control file.

Original attributed baseline notices and asset reviews remain in force. Existing scoped reuse/v9 working assumption is preserved for this requested continuation. No new external model/data asset is introduced; FRIGID, MIST, NPAtlas and official pretrained Qwen are unused.
