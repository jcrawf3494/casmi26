> November 10: Use **exp_079_winning-offline-inference_v2.ipynb**, **Kaggle 2×T4, internet OFF**. First publish completed078 through080, then attach processed `jcrawf1077/casmi26-transformer-winner`, the newly published code after this PR merges, competition data, wheels and all original073 baseline inputs. Setup checks both GPUs and the complete package before expensive execution; folder ZIPs are supported. Save Version runs a separate two-molecule, four-model smoke and leaves the upstream setup placeholder intact. Submit to Competition triggers full fresh-hidden inference. Baseline executes first; then independent model queues use both T4s with unchanged float32, batches, spectra and candidate windows. Fixed fusion is .75 baseline/.25 challenger, with .25 each inside the four-model ensemble. No measured improvement over reported0.481 yet. The 3–7h estimate is unbenchmarked; record actual per-model timings, exact dataset versions and the submission receipt. The 9h limit remains binding.

> November 9: exp_074 completed after the invalid-SMILES recovery (704,174 candidates; two rejected; zero cached molecular identities lost). Use exp_076_qwen-compact-training_v2.ipynb for a fresh Colab A100 High-RAM run after its code PR merges/publishes. All data, float32 precision, batch size, peak count, candidate windows, validation frequency and four 40k-step runs are retained. V2 skips recovery backups during staging, reuses local copies, optionally preloads up to 8 GiB of exact cache arrays, reuses training negatives and exact validation candidate batches, and checkpoints before validation plus every 15 minutes. CPU tests check exact score and sampling parity; GPU speed/accuracy have not been measured locally. See EXP_076_REVIEW_2026-11-09.md.

> November 8 v3 update: J explicitly accepts the original v9 bundle under a working assumption. V3 retains its pending provenance fields, records that assumption, and enables private publication by default. Use updated casmi26-code for both 072 and 073. Reuse of the completed v2 wheels is automatic; missing wheels are downloaded. Successful preparation prints READY_FOR_073_WITH_WORKING_ASSUMPTION. Wait for the published Kaggle dataset to finish processing before attaching it. Earlier strict-review descriptions below describe v2/default behavior without the assumption.

# Public baseline and matched transformer workflow

Author: J · 2026-11-08 · Status: built; competition GPU runs and leaderboard scores pending.

Goal: reproduce the supplied strong public baseline, identify candidate/ranking failures,
train a serious random-initialized Qwen3 challenger against a compact transformer, combine
eligible evidence, and deploy the selected combination. Target 0.4 is an objective, not a forecast.

## Run order

| Notebook | Platform | Inputs | Output / decision |
|---|---|---|---|
| exp_072 public-baseline-assets **v2** | Colab CPU | bundled factual asset records; Kaggle token; internet ON | original pin checks, source/notices, Python 3.13 Linux wheels, explicit 073 readiness; guarded optional publication |
| exp_073 public-baseline-reproduction | Kaggle T4, internet OFF | source manifest, original attached assets, v80 kernel output, wheels, code, competition | setup/smoke/full-rerun distinction; baseline submission and stage reports |
| exp_074 shared-spectral-cache | Colab CPU High-RAM | competition train; our ranker-b candidate pool | resumable float32 chunks, molecule splits, pool and fixed queries |
| exp_076 qwen-compact-training | Colab A100 recommended | exp_074 cache/pool/queries | two backbones × two seeds, 40k steps each; common-window score tables |
| exp_075 candidate-failure-report | Colab, GPU if scoring 046/050 | exact exp_076 run; optional old packages and score tables | per-candidate comparison, per-molecule failure reasons, exposure labels |
| exp_077 evidence-selection | Colab CPU/GPU | same evidence/config as exp_075 | small calibration-only RRF grid; frozen report evaluation; selection.json |
| exp_078 production-refit-package | Colab GPU | exact exp_077 selection, full cache and pool | selected new models refit at selected step; eligible old models frozen; package |
| exp_080 publish-and-score | Colab CPU | exp_078 package or completed exp_073 kernel version | optional versioned private publication and explicit baseline scoring receipt |
| exp_079 winning-offline-inference **v2** | Kaggle 2×T4, internet OFF | winner package + public baseline dependencies | recomputes baseline on current hidden spectra, adds frozen challenger RRF; submission.csv |

Code and notebooks must be merged by J first; the publish-code Action includes the attributed
reference resource in casmi26-code. The notebook loader names missing modules and attachments.
Pin the resulting code version for repeated experiments. All configs also live in configs/exp_072–080.yaml.

## Before the first run

1. Run `notebooks/exp_072_public-baseline-assets_v3.ipynb` on **Colab CPU**, internet ON.
   It installs the bundled `public_assets.reviewed.json` on first run. An untouched v1 blank
   template is backed up and upgraded automatically; manually edited records are preserved.
2. The nine original source pins, including the v80 output, are checked against public version
   metadata without downloading the original model/data files. Versions are never replaced by latest.
   Dataset version numbers and numeric source-version IDs are recorded separately.
3. Read the final **Ready for 073** line and `ATTACHMENTS.md`. Preparation can finish while a
   specific eligibility or pin check is pending. Current legacy-engine producer questions remain
   documented; the notebook never turns an unresolved review into approval. No manual checkbox
   or blank-manifest completion is needed to run preparation. [Source review](PUBLIC_ASSET_REVIEW_2026-11-08.md).
4. Set the KAGGLE_API_TOKEN Colab Secret. The generated loader obtains it and mounts Drive FIRST.
5. Competition data should already be at `paths.TRAIN_PARQUET`; exp_074 defaults to our existing
   `candidates/casmi26-ranker-b/ranker_pool.parquet`. Change only the CONFIG path if the package is elsewhere.
6. Fill `SET_EXACT_EXP_*_RUN` paths with the preceding notebook's printed path. There is no latest-run selection.
7. When `ready_for_073=True`, optional `publish=True` publishes exp_072's private source package;
   otherwise publication is skipped with a recorded reason and the notebook still archives the run.
   Record the actual completed Kaggle dataset version before attaching it. The original external
   inputs remain attached individually at the versions in `ATTACHMENTS.md`; exp_072 does not copy
   or redistribute their model/data contents. Wheels explicitly target Kaggle Python **3.13/Linux**
   regardless of Colab's Python minor version, with a target-Linux dependency-closure check;
   change `kaggle_python` if Kaggle's image changes.

V2 outputs include `public_assets.reviewed.json` (input snapshot), `asset_checks.json`,
`resolved_assets.json`, `preparation.json`, `ATTACHMENTS.md`, preserved source/attribution and
source-review notes, `wheels/`, `wheel_environment.json`, and the final results/archive record.
`PREPARED_NOT_READY_FOR_073` is a completed preparation run, **not** permission to run the models.
The downstream loader rejects a v2 manifest whose readiness or version checks are false.

## Reproduction and scoring

The supplied notebook's fast commit path writes placeholders and skips expensive stages.
exp_073 labels that SETUP_ONLY and copies a preview while preserving submission.csv so Kaggle can launch the code submission. These are launch placeholders, never real predictions. A smoke run is
VISIBLE_SMOKE_ONLY, never validation MRR. During Kaggle's true hidden rerun the original code
processes the hidden data. Save a Kaggle version, then submit that version through Kaggle.
exp_080 provides an explicit receipt action after the commit completes; `submit_baseline=False`
by default, and a prediction must be recorded before changing it. Do not report 0.481 as ours.

The four supplied dataset links do not include every dependency: the second neural model comes
from popwenman's scorer-train-v80 notebook output. Missing that output used to silently retain the
public model twice; this workflow stops instead. Model kits, LOTUS candidates, and the fold-safe
FPNet must also match the supplied source. LOTUS is now resolved to
`qwertykeypadapple/casmi26-lotus-candidates` v2; v80 is version 1, numeric output ID 366017954.

The reference is preserved verbatim, including its existing checks and upstream credits. This
is a scoped foreign-reference exception to the old own-weights policy, authorized by this chat.
We add no project artifact hashing. Only baseline_mode='smoke' changes COMMIT_MODE for a visible
operational test; 'reproduce' preserves the supplied decisions. Stage time guards can change
which optional evidence executes; inspect saved reports before comparing scores.

## Honest evaluation

- Split by official metric identity; optional scaffold split groups all shared scaffolds.
- Cache float32 peak coordinates. Metadata never includes molecular labels.
- Negatives contain training identities only; no calibration/report identity enters gradients.
- Validation ranks complete mass windows without inserting the answer. Training positives are known labels.
- C1/C2/C3 outputs are explicitly proxies. The default no-reference structure-ranking task is C2;
  absent proxy strata are null, not fabricated zero performance on hidden classes.
- An old/public scorer is diagnostic unless its explicit training_scope.json excludes every
  calibration and report identity. Public full-data models cannot become clean by relabeling a split.
- Additional score tables require columns molecule_id/candidate_key/smiles/score, matching metric
  identities and the same query cohort. Declare column maps in additional_evidence when importing.
- exp_075 can score our ranker-b package and the archived 046-final/050 comparison package directly.
  The latter produces separate inverse, learned-forward and fragment-coverage tables on the same windows.
  Confirm old training identity lists before setting forward_scope or legacy_scope.
- exp_077 selects weights on calibration only; report bootstrap evaluates the frozen choice once.
  A blend must beat the calibration-selected best single by >=0.005 and have positive CI lower bound;
  otherwise production selects that single. Unknown-exposure public scores are never fitted as clean meta-features.
- Additional imported scores without a deployment adapter remain report-only. Native deployed adapters
  cover both new backbones, ranker-b and 046/050/coverage. Their original training sets remain documented.
- exp_078 refits only selected new models, on all development identities. Those production checkpoints
  must not be re-evaluated on former report molecules. Existing selected packages remain frozen.

Training mirrors the cache and candidate pool to paths.SCRATCH by default to avoid random Drive reads; checkpoints remain on Drive. Ensure enough local disk for the float32 arrays.

The cached data is resumable by committed chunks; model checkpoints include optimizer, sampling
and Torch/CUDA RNG state. Reuse a training output directory only with the identical config.
To resume exp_076, set CONFIG['resume_run'] to the interrupted run path. The config is checked before reusing OUT. New hyperparameters require a new revision/run.

## Production

exp_079 generates all predictions from its current test input, never from an attached visible-test CSV.
Its default is baseline + 0.25 challenger RRF; this is a predeclared board experiment, not a validated
claim that 0.25 is optimal. Run challenger-only by setting include_public_baseline=False and weight=1.
Compare each actual score against the reproduced control. For final choice retain scored baseline,
challenger-only and combined artifacts; don't assume the newest is strongest.

The supplied baseline needs a GPU. The complete combined hidden runtime remains unmeasured and may
exceed nine hours. Benchmark visible full/smoke stages, inspect projected time, and reduce an optional
challenger only through a separately evaluated configuration. No internet calls occur in exp_073/079.
RDKit 2026.03.3 is asserted before feature or metric computation. All 25 predictions are canonical-key
unique. Deterministic filler is used only when fewer than 25 retrieved structures remain.

## Run status

Local verification uses synthetic fixtures only: both architectures train, resume, refit, reload and
produce full-25 submissions. Full data preparation, legacy real-weight parity, asset licence/version
resolution, GPU budgets, Kaggle publication and leaderboard scoring require actual platform runs.
The work does not assert any new competition score or completed large training experiment.

## Local build verification

Full suite: 745 passed, 2 skipped (Windows, Python 3.12, RDKit 2026.03.3, Torch 2.8.0, Transformers 4.57.3). Nine notebook prechecks: zero errors/warnings. Metric self-test passes. Synthetic checks are not competition accuracy or GPU runtime measurements. Latest tier/smoke guards receive a targeted follow-up test.
