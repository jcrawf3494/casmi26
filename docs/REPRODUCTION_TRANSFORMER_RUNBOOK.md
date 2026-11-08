# Public baseline and matched transformer workflow

Author: J · 2026-11-08 · Status: built; competition GPU runs and leaderboard scores pending.

Goal: reproduce the supplied strong public baseline, identify candidate/ranking failures,
train a serious random-initialized Qwen3 challenger against a compact transformer, combine
eligible evidence, and deploy the selected combination. Target 0.4 is an objective, not a forecast.

## Run order

| Notebook | Platform | Inputs | Output / decision |
|---|---|---|---|
| exp_072 public-baseline-assets | Colab CPU | reviewed `public_assets.json` with integer version pins | resolved assets/source manifest; optional private source publication |
| exp_073 public-baseline-reproduction | Kaggle T4, internet OFF | source manifest, original attached assets, v80 kernel output, wheels, code, competition | setup/smoke/full-rerun distinction; baseline submission and stage reports |
| exp_074 shared-spectral-cache | Colab CPU High-RAM | competition train; our ranker-b candidate pool | resumable float32 chunks, molecule splits, pool and fixed queries |
| exp_076 qwen-compact-training | Colab A100 recommended | exp_074 cache/pool/queries | two backbones × two seeds, 40k steps each; common-window score tables |
| exp_075 candidate-failure-report | Colab, GPU if scoring 046/050 | exact exp_076 run; optional old packages and score tables | per-candidate comparison, per-molecule failure reasons, exposure labels |
| exp_077 evidence-selection | Colab CPU/GPU | same evidence/config as exp_075 | small calibration-only RRF grid; frozen report evaluation; selection.json |
| exp_078 production-refit-package | Colab GPU | exact exp_077 selection, full cache and pool | selected new models refit at selected step; eligible old models frozen; package |
| exp_080 publish-and-score | Colab CPU | exp_078 package or completed exp_073 kernel version | optional versioned private publication and explicit baseline scoring receipt |
| exp_079 winning-offline-inference | Kaggle GPU, internet OFF | winner package + public baseline dependencies | recomputes baseline on current hidden spectra, adds frozen challenger RRF; submission.csv |

Code and notebooks must be merged by J first; the publish-code Action includes the attributed
reference resource in casmi26-code. The notebook loader names missing modules and attachments.
Pin the resulting code version for repeated experiments. All configs also live in configs/exp_072–080.yaml.

## Before the first run

1. Copy `docs/public_assets.template.json` to Drive's `casmi26/workflow/public_assets.json`.
   Resolve exact versions from the supplied notebook's Kaggle Input panel, including the v80
   notebook output. The original numeric datasetVersion IDs are preserved in the source resource;
   they are not interchangeable with dataset version numbers. Do not silently replace them with latest.
2. Add any dependencies in that Input panel absent from the template. The list is a checklist,
   not certification of rights or a claim all original IDs have been resolved.
3. For each item record its actual licence and checkpoint training provenance, set review_status
   to verified only after checking evidence, and record no-NIST gradient evidence. Source code
   licensing does not certify model weights. Reuse was authorized by J; competition eligibility remains binding.
4. Set the KAGGLE_API_TOKEN Colab Secret. The generated loader obtains it and mounts Drive FIRST.
5. Competition data should already be at `paths.TRAIN_PARQUET`; exp_074 defaults to our existing
   `candidates/casmi26-ranker-b/ranker_pool.parquet`. Change only the CONFIG path if the package is elsewhere.
6. Fill `SET_EXACT_EXP_*_RUN` paths with the preceding notebook's printed path. There is no latest-run selection.
7. Publish exp_072's output with its own optional publish flag, then record/pin its completed version.
   Original external inputs remain attached individually; exp_072 does not redistribute their contents. It also downloads Linux/Python-compatible offline wheels into the source package. Use the same Python minor version as Kaggle when preparing binary wheels.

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
FPNet must also match the supplied source. The exact LOTUS owner/version remains to be resolved.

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
