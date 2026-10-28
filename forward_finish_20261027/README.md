# Scoring-only forward-evidence replay — local build, 2026-10-27

Open [this notebook](notebooks/exp_050_forward-fragment-evidence_v2.ipynb) in **Colab A100 + High-RAM** and choose **Run all**. It carries its own code. No training, Git operation, Kaggle upload or submission runs.

## Preserve your completed training

Keep the **entire existing** Drive folder:

```
MyDrive/casmi26/ckpts/exp_050/v1/af4c7e22cf2a87c59957/
```

In particular, retain `forward_training/best.pt`, `resume.pt`, `training_summary.json`, the `forward_fragments/` bank and saved calibration/report candidates. The notebook automatically copies the three training files into its new output's **`preserved_forward_training/`** directory before scoring and prints that backup path. Original files are read only. You do not need to download/reupload the weights or retrain.

It also reads the existing original 046 final checkpoints and export metadata:

```
MyDrive/casmi26/ckpts/exp_046/v1/3ba983f5e4cfe47c2996/seed_42/resume.pt
MyDrive/casmi26/ckpts/exp_046/v1/3ba983f5e4cfe47c2996/seed_1337/resume.pt
MyDrive/casmi26/ckpts/exp_046/v1/3ba983f5e4cfe47c2996/split_manifest.json
MyDrive/casmi26/ckpts/exp_046/v1/3ba983f5e4cfe47c2996/casmi26-wildcard-sudoku/wildcard_meta.json
```

The only dataset files it needs are the same competition `data/competition/train.parquet` and `ckpts/exp_004/canonical_keys.parquet`. No new dataset/model is required. Original graph/vector/pool arrays and 049/v3 replay outputs are not needed; candidate identities and saved fragment features come from completed 050.

## What it measures

- Frozen final 046 ensemble, with and without learned 050 evidence.
- Uniform fragment probabilities with a fixed background probability.
- Uniform fragments with the trained model's background probability, isolating fragment-intensity allocation from background fitting.
- Simple fragment mass coverage, with no learned intensity allocation.
- Calibration-selected and fixed 25% mixtures, identical corrected library fusion across methods, ranker-only controls and paired NP intervals. Zero learned contribution can win.

The saved 050 fragment vocabulary is reused exactly; a missing `.npz` cache produces a clear missing-file error instead of silently changing the trained grammar. New raw scores and independent library hits are resumable. Run directories use timestamps and plain input paths/size/mtime records; no file/run hashing is added.

## C1 and C3 boundaries

C2 keeps the original spectrum recipe and has a historical replay check against the recorded original blend. C1 uses a **new clean spectrum split**, with direct exact-array duplicate comparisons and rebuilt library references; the earlier digest-order split is not recreated. All new methods see the same query/candidate/reference control, but its C1 baseline is not an exact replication of the older number. Retained counts and exclusions are logged.

The original 96 calibration identities choose settings before NP reporting. Those identities already selected the saved model, so this is not a new untouched confirmation set. NP remains iterative development, not a hidden-score estimate. C3 stays a checked structural zero because this notebook creates no new identities; 051 addresses generation. No route to 0.7 is established by this build.

## Runtime and outputs

Provisional estimates: **A100 40–120 min**, L4 1.5–4 h, T4 3–8 h, CPU 12–40 h. Use A100 + High-RAM for this replay. All arms retain the same data/candidates; smaller GPU profiles only lower batch sizes explicitly. Two batched parquet reads, library construction and Drive I/O can dominate. The full runtime is unmeasured.

Everything new goes under:

```
MyDrive/casmi26/ckpts/exp_050/v2-evidence-replay/YYYYMMDD-HHMM/
```

At completion, keep the printed result tables and download the executed notebook **with outputs**. The archive helper catches a missing Colab notebook response and prints a manual destination while preserving metrics and checkpoints. If a session disconnects, rerun the same notebook/config to reuse compatible backups, library hits and per-query scores.

## Local checks

Notebook precheck, recursive import/global-name and CONFIG checks, minimal embedded-source consistency, original/new architecture numerical compatibility, normalized uniform/background controls, and one tiny synthetic CPU pipeline for backup/reopen, parquet/query/library reconstruction, saved-score reuse and matched reports. No competition-data run, GPU inference/training, broad suite, new external asset, commit, push or submission. Built, unexecuted; no gain is claimed yet.
