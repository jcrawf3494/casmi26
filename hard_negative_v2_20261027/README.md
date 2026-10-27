# Revised local exp_049 — 2026-10-27

[Notebook](notebooks/exp_049_hard-negative-ranking_v2.ipynb), **completed and reviewed 2026-10-27**: [results](results.md). Actual A100 80GB runtime **56.3 minutes**; all six fine-tunes finished, no errors. Tuning retained frozen final 046 weights; hard C2 .303431 vs random .304393 and frozen .311452. Only 3.3% of hard/random sets were identical, so the intended contrast was real; no large gain emerged. **Do not rerun unchanged.** Preserve weights/caches and proceed to 050/051. Original provisional estimates were A100 1.5–4 h, L4 4–10 h, T4 8–20 h; full CPU training remains impractical. This is a revision of local wildcard 049, not a Kaggle submission or a change to 050.

## What changed

- Real hard/random subset selection: up to 16 negatives, at most half of available candidates, instead of giving both arms every negative in small windows. At least two eligible negatives are required. A uniform-random control can overlap accidentally; overlap/Jaccard, identical-set fraction, same-formula counts and teacher-score separation are measured instead of forcing disjoint sets. A wider up-to-63-negative random arm measures the cost of changing slate width.
- Both final 046 checkpoints supply matched frozen, random, hard and wide controls. Two seeds, three fine-tunes each, 2,000 updates/arm, validation every 500; initial step zero is selectable. Optimizer/RNG checkpoints resume. Selected best and final optimizer/model files are retained separately.
- Original embedding pairs screen candidates; final weights rerank. Final query embeddings are never used with old graph embeddings. Mining scores all eligible candidates up to 512, then uses bounded original-vector shortlists for larger windows.
- Independent 20-ppm library lists and their own confidence; fixed generation-off evaluation. Common fusion is selected on tuning frozen weights only and is identical across all arms. Ranker-only and individual-seed controls accompany ensemble results.
- Original 96 calibration identities split deterministically into 64 tuning / 32 confirmation. Confirmation never selects a checkpoint, arm or fusion setting; it accepts/rejects the tuning-selected candidate. Those original calibration molecules were used in earlier development, so this is not a fresh external holdout. The NP report is iterative development.

## Inputs

Keep the same competition parquet, exp_004 keys/metadata/folds, COCONUT pool and original completed `ckpts/exp_046/v1/3ba983f5e4cfe47c2996/casmi26-wildcard-sudoku/` export used by 049/050. Also retain these **already existing** files:

```
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/seed_42/resume.pt
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/seed_1337/resume.pt
```

These are the completed original 30,000-step checkpoints, not the packaged best `weights_*.pt`. Both are hashed into the run identity; missing/incomplete inputs stop before training. No new model weights or datasets need to be downloaded or attached. Original 049 outputs and v2/v3 recovery files are not required. No 050 result is required.

## C3 zero explained

Original 049 had **0/240 C3 candidate reach**. The deletion proxy removes the answers from database access and spectral references, and 049 has `own_seeds=neighbor_seeds=wide_seeds=0`. Its `generation='all'` report label did not create candidates. A ranker cannot return an identity missing from every candidate source.

This revision intentionally remains ranking-only. A dedicated audit independently checks the answer in neural candidates, library hits, generated rows and padding. The expected result is explicitly `STRUCTURAL_ZERO_RANKING_ONLY`; unexpected answer access stops the run. It does not insert answers or enable hidden oracle access to make C3 nonzero. Run 051 to test candidate generation. Ranking gains alone do not establish a path to the 0.7 target.

## Independence from the running 050

All outputs go into separate `ckpts/exp_049/v2-subset-finals/<digest>/` folders. The original 046, original 049 and 050 assets are read only. You can run this alongside 050 **on a separate Colab runtime/GPU**. Keep one training notebook per GPU. Nothing here starts, interrupts, edits or waits for 050.

## Checks performed locally

Deterministic notebook precheck, module imports/syntax, CONFIG names and embedded-source consistency; small subset cardinality/overlap checks and a two-update synthetic CPU check of both seeds/all three arms, checkpoint resume, saved-score fresh/cache replay, C3 isolation and 25-slot deduplication. No competition-data run, GPU training, broad test suite, external asset, Git commit/push, upload or submission. Actual gains and runtime are unmeasured.

Preserve the executed notebook with outputs after archival. The final cell archives permanent results and the executed record; local research ledgers are updated only after reviewing actual outputs.
