# Wildcard finishing pass — exp_046 v3

Open **[exp_046_wildcard-molecular-sudoku_v3.ipynb](notebooks/exp_046_wildcard-molecular-sudoku_v3.ipynb)** in **Colab A100 + High-RAM**, then Run all. The source is embedded; upload just the notebook.

This is an **inference-only** finishing pass. It does not train or resume an optimizer. It:

1. Restores an independent 20-ppm spectral-library list and pairs confidence with the actual fused list.
2. Replays the old v2 policy exactly, then compares retained-confidence correction, ranker-only scoring and library leads 0/1/3.
3. Compares packaged best weights with the final `resume.pt` weights on the same saved candidate universe; no full-pool re-embedding is claimed.
4. Reports saved cap/censoring counts and a bounded 24-query calibration diagnostic of key-ordered versus model-ranked product retention.
5. Reports networking as **untested** when calibration has no edges, without tuning on NP network results.

Keep the same Drive competition/exp_004/COCONUT inputs, complete v1 wildcard directory and complete v2 recovery directory. The defaults target the reviewed v2 run `exp_046/v2-recovery/16c91d31b29ff96569c0`. **In addition to the export, final-weight comparison needs the original `seed_42/resume.pt` and `seed_1337/resume.pt` under v1.** These files already came from training. Missing files stop clearly; no training starts as a fallback. Exact paths are listed inside the notebook.

Results go to a separate `ckpts/exp_046/v3-finishing/<digest>/`. Hashes of v2 states and final checkpoints determine the identity. Completed library matches and per-query model scores resume on re-run. A four-query, label-free FP32 guard checks that cached best-checkpoint scores agree with the current runtime before comparing newly scored final weights.

The optional CONFIG mapping `pilot_runs` carries corrected evaluation into **completed 049–051 runs**. Enter exact CKPTS-relative paths, e.g. `{'049':'exp_049/v1/<digest>','050':'','051':''}`. Empty entries skip that pilot. Its original saved candidate universe, learned weights or assembly products are read only; output goes under this finishing run. No training or proposal generation is called by the pilot replay. Original training notebooks/checkpoints are preserved, so running jobs can finish before using this evaluation path.

No production-ranker/wildcard ensemble is measured here; that needs their shared unseen fold-4 population. Expanded cap diagnostics never enter the finishing policy's candidate sets. The previously inspected NP examples remain iterative development, and assumed class-share arithmetic is not a leaderboard forecast. The goal is 0.7; no gain from v3 is established until it runs.

Provisional main-run estimates: A100 45–150 min, L4 1.5–4 h, T4 2.5–7 h; optional pilot re-evaluation is additional. CPU-only is unsuitable for the full model-scoring pass. Tiny authoring checks and static prechecks passed; no full-data/GPU execution occurred locally. Nothing was committed, pushed, uploaded or submitted.
