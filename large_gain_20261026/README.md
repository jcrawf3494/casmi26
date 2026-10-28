# Large-gain notebooks — built locally, 2026-10-26

**Evaluation correction:** [wildcard v3 finishing pass](../wildcard_finish_20261026/notebooks/exp_046_wildcard-molecular-sudoku_v3.ipynb) includes corrected independent-library/confidence logic and optional checkpoint-only re-evaluation of completed 049–051 runs. Existing training can finish; use that replay before adopting scores from the older fused evaluation. Original weights, optimizers and source notebooks are retained. The new replay reads each pilot's own saved candidate universe and does not retrain it.

| Run | Notebook | What it tests |
|---|---|---|
| First | [exp_049 — Hard-negative ranking](notebooks/exp_049_hard-negative-ranking.ipynb) | Mine actual wrong candidates, then compare hard-negative and random-negative fine-tunes from identical existing weights. |
| Second | [exp_050 — Forward fragment evidence](notebooks/exp_050_forward-fragment-evidence.ipynb) | Train our own candidate-to-spectrum model; test standalone evidence and a calibration-selected blend with the frozen scorer. |
| High-risk branch | [exp_051 — Scaffold fragment assembly](notebooks/exp_051_scaffold-fragment-assembly.ipynb) | Join attachment fragments from different training molecules; compare with local edits and separate truth-assisted grammar diagnostics. |

Open each individual `.ipynb` in **Colab A100 + High-RAM**, then Run all. Source is embedded. Use one training/scoring notebook at a time per GPU. With separate GPUs, 049 and 050 are independent; 051 does not require either result. All can start from the completed original wildcard export; recovery-v2 results are not a prerequisite. A later ensemble requires its own calibration and offline implementation.

All three need the existing Drive competition training parquet, exp_004 canonical-key parquet/metadata/folds, COCONUT pool, and completed `ckpts/exp_046/v1/3ba983f5e4cfe47c2996/` directory including its own `casmi26-wildcard-sudoku` weights/graph/vector export. Exact paths are listed inside every notebook. **No new model weights or Kaggle datasets are required.** Existing parent assets remain read only. Missing inputs stop before training.

Each experiment writes separate content-addressed outputs and checkpoints to Drive. Re-running the same source, CONFIG, software and inputs resumes compatible work. All NP identities remain out of supervised training. Calibration uses the original non-NP identities; the previously inspected NP population is iterative development. C1/C2/deleted-C3 controls, MRR/top-1/top-3, candidate reach and paired comparisons remain explicit. The target is 0.7; no experiment has demonstrated that route yet, and scenario arithmetic is not a leaderboard forecast.

The notebooks explain likely failure points and continuation criteria. In 049 the intervention must beat both continued random training and the frozen baseline. In 050 a zero forward-model blend is selectable. In 051 generation off can win, and oracle-fragment reconstruction is never presented as deployable performance.

Default provisional A100 estimates: 049 **3–10 h**, 050 **4–12 h**, 051 **3–10 h**. These have not been measured; CPU chemistry, reference construction and Drive I/O may dominate. Periodic training checkpoints and query/bank caches protect interrupted sessions. No submission runtime claim is made.

Authoring checks are deliberately limited: imports, configuration/cell order, source stamps and tiny numerical/fragment checks. No full-data experiment, A100 execution, broad test suite, upload or submission occurred locally. Nothing was committed or pushed. GitHub's separate experiments numbered 046–048 are distinct; these notebooks use 049–051 to avoid that collision.
