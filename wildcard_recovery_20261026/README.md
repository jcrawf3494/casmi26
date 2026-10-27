# Wildcard recovery — exp_046 v2

Open **[exp_046_wildcard-molecular-sudoku_v2.ipynb](notebooks/exp_046_wildcard-molecular-sudoku_v2.ipynb)** in **Colab A100 + High-RAM**, then run all cells. The notebook contains its source; no GitHub push or source-folder upload is needed.

This is an inference-only recovery of your completed exp_046 run. It loads both existing best checkpoints and their graph/vector export. It does not retrain either seed. Keep the complete parent Drive folder `casmi26/ckpts/exp_046/v1/3ba983f5e4cfe47c2996/` in place, along with the same competition train, exp_004 keys/folds and COCONUT pool. Exact file paths are listed inside the notebook. No new weights, external data or Kaggle datasets are needed.

The run corrects padding contamination, offers a generation-off control, compares both saved seeds and their ensemble, checks genuine C1 reference presence, reserves proposal sources, and explores bounded two-edit bridges. Results and completed query checkpoints go to a separate `exp_046/v2-recovery/<digest>/` directory. Re-running the same notebook/config/software reuses completed queries. Existing v1 weights and outputs remain untouched.

The A100 improvements are cached spectrum encoding, GPU-resident pool vectors, batched frozen-model scoring and optional BF16 with a small numerical guard. If already installed, cuDF is benchmarked for one scalar metadata join; pandas remains the fallback. cuML is unnecessary for this PyTorch model. CPU chemistry and Drive I/O still limit speed. Provisional full-run time: A100 2–6 hours; actual timing is unmeasured.

The target remains 0.7, but this run is a diagnosis, not a claimed route to that score. It reports class-proxy MRR, paired controls, screening/generation reach, padding effects and scenario bounds. The NP examples have already informed the revision; the report is iterative development rather than a fresh holdout.

**Do not run exp_047 v1 to deploy these changes.** Its old inference path does not implement this recovery. Review the executed recovery results before building the matching Kaggle-offline companion.

Validation was deliberately limited to imports/configuration/cell order/source stamp plus a tiny CPU scorer-parity, padding/empty-network and two-edit-bridge check. No competition-data run, training, full test suite or A100 execution was performed locally. Nothing was committed, pushed, uploaded or submitted.

Author: J. Built 2026-10-26. See [PROJECT_STATE.md](PROJECT_STATE.md).
