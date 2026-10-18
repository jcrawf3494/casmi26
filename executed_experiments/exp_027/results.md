# exp_027 v1-pathA executed review — 2026-10-18

- Author: J · notebook `exp_027_production-ranker_pathA__20261018-2055.ipynb` · casmi stamp `331457f9e760` (= main after PR #67) · Colab A100, tier Better, 52.3 min (plan said 2–4 h).
- Path: **A** (`external_data` False, pool = 274,186 train structures, no COCONUT). Exported `candidates/casmi26-ranker-a/` (single.pt, merged.pt, ranker_pool.parquet, ranker_pool_fps.npy, ranker_meta.json). Path B is still to run.
- Hypothesis: the two-view ranker beats mass-only ordering on held-out C2-proxy molecules by ≥ 0.020 MRR@25 inside its deployment pool.
- Execution: cells 1–10 ran once, in order, no errors; every cell matches `notebooks/exp_027_production-ranker.ipynb` on main. Config as pre-registered: ±10 ppm, 63 decoys, 20,000 steps per view, held-out fold 4 split 450/450 molecules into selection and report (300 per class each).
- Training: both views' best selection C2 at step 16,000 (single 0.4983, merged 0.5141); curves are flat from ~8k steps.
- Report half (MRR@25, ensemble vs mass-only): C1 0.5703 / 0.2015 · C2 0.5328 / 0.2213 · C3 0.5274 / 0.1751 · all 0.5435 / 0.1993. **C2 delta +0.3114**, n = 300.
- Scope: every held-out structure is in the pool by construction, so this is ranking-given-reach. C3 is not zero here and is not a generation number. On the hidden test the path-A pool cannot contain class-2 structures, so this ranker can only help where the answer is a train structure.
- NOTE: the number of report molecules with no usable query mass (103 adduct strings have no shift; only the first 4 spectra are used) is not printed. Both arms score 0 on those, so the delta is unaffected.
- Eligibility: competition data only; own random-init weights; RDKit BSD-3, PyTorch BSD-3; no NIST, no competitor artifact.
- **Verdict: SUPPORTED — ship `casmi26-ranker-a`.**
- Next: upload `casmi26-ranker-a` as a private Kaggle Dataset → exp_028 path A; run exp_027 path B once exp_005 v2's `casmi26-coconut-pool` exists.
