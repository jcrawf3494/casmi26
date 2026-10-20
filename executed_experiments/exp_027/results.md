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

# exp_027 v1-pathB executed review — 2026-10-19

- Author: J · notebook `exp_027_production-ranker_pathB__20261019-0344.ipynb` · casmi stamp `331457f9e760` (main at PR #67; `src/casmi` differs from current main only by the new `pool_cv.py`, which this run does not import) · Colab A100, tier Better, 59.8 min.
- Path: **B** (`external_data` True; the only cell changed from the path A run is that flag). Pool 704,172 structures = 274,186 train + 429,986 COCONUT (exp_005 v2 pool, 454,845 keys; key fingerprint checked on load). Exported `candidates/casmi26-ranker-b/`.
- Execution: cells 1–10 ran once, in order, no errors. Same split as path A (fold 4, 300 per class for selection and for report).
- Training: best selection C2 single 0.4954 @ 12,000, merged 0.4902 @ 17,000; flat after ~8k steps.
- Report half (MRR@25, ensemble vs mass-only): C1 0.5373 / 0.1487 · C2 0.5261 / 0.1496 · C3 0.4899 / 0.1238 · all 0.5178 / 0.1407. **C2 delta +0.3765**, n = 300.
- Against path A on the same queries: mass-only C2 falls 0.221 → 0.150 (≈1.5× denser windows) while the ranker falls only 0.533 → 0.526.
- WARNING: every positive is a train structure and COCONUT-only structures appear only as decoys, so the ranker can learn "COCONUT-style = wrong". That inflates this number and would hurt exactly the hidden C2 answers path B exists for. exp_029's honest pool CV is the measurement that settles it; no LB prediction follows from this run.
- Eligibility: competition data + COCONUT (CC0 / CC BY 4.0, host-cleared 743234, PROJECT_STATE §7); own random-init weights; no NIST, no competitor artifact.
- **Verdict: SUPPORTED — ship `casmi26-ranker-b`.**
- Next: upload `casmi26-ranker-b` as a private Kaggle Dataset → exp_029 v2 (honest pool CV), then exp_028 path B.
