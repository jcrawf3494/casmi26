# WILDCARD — Molecular Sudoku

One separate high-risk idea, designed around a one-week attempt at 0.7 MRR@25.
Built locally on 2026-10-25. Nothing in this bundle has been pushed to GitHub, trained on
competition data, uploaded to Kaggle or submitted. No score is promised.

## Start here

Open **[exp_046_wildcard-molecular-sudoku.ipynb](notebooks/exp_046_wildcard-molecular-sudoku.ipynb)**
in Colab on **A100 + High-RAM**. The detailed notebook explains the hypothesis, critique,
architecture, seven-day schedule, rule boundaries, validation interventions and failure decisions.
It carries all source code in its generated cell 00, so no GitHub checkout/source upload is needed.

The default Best profile trains two own random-init seeds for 30,000 updates each. Good is an
explicit setup smoke profile; Better trains one full seed. Full data execution and measured timing
are still required. Provisional budget: roughly 1–3 days for preparation/training plus 2–10 hours
for policy/report/export on A100, with a large uncertainty margin and resumable checkpoints.

Expected existing Drive inputs:

- `data/competition/train.parquet`.
- `ckpts/exp_004/canonical_keys.parquet`, `canonical_keys.meta.json`, `fold_assignments.parquet`.
- `candidates/casmi26-ranker-b/ranker_pool.parquet`, `ranker_pool_fps.npy` and `ranker_meta.json`.
- `candidates/casmi26-coconut-pool/coconut_pool.parquet` and its existing metadata.

Existing ranker weights are not loaded. The new scorer learns continuous peak/CE/adduct features
and candidate graph alignment from eligible competition training pairs. The virtual grammar and
sparse query network can propose new candidates; the same learned scorer ranks them in lead slots.
Every NP identity is excluded from supervised training spectra and training candidate slates.
The graph cache is addressed by pool content, source, RDKit and graph limits, so an unchanged
cache built during Good can be reused by Best without recomputing every structure.

## Deployment companion

The main notebook exports an own Dataset folder named `casmi26-wildcard-sudoku`. Upload it
manually and record its exact version. Then open
[exp_047_wildcard-offline-inference.ipynb](notebooks/exp_047_wildcard-offline-inference.ipynb).
This is a separate notebook because the project requires one platform per notebook.

On Kaggle, attach competition data, `casmi26-wheels`, `casmi26-exp004-keys` including metadata,
and the newly built `casmi26-wildcard-sudoku` package. Use **GPU, Internet OFF**. The wildcard package
contains both weights, structure pool, graph cache, pool vectors, calibrated policy and provenance.
No old ranker or separate COCONUT attachment is required by the companion.

The companion defaults to dry run. It writes a full-25 validated draft and diagnostics, and blocks
the scored filename after an emergency runtime fallback. No code uploads a Dataset or submits a
prediction automatically.

## Interpretation

The family hypothesis is unverified. The edit grammar cannot invent arbitrary scaffolds. Learned
peak/atom attention is not a physical fragmentation proof. The deleted-structure C3 proxy may be
much easier than genuinely database-absent molecules. Scenario score arithmetic is labelled as
unverified and is not a leaderboard prediction. A route whose measured proposal ceiling is too low
cannot be rescued by a better ranker alone.

Validation was deliberately limited: import/name/order prechecks, source syntax/stamp checks and
one tiny model/graph/graft interface check. No expanded test suite or full-data run was performed.
Reusable logic is in `src/casmi/wildcard_*.py`; the notebooks are the experiment execution records.
