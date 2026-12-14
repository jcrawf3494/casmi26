# Task: build `notebooks/exp_017_candidate-window-curve.ipynb` in jcrawf3494/casmi26

You have read access to the GitHub repo `jcrawf3494/casmi26`. Read these files before
writing anything, in this order:

1. `CLAUDE.md` — the project's hard constraints.
2. `rules.md` — binding. Especially §1.2 (CONFIG), §1.3a (runtime guard), §1.3b (cell 00),
   §1.7 (log cell), §1.8 (versioning), §2 (every cell prints), §3.4 (notebooks never write
   `experiments/experiments.csv`).
3. `.claude/skills/notebook-authoring/SKILL.md` — the mandatory cell structure. Follow it exactly.
4. `notebooks/templates/exp_template.ipynb` — start from this.
5. `notebooks/exp_016_pool-density-ladder_v2.ipynb` — **the structural model for this notebook.**
   Its cells 03, 04 and 05 are almost exactly what exp_017 needs; reuse their logic.
6. `docs/DATA.md` (verified column schema — not the competition doc) and `docs/ENV.md`
   (verified runtime + library quirks).
7. `ideas.md`, row `idea_053` — the hypothesis this notebook tests.
8. `executed_experiments/exp_016/results.md` — the measured slope this notebook builds on.

## What the experiment is

`exp_014`, `exp_015` and `exp_016` all hard-code `candidate_ppm=10.0`: the Layer B candidate
window is ±10 ppm around the query's neutral mass. Nobody has measured what that window
costs or what a wider one buys.

exp_016 measured the price of density: the learned ranker loses **~0.069 C2 MRR@25 per
doubling of the slate** (0.9278 at K=4 down to 0.3780 at K=1024, mass fill). So widening the
window is not free — it raises recall and grows the slate at the same time, and the slate
growth eats MRR.

**Hypothesis (write it in the header):** there is a candidate-window width that maximises
expected C2 MRR@25, and ±10 ppm is not obviously it. The notebook sweeps the window and
reports, per novelty class, (a) candidate recall — is the true structure inside the window —
and (b) window size. The decision it drives: what `candidate_ppm` every Layer B notebook
should use.

This is a **measurement notebook**: no ranking, no model inference, no GPU. It must run on a
Colab T4 (or CPU) in well under an hour.

## Exactly what to compute

- `CONFIG['runs_on'] = 'colab'`, `seed=42`, `upstream_exp='exp_004'`.
- `CONFIG['ppm_grid'] = [2.5, 5, 10, 15, 20, 30, 40, 60, 100]` — the sweep. No magic numbers
  outside CONFIG.
- Load identities and folds exactly as exp_016 cell 03 does (`canonical_keys.parquet` +
  `fold_assignments.parquet` from the exp_004 Drive directory, the same key spot-check assert,
  the same fingerprint assert against `canonical_keys.meta.json`).
- Build the pool exactly as exp_016 cell 04 does, but **only the mass arrays** —
  `an.make_pool`, `an.mass_array`, `POOL_AT`, `ORDER_MASS`, `SORTED_MASS`,
  `ld.formula_index(pool)`. Do **not** compute fingerprints, the screen index, or load any
  checkpoint; none of it is needed and it is the expensive half of exp_016.
- Build the query set exactly as exp_016 cell 05 does (fold 1, `queries_per_class`,
  `spectra_per_query`, median neutral mass across a molecule's spectra). Raise
  `queries_per_class` to `{'C1': 600, 'C2': 1200, 'C3': 100}` — with no ranking to run, the
  query set can be much larger, and a tighter C2 error bar is the whole point.
- For each query and each ppm in the grid, call
  `fr.mass_window_sorted(SORTED_MASS, ORDER_MASS, qmass, ppm)` and record:
  `n_window` (slate size) and `reachable` (whether `POOL_AT[query_key]` is in the window).
  Compute the window **once per (query, ppm)**; don't recompute per statistic.
- Report per novelty class per ppm: `n_queries`, `recall` (mean of `reachable`), and the
  mean, median and 90th percentile of `n_window`. Print it as one tidy DataFrame.
- Also report the **marginal** view: for each step up the grid, the recall gained and the
  factor the median window grew by.
- Finally, a clearly-labelled **projection** (not a measurement): using exp_016's measured
  −0.069 C2 MRR per slate doubling, project expected C2 MRR at each ppm as
  `mrr_at_ppm10_baseline − 0.069 * log2(median_window_ppm / median_window_ppm10)` and add
  the recall ceiling as a separate column. Label the column `projected_c2_mrr` and state in a
  comment and in the printed output that it is an extrapolation from a single measured slope,
  not an observation. Do not let it drive the verdict on its own.

## Caveat the notebook must state in its own output

Recall here is measured against the **train** pool, whose precursor masses carry the train
set's own annotation error. The hidden test's precursor error is what sub-1011-1 (ppm 10,
LB 0.127) vs sub-1013-1 (ppm 20, LB 0.149) is probing, and it may be worse. So a high recall
at ±10 ppm on the train pool does **not** prove ±10 ppm is safe on the test set — it bounds
the problem from the optimistic side. Print that sentence in the evaluation cell.

## Hard rules you must not break

- **Author is `J`.** In the header, in any byline, in the `results.md` the log cell writes.
  Never your own name, never a model name, never "(for J review)".
- **Do not write `experiments/experiments.csv`.** That row is added at review time (rules §3.4).
- **Cell 00 is generated, never hand-written.** You cannot run `python -m casmi.stamp`, so copy
  cell 00 **verbatim** from `notebooks/exp_016_pool-density-ladder_v2.ipynb` (stamp version
  `9aacb98cdaaa`) and change nothing in it. It is valid only while `src/casmi/` is unchanged —
  so **do not modify anything under `src/casmi/`**. If you believe a change there is needed,
  stop and say so instead; it has to be stamped and re-committed locally.
- **No new code in `src/casmi/`** for the same reason. If a cell body would exceed ~15 lines of
  real logic, say so in the PR rather than inlining a large function.
- RDKit pinned `2026.03.3` in the pip cell. matchms is not needed here; do not install it.
- Every code cell opens with `# [cell NN] Title` and ends with a `print("[cell NN done] ...")`.
  Numbers run in execution order. A cell with no output is a rules violation.
- Any loop over queries wraps in `tqdm(..., miniters=10)`.
- Seeds for `random` and `numpy` in the CONFIG cell. `torch` is not needed; don't import it.
- Cell 02 opens with the runtime guard copied verbatim from `docs/ENV.md` "Runtime contract",
  then `assert paths.ENV == CONFIG['runs_on']`.
- All paths through `casmi.paths`. Never hardcode `/content/...`.
- Last cell writes `results.md` to the Drive `executed_experiments/exp_017/` directory, saves
  artifacts to `ckpts/exp_017/` only, prints a 3-line summary, and reminds the user to download
  the executed notebook.
- Write the .ipynb with `json.dump(nb, f, indent=1, ensure_ascii=False)`.
- **NO MERGES.** Push to a new branch and open a pull request. Never merge it, never push to
  `main`, never enable auto-merge. J reviews and merges every PR himself.
- **No competitor weights, checkpoints, embeddings, precomputed predictions or candidate lists**
  from any other competitor's notebook, Kaggle Dataset or repo — not even for comparison.
- No secrets in the repo.

## Deliverable

One commit on a new branch adding `notebooks/exp_017_candidate-window-curve.ipynb`, and a PR
whose body says what the notebook measures, the hypothesis, what it deliberately does not do
(no ranking, no GPU), and the expected runtime. Nothing else changes — no ledger edits, no
`src/casmi/` edits, no `experiments.csv` row.
