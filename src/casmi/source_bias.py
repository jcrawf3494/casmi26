"""exp_031: does the path-B ranker penalise external-pool structures? (2026-10-20)

exp_027's path-B review records the hazard. Every training positive was a train structure and
every COCONUT-only structure appeared solely as a decoy, so the ranker can learn "COCONUT-style
means wrong" and would then bury exactly the hidden class-2 answers path B exists to retrieve.
The competitor review (docs/competitor_review_2026-10-11.md §5) records the same defect measured
in someone else's harness: provenance that correlates with the label took a holdout from an honest
0.55 to 0.94.

Two measurements settle it, on one honest pool (`pool_cv`) and one query set:

- `paired_rr` / `decide_bias` — the same molecules ranked by the path-A ranker (which never saw
  COCONUT) and by the path-B ranker. Both arms search the identical honest pool, so the only
  difference is the weights. A positive A-minus-B delta on the molecules reachable only through
  COCONUT is the bias, in the units the competition scores.
- `source_score_gap` — within each query's own window, the standardised score the ranker gives
  external-source candidates minus the score it gives train-source ones. This needs no second
  model and reads the mechanism directly: a negative gap is the ranker discounting a candidate
  for its provenance.

Neither function fits a model or chooses a threshold: the bar lives in the notebook CONFIG and is
pre-registered, and `decide_bias` only compares a bootstrap interval against it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import experiment_validation as ev
from . import fp_ranker as fr
from . import ranker_prod as rp
from .metric import reciprocal_rank


def paired_rr(predictions_a, predictions_b, answers, keys, reachable=None, classes=None):
    """Per-molecule reciprocal rank under both arms, paired on the molecule.

    `reachable` marks the molecules the pool can actually answer and `classes` their novelty
    stratum; both are carried through so the caller can cut the delta by either without
    re-ranking.
    """
    rows = []
    for key in list(keys):
        rows.append(dict(canonical_key=key,
                         novelty=(classes or {}).get(key),
                         in_pool=bool((reachable or {}).get(key, True)),
                         rr_a=reciprocal_rank(predictions_a.get(key, ()), answers[key]),
                         rr_b=reciprocal_rank(predictions_b.get(key, ()), answers[key])))
    return pd.DataFrame(rows)


def delta_interval(rows, seed=42, draws=2000):
    """Mean rr_a - rr_b over the given molecules, with a paired bootstrap interval.

    Positive means the path-A ranker places the true structure higher, which is the direction
    source bias in the path-B ranker would produce.
    """
    if not len(rows):
        return dict(n=0, estimate=None, ci95=None, mean_a=None, mean_b=None)
    stats = ev.paired_interval(rows.rr_a.to_numpy(dtype=float)[None, :],
                               rows.rr_b.to_numpy(dtype=float)[None, :], seed=seed, draws=draws)
    return dict(n=int(len(rows)), estimate=stats['estimate'], ci95=stats['ci95'],
                mean_a=float(rows.rr_a.mean()), mean_b=float(rows.rr_b.mean()))


def window_scores(models, rows, pool, cfg, device='cpu'):
    """The ranker's raw two-view score for every candidate in one molecule's window.

    Returns (pool row indices, scores). Mirrors `ranker_prod.rank_molecule_ids` up to the sort,
    which is what lets the gap below be read on the same scale the ranking uses.
    """
    masses = [m for m in (rp.query_mass(r, cfg) for r in rows) if np.isfinite(m)]
    if not masses:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    mass = float(np.median(masses))
    ids = pool.window(mass, cfg['candidate_ppm'])
    if not len(ids):
        return ids, np.empty(0, dtype=float)
    single, merged = rp.embed(models, rows, mass, cfg, device)
    return ids, np.asarray(fr.two_view_scores(single, merged, pool.fps(ids)), dtype=float)


def standardised_gap(scores, is_external):
    """(mean external - mean train) score, in standard deviations of this window's own scores.

    A window holding only one source, or no score spread, yields NaN: there is nothing to compare.
    Standardising per window is what makes the gaps comparable across molecules, whose score
    scales differ with slate size.
    """
    scores, is_external = np.asarray(scores, dtype=float), np.asarray(is_external, dtype=bool)
    if len(scores) != len(is_external) or not is_external.any() or is_external.all():
        return np.nan
    spread = scores.std()
    if not np.isfinite(spread) or spread <= 0:
        return np.nan
    return float((scores[is_external].mean() - scores[~is_external].mean()) / spread)


def source_score_gap(models, groups, keys, pool, cfg, device='cpu', progress=lambda x: x):
    """Per-query standardised external-minus-train score gap, and the window's source mix."""
    external = np.asarray(pool.frame.source.to_numpy() == 'external', dtype=bool)
    rows = []
    for key in progress(list(keys)):
        spectra = [r for _, r in groups[key].head(cfg['spectra_eval']).iterrows()]
        ids, scores = window_scores(models, spectra, pool, cfg, device)
        flags = external[np.asarray(ids, dtype=np.int64)] if len(ids) else np.empty(0, dtype=bool)
        rows.append(dict(canonical_key=key, window=int(len(ids)),
                         n_external=int(flags.sum()), n_train=int((~flags).sum()),
                         gap=standardised_gap(scores, flags)))
    return pd.DataFrame(rows)


def gap_interval(rows, seed=42, draws=2000):
    """Mean score gap over the queries where it is defined, with a bootstrap interval."""
    values = rows.gap.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, estimate=None, ci95=None)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(draws, len(values)), replace=True).mean(1)
    return dict(n=int(len(values)), estimate=float(values.mean()),
                ci95=np.quantile(boot, [.025, .975]).tolist())


def decide_bias(delta, cfg, decision_grade=True):
    """Pre-registered: is the path-B ranker's source bias real and worth retraining for?

    SUPPORTED (the bias is real) when the paired delta's lower bound clears `bias_bar`; REJECTED
    when its upper bound is below the bar, which retires the retrain. Too few molecules, or a
    Good-tier smoke run, is INCONCLUSIVE by construction.
    """
    bar = float(cfg['bias_bar'])
    grade = decision_grade and cfg.get('tier') != 'Good' and delta['n'] >= cfg['decision_min_molecules']
    verdict = ev.gate_intervals([(delta, bar)], decision_grade=grade)
    return dict(verdict=verdict, bias_bar=bar, delta=delta, n=delta['n'],
                decision_grade=bool(grade))
