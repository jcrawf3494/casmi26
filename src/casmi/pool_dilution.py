"""exp_048: what a denser candidate pool costs before we build one (idea_115).

`pubchem_slice` records the published outcome of the obvious aggressive move: "Two teams added
PubChem whole and gained +0.001 to +0.002: 120M structures put thousands of candidates in every
mass window and the ranker drowns." Our own numbers say the same thing from the other side --
exp_043 v2 found the ranker's same-formula advantage is largest on molecules with few competitors
and smallest on those with many.

A bigger pool therefore buys reach and sells ranking at the same time, and the net is a property
of OUR scorer, not of PubChem. So measure the scorer's decay first, on the pool we already have,
and let that decide whether a 120M-structure build is worth the days it costs:

    MRR(window size) measured by padding each query's real window with mass-compatible
    structures the pool already contains, at several dilution factors.

Padding, not sampling a bigger database, is what makes this cheap and fair. `nearest` padding
adds the mass-nearest rows outside the window, which is what a denser database actually
contributes; `random` padding adds uniformly drawn rows as the uninformative control. The answer
is never removed and never re-inserted, so the only thing that changes between factors is how
many wrong candidates the scorer must beat.

The gate is a projection, and it is stated as one: `project` extrapolates the measured decay to a
target window size and `decide` passes only if the projected ranking at that density, times the
coverage such a pool would reach, beats today's product by the bar. A projection is evidence for
spending a build, never a result -- the build itself is the experiment that measures the pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import next72 as n72
from .fusion_gate import reciprocal_rank   # key-based: pool keys ARE metric keys

PAD_MODES = ('nearest', 'random')


# ---- diluting one window ---------------------------------------------------------------------

def dilute(window, pool, factor, rng, mode='nearest', mass=None):
    """`window` padded to `factor` times its size with pool rows that are not already in it.

    The real window is always a subset of the diluted one, so a query's answer cannot be lost by
    dilution and the arms stay paired. Returns the real window unchanged when the pool has nothing
    left to add.
    """
    if mode not in PAD_MODES:
        raise ValueError(f'mode must be one of {PAD_MODES}, not {mode!r}')
    window = np.asarray(window, dtype='int64')
    target = int(round(len(window) * float(factor)))
    extra = target - len(window)
    if len(window) == 0 or extra <= 0:
        return window
    present = set(window.tolist())
    if mode == 'nearest':
        centre = float(mass) if mass is not None else float(pool.mass[window].mean())
        pos = int(np.searchsorted(pool.mass, centre))
        lo, hi = pos, pos
        picks = []
        while len(picks) < extra and (lo > 0 or hi < len(pool.mass) - 1):
            if lo > 0:
                lo -= 1
                if lo not in present:
                    picks.append(lo)
            if hi < len(pool.mass) - 1 and len(picks) < extra:
                hi += 1
                if hi not in present:
                    picks.append(hi)
        chosen = np.asarray(picks[:extra], dtype='int64')
    else:
        pool_rows = np.setdiff1d(np.arange(len(pool.mass), dtype='int64'), window,
                                 assume_unique=False)
        if len(pool_rows) == 0:
            return window
        chosen = rng.choice(pool_rows, size=min(extra, len(pool_rows)), replace=False)
    return np.concatenate([window, chosen])


# ---- the decay curve -------------------------------------------------------------------------

def curve(score_fn, queries, pool, cfg, progress=lambda x, **k: x):
    """Reciprocal rank per query at every dilution factor, with the window size it faced.

    `score_fn(query, indices) -> scores` is the scorer under test and is handed the same pool
    rows at every factor, so it cannot tell which arm it is scoring. Factor 1.0 is the honest
    baseline and must be present in `cfg['dilution_factors']`.
    """
    if 1.0 not in tuple(cfg['dilution_factors']):
        raise ValueError("cfg['dilution_factors'] must include 1.0, the undiluted baseline")
    rng = np.random.default_rng(cfg['seed'])
    rows = []
    for query in progress(list(queries)):
        base = pool.window(query['mass'], cfg['candidate_ppm'])
        if len(base) == 0:
            continue
        reachable = query['canonical_key'] in {pool.keys[i] for i in base}
        for factor in cfg['dilution_factors']:
            indices = dilute(base, pool, factor, rng, cfg['pad_mode'], query['mass'])
            scores = np.asarray(score_fn(query, indices), dtype=float)
            order = indices[np.argsort(-scores, kind='stable')][:cfg['n_slots']]
            rows.append(dict(canonical_key=query['canonical_key'], factor=float(factor),
                             window=int(len(indices)), reachable=reachable,
                             rr=reciprocal_rank([pool.keys[i] for i in order],
                                                query['canonical_key'])))
    return pd.DataFrame(rows)


def decay_table(result, cfg):
    """Mean reciprocal rank and median window per factor, over the reachable queries only.

    Unreachable queries score 0 at every factor and would dilute the decay with a constant, which
    is exactly the confusion between coverage and ranking this project has corrected twice.
    """
    reachable = result[result.reachable]
    if not len(reachable):
        return pd.DataFrame(columns=['factor', 'n', 'median_window', 'ranking_given_reach'])
    grouped = reachable.groupby('factor', sort=True)
    table = grouped.agg(n=('rr', 'size'), median_window=('window', 'median'),
                        ranking_given_reach=('rr', 'mean')).reset_index()
    base = table.loc[table.factor == 1.0, 'ranking_given_reach'].iloc[0]
    table['relative'] = table.ranking_given_reach / base if base else np.nan
    paired = []
    wide = reachable.pivot_table(index='canonical_key', columns='factor', values='rr')
    for factor in table.factor:
        paired.append(n72.interval(wide[factor], wide[1.0], cfg['seed'], cfg['bootstrap_draws'])
                      if factor != 1.0 else dict(n=len(wide), estimate=0.0, ci95=[0.0, 0.0]))
    table['paired_vs_undiluted'] = paired
    return table


def fit_decay(table):
    """Least-squares slope of ranking against log2 window size: MRR lost per doubling.

    Returned as a negative number when ranking falls with density, which is the expected sign.
    Needs at least two distinct window sizes; returns None otherwise.
    """
    work = table.dropna(subset=['median_window', 'ranking_given_reach'])
    work = work[work.median_window > 0]
    if work.median_window.nunique() < 2:
        return None
    x = np.log2(work.median_window.to_numpy(dtype=float))
    y = work.ranking_given_reach.to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(per_doubling=float(slope), intercept=float(intercept),
                r2=float(1.0 - ((y - pred) ** 2).sum() / ss_tot) if ss_tot > 0 else None,
                doublings_measured=float(x.max() - x.min()))


def project(fit, table, target_window):
    """Projected ranking given reach at `target_window`, and how far past the data it reaches.

    `extrapolation_doublings` is the honest health warning: a projection two doublings past the
    measured range is an estimate, and one eight doublings past it is a guess.
    """
    if fit is None or target_window <= 0:
        return None
    measured_max = float(table.median_window.max())
    doublings = float(np.log2(target_window) - np.log2(max(measured_max, 1.0)))
    value = fit['intercept'] + fit['per_doubling'] * np.log2(target_window)
    return dict(target_window=float(target_window), projected=float(np.clip(value, 0.0, 1.0)),
                extrapolation_doublings=doublings, clipped=bool(value < 0.0 or value > 1.0))


# ---- the decision ----------------------------------------------------------------------------

def decide(table, fit, cfg):
    """Does a denser pool pay for THIS scorer, at the coverage such a pool would reach?

    The product that matters is `coverage * ranking_given_reach`, so a pool that doubles coverage
    while halving ranking is worth nothing. `cfg['target_coverage']` is what a PubChem-density
    pool is assumed to reach and `cfg['current_coverage']` is what today's pool measures; both are
    inputs, not findings, and the verdict names them.
    """
    if fit is None or not len(table):
        return dict(verdict='INCONCLUSIVE', reason='fewer than two window sizes measured')
    projection = project(fit, table, cfg['target_window'])
    base_ranking = float(table.loc[table.factor == 1.0, 'ranking_given_reach'].iloc[0])
    today = cfg['current_coverage'] * base_ranking
    projected = cfg['target_coverage'] * projection['projected']
    enough = (cfg['tier'] != 'Good'
              and int(table.loc[table.factor == 1.0, 'n'].iloc[0]) >= cfg['decision_min_queries'])
    gain = projected - today
    verdict = ('INCONCLUSIVE' if not enough else
               'SUPPORTED' if gain > cfg['gain_bar'] else
               'REJECTED' if gain < 0 else 'INCONCLUSIVE')
    return dict(verdict=verdict, honest_c2_today=today, honest_c2_projected=projected,
                projected_gain=gain, bar=cfg['gain_bar'], projection=projection,
                decay_per_doubling=fit['per_doubling'], r2=fit['r2'],
                base_ranking_given_reach=base_ranking,
                assumed_coverage=dict(today=cfg['current_coverage'],
                                      target=cfg['target_coverage']),
                scope='A PROJECTION, not a measured pool. Coverage figures are assumptions stated '
                      'in CONFIG, not findings of this run. SUPPORTED means the build is worth '
                      'its days, never that the gain is real: the build measures the pool. '
                      'Padding is drawn from the existing pool, so it understates a real '
                      'database whose extra structures are chemically different.')
