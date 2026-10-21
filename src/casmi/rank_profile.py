"""idea_091: where in the 25 do our correct answers actually land?

The project reports MRR and coverage, and neither separates the two things that can be wrong.
MRR is 1/rank of the *first* hit, so a hit at rank 1 is worth twice one at rank 2 and 21 times
one at rank 21, and an MRR of 0.11 is equally consistent with "we find 11% of answers and always
rank them first" and with "we find 40% and bury them around rank 4". Those two worlds call for
opposite work, and nothing we have run can tell them apart.

The decomposition is exact and needs no model. Let `h` be the share of molecules with a hit
anywhere in the 25. Reorder every list perfectly and each hit moves to rank 1, so MRR becomes
exactly `h`. Therefore:

    1 - h          is the headroom NO re-ranking can reach  (the answer is not in the 25 at all)
    h - MRR        is the headroom perfect re-ranking WOULD reach
    MRR            is what we already have

Every ranking experiment in the project is aimed at `h - MRR`. If that term is small, they are
aimed at nothing. The three sum to 1, which makes the comparison honest: it is the same budget
split three ways, not two numbers on different scales.

All of it reads off saved reciprocal ranks — `rank = 1/rr` exactly, because the metric emits
nothing else — so this runs on reports already on Drive, with no scoring and no model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Rank bands worth distinguishing. The first three are separate because the reciprocal-rank
#: difference between them is larger than everything in the last band put together.
BANDS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 25))


def ranks_from_rr(rr):
    """Exact rank of the first hit, or NaN where there was none. `rank = 1/rr` by definition."""
    rr = np.asarray(rr, dtype=float)
    out = np.full(len(rr), np.nan)
    hit = rr > 0
    out[hit] = np.rint(1.0 / rr[hit])
    return out


def band_of(rank):
    """The band label a rank falls in, or None for a miss."""
    if rank is None or not np.isfinite(rank):
        return None
    for lo, hi in BANDS:
        if lo <= rank <= hi:
            return f'{lo}' if lo == hi else f'{lo}-{hi}'
    return f'>{BANDS[-1][1]}'


def histogram(rr):
    """Molecules per rank band plus `miss`, and the share of total RR each band contributes.

    The second half is the one that changes minds: rank 1 usually holds a minority of the hits
    and a majority of the score, which is why moving a hit from 3 to 1 is worth more than finding
    two new ones at rank 10.
    """
    rr = np.asarray(rr, dtype=float)
    ranks = ranks_from_rr(rr)
    labels = [band_of(r) or 'miss' for r in ranks]
    total = float(rr.sum())
    rows = []
    for lo, hi in BANDS:
        label = f'{lo}' if lo == hi else f'{lo}-{hi}'
        sel = np.array([l == label for l in labels], dtype=bool)
        rows.append(dict(band=label, n=int(sel.sum()),
                         share_of_molecules=float(sel.mean()) if len(rr) else 0.0,
                         rr_mass=float(rr[sel].sum()),
                         share_of_score=float(rr[sel].sum() / total) if total else 0.0))
    miss = np.array([l == 'miss' for l in labels], dtype=bool)
    rows.append(dict(band='miss', n=int(miss.sum()),
                     share_of_molecules=float(miss.mean()) if len(rr) else 0.0,
                     rr_mass=0.0, share_of_score=0.0))
    return pd.DataFrame(rows)


def headroom(rr, seed=42, draws=2000):
    """The three-way split of the budget: unreachable, re-rankable, already held.

    `perfect_rerank_mrr` is the hit rate, because a perfectly ordered list puts every hit it
    contains at rank 1. The bootstrap is over molecules, so the interval on `from_ranking` says
    whether the re-ranking headroom is distinguishable from zero at all.
    """
    rr = np.asarray(rr, dtype=float)
    if not len(rr):
        return dict(n=0, mrr=None, hit_rate=None, from_ranking=None, from_reach=None)
    hit = (rr > 0).astype(float)
    mrr, h = float(rr.mean()), float(hit.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(rr), size=(draws, len(rr)))
    boot = hit[idx].mean(1) - rr[idx].mean(1)
    return dict(n=int(len(rr)), mrr=mrr, hit_rate=h,
                from_ranking=float(h - mrr),
                from_ranking_ci95=np.quantile(boot, [.025, .975]).tolist(),
                from_reach=float(1.0 - h),
                mean_rank_of_hits=float(np.nanmean(ranks_from_rr(rr))) if h else None)


def profile(frame, column='rr', by=None):
    """`headroom` per group — pass `by='novelty'` or `by='answer_source'` to cut it."""
    if by is None:
        return pd.DataFrame([dict(group='all', **headroom(frame[column]))])
    rows = []
    for key, g in frame.groupby(by, sort=True):
        rows.append(dict(group=str(key), **headroom(g[column])))
    return pd.DataFrame(rows)


def verdict(head, cfg):
    """Which kind of work the numbers license, stated before the run rather than after.

    Pre-registered: re-ranking is worth building only if its headroom clears the project's
    standing gain bar with its whole interval AND is the larger of the two terms. Otherwise the
    binding constraint is reach, and a ranking experiment cannot pay for itself whatever it finds.
    """
    if head['mrr'] is None or head['n'] < cfg['decision_min_molecules']:
        return dict(verdict='UNDECIDED', reason='too few molecules', binding=None)
    clears = head['from_ranking_ci95'][0] > cfg['gain_bar']
    larger = head['from_ranking'] > head['from_reach']
    return dict(verdict='RANKING' if clears else 'REACH',
                binding='ranking' if larger else 'reach',
                from_ranking=head['from_ranking'], from_reach=head['from_reach'],
                bar=cfg['gain_bar'], clears_bar=bool(clears),
                note=('re-ranking headroom clears the bar' if clears else
                      're-ranking cannot pay for itself at this hit rate'))
