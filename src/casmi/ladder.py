"""Experiment 016 (idea_051): one shared query set and one shared candidate slate, scored by
every Layer B method, over a ladder of slate sizes.

Why this exists. exp_014 (analog propagation, C2 MRR@25 0.5444) and exp_015 (two-view learned
ranker, 0.7387) were both measured on the train-only pool, where a +-10 ppm window holds about
four structures — their blind baselines, 0.2426 and 0.2590, are essentially 1-in-4. Neither
number survives a PubChem- or COCONUT-scale pool, and neither run says which method DEGRADES
more slowly, which is the thing that predicts the leaderboard.

This module builds slates of a chosen size K around each query's true answer, so one query can
be scored at K = 4 (its natural window) and at K = 1024 and the slope read off. Two
densification modes, deliberately bracketing rather than pretending to one answer:

  'mass'    - fill with the pool structures nearest the query's neutral mass. The hardest
              decoys the pool can offer by mass, but past the window they ARE mass-separable,
              so a method that uses the precursor can still reject them. Optimistic bound.
  'formula' - fill with other structures sharing the query's molecular formula. Genuinely
              indistinguishable by mass, so closer to what a dense real pool feels like. Only
              some formulas have many isomers in a 246,763-structure pool, so this mode
              reports on a subset of queries. Pessimistic bound.

The train pool cannot reach PubChem's isomer density, so a ladder here measures a slope over
the range it can reach. It does not replace the external-pool measurement (idea_006); it says
which channel to invest in without waiting on it.
"""
from __future__ import annotations

import numpy as np


def formula_index(pool):
    """{molecular_formula: ascending pool indices} over rows with a usable formula.

    Keyed on the formula string as the competition data spells it, so two spellings of one
    composition do not pool together. That is the conservative direction here: it can only
    make a 'formula' slate smaller (fewer isomers found), never wrongly call two different
    compositions isomers.
    """
    out: dict[str, list[int]] = {}
    for i, f in enumerate(pool.molecular_formula.to_numpy()):
        if isinstance(f, str) and f:
            out.setdefault(f, []).append(i)
    return {f: np.asarray(v, dtype=np.int64) for f, v in out.items()}


def densify(true_idx, window_ids, k, *, mode, center=None, sorted_mass=None, order=None,
            formula_ids=None, rng=None):
    """A slate of at most `k` DISTINCT pool indices, always containing `true_idx`.

    The query's own +-10 ppm window comes first — that is the natural task — then the slate is
    filled to `k` from the chosen mode. It never samples with replacement: a query whose window
    and formula class can only supply 9 structures is reported at 9, not padded to look like
    1024. That padding is exactly what turned exp_015's "63 decoys" into a handful of repeats
    (idea_050), and a ladder built on it would measure nothing. The caller reads the real slate
    size off `len(...)` and reports it.

    mode='mass' needs `center` (the query's neutral mass) plus `sorted_mass` and `order`, the
    ascending masses and the argsort that produced them, which the notebook already holds for
    window lookups. mode='formula' needs `formula_ids` for the query's formula, and uses `rng`
    to choose among isomers when there are more than `k`.
    """
    if mode not in ('mass', 'formula'):
        raise ValueError(f"mode must be 'mass' or 'formula', got {mode!r}")
    true_idx = int(true_idx)
    slate = [true_idx]
    seen = {true_idx}
    for i in (int(x) for x in window_ids):
        if i not in seen:
            seen.add(i)
            slate.append(i)
    need = k - len(slate)
    if need <= 0:
        return np.asarray(slate[:k], dtype=np.int64)

    if mode == 'formula':
        if formula_ids is None:
            raise ValueError("mode='formula' needs formula_ids from formula_index(pool)")
        extra = np.asarray([int(i) for i in formula_ids if int(i) not in seen], dtype=np.int64)
        if len(extra) > need:
            extra = (np.sort(rng.choice(extra, size=need, replace=False)) if rng is not None
                     else extra[:need])
        slate += [int(i) for i in extra]
        return np.asarray(slate, dtype=np.int64)

    if center is None or sorted_mass is None or order is None:
        raise ValueError("mode='mass' needs center, sorted_mass and order")
    # Walk outward from the query's mass in the sorted view, nearest first. O(log N + k), and
    # it uses the query's own mass rather than the answer's, which is what a method actually
    # sees at inference.
    hi = int(np.searchsorted(sorted_mass, center))
    lo = hi - 1
    while len(slate) < k and (lo >= 0 or hi < len(order)):
        take_hi = (lo < 0 or (hi < len(order) and
                              abs(sorted_mass[hi] - center) <= abs(center - sorted_mass[lo])))
        if take_hi and hi < len(order):
            i = int(order[hi]); hi += 1
        elif lo >= 0:
            i = int(order[lo]); lo -= 1
        else:
            break
        if i not in seen:
            seen.add(i)
            slate.append(i)
    return np.asarray(slate, dtype=np.int64)


def ladder_plan(ks, modes, methods):
    """The (mode, K, method) passes in one fixed, printable order.

    Kept out of the notebook so its progress output and its resume logic both read one
    explicit list instead of three nested loops.
    """
    return [dict(mode=str(mode), k=int(k), method=str(m))
            for mode in modes for k in sorted(int(x) for x in ks) for m in methods]
