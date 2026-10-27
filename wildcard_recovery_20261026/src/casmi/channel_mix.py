"""exp_034: do the two Layer B channels fail on the same molecules? (idea_083, 2026-10-21)

exp_031 v3 and exp_032 v2 ranked the **same** 900 held-out molecules against the **same** honest
train + COCONUT pool, with the same seed, fold and library exclusion, and both runs saved a
per-molecule reciprocal rank: `arm_report.parquet` (ranker arms A and B) and
`propagation_report.parquet` (analog propagation and its mass-only control). Their headline numbers
landed 0.009 apart — ranker-b 0.1115, propagation 0.1028 — which says nothing about whether they
answer the same molecules.

That is the question a second lead in exp_028 turns on, and it needs no scoring: joining the two
reports on `canonical_key` gives the per-molecule outcome under each channel, so this module is a
join and some arithmetic over it. Two quantities come out:

- **Complementarity.** How many molecules each channel hits alone. A channel that hits nothing the
  other misses cannot pay for a slot, however good its average.
- **The oracle.** Per molecule, the better of the two reciprocal ranks. No fusion rule can beat it,
  so the oracle minus the best single channel is an **upper bound** on what fusing could ever buy,
  and the pre-registered gate reads that bound: below the bar, fusion is settled without building
  it; above the bar, a real fusion rule is worth writing.

Neither report keeps its candidate list, so a fused MRR cannot be computed here — only the bound.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RANKER_COLUMN = dict(a='rr_a', b='rr_b')


def join_reports(arm_report, propagation_report, ranker='b'):
    """One row per molecule with the ranker's and propagation's reciprocal ranks side by side.

    Only molecules present in both reports are kept, and the join asserts they are the same query
    set rather than silently intersecting two different ones: the whole comparison rests on that.
    """
    column = RANKER_COLUMN[ranker]
    left = arm_report[['canonical_key', 'novelty', 'in_pool', column]].rename(
        columns={column: 'rr_ranker'})
    right = propagation_report[['canonical_key', 'rr', 'rr_mass']].rename(
        columns={'rr': 'rr_analog', 'rr_mass': 'rr_mass_only'})
    if set(left.canonical_key) != set(right.canonical_key):
        raise ValueError('the two reports are not the same query set: '
                         f'{len(set(left.canonical_key) ^ set(right.canonical_key))} keys differ')
    out = left.merge(right, on='canonical_key', how='inner', validate='one_to_one')
    return out.sort_values('canonical_key').reset_index(drop=True)


def hit_table(rows, by=None):
    """Hit counts split by which channel found the answer in its 25 slots.

    A "hit" is a non-zero reciprocal rank, which is what a slot in the submission is worth caring
    about; `only_*` is the complementarity the fusion argument needs.
    """
    groups = [(None, rows)] if by is None else list(rows.groupby(by, sort=True))
    out = []
    for name, part in groups:
        ranker, analog = part.rr_ranker > 0, part.rr_analog > 0
        row = dict(n=int(len(part)),
                   ranker=int(ranker.sum()), analog=int(analog.sum()),
                   both=int((ranker & analog).sum()),
                   only_ranker=int((ranker & ~analog).sum()),
                   only_analog=int((~ranker & analog).sum()),
                   neither=int((~ranker & ~analog).sum()))
        row['union'] = row['both'] + row['only_ranker'] + row['only_analog']
        if by is not None:
            row = dict({by: name}, **row)
        out.append(row)
    return pd.DataFrame(out)


def oracle_frame(rows):
    """Adds the per-molecule oracle: the better of the two channels, which fusion cannot beat."""
    out = rows.copy()
    out['rr_oracle'] = np.maximum(out.rr_ranker.to_numpy(dtype=float),
                                  out.rr_analog.to_numpy(dtype=float))
    out['better'] = np.where(out.rr_analog > out.rr_ranker, 'analog',
                             np.where(out.rr_ranker > out.rr_analog, 'ranker', 'tie'))
    return out


def oracle_gain_interval(rows, seed=42, draws=2000):
    """Paired oracle-minus-best-single-channel interval: the ceiling on fusing the two.

    The "best single channel" is whichever of the two has the higher mean on these molecules, not a
    per-molecule choice — picking per molecule is the oracle itself.
    """
    from . import experiment_validation as ev
    if not len(rows):
        return dict(n=0, estimate=None, ci95=None, best_channel=None,
                    mean_oracle=None, mean_best=None)
    frame = oracle_frame(rows)
    best = 'ranker' if frame.rr_ranker.mean() >= frame.rr_analog.mean() else 'analog'
    baseline = frame.rr_ranker if best == 'ranker' else frame.rr_analog
    stats = ev.paired_interval(frame.rr_oracle.to_numpy(dtype=float)[None, :],
                               baseline.to_numpy(dtype=float)[None, :], seed=seed, draws=draws)
    return dict(n=int(len(frame)), estimate=stats['estimate'], ci95=stats['ci95'],
                best_channel=best, mean_oracle=float(frame.rr_oracle.mean()),
                mean_best=float(baseline.mean()))


def decide_mix(oracle, cfg, decision_grade=True):
    """Pre-registered: can fusing the two channels buy at least `mix_bar` MRR@25, at best?

    SUPPORTED means the ceiling clears the bar, so a fusion rule is worth building — not that any
    particular rule reaches it. REJECTED means no rule can, and the second lead is settled.
    """
    from . import experiment_validation as ev
    bar = float(cfg['mix_bar'])
    grade = (decision_grade and cfg.get('tier') != 'Good'
             and oracle['n'] >= cfg['decision_min_molecules'])
    verdict = (ev.gate_intervals([(oracle, bar)], decision_grade=grade)
               if oracle['ci95'] else 'INCONCLUSIVE')
    return dict(verdict=verdict, mix_bar=bar, oracle=oracle, n=oracle['n'],
                decision_grade=bool(grade))
