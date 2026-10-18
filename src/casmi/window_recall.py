"""exp_024 (idea_053): what does a +-N ppm candidate window cost in true answers?

Every Layer B notebook in this repo hard-codes `candidate_ppm=10`. Layer A's only real
lift in exp_002 came from widening its library window from 10 to 20 ppm, which raises an
unmeasured question: does the Layer B retrieval window drop true answers BEFORE any ranker
sees them? No amount of reranking recovers a candidate that was never retrieved, so this
is logically upstream of exp_014/015/016 and of every slate experiment after them.

What this measures. For each held-out report molecule, the query neutral mass as inference
computes it (precursor m/z + adduct, pooled across the molecule's spectra) against each
candidate's mass computed from its STRUCTURE (`ownweights.structure_mass`, the correction
the exp_021 audit required). Window membership uses `fp_ranker.mass_window_sorted`, the
same function the ranker calls, so the number is the ranker's own recall and not a
re-derivation of it.

What this does NOT measure. The pool here is train-only, so a C3 structure is absent by
construction and its window recall is zero for a reason that has nothing to do with ppm.
The standing hazard of PROJECT_STATE §3 applies in full: C1/C2 report structures are in
the pool by construction, so this bounds the window's contribution to recall loss and
says nothing about database coverage.

No training, no checkpoint, no external data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ownweights as ow, experiment_validation as ev
from .fp_ranker import mass_window_sorted


def prepare_pool(data, cfg, out, progress=lambda x: x):
    """Candidate pool and held-out records, without the supervised feature tensors.

    `audited_experiments.prepare_models` also builds histogram/peak tensors for every
    training molecule, which a measurement-only notebook never uses and which dominates its
    runtime. This builds the three things exp_024 and exp_025 actually need: the C1+C2
    structure pool with STRUCTURE-derived masses, and one record per CALIBRATION and per
    REPORT molecule carrying the neutral mass inference would compute from its precursors.

    Both held-out roles are built because exp_025 chooses its threshold on calibration and
    evaluates the frozen choice on report. Selecting and reporting on the same rows is the
    defect the exp_017 audit found; building only `report` here is what made it easy to
    repeat (found in review, 2026-10-18).
    """
    frame = data['frame']
    base = frame[frame.novelty.isin(['C1', 'C2'])]
    pool = []
    for key, group in progress(list(base.groupby('canonical_key', sort=True))):
        smiles = str(min(group.normalized_smiles))
        mass = ow.structure_mass(smiles)
        if np.isfinite(mass):
            pool.append(dict(key=key, smiles=smiles, mass=float(mass)))
    data['pool'] = pool
    pool_keys = {p['key'] for p in pool}
    counts = dict(pool=len(pool),
                  dropped_unparsed=int(base.canonical_key.nunique() - len(pool)))
    for role, group_key in (('report', 'report_groups'), ('cal', 'cal_groups')):
        records = []
        for key, group in progress(data[group_key]):
            records.append(dict(key=key, smiles=str(min(group.normalized_smiles)),
                                novelty=str(group.iloc[0].novelty),
                                adduct=str(group.iloc[0].adduct),
                                formula=group.iloc[0].molecular_formula,
                                mass=float(ow.group_neutral_mass(group))))
        data[role] = records
        counts[role] = len(records)
        counts[f'{role}_in_pool'] = sum(r['key'] in pool_keys for r in records)
    ev.atomic_json(counts, out / 'pool_counts.json')
    print('Pool/query counts:', counts, flush=True)
    return data


def pool_mass_index(pool):
    """Ascending structure masses plus the argsort that produced them, for window lookups."""
    masses = np.asarray([r['mass'] for r in pool], dtype=float)
    order = np.argsort(np.where(np.isfinite(masses), masses, np.inf), kind='stable')
    return masses, order, masses[order]


def query_rows(data, cfg, role='report'):
    """One row per held-out molecule of `role`: the mass inference sees, and where the truth really sits.

    `true_index` is the pool row holding this molecule's own structure, or None when the pool
    does not contain it at all (every C3 molecule, by construction). `ppm_error` is the signed
    error of the inference-time mass against the true structure's exact mass — the quantity
    that actually decides how wide a window has to be.
    """
    index = {r['key']: i for i, r in enumerate(data['pool'])}
    rows = []
    for record in data[role]:
        true_index = index.get(record['key'])
        qmass = float(record['mass'])
        tmass = float(data['pool'][true_index]['mass']) if true_index is not None else np.nan
        error = ((qmass - tmass) / tmass * 1e6
                 if np.isfinite(qmass) and np.isfinite(tmass) and tmass > 0 else np.nan)
        rows.append(dict(key=record['key'], novelty=record['novelty'], adduct=record['adduct'],
                         mass=qmass, true_index=true_index, true_mass=tmass,
                         ppm_error=error, in_pool=true_index is not None,
                         usable=bool(np.isfinite(qmass) and qmass > 0)))
    unusable = [r for r in rows if not r['usable']]
    if len(unusable) > cfg['max_missing_mass_fraction'] * max(len(rows), 1):
        raise ValueError(f'{len(unusable)}/{len(rows)} {role} molecules have no usable neutral '
                         'mass; check the adduct vocabulary before reading any recall number')
    return rows


def sweep_windows(rows, pool, cfg, progress=lambda x: x):
    """Window size and truth-membership for every (molecule, ppm) pair on the grid."""
    _, order, sorted_mass = pool_mass_index(pool)
    grid = sorted(float(p) for p in cfg['ppm_grid'])
    out = []
    for row in progress(rows):
        if not row['usable']:
            continue
        for ppm in grid:
            window = mass_window_sorted(sorted_mass, order, row['mass'], ppm)
            hit = row['true_index'] is not None and int(row['true_index']) in set(int(i) for i in window)
            out.append(dict(key=row['key'], novelty=row['novelty'], ppm=ppm,
                            n_window=int(len(window)), hit=int(hit), in_pool=int(row['in_pool'])))
    return pd.DataFrame(out)


def summarize(sweep, cfg):
    """Recall and slate cost per (novelty, ppm), plus the pool-reachable conditional recall.

    `recall` counts every report molecule of the class, so C3 reads 0 by construction.
    `recall_in_pool` conditions on the pool actually holding the structure, which is the
    number that isolates the window's own contribution.
    """
    if sweep.empty:
        return pd.DataFrame()
    grouped = sweep.groupby(['novelty', 'ppm'], sort=True)
    table = grouped.agg(n=('hit', 'size'), recall=('hit', 'mean'),
                        n_in_pool=('in_pool', 'sum'),
                        median_window=('n_window', 'median'),
                        mean_window=('n_window', 'mean')).reset_index()
    reachable = sweep[sweep.in_pool == 1]
    if not reachable.empty:
        cond = (reachable.groupby(['novelty', 'ppm'], sort=True)
                .hit.mean().rename('recall_in_pool').reset_index())
        table = table.merge(cond, on=['novelty', 'ppm'], how='left')
    else:
        table['recall_in_pool'] = np.nan
    base = table[table.ppm == float(cfg['base_ppm'])][['novelty', 'median_window']]
    base = base.rename(columns={'median_window': '_base_window'})
    table = table.merge(base, on='novelty', how='left')
    table['window_growth'] = table.median_window / table._base_window.replace(0, np.nan)
    return table.drop(columns='_base_window')


def ppm_error_quantiles(rows, cfg):
    """Where the observed mass error actually lives — the direct answer to 'how wide?'.

    Reported on molecules whose structure is in the pool, since an error needs a truth to
    be measured against. The quantiles say which window a given recall target requires,
    independently of the pool's density.
    """
    errors = np.asarray([r['ppm_error'] for r in rows
                         if r['in_pool'] and np.isfinite(r['ppm_error'])], dtype=float)
    if not len(errors):
        return dict(n=0, quantiles={}, over_base=None)
    qs = {str(q): float(np.quantile(np.abs(errors), q)) for q in cfg['error_quantiles']}
    return dict(n=int(len(errors)), median_signed=float(np.median(errors)),
                quantiles=qs,
                over_base=float(np.mean(np.abs(errors) > float(cfg['base_ppm']))),
                over_target=float(np.mean(np.abs(errors) > float(cfg['target_ppm']))))


def decide_window(sweep, rows, cfg, out):
    """Pre-registered: does widening base -> target recover C2 answers, and at what cost?

    Paired over molecules (the same query is scored at both windows), so the interval is a
    within-molecule comparison and not two independent recall estimates.
    """
    cls = cfg['decision_class']
    base, target = float(cfg['base_ppm']), float(cfg['target_ppm'])
    frame = sweep[(sweep.novelty == cls) & (sweep.ppm.isin([base, target]))]
    pivot = frame.pivot_table(index='key', columns='ppm', values='hit', aggfunc='max')
    decision_grade = (cfg['tier'] != 'Good' and len(pivot) >= cfg['decision_min_per_class']
                      and {base, target}.issubset(set(pivot.columns)))
    if not decision_grade:
        interval = dict(n=int(len(pivot)), seeds=1, estimate=None, ci95=None,
                        reason='insufficient report molecules or exploratory tier')
    else:
        interval = ev.paired_interval(pivot[target].to_numpy(dtype=float)[None, :],
                                      pivot[base].to_numpy(dtype=float)[None, :],
                                      seed=cfg['bootstrap_seed'], draws=cfg['bootstrap_draws'])
    verdict = ev.gate_intervals([(interval, cfg['min_recall_gain'])], decision_grade)
    table = summarize(sweep, cfg)
    cost = table[(table.novelty == cls) & (table.ppm == target)].window_growth
    results = dict(verdict=verdict, decision_class=cls, base_ppm=base, target_ppm=target,
                   min_recall_gain=cfg['min_recall_gain'], paired_recall_gain=interval,
                   median_window_growth=(float(cost.iloc[0]) if len(cost) and
                                         np.isfinite(cost.iloc[0]) else None),
                   per_class=table.to_dict('records'),
                   mass_error=ppm_error_quantiles(rows, cfg),
                   wilson_recall={
                       f'{c}@{p:g}': ev.recall_interval(
                           sweep[(sweep.novelty == c) & (sweep.ppm == p)].hit.to_numpy())
                       for c in ('C1', 'C2', 'C3') for p in (base, target)},
                   scope=ev.PROXY_NOTE)
    ev.atomic_json(ev.json_safe(results), out / 'window_recall.json')
    ow.save_frame_atomic(sweep, out / 'window_sweep.parquet')
    ow.save_frame_atomic(table, out / 'window_summary.parquet')
    return results
