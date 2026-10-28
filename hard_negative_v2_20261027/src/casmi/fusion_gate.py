"""Experiment 030: calibrate the Layer A / ranker fusion gate on held-out molecules (idea_074).

exp_028 path A (sub-1019-1, LB 0.148) routed all 400 test molecules to Layer A: with entropy
similarity over a 2.4M-spectrum library, every molecule finds some spectrum at or above the
untuned gate of 0.7, so the ranker never led and its best guess sat at rank 4 at most.

The gate has to come from data. Each held-out molecule is scored twice from ONE Layer A pass:

- `in_library` (the hidden class-1 stand-in): the molecule's own library is held out, so the
  structure is reachable only through other libraries' spectra. Only structures with spectra in
  at least two libraries qualify. The ranker searches exp_027's packaged pool, which holds them.
- `not_in_library` (the class-2 stand-in): the true structure is deleted from Layer A's hits,
  which is exactly what removing all its spectra from the library would return, since every
  candidate is scored independently. The ranker searches the honest pool (`pool_cv`), where the
  structure is reachable only if COCONUT holds it.

Class 3 is absent from both the library and COCONUT, so both channels score 0 on it whatever the
gate; it drops out of the objective. Everything here works on metric keys, so no SMILES is
re-canonicalized inside the sweep.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import experiment_validation as ev
from . import layer_a as la
from . import ranker_prod as rp

SCENARIOS = ('in_library', 'not_in_library')


def layer_a_scores(index, rows, cfg):
    """{key: best similarity} over a molecule's spectra, each with its own library held out."""
    return la.fuse_max(
        index.match(r.ms2_mzs, r.ms2_normalized_intensities, r.ionization_mode, r.adduct,
                    r.precursor_mz, same_adduct=cfg['match_same_adduct'], exclude_lib=r.ingest_lib)
        for r in rows)


def layer_a_view(scores, answer, remove, top_n):
    """Layer A's ranked keys and top similarity; `remove` deletes the answer (class-2 stand-in)."""
    scores = {k: v for k, v in scores.items() if not (remove and k == answer)}
    ranked = la.rank_keys(scores, top_n)
    return ranked, (float(scores[ranked[0]]) if ranked else None)


def ranker_keys(models, rows, pool, cfg, device='cpu', n=25):
    """The ranker's top `n` metric keys for one molecule (pool keys are already unique)."""
    ordered, _ = rp.rank_molecule_ids(models, rows, pool, cfg, device, n)
    return [pool.keys[i] for i in ordered[:n]]


def dedupe_keys(keys, n=25):
    out, seen = [], set()
    for k in keys:
        if k not in seen:
            seen.add(k); out.append(k)
            if len(out) == n:
                break
    return out


def reciprocal_rank(keys, answer, n=25):
    for i, k in enumerate(keys[:n], start=1):
        if k == answer:
            return 1.0 / i
    return 0.0


def fused_rr(row, gate, n=25):
    """Reciprocal rank of the answer in the fused list one gate setting produces for one row."""
    keys = dedupe_keys(rp.fuse_order(row['layer_a'], row['top'], row['ranker'], gate), n)
    return reciprocal_rank(keys, row['answer'], n)


def gate_grid(cfg):
    """Every (tau, lead_a, lead_ranker) setting the sweep scores, the baseline included."""
    taus = sorted(set(np.round(np.arange(cfg['tau_min'], cfg['tau_max'] + 1e-9, cfg['tau_step']), 4))
                  | {float(cfg['baseline']['fusion_tau']), float(cfg['tau_never'])})
    grid = [dict(fusion_tau=float(t), fusion_lead_a=a, fusion_lead_ranker=r)
            for t, a, r in itertools.product(taus, cfg['lead_a_grid'], cfg['lead_ranker_grid'])]
    if cfg['baseline'] not in grid:
        grid.append(dict(cfg['baseline']))
    return grid


def per_row_rr(table, grid, n=25, progress=None):
    """[rows x settings] reciprocal ranks; column j is grid[j]. `progress` wraps the row loop (tqdm)."""
    records = table.to_dict('records')
    it = progress(records) if progress is not None else records
    return np.array([[fused_rr(r, g, n) for g in grid] for r in it], dtype=float)


def objective(rr, scenarios, weights):
    """Class-share-weighted MRR per setting: sum over scenarios of weight x scenario mean."""
    scenarios = np.asarray(scenarios)
    total = np.zeros(rr.shape[1])
    for s in SCENARIOS:
        mask = scenarios == s
        if mask.any():
            total += float(weights[s]) * rr[mask].mean(0)
    return total


def sweep(table, cfg, n=25, progress=None):
    """Score every gate setting; returns the per-setting frame and the [rows x settings] matrix."""
    grid = gate_grid(cfg)
    rr = per_row_rr(table, grid, n, progress)
    obj = objective(rr, table['scenario'], cfg['scenario_weights'])
    frame = pd.DataFrame(grid)
    frame['objective'] = obj
    for s in SCENARIOS:
        mask = (table['scenario'] == s).to_numpy()
        frame[f'mrr_{s}'] = rr[mask].mean(0) if mask.any() else np.nan
    return frame, rr


def choose(frame):
    """Best objective; ties go to the higher tau, then the smaller leads (deterministic)."""
    order = frame.sort_values(['objective', 'fusion_tau', 'fusion_lead_a', 'fusion_lead_ranker'],
                              ascending=[False, False, True, True], kind='mergesort')
    best = order.iloc[0]
    return dict(fusion_tau=float(best.fusion_tau), fusion_lead_a=int(best.fusion_lead_a),
                fusion_lead_ranker=int(best.fusion_lead_ranker))


def setting_rr(table, setting, n=25):
    return np.array([fused_rr(r, setting, n) for r in table.to_dict('records')], dtype=float)


def weighted_gain(table, chosen, baseline, weights, seed=42, draws=2000, n=25, progress=None):
    """Paired class-share-weighted MRR gain of `chosen` over `baseline`, bootstrapped per scenario."""
    new, base = setting_rr(table, chosen, n), setting_rr(table, baseline, n)
    scen = table['scenario'].to_numpy()
    parts = {s: new[scen == s] - base[scen == s] for s in SCENARIOS if (scen == s).any()}
    estimate = sum(float(weights[s]) * d.mean() for s, d in parts.items())
    rng = np.random.default_rng(seed)
    samples = [sum(float(weights[s]) * d[rng.integers(len(d), size=len(d))].mean()
                   for s, d in parts.items()) for _ in (progress(range(draws)) if progress else range(draws))]
    return dict(estimate=float(estimate), ci95=np.quantile(samples, [.025, .975]).tolist(),
                n={s: int(len(d)) for s, d in parts.items()})


def decide(gain, cfg):
    """Pre-registered: adopt the calibrated gate when its paired gain clears `min_gain`."""
    grade = cfg.get('tier') != 'Good' and min(gain['n'].values(), default=0) >= cfg['decision_min_rows']
    return ev.gate_intervals([(gain, cfg['min_gain'])], decision_grade=grade)


def routing_share(tops, tau):
    """Share of molecules whose top Layer A similarity routes them to Layer A at `tau`."""
    tops = np.array([np.nan if t is None else t for t in tops], dtype=float)
    return float(np.mean(np.nan_to_num(tops, nan=-1.0) >= tau)) if len(tops) else None
