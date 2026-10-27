"""idea_077: what does narrowing the Layer B mass window buy, with the ranker in the loop?

exp_024 measured one half of the trade — C2 recall 0.975 at 5 ppm against 0.982 at 10, median
slate 30 against 49 — and the other half was an extrapolation: exp_016's -0.069 MRR per doubling
of the slate turns a 39% smaller slate into roughly +0.05 C2 MRR. Nobody has checked that with a
ranker actually ranking, and a product of two measurements taken in different harnesses is not a
measurement.

Both halves move in opposite directions and they are not symmetric. An answer that falls out of
the window can still be caught by `rank_molecule_ids`'s nearest-mass filler, so a narrower window
degrades gracefully rather than zeroing the molecule — which also means `rr` alone hides where
the loss is coming from. So the sweep reports, per molecule and per setting: the reciprocal rank,
the window size, whether the answer was *in* the window, and whether it was reachable at all.
The decision then reads the ranking gain and the in-window loss as two numbers, not one.

Everything is paired on the molecule: the same queries, the same pool, the same weights, one
setting changed. The only input that varies across arms is `cfg['candidate_ppm']`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import experiment_validation as ev
from . import ranker_prod as rp
from .metric import reciprocal_rank


def query_mass(spectra, cfg):
    """The mass `rank_molecule_ids` would window on: the median of the finite per-spectrum masses."""
    masses = [m for m in (rp.query_mass(r, cfg) for r in spectra) if np.isfinite(m)]
    return float(np.median(masses)) if masses else float('nan')


def answer_in_window(pool, mass, answer_key, ppm):
    """Is the true structure inside the +/- ppm window at all, before any ranking happens?"""
    row = pool.at.get(answer_key)
    if row is None or not np.isfinite(mass):
        return False
    return bool(np.isin(pool.window(mass, ppm), row).any())


def sweep_windows(models, groups, keys, pool, answers, answer_keys, cfg, ppms,
                  device='cpu', progress=lambda x: x):
    """One tidy row per (molecule, ppm): rr, window size, whether the answer was in the window.

    `answers` maps a molecule to its true SMILES and `answer_keys` to its metric key; both are
    needed because `rr` is scored on the SMILES while the window check is on the pool's key.
    The spectra are chosen once per molecule and reused across settings, so the only difference
    between two rows of the same molecule is the window.
    """
    rows = []
    for key in progress(list(keys)):
        spectra = [r for _, r in groups[key].head(cfg['spectra_eval']).iterrows()]
        mass = query_mass(spectra, cfg)
        # The embedding depends on the spectra and the query mass, not on the window, so it is
        # computed once and handed to every arm. That makes the arms cheaper and, more to the
        # point, provably identical everywhere except the window.
        shared = rp.embed(models, spectra, mass, cfg, device) if np.isfinite(mass) else None
        for ppm in ppms:
            arm = dict(cfg, candidate_ppm=float(ppm))
            predictions, window = rp.rank_molecule(models, spectra, pool, arm, device,
                                                   embedding=shared)
            rows.append(dict(canonical_key=key, ppm=float(ppm), window=int(window),
                             rr=reciprocal_rank(predictions, answers[key]),
                             in_window=answer_in_window(pool, mass, answer_keys[key], float(ppm)),
                             reachable=answer_keys[key] in pool.at))
    return pd.DataFrame(rows)


def paired_delta(frame, ppm, base_ppm, seed=42, draws=2000):
    """Mean rr(ppm) - rr(base_ppm) on the molecules measured at both, with a paired bootstrap.

    Positive means the tighter window ranks better. The pairing is on `canonical_key`, so the
    molecule-to-molecule variance that dominates a 900-query MRR drops out.
    """
    wide = (frame[frame.ppm.isin([float(ppm), float(base_ppm)])]
            .pivot_table(index='canonical_key', columns='ppm', values='rr'))
    wide = wide.dropna()
    if not len(wide) or float(ppm) not in wide or float(base_ppm) not in wide:
        return dict(n=0, estimate=None, ci95=None, mean=None, mean_base=None)
    a = wide[float(ppm)].to_numpy(dtype=float)
    b = wide[float(base_ppm)].to_numpy(dtype=float)
    stats = ev.paired_interval(a[None, :], b[None, :], seed=seed, draws=draws)
    return dict(n=int(len(wide)), estimate=stats['estimate'], ci95=stats['ci95'],
                mean=float(a.mean()), mean_base=float(b.mean()))


def window_summary(frame):
    """Per-setting medians and rates, the table the verdict is read off."""
    out = []
    for ppm, g in frame.groupby('ppm', sort=True):
        reach = g[g.reachable]
        out.append(dict(ppm=float(ppm), n=int(len(g)),
                        median_window=float(np.median(g.window)),
                        mean_rr=float(g.rr.mean()),
                        in_window_rate=float(reach.in_window.mean()) if len(reach) else None,
                        n_reachable=int(len(reach)),
                        rescued_by_filler=int(((~g.in_window) & (g.rr > 0)).sum())))
    return pd.DataFrame(out)


def decide_window(deltas, summary, cfg):
    """Pre-registered: does a tighter window earn the default, and is anything lost for it?

    The gain must clear `cfg['gain_bar']` with its whole interval, as every other channel in this
    project has had to. The in-window loss is reported beside it rather than gated on, because a
    molecule the filler rescues is not lost and the reciprocal ranks already price that in.
    """
    base = float(cfg['base_ppm'])
    rates = {float(r.ppm): r.in_window_rate for r in summary.itertuples()}
    best, verdict = None, 'REJECTED'
    scored = [p for p in deltas if deltas[p]['estimate'] is not None]
    for ppm in sorted(scored, key=lambda p: deltas[p]['estimate'], reverse=True):
        d = deltas[ppm]
        if d['n'] < cfg['decision_min_molecules']:
            continue
        if d['ci95'][0] > cfg['gain_bar']:
            best, verdict = ppm, 'SUPPORTED'
            break
        if best is None and d['ci95'][0] > 0:
            best, verdict = ppm, 'INCONCLUSIVE'
    return dict(verdict=verdict, best_ppm=best, base_ppm=base, bar=cfg['gain_bar'],
                delta=deltas.get(best) if best is not None else None,
                in_window_at_best=rates.get(best), in_window_at_base=rates.get(base))
