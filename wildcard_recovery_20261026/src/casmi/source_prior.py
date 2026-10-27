"""idea_085: the ranker's provenance discount, made explicit and tunable — without retraining.

exp_031 v3 measured the discount the path-B ranker already applies: external candidates score
**-0.508 sd** below train ones in the same window (CI [-0.564, -0.452], n=760 windows) while the
path-A ranker is flat, and the arm carrying the discount is the arm that wins (+0.024 honest MRR
overall, +0.035 on C2). So provenance is paying signal that the model reconstructs from structure
alone. idea_085 proposes handing it the flag directly, which costs an A100 retrain.

This module does the cheaper half first, and it is the half that answers the question that
matters: **is the learned discount the right size?** The ranker's scores are already computed; a
prior is one addition before the sort. `lam` is in units of the window's own score spread, so it
is directly comparable to the -0.508 exp_031 measured, and `lam = +0.508` is roughly "cancel the
learned discount". No training, one forward pass per molecule, the whole grid swept in numpy.

**The reason this is worth more than a tuning sweep.** A positive `lam` helps molecules whose
answer is external-only and hurts molecules whose answer is in the train pool. The net depends
entirely on the mix of those two populations — and the honest CV's mix is *not* the hidden test's.
On the test, class 2 (structure in PubChem/COCONUT, no public spectra) is external by definition
and class 1 is in the libraries, so the competitor-reported 16/45 split is the mix that pays.
`curve_by_source` therefore keeps the two populations apart, and `reweight` recombines them under
whatever mix the caller believes in, with the CV's own mix reported beside it so the two are never
confused. Optimising `lam` against the CV's mix would set the prior for chemistry the board does
not contain, which is idea_082's mistake in a different costume.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import experiment_validation as ev
from . import fp_ranker as fr
from . import ranker_prod as rp
from .metric import dedupe_candidates, reciprocal_rank


def apply_prior(scores, is_external, lam):
    """Add `lam` window standard deviations to every external candidate's score.

    Scaling by the window's own spread is what makes `lam` mean the same thing in a window of 30
    candidates and one of 500, and what makes it comparable to exp_031's -0.508 sd. A window whose
    scores are all equal has no spread to scale by, so the prior is a no-op there rather than an
    arbitrary shift.
    """
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or lam == 0:
        return scores
    spread = float(scores.std())
    if not np.isfinite(spread) or spread == 0:
        return scores
    return scores + float(lam) * spread * np.asarray(is_external, dtype=float)


def sweep_prior(models, groups, keys, pool, answers, answer_keys, cfg, lams,
                external_rows, device='cpu', n=25, progress=lambda x: x):
    """One tidy row per (molecule, lam): rr, and which source the answer came from.

    `external_rows` is a boolean array over pool rows. The window and the scores are computed
    once per molecule and every `lam` reuses them, so the grid costs almost nothing after the
    first arm and no two arms can differ by anything but the prior.
    """
    external_rows = np.asarray(external_rows, dtype=bool)
    rows = []
    for key in progress(list(keys)):
        spectra = [r for _, r in groups[key].head(cfg['spectra_eval']).iterrows()]
        masses = [m for m in (rp.query_mass(r, cfg) for r in spectra) if np.isfinite(m)]
        mass = float(np.median(masses)) if masses else float('nan')
        ids = pool.window(mass, cfg['candidate_ppm']) if np.isfinite(mass) else np.empty(0, int)
        scores = None
        if len(ids):
            single, merged = rp.embed(models, spectra, mass, cfg, device)
            scores = fr.two_view_scores(single, merged, pool.fps(ids))
        row = pool.at.get(answer_keys[key])
        source = ('absent' if row is None else
                  'external' if external_rows[row] else 'train')
        for lam in lams:
            adjusted = None if scores is None else apply_prior(scores, external_rows[ids], lam)
            ordered = rp.order_from_scores(ids, adjusted, pool, mass, n)
            predictions = dedupe_candidates([pool.smiles[i] for i in ordered], max_n=n)
            rows.append(dict(canonical_key=key, lam=float(lam),
                             rr=reciprocal_rank(predictions, answers[key]),
                             answer_source=source, window=int(len(ids))))
    return pd.DataFrame(rows)


def curve_by_source(frame):
    """Mean rr at each `lam`, kept apart by where the answer lives. The whole point of the module.

    A molecule whose answer is not in the pool at all scores 0 at every `lam` and stays in its own
    row, so it can be counted in a mix or left out of one, but never silently folded into either
    of the two populations the prior actually moves.
    """
    out = frame.groupby(['lam', 'answer_source'], sort=True).rr.agg(['mean', 'size'])
    return out.rename(columns={'mean': 'mean_rr', 'size': 'n'}).reset_index()


def reweight(curve, weights):
    """Recombine the per-source curves under a chosen mix, e.g. the test's class shares.

    `weights` maps a source ('train', 'external', 'absent') to its share of the board. Shares for
    sources the curve does not contain are dropped and named, and the rest are renormalised, so a
    missing population shows up as a caveat rather than as a silently different question.
    """
    have = set(curve.answer_source)
    used = {k: float(v) for k, v in weights.items() if k in have and float(v) > 0}
    dropped = sorted(set(weights) - set(used))
    total = sum(used.values())
    if not total:
        return dict(curve={}, weights={}, dropped=dropped, best_lam=None)
    share = {k: v / total for k, v in used.items()}
    combined = {}
    for lam, g in curve.groupby('lam', sort=True):
        at = dict(zip(g.answer_source, g.mean_rr))
        if set(share) <= set(at):
            combined[float(lam)] = float(sum(share[k] * at[k] for k in share))
    best = max(combined, key=combined.get) if combined else None
    return dict(curve=combined, weights=share, dropped=dropped, best_lam=best)


def paired_delta(frame, lam, base_lam=0.0, subset=None, weights=None, seed=42, draws=2000):
    """Mean rr(lam) - rr(base_lam), paired on the molecule.

    `subset` restricts to one source. `weights` instead reads the same paired difference at a
    chosen population mix: each molecule is weighted by its source's target share divided by how
    many molecules of that source this query set happens to hold, and the bootstrap resamples
    **within each source** so the interval reflects the target mix rather than ours. Without it
    the estimate is this query set's own mix, which for a prior that trades one population
    against another is the wrong question — see the module docstring.
    """
    rows = frame if subset is None else frame[frame.answer_source == subset]
    pair = rows[rows.lam.isin([float(lam), float(base_lam)])]
    wide = pair.pivot_table(index='canonical_key', columns='lam', values='rr').dropna()
    if not len(wide) or float(lam) not in wide or float(base_lam) not in wide:
        return dict(n=0, estimate=None, ci95=None, mean=None, mean_base=None)
    diff = (wide[float(lam)] - wide[float(base_lam)]).astype(float)
    if weights is None:
        stats = ev.paired_interval(wide[float(lam)].to_numpy(dtype=float)[None, :],
                                   wide[float(base_lam)].to_numpy(dtype=float)[None, :],
                                   seed=seed, draws=draws)
        return dict(n=int(len(wide)), estimate=stats['estimate'], ci95=stats['ci95'],
                    mean=float(wide[float(lam)].mean()),
                    mean_base=float(wide[float(base_lam)].mean()), mix=None)
    source = (pair.drop_duplicates('canonical_key').set_index('canonical_key').answer_source
              .reindex(wide.index))
    strata = {src: diff[source == src].to_numpy(dtype=float) for src in source.dropna().unique()}
    strata = {src: v for src, v in strata.items() if len(v)}
    used = {src: float(weights[src]) for src in strata if float(weights.get(src, 0)) > 0}
    total = sum(used.values())
    if not total:
        return dict(n=0, estimate=None, ci95=None, mean=None, mean_base=None,
                    mix=None, dropped=sorted(weights))
    share = {src: w / total for src, w in used.items()}
    estimate = sum(share[src] * float(strata[src].mean()) for src in share)
    rng = np.random.default_rng(seed)
    draws_out = np.empty(draws, dtype=float)
    for d in range(draws):
        draws_out[d] = sum(share[src] * float(rng.choice(strata[src], size=len(strata[src]),
                                                         replace=True).mean())
                           for src in share)
    return dict(n=int(sum(len(strata[src]) for src in share)), estimate=float(estimate),
                ci95=np.quantile(draws_out, [.025, .975]).tolist(),
                mean=None, mean_base=None, mix=share,
                dropped=sorted(set(weights) - set(share)))


def decide_prior(deltas, cfg):
    """Pre-registered: does any prior beat the learned discount by the standing bar?

    Gated on the delta at the mix the caller nominated, whole interval above `gain_bar`. A prior
    that only wins under the CV's own mix is not a finding, because the CV's mix is not the
    board's, so the caller is expected to pass the test-mix deltas here.
    """
    scored = {l: d for l, d in deltas.items()
              if d['estimate'] is not None and d['n'] >= cfg['decision_min_molecules']}
    if not scored:
        return dict(verdict='REJECTED', best_lam=None, bar=cfg['gain_bar'], delta=None)
    best = max(scored, key=lambda l: scored[l]['estimate'])
    d = scored[best]
    verdict = ('SUPPORTED' if d['ci95'][0] > cfg['gain_bar'] else
               'INCONCLUSIVE' if d['ci95'][0] > 0 else 'REJECTED')
    return dict(verdict=verdict, best_lam=float(best) if verdict != 'REJECTED' else None,
                bar=cfg['gain_bar'], delta=d)
