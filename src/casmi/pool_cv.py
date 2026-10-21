"""Honest pool CV: a C2 estimate that can see a candidate-pool coverage failure (2026-10-18).

PROJECT_STATE §3 records a standing hazard. Every C2-proxy we have built so far draws its
held-out structures from the very pool the ranker then searches, so the answer is reachable by
construction and the CV cannot measure coverage — only ranking given reach. exp_015's C2 0.7387
is a ranking number, not a reach number.

The fix is structural, not statistical: build the deployment pool from the *external source as it
is*, remove the held-out structures from the train component only, and never inject them back.
A held-out structure is then reachable exactly when the external source happens to contain it,
which is the quantity the hidden test actually asks about. `assert_honest` refuses to let an
evaluation proceed if that invariant is broken, so the hazard cannot creep back in silently.

The honest estimate factorises, and the module reports both halves plus their product:

    honest C2 MRR = coverage x (MRR given reachable)

`inflated_pool` builds the biased comparator on purpose, so a run can report the size of the
blind spot rather than merely asserting that one exists.
"""
import numpy as np
import pandas as pd

from . import experiment_validation as ev
from . import ranker_prod as rp
from .metric import reciprocal_rank


def deployment_pool(train_pool, external, holdout_keys):
    """The pool as deployed: train structures minus the held-out ones, plus the external source.

    The external frame is passed through untouched — filtering it to or against the holdout is
    precisely the cheat this module exists to prevent.
    """
    holdout = set(holdout_keys)
    kept = train_pool[~train_pool.canonical_key.isin(holdout)]
    return rp.ranking_pool(kept.reset_index(drop=True), external)


def inflated_pool(train_pool, external, holdout_keys):
    """The biased comparator: the same pool with every held-out structure injected.

    This is what our earlier C2-proxies measured. Use it only to quantify the blind spot.
    """
    holdout = set(holdout_keys)
    injected = train_pool[train_pool.canonical_key.isin(holdout)]
    pool = deployment_pool(train_pool, external, holdout_keys)
    return rp.ranking_pool(injected.reset_index(drop=True), pool.drop(columns='source'))


def restrict_pool(frame, packed, holdout_keys, external_keys):
    """Turn a packaged (inflated) ranker pool into the honest one, reusing its fingerprints.

    A held-out structure survives only where the external source also holds it, and is relabelled
    `external` because that is now the only reason it is reachable. Dropping rows keeps the frame
    mass-sorted, so the packed fingerprints stay row-aligned and nothing is recomputed.

    The surviving row keeps the packaged representative SMILES rather than the external source's,
    which is immaterial: both reduce to the same metric key, and the metric compares keys.
    """
    holdout, external = set(holdout_keys), set(external_keys)
    keep = ~(frame.canonical_key.isin(holdout - external)).to_numpy()
    out = frame[keep].reset_index(drop=True)
    if 'source' in out.columns:
        out.loc[out.canonical_key.isin(holdout & external), 'source'] = 'external'
    return out, packed[keep]


def honesty_report(pool_keys, holdout_keys, external_keys):
    """Where each held-out structure sits: reachable only via the external source, or leaked."""
    pool, external = set(pool_keys), set(external_keys)
    keys = sorted(set(holdout_keys))
    return pd.DataFrame({'canonical_key': keys,
                         'in_pool': [k in pool for k in keys],
                         'in_external': [k in external for k in keys],
                         'leaked': [k in pool and k not in external for k in keys]})


def assert_honest(pool_keys, holdout_keys, external_keys):
    """Refuse an evaluation whose held-out structures reached the pool other than externally.

    Raises on the PROJECT_STATE §3 hazard. Returns the report when the pool is honest.
    """
    report = honesty_report(pool_keys, holdout_keys, external_keys)
    leaked = report[report.leaked]
    if len(leaked):
        raise ValueError(f'{len(leaked)} held-out structures are in the pool but not in the '
                         f'external source (PROJECT_STATE §3): {leaked.canonical_key.tolist()[:5]}')
    return report


def honest_mrr(predictions, answers, pool_keys, seed=42, draws=2000):
    """Coverage, MRR given reach, and the honest product, over every held-out molecule.

    A structure the pool does not contain scores 0 and stays in the denominator: that is the
    whole point. `mrr_given_reachable` is the old, reach-blind number, reported alongside so the
    two are never confused.
    """
    pool = set(pool_keys)
    keys = sorted(answers)
    reach = np.array([k in pool for k in keys], dtype=bool)
    rr = np.array([reciprocal_rank(predictions.get(k, ()), answers[k]) for k in keys], dtype=float)
    if np.any(rr[~reach] > 0):
        raise ValueError('an unreachable structure was ranked: the pool and the predictions disagree')
    rng = np.random.default_rng(seed)
    boot = rng.choice(rr, size=(draws, len(rr)), replace=True).mean(1) if len(rr) else np.zeros(0)
    return dict(n=len(keys),
                coverage=ev.recall_interval(reach.astype(float)),
                mrr_given_reachable=float(rr[reach].mean()) if reach.any() else None,
                n_reachable=int(reach.sum()),
                honest_mrr=float(rr.mean()) if len(rr) else None,
                honest_ci95=np.quantile(boot, [.025, .975]).tolist() if len(rr) else None)


def blind_spot(honest, inflated):
    """How much the reach-blind harness overstated C2: the gap this module exists to expose."""
    if honest['honest_mrr'] is None or inflated['honest_mrr'] is None:
        return dict(overstatement=None)
    return dict(honest=honest['honest_mrr'], inflated=inflated['honest_mrr'],
                overstatement=float(inflated['honest_mrr'] - honest['honest_mrr']),
                coverage=honest['coverage']['rate'])


def decide_pool(stats, cfg):
    """Pre-registered: is the external pool's honest C2 worth carrying into a submission?

    SUPPORTED when the bootstrap lower bound clears `honest_bar`; REJECTED when the upper bound
    is below it. A Good-tier smoke run, or too few held-out molecules, is INCONCLUSIVE by
    construction — a reach estimate on a handful of structures says nothing.
    """
    bar = float(cfg['honest_bar'])
    ci = stats.get('honest_ci95')
    decision_grade = cfg.get('tier') != 'Good' and stats['n'] >= cfg['decision_min_molecules']
    if not decision_grade or ci is None:
        verdict = 'INCONCLUSIVE'
    elif ci[0] >= bar:
        verdict = 'SUPPORTED'
    elif ci[1] < bar:
        verdict = 'REJECTED'
    else:
        verdict = 'INCONCLUSIVE'
    return dict(verdict=verdict, honest_bar=bar, honest_mrr=stats['honest_mrr'],
                honest_ci95=ci, coverage=stats['coverage'], n=stats['n'],
                mrr_given_reachable=stats['mrr_given_reachable'])


def rank_holdout(models, groups, keys, pool, cfg, device='cpu', progress=lambda x: x):
    """Ranked predictions and the true answer for each held-out molecule."""
    predictions, answers, windows = {}, {}, {}
    for key in progress(list(keys)):
        rows = [r for _, r in groups[key].head(cfg['spectra_eval']).iterrows()]
        predictions[key], windows[key] = rp.rank_molecule(models, rows, pool, cfg, device)
        answers[key] = str(min(groups[key].normalized_smiles))
    return predictions, answers, windows


def library_mrr(frame, column='rr', weights=None, seed=42, draws=2000, min_n=30):
    """Per-library mean reciprocal rank, and an optional chemistry-weighted combination.

    idea_082. A headline averaged over the whole query set weights each library by how many
    structures train happens to hold, which is not how the hidden test is composed. This reads an
    existing per-molecule report (any frame with a `libraries` column, as exp_031 and exp_032 both
    save) and reports each library separately, so a bar can be set on the chemistry the test
    actually contains without re-scoring anything.

    `weights` maps library -> weight for the combined number; missing libraries are dropped and the
    rest renormalised. Every row carries `n` and `small` so a library too thin to support a bar
    cannot be quoted as though it were not: `enveda-np-examples` contributed 5 molecules to
    exp_032 v2, where any mean has a CI wider than the effects we are testing for.
    """
    rows, rng = [], np.random.default_rng(seed)
    exploded = frame.assign(_lib=frame.libraries.fillna('').str.split(';')).explode('_lib')
    exploded = exploded[exploded._lib.astype(bool)]
    for lib, part in exploded.groupby('_lib', sort=True):
        rr = part[column].to_numpy(dtype=float)
        boot = rng.choice(rr, size=(draws, len(rr)), replace=True).mean(1) if len(rr) else np.zeros(0)
        rows.append(dict(library=lib, n=int(len(rr)), mrr=float(rr.mean()) if len(rr) else None,
                         ci95=np.quantile(boot, [.025, .975]).tolist() if len(rr) else None,
                         small=bool(len(rr) < min_n)))
    table = pd.DataFrame(rows)
    combined = None
    if weights:
        use = table[table.library.isin(weights) & table.mrr.notna()]
        total = sum(float(weights[l]) for l in use.library)
        if total > 0:
            combined = dict(
                mrr=float(sum(float(weights[l]) * m for l, m in zip(use.library, use.mrr)) / total),
                libraries={l: float(weights[l]) / total for l in use.library},
                dropped=sorted(set(weights) - set(use.library)),
                n_molecules=int(use.n.sum()),
                any_small=bool(use.small.any()))
    return dict(by_library=table.to_dict('records'), weighted=combined, column=column)
