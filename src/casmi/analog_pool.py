"""exp_032: analog propagation against the external union pool, on the honest CV (2026-10-20)

exp_014 measured `score(c) = max_a sim(a)^3 * Tanimoto(c, a)` on the train-only pool and exp_016
confirmed it is a real channel that loses to the learned ranker on class 2 while beating it on
class 1 as slates grow. It has never been run against an external pool and has never been
submitted, so the leaderboard has seen nothing of it.

This module is the thin adapter that lets `analog` run on a `ranker_prod.Pool` built by
`pool_cv`, which matters for two reasons:

- The channel is **source-blind**: it scores a candidate by its similarity to a spectral analog,
  never by where the candidate came from. Whatever exp_031 finds about the ranker's provenance
  bias cannot apply here, so this is the path-B channel whose honest number needs no caveat.
- Fingerprints are the cost. The union pool holds ~704k structures and `analog` needs RDKit
  fingerprint objects for Tanimoto, which is why `candidate_subset` builds them for the union of
  the queries' own windows only (a few thousand structures) instead of the whole pool.

The library side keeps exp_014's representatives (one spectrum per structure, instrument-matched),
but the caller must exclude the held-out fold from it: a held-out structure whose own spectra sit
in the analog library is answered by Layer A, not by propagation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import analog as an


def analog_frame(frame):
    """A `pool_cv` / `ranker_prod` pool frame in the column names `analog` expects."""
    out = frame.rename(columns={'canonical_key': 'ckey', 'smiles': 'normalized_smiles'})
    keep = [c for c in ('ckey', 'normalized_smiles', 'mass', 'source') if c in out.columns]
    return out[keep].reset_index(drop=True)


def honest_frame(frame, holdout_keys, external_keys):
    """`pool_cv.restrict_pool` for a pool frame on its own, with no packed fingerprints.

    Propagation computes its own RDKit fingerprints for the windowed subset, so this channel never
    loads a ranker's packed array; the honest restriction still has to be identical, which is why
    the rule lives here once rather than in the notebook: a held-out structure survives only where
    the external source holds it, and is relabelled `external` because that is now the only reason
    it is reachable.
    """
    holdout, external = set(holdout_keys), set(external_keys)
    out = frame[~frame.canonical_key.isin(holdout - external)].reset_index(drop=True)
    if 'source' in out.columns:
        out.loc[out.canonical_key.isin(holdout & external), 'source'] = 'external'
    return out


def window_union(masses, query_masses, ppm, progress=lambda x: x):
    """Every pool row inside any query's +-ppm window, once, in mass order.

    This is the only part of the pool that propagation can ever score, so it is the only part
    whose fingerprints are worth computing.
    """
    masses = np.asarray(masses, dtype=float)
    hits = set()
    for qmass in progress(list(query_masses)):
        hits.update(int(i) for i in an.candidate_ids(masses, float(qmass), ppm))
    return np.array(sorted(hits), dtype=np.int64)


def candidate_subset(frame, indices, bits, radius, progress=lambda x: x):
    """The windowed slice of the pool, mass-ordered, with its fingerprints and mass array."""
    sub = analog_frame(frame).iloc[np.asarray(indices, dtype=np.int64)].reset_index(drop=True)
    mass = sub['mass'].to_numpy(dtype=float)
    fps = an.fingerprints(sub, bits, radius, progress=progress)
    return sub, mass, fps


def library_representatives(train, exclude_keys, cfg):
    """One analog-library spectrum per structure, with every held-out structure removed.

    Dropping the held-out structures is what makes the measurement honest: propagation must reach
    the answer from a *different* molecule's spectrum, which is the class-2 situation.
    """
    excluded = set(exclude_keys)
    lib = train[~train.ckey.isin(excluded)]
    reps = an.choose_representatives(lib, cfg['instrument'])
    if reps.ckey.isin(excluded).any():
        raise ValueError('held-out structures reached the analog library')
    rep_mass, n_formula = an.mass_array(reps, cfg['adduct_shifts'])
    return reps.reset_index(drop=True), rep_mass, int(n_formula)


def deployment_library(train, cfg, progress=lambda x: x):
    """The analog library for a submission: every train structure, nothing held out.

    exp_032 removed the held-out fold so propagation had to reach each answer from a different
    molecule's spectrum; the hidden test has no fold to hold out, so here every structure keeps its
    instrument-matched representative and a class-1 test molecule finds its own spectrum first.
    The screening index is built in memory, since a Kaggle run has no Drive to resume it from.
    """
    lib = train[pd.to_numeric(train.num_peaks, errors='coerce').fillna(0) > 0]
    reps, rep_mass, n_formula = library_representatives(lib, (), cfg)
    rep_fp = an.fingerprints(reps, cfg['fp_bits'], cfg['fp_radius'], progress=progress)
    index = an.signature_csr(reps, rep_mass, cfg, progress=progress)
    return dict(reps=reps, rep_mass=rep_mass, rep_fp=rep_fp, index=index, n_formula=n_formula)


def query_mass(rows, cfg):
    """One neutral mass per molecule: the median over its usable spectra."""
    values = np.array([an.neutral_mass(r.precursor_mz, r.adduct, cfg['adduct_shifts'])
                       for r in rows], dtype=float)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan


def propagate_query(rows, qmass, reps, rep_mass, rep_fp, index, sub, sub_mass, sub_fp, scorer, cfg,
                    progress=lambda x: x):
    """Propagation's ranked SMILES for one molecule, plus the mass-only control on the same slate.

    The control is the same candidate list ordered by |mass error|, which is exp_014's and
    exp_027's baseline, so the gain is measured against the same thing both of them used.
    """
    if not np.isfinite(qmass):
        return dict(predicted=[], baseline=[], candidates=0, analogs=0, top_similarity=0.0)
    candidates = an.candidate_ids(sub_mass, qmass, cfg['candidate_ppm'])
    fallback = np.argsort(np.abs(sub_mass - qmass), kind='stable')[:cfg['n_rank'] * 4]
    evidence, analogs, best = [], 0, 0.0
    for row in rows:
        shortlist = an.shortlist_csr(index, rep_mass, row, qmass, cfg)
        matches = an.analog_matches(row, reps, shortlist, scorer, cfg['n_analogs'], progress=progress)
        analogs += len(matches)
        best = max([best] + [float(s) for _, s in matches[:1]])
        evidence.append(an.propagate(matches, reps, rep_fp, sub_fp, candidates, cfg['sim_power']))
    predicted = an.combine_query_scores(evidence, candidates, sub, fallback, cfg['n_rank'])
    control = {int(i): -abs(sub_mass[int(i)] - qmass) for i in candidates}
    baseline = an.rank_scores(control, candidates, sub, fallback, cfg['n_rank'])
    return dict(predicted=predicted, baseline=baseline, candidates=int(len(candidates)),
                analogs=int(analogs), top_similarity=float(best))


def decide_channel(honest, control, cfg, decision_grade=True):
    """Pre-registered: does propagation beat mass ordering on the honest pool by `gain_bar`?

    The comparison is honest MRR against honest MRR on the same molecules, so a coverage failure
    counts against both arms and cannot be mistaken for a gain.
    """
    from . import experiment_validation as ev
    bar = float(cfg['gain_bar'])
    grade = (decision_grade and cfg.get('tier') != 'Good'
             and honest['n'] >= cfg['decision_min_molecules'])
    delta = ev.gate_intervals([(control, bar)], decision_grade=grade) if control['ci95'] else 'INCONCLUSIVE'
    return dict(verdict=delta, gain_bar=bar, gain=control, honest_mrr=honest['honest_mrr'],
                coverage=honest['coverage'], n=honest['n'], decision_grade=bool(grade))


def gain_interval(rows, seed=42, draws=2000):
    """Paired propagation-minus-mass-only reciprocal rank over the queries."""
    from . import experiment_validation as ev
    if not len(rows):
        return dict(n=0, estimate=None, ci95=None)
    stats = ev.paired_interval(rows.rr.to_numpy(dtype=float)[None, :],
                               rows.rr_mass.to_numpy(dtype=float)[None, :], seed=seed, draws=draws)
    return dict(n=int(len(rows)), estimate=stats['estimate'], ci95=stats['ci95'],
                mean_propagation=float(rows.rr.mean()), mean_mass_only=float(rows.rr_mass.mean()))


def runtime_projection(seconds, n_queries, test_spectra=1500, spectra_per_query=4):
    """Hours the same work would take on the hidden test set, for the 9 h Kaggle budget.

    Propagation's cost is per spectrum compared, so the projection scales by spectra, not by
    molecules; `test_spectra` is the competition card's ~1,500.
    """
    if n_queries <= 0:
        return dict(seconds_per_query=None, projected_hours=None)
    per_query = float(seconds) / n_queries
    return dict(seconds_per_query=per_query,
                projected_hours=per_query * (test_spectra / spectra_per_query) / 3600.0)
