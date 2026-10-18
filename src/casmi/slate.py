"""exp_025 (idea_057): shrink the candidate slate BEFORE ranking, not after.

exp_016 measured the slope that makes this the highest-leverage Layer B direction: the
learned ranker loses about 0.069 C2 MRR@25 per DOUBLING of slate size (0.9278 at K=4 down
to 0.3780 at K=1024, mass mode). A PubChem- or COCONUT-scale window is one to two orders
of magnitude past K=1024, which at that rate puts C2 near 0.1 whatever the ranker is. So
every halving of the slate is worth about as much as the entire ranker-over-analog
advantage exp_014/015/016 spent three runs establishing.

The filter measured here is spectrum-conditioned and training-free. A candidate survives
when the molecule's own elemental composition can account for enough of the observed
fragment intensity:

  subformula test - a fragment at m/z f is 'explained' by candidate formula F when some
  sub-composition of F has a neutral mass within tolerance of f's neutral mass, allowing
  the +-1 H that hydrogen rearrangement routinely moves. This is idea_045's mechanism used
  as a FILTER rather than as a reranker (which is exp_022's job), and it is far cheaper:
  no bond enumeration, one cached mass table per distinct formula.

Reported as a retention curve - retained slate fraction against true-answer recall, per
novelty class - because that is the number that transfers to a pool this notebook cannot
build. An MRR figure measured on the train-only pool would not.

The downstream MRR implication is computed from exp_016's slope and labelled an
EXTRAPOLATION everywhere it appears. It is arithmetic on a previously measured slope, not
a measurement this notebook makes.

No training, no checkpoint, no external data.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import ownweights as ow, experiment_validation as ev
from .formula_model import ELEMENTS, MASS, parse_formula
from .fp_ranker import mass_window_sorted

PROTON = 1.00727646


def formula_counts(smiles):
    """Elemental counts from the STRUCTURE, never from a train-only metadata column.

    Returns None for a structure RDKit cannot parse, or one carrying an element outside the
    nine this project models — both are excluded from the filter rather than guessed at.
    """
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    text = CalcMolFormula(mol)
    stripped = text.replace('+', '').replace('-', '')
    try:
        counts = parse_formula(stripped)
    except (ValueError, KeyError):
        return None
    if counts is None:
        return None
    return np.asarray(counts, dtype=np.int32)


def subformula_table_size(counts):
    return int(np.prod([int(c) + 1 for c in counts], dtype=np.int64))


@lru_cache(maxsize=256)
def _subformula_masses(key, cap):
    """Sorted neutral masses of every sub-composition of `key`, or None when too large.

    `key` is a tuple so the cache is shared across the many pool structures that are
    isomers of one another, which is where almost all of the reuse comes from. The cache is
    deliberately small: one table at the default cap is ~2 MB, so 256 entries bound it at
    about half a gigabyte. A composition whose table would exceed `cap` returns None and its
    candidates are RETAINED, never dropped — a filter that cannot judge a candidate must not
    remove it, and `slate_scope.json` reports how often that happened.
    """
    counts = np.asarray(key, dtype=np.int64)
    if subformula_table_size(counts) > cap:
        return None
    grids = np.meshgrid(*[np.arange(int(c) + 1) for c in counts], indexing='ij')
    flat = np.stack([g.ravel() for g in grids], axis=1)
    masses = flat @ MASS
    return np.sort(masses)


def subformula_masses(counts, cap):
    return _subformula_masses(tuple(int(c) for c in counts), int(cap))


def fragment_targets(spectra, cfg):
    """Top fragments as neutral masses, with their sqrt intensities, pooled over spectra.

    A product ion of charge z at m/z f carries neutral mass f*z - z*PROTON in positive mode
    (and + z*PROTON in negative mode). Peaks at or above the precursor are dropped: they are
    the precursor itself or an artefact, and neither constrains the composition.
    """
    masses, weights = [], []
    for row in spectra:
        mz = np.asarray(row['mzs'] if row['mzs'] is not None else [], dtype=float).ravel()
        it = np.asarray(row['ints'] if row['ints'] is not None else [], dtype=float).ravel()
        n = min(len(mz), len(it))
        mz, it = mz[:n], it[:n]
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        precursor = float(row['precursor']) if np.isfinite(row['precursor']) else np.inf
        keep = mz < precursor - cfg['precursor_guard_da']
        mz, it = mz[keep], it[keep]
        if not len(mz):
            continue
        if len(mz) > cfg['explain_top_k']:
            pick = np.argsort(-it, kind='stable')[:cfg['explain_top_k']]
            mz, it = mz[pick], it[pick]
        charge = ow.adduct_charge(row['adduct'])
        sign = -1.0 if str(row['adduct']).rstrip('0123456789').endswith('-') else 1.0
        masses.append(mz * charge - sign * charge * PROTON)
        weights.append(np.sqrt(it))
    if not masses:
        return np.empty(0), np.empty(0)
    return np.concatenate(masses), np.concatenate(weights)


def explained_fraction(sub_masses, targets, weights, cfg):
    """Share of fragment sqrt-intensity a composition can account for.

    Hydrogen rearrangement moves whole hydrogens, so the allowance is a small set of
    DISCRETE shifts — by default -H, 0 and +H — each probed at the narrow `explain_tol_da`.
    It is NOT one wide window: adding a hydrogen mass to the tolerance would accept anything
    within about +-1.018 Da of a sub-composition, which passes peaks matching none of the
    three shifts and leaves the filter nearly unselective. That defect was in the first
    version of this function (found in review, 2026-10-18) and `explain_h_slack` is gone
    with it; `explain_h_shifts` replaces it.

    `sub_masses` is sorted, so each (fragment, shift) pair costs one binary search.
    """
    if sub_masses is None or not len(targets):
        return np.nan
    total = float(weights.sum())
    if total <= 0:
        return np.nan
    tol = float(cfg['explain_tol_da'])
    h = MASS[ELEMENTS.index('H')]
    hit = np.zeros(len(targets), dtype=bool)
    for n in cfg['explain_h_shifts']:
        probe = targets + float(n) * h
        lo = np.searchsorted(sub_masses, probe - tol, side='left')
        hi = np.searchsorted(sub_masses, probe + tol, side='right')
        hit |= hi > lo
    return float(weights[hit].sum() / total)


def role_spectra(data, cfg, role='report'):
    """Raw peak lists per molecule of one role, from the frame rather than the feature cache.

    The cached features are histogrammed and top-k truncated for the model; the filter needs
    the peaks as measured.
    """
    frame = data['frame']
    wanted = {r['key'] for r in data[role]}
    out = {}
    for key, group in frame[frame.canonical_key.isin(wanted)].groupby('canonical_key', sort=True):
        rows = []
        for row in group.head(cfg['max_spectra']).itertuples():
            rows.append(dict(mzs=row.ms2_mzs, ints=row.ms2_normalized_intensities,
                             precursor=float(row.precursor_mz) if row.precursor_mz is not None else np.nan,
                             adduct=str(row.adduct)))
        out[key] = rows
    return out


def score_slates(data, cfg, out, progress=lambda x: x, role='report'):
    """Per (query, candidate) explained fraction over each query's +-ppm window.

    `role` selects which held-out set is scored. The threshold is chosen on 'cal' and the
    frozen choice is evaluated on 'report' (see `select_threshold` and `decide_slate`):
    scanning thresholds on the report rows and then reporting on those same rows is
    selection on the evaluation set, which is the defect the exp_017 audit found and which
    the first version of this module repeated (found in review, 2026-10-18).

    The slate is the window the ranker would actually receive, so a retention figure here is
    a retention figure there. Candidates whose composition table exceeds the cap are kept and
    flagged `unfiltered`, never silently dropped: a filter that cannot judge a candidate must
    not remove it.
    """
    pool = data['pool']
    masses = np.asarray([r['mass'] for r in pool], dtype=float)
    order = np.argsort(np.where(np.isfinite(masses), masses, np.inf), kind='stable')
    sorted_mass = masses[order]
    counts = {}
    for i, row in enumerate(progress(pool)):
        counts[i] = formula_counts(row['smiles'])
    spectra = role_spectra(data, cfg, role)
    index = {r['key']: i for i, r in enumerate(pool)}
    rows, skipped = [], 0
    for record in progress(data[role]):
        targets, weights = fragment_targets(spectra.get(record['key'], []), cfg)
        if not len(targets):
            skipped += 1
            continue
        window = mass_window_sorted(sorted_mass, order, record['mass'], cfg['slate_ppm'])
        true_index = index.get(record['key'])
        for cand in window:
            comp = counts.get(int(cand))
            table = None if comp is None else subformula_masses(comp, cfg['max_subformulas'])
            frac = explained_fraction(table, targets, weights, cfg)
            rows.append(dict(key=record['key'], novelty=record['novelty'],
                             candidate=int(cand), is_truth=int(true_index == int(cand)),
                             explained=frac, unfiltered=int(not np.isfinite(frac))))
    frame = pd.DataFrame(rows)
    ow.save_frame_atomic(frame, out / f'slate_scores_{role}.parquet')
    ev.atomic_json(dict(role=role, queries=len(data[role]),
                        scored=int(frame.key.nunique()) if len(frame) else 0,
                        skipped_no_fragments=skipped, pairs=len(frame),
                        unfiltered_fraction=float(frame.unfiltered.mean()) if len(frame) else None,
                        cap=cfg['max_subformulas'], slate_ppm=cfg['slate_ppm'],
                        h_shifts=list(cfg['explain_h_shifts']), tol_da=cfg['explain_tol_da']),
                   out / f'slate_scope_{role}.json')
    return frame


def retention_curve(scores, cfg):
    """Retained slate fraction and true-answer recall at each threshold, per class.

    A candidate the filter could not judge is always retained, so `retained` is an upper
    bound on what any deployment of this filter would keep.
    """
    out = []
    for tau in sorted(float(t) for t in cfg['explain_thresholds']):
        d = scores.assign(
            keep=((scores.explained >= tau) | (scores.unfiltered == 1)).astype(int))
        d = d.assign(truth_keep=d.keep * d.is_truth)
        per_query = d.groupby(['novelty', 'key'], sort=True).agg(
            n=('keep', 'size'), kept=('keep', 'sum'),
            truth_keep=('truth_keep', 'sum'), has_truth=('is_truth', 'sum')).reset_index()
        per_query['fraction'] = per_query.kept / per_query.n.clip(lower=1)
        for novelty, part in per_query.groupby('novelty', sort=True):
            with_truth = part[part.has_truth > 0]
            out.append(dict(
                novelty=novelty, threshold=tau, n_queries=int(len(part)),
                retained=float(part.fraction.mean()),
                median_slate=float(part.kept.median()),
                n_with_truth=int(len(with_truth)),
                recall=float((with_truth.truth_keep > 0).mean()) if len(with_truth) else np.nan))
    curve = pd.DataFrame(out)
    if not curve.empty:
        # exp_016 measured -0.069 C2 MRR@25 per doubling of slate size. EXTRAPOLATION ONLY.
        curve['implied_c2_mrr_gain'] = np.where(
            curve.retained > 0,
            -cfg['mrr_per_doubling'] * np.log2(curve.retained.clip(lower=1e-9)), np.nan)
    return curve


def _recall_at(scores, cls, tau):
    """Per-molecule truth retention of class `cls` at threshold `tau`, as a 0/1 vector."""
    truth = scores[(scores.novelty == cls) & (scores.is_truth == 1)]
    if not len(truth):
        return np.empty(0), []
    kept = ((truth.explained >= tau) | (truth.unfiltered == 1)).astype(float)
    per_key = kept.groupby(truth.key).max().sort_index()
    return per_key.to_numpy(dtype=float), list(per_key.index)


def select_threshold(cal_scores, cal_curve, cfg):
    """Choose the threshold on the CALIBRATION fold and freeze it before report is touched.

    The first version of this module scanned the grid on `data['report']` and then reported
    the winning threshold's recall on those same molecules (found in review, 2026-10-18).
    That is selection on the evaluation set — the exp_017 audit's finding — and it inflates
    the reported recall by however much the scan overfits the grid. Here the scan runs on
    calibration with a point estimate (no interval is claimed for a selection step), and
    `decide_slate` spends the report fold on the single surviving threshold.

    Admissible means calibration C2 truth retention is at least 1 - `max_recall_loss`; among
    those, the least-retaining threshold wins, because retention is what buys MRR back.
    """
    cls = cfg['decision_class']
    rows, chosen = [], None
    for tau in sorted(float(t) for t in cfg['explain_thresholds']):
        kept, keys = _recall_at(cal_scores, cls, tau)
        recall = float(kept.mean()) if len(kept) else np.nan
        band = cal_curve[(cal_curve.novelty == cls) & (cal_curve.threshold == tau)]
        retained = float(band.retained.iloc[0]) if len(band) else np.nan
        row = dict(threshold=tau, cal_recall=recall, cal_retained=retained,
                   n_truth=len(keys),
                   admissible=bool(np.isfinite(recall) and np.isfinite(retained)
                                   and recall >= 1.0 - cfg['max_recall_loss']))
        rows.append(row)
        if row['admissible'] and (chosen is None or retained < chosen['cal_retained']):
            chosen = row
    selection = dict(decision_class=cls, chosen=chosen, scan=rows,
                     max_recall_loss=cfg['max_recall_loss'],
                     note=('selected on the calibration fold; no interval is reported for a '
                           'selection step and none should be quoted from it'))
    return selection


def decide_slate(scores, curve, selection, cfg, out):
    """Pre-registered: evaluate the ONE frozen threshold on the report fold.

    Recall loss is paired per molecule against the unfiltered slate (where retention is 1 by
    construction for a molecule whose structure is in the pool), so the interval is a
    within-molecule comparison. Exactly one threshold is tested here: the grid was already
    spent on calibration in `select_threshold`, and re-scanning it on report would put the
    selection back on the evaluation set.
    """
    cls = cfg['decision_class']
    chosen = selection.get('chosen')
    if chosen is None:
        results = dict(verdict='INCONCLUSIVE', decision_class=cls,
                       reason='no calibration threshold met the recall bar',
                       selection=selection, curve=curve.to_dict('records'),
                       scope=ev.PROXY_NOTE)
        ev.atomic_json(ev.json_safe(results), out / 'slate_decision.json')
        ow.save_frame_atomic(curve, out / 'retention_curve.parquet')
        return results
    tau = float(chosen['threshold'])
    kept, keys = _recall_at(scores, cls, tau)
    decision_grade = cfg['tier'] != 'Good' and len(keys) >= cfg['decision_min_per_class']
    interval = (ev.paired_interval(kept[None, :], np.ones((1, len(kept))),
                                   seed=cfg['bootstrap_seed'], draws=cfg['bootstrap_draws'])
                if decision_grade and len(kept) else
                dict(n=int(len(kept)), seeds=1, estimate=None, ci95=None,
                     reason='insufficient report molecules or exploratory tier'))
    band = curve[(curve.novelty == cls) & (curve.threshold == tau)]
    retained = float(band.retained.iloc[0]) if len(band) else np.nan
    within_bar = bool(interval['ci95'] is not None
                      and interval['ci95'][0] >= -cfg['max_recall_loss'])
    if not decision_grade:
        verdict = 'INCONCLUSIVE'
    elif not within_bar:
        verdict = 'REJECTED'
    else:
        verdict = 'SUPPORTED' if retained <= cfg['max_retained'] else 'REJECTED'
    results = dict(verdict=verdict, decision_class=cls, slate_ppm=cfg['slate_ppm'],
                   threshold=tau, selected_on='calibration fold', selection=selection,
                   max_recall_loss=cfg['max_recall_loss'], max_retained=cfg['max_retained'],
                   report_retained=retained, report_recall_delta=interval,
                   within_recall_bar=within_bar, n_report_truth=len(keys),
                   curve=curve.to_dict('records'),
                   extrapolation_note=('implied_c2_mrr_gain applies exp_016\'s measured '
                                       '-0.069 C2 MRR per slate doubling to the retained '
                                       'fraction. It is arithmetic on a previous slope, not '
                                       'a measurement made here.'),
                   scope=ev.PROXY_NOTE)
    ev.atomic_json(ev.json_safe(results), out / 'slate_decision.json')
    ow.save_frame_atomic(curve, out / 'retention_curve.parquet')
    return results
