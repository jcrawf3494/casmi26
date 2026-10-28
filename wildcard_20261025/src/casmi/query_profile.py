"""idea_099: the query is a variable, and so far we have treated it as a constant.

exp_037 cut the honest query set two ways. By novelty class the reach wall was flat — C1/C2/C3
at 0.767/0.790/0.787, a 2-point spread inside its own intervals. By spectrum library it was not:
hit rate ran from 0.141 on `pluskal_ms2` (467 of 900 queries) to 0.571 on `mona`, a five-fold
spread on ONE pool with ONE ranker in ONE run. Every lever in the queue acts on the pool
(idea_077, idea_098) or on the scorer (idea_085, idea_093). None acts on the query, and the reach
wall is 78% of the budget.

This module asks three questions of data already on Drive. None of them scores anything.

**1. Is the spread pool-side or query-side?** A library's hit rate factors exactly:

    hit = reachable x hit_given_reachable

where `reachable` means the answer is in the pool and inside the candidate window at all. Those
are different diagnoses with opposite fixes. If `pluskal_ms2` molecules are simply absent from
train union COCONUT, no amount of spectrum work helps and the lever is the pool. If they are
present and we fail to find them, the pool is fine and the lever is the spectrum.

**2. Does novelty separate anything once library is held fixed?** The marginal novelty cut was
flat, but flat margins can hide a real effect, and a *visible* margin can be entirely confounded
— novelty class and library are both properties of the same molecules. This matters beyond
bookkeeping: a C3 router gate trained on CV can learn "this spectrum came from a poor library",
score well in cross-validation, and fail on a hidden test drawn from a different mix. The test
here is direct standardisation: recompute each class's outcome against one common library mix, so
every class is compared on the same chemistry, and see whether anything survives.

**3. Which spectrum features move the outcome, within a library?** Peak count, collision energy,
adduct usability, number of spectra, precursor m/z, base-peak dominance. Reported marginally and
library-standardised side by side, because the gap between those two numbers IS the confounding.

The same standardisation does all three jobs, which is why they are one module. Nothing here
fits a model: direct standardisation is a weighted mean, so every number stays readable as a
count and a share, and the only statistics are bootstrap intervals that resample molecules
within their stratum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: A stratum thinner than this cannot support a bar, and is flagged rather than dropped — dropping
#: it silently is how a mix gets re-weighted without anyone deciding to.
MIN_STRATUM = 30


def explode_libraries(frame, column='libraries'):
    """One row per (molecule, library). A molecule with spectra in two libraries counts in both.

    exp_031 and exp_032 both save `libraries` as a ';'-joined string, as `pool_cv.library_mrr`
    reads it. Rows with no library are dropped, not relabelled, so they cannot become a stratum.
    """
    out = frame.assign(_lib=frame[column].fillna('').astype(str).str.split(';')).explode('_lib')
    out['_lib'] = out['_lib'].astype(str).str.strip()
    return out[out._lib.astype(bool)].rename(columns={'_lib': 'library'}).reset_index(drop=True)


def reach_split(frame, hit='hit', reachable='reachable', stratum='library', min_n=MIN_STRATUM,
                seed=42, draws=2000, extras=()):
    """Per stratum: `hit = reachable x hit_given_reachable`, the factorisation of question 1.

    `hit_given_reachable` is NaN where nothing was reachable, which is a real answer (we cannot
    say how well we rank what we never saw) and must not be read as zero.

    `extras` names further columns to average per stratum and carry alongside — descriptive only,
    never part of the factorisation, so a column added for context cannot quietly enter the gate.
    """
    rows, rng = [], np.random.default_rng(seed)
    for name, part in frame.groupby(stratum, sort=True):
        h = part[hit].to_numpy(dtype=float)
        r = part[reachable].to_numpy(dtype=float)
        n_reach = int(r.sum())
        boot = np.full(draws, np.nan)
        if n_reach:
            idx = rng.integers(len(h), size=(draws, len(h)))
            num, den = h[idx].sum(1), r[idx].sum(1)
            boot = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        rows.append(dict(
            stratum=str(name), n=int(len(h)), n_reachable=n_reach,
            hit_rate=float(h.mean()), reachable_rate=float(r.mean()),
            hit_given_reachable=float(h.sum() / n_reach) if n_reach else None,
            hgr_ci95=(np.nanquantile(boot, [.025, .975]).tolist() if n_reach else None),
            small=bool(len(h) < min_n),
            **{f'mean_{c}': (float(pd.to_numeric(part[c], errors='coerce').mean())
                             if c in part else None) for c in extras}))
    return pd.DataFrame(rows)


def spread_verdict(table, min_n=MIN_STRATUM):
    """Which of the two factors carries the between-stratum spread — the pool, or the query.

    Compared on the log scale, because the factors multiply: a 2x spread in reach and a 2x spread
    in ranking-given-reach contribute equally to a 4x spread in hit rate, and a difference of
    rates would make the larger factor look bigger merely for being larger.
    """
    # `small` is recomputed from `n` rather than read off the column, so this function gives the
    # same answer whatever size floor the table was built with.
    use = table[(table.n >= min_n) & table.hit_given_reachable.notna()
                & (table.reachable_rate > 0) & (table.hit_given_reachable > 0)]
    if len(use) < 2:
        return dict(verdict='UNDECIDED', reason='fewer than two strata above the size floor',
                    n_strata=int(len(use)))
    reach = np.log(use.reachable_rate.to_numpy(dtype=float))
    given = np.log(use.hit_given_reachable.to_numpy(dtype=float))
    r_spread, g_spread = float(reach.max() - reach.min()), float(given.max() - given.min())
    return dict(verdict='POOL' if r_spread > g_spread else 'QUERY',
                n_strata=int(len(use)),
                log_spread_reachable=r_spread, log_spread_given_reachable=g_spread,
                fold_reachable=float(np.exp(r_spread)), fold_given_reachable=float(np.exp(g_spread)),
                widest_reachable=[str(use.stratum.iloc[int(reach.argmin())]),
                                  str(use.stratum.iloc[int(reach.argmax())])],
                widest_given=[str(use.stratum.iloc[int(given.argmin())]),
                              str(use.stratum.iloc[int(given.argmax())])],
                note=('coverage of the pool differs more across libraries than our ability to '
                      'rank what we reached' if r_spread > g_spread else
                      'we reach comparable shares and differ in what we do with them'))


def stratum_weights(frame, stratum='library'):
    """The one mix every group gets standardised to: this query set's own stratum shares."""
    counts = frame.groupby(stratum, sort=True).size()
    return (counts / counts.sum()).to_dict()


def standardise(frame, group, outcome, stratum='library', weights=None, min_cell=1):
    """Each group's outcome recomputed against one common stratum mix (direct standardisation).

    The crude mean lets each group be scored on whatever chemistry it happens to contain. The
    standardised mean scores every group on the SAME chemistry, so a difference that survives is
    a difference in the group and not in its mix. Strata a group never occupies are dropped from
    its own weighting and the rest renormalised, which is reported as `coverage`: a group standing
    on half the mix is not comparable to one standing on all of it, however tight its interval.
    """
    weights = dict(weights or stratum_weights(frame, stratum))
    rows = []
    for name, part in frame.groupby(group, sort=True):
        cells = part.groupby(stratum, sort=True)[outcome].agg(['mean', 'size'])
        cells = cells[cells['size'] >= min_cell]
        w = {s: weights[s] for s in cells.index if s in weights}
        total = float(sum(w.values()))
        rows.append(dict(
            group=str(name), n=int(len(part)),
            crude=float(part[outcome].mean()),
            standardised=(float(sum(w[s] * cells.loc[s, 'mean'] for s in w) / total)
                          if total > 0 else None),
            coverage=total, n_strata=int(len(w)),
            thin_cells=sorted(str(s) for s in cells.index
                              if s in w and cells.loc[s, 'size'] < MIN_STRATUM)))
    return pd.DataFrame(rows)


def standardised_gap(frame, group, outcome, a, b, stratum='library', seed=42, draws=2000):
    """`a` minus `b` on the common mix, with a bootstrap that resamples within each stratum.

    Resampling within the stratum is the point: a bootstrap over the whole frame would let the
    stratum mix itself wobble, which is exactly the variation standardisation removed. A draw in
    which some stratum happens to contain only one of the two groups contributes that stratum to
    neither, and the renormalisation is redone per draw, so `coverage` varies with the resample
    as it should rather than being frozen at the point estimate's value.
    """
    weights = stratum_weights(frame, stratum)
    sub = frame[frame[group].astype(str).isin([str(a), str(b)])]
    rng = np.random.default_rng(seed)

    num = np.zeros(draws)       # sum of w * cell mean, over strata holding both groups
    den = np.zeros(draws)       # sum of those w, per draw -- the renormaliser
    for s, part in sub.groupby(stratum, sort=True):
        w = float(weights.get(s, 0.0))
        if w <= 0 or not len(part):
            continue
        y = part[outcome].to_numpy(dtype=float)
        is_a = part[group].astype(str).eq(str(a)).to_numpy()
        idx = rng.integers(len(y), size=(draws, len(y)))
        ys, as_ = y[idx], is_a[idx]
        n_a, n_b = as_.sum(1), (~as_).sum(1)
        both = (n_a > 0) & (n_b > 0)
        diff = np.zeros(draws)
        np.divide((ys * as_).sum(1), np.where(n_a > 0, n_a, 1), out=diff, where=both)
        other = np.zeros(draws)
        np.divide((ys * ~as_).sum(1), np.where(n_b > 0, n_b, 1), out=other, where=both)
        num += np.where(both, w * (diff - other), 0.0)
        den += np.where(both, w, 0.0)

    boot = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    base = standardise(sub, group, outcome, stratum, weights)
    point = {r['group']: r['standardised'] for _, r in base.iterrows()}
    crude = {r['group']: r['crude'] for _, r in base.iterrows()}
    shared = standardise(sub[sub[stratum].isin(
        {s for s, p in sub.groupby(stratum, sort=True)
         if p[group].astype(str).nunique() == 2})], group, outcome, stratum, weights)
    paired = {r['group']: r['standardised'] for _, r in shared.iterrows()}
    ok = np.isfinite(boot)
    return dict(a=str(a), b=str(b),
                crude_gap=(float(crude[str(a)] - crude[str(b)])
                           if str(a) in crude and str(b) in crude else None),
                standardised_gap=(float(paired[str(a)] - paired[str(b)])
                                  if paired.get(str(a)) is not None
                                  and paired.get(str(b)) is not None else None),
                unpaired_gap=(float(point[str(a)] - point[str(b)])
                              if point.get(str(a)) is not None
                              and point.get(str(b)) is not None else None),
                ci95=(np.quantile(boot[ok], [.025, .975]).tolist()
                      if ok.sum() >= draws // 2 else None),
                draws_used=int(ok.sum()))


def novelty_verdict(gaps, bar):
    """Pre-registered: novelty carries information only if a gap survives standardisation.

    `gaps` are the pairwise results from `standardised_gap`. A gap survives if its interval
    excludes zero AND its magnitude clears `bar`. If none survives, the C3 router must not gate on
    novelty: a gate that scores well on CV is then reading query quality, which the hidden test
    re-mixes.

    The negative verdict is one word but two situations, and `reason` keeps them apart. A gap can
    fail because standardisation destroyed it, which IS confounding and is the warning the router
    needs; or because it was always too small to act on, which is not confounding and would be a
    slander on the data to call one.
    """
    survived, shrunk, significant = [], [], []
    for g in gaps:
        s, ci, crude = g.get('standardised_gap'), g.get('ci95'), g.get('crude_gap')
        name = f"{g.get('a')}-{g.get('b')}"
        if s is None or not ci:
            continue
        excludes_zero = ci[0] > 0 or ci[1] < 0
        if excludes_zero:
            significant.append(name)
        if excludes_zero and abs(s) >= bar:
            survived.append(name)
        if crude is not None and abs(crude) >= bar and abs(s) < abs(crude) * 0.5:
            shrunk.append(name)
    if survived:
        reason = 'at least one novelty gap survives holding library fixed'
    elif shrunk:
        reason = ('every novelty gap shrank by more than half under standardisation, so a gate '
                  'trained on novelty is at risk of learning query quality instead')
    else:
        reason = ('no novelty gap was large enough to act on before or after standardisation, '
                  'so novelty is uninformative here rather than confounded')
    return dict(verdict='NOVELTY-REAL' if survived else 'NOVELTY-NOT-USABLE',
                survived=survived, halved_by_standardisation=shrunk,
                significant_but_below_bar=[n for n in significant if n not in survived],
                confounded=bool(shrunk and not survived), bar=bar, note=reason)


#: Per-molecule spectrum features. Each takes the molecule's eval spectra and returns one float,
#: or NaN where the column is missing or unusable — never a zero, which would be a measurement.
def _num(series):
    return pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)


def _peak_count(group, cfg):
    v = _num(group.num_peaks) if 'num_peaks' in group else np.array([np.nan])
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan


def _base_peak_share(group, cfg):
    """How much of the total intensity sits in the single largest peak.

    A spectrum that is one dominant peak and noise carries little structural evidence however
    many peaks it nominally has, which `num_peaks` alone cannot see.
    """
    shares = []
    col = 'ms2_normalized_intensities'
    if col not in group:
        return np.nan
    for v in group[col]:
        z = np.asarray(v if v is not None else [], dtype=float).reshape(-1)
        z = z[np.isfinite(z) & (z > 0)]
        if len(z):
            shares.append(float(z.max() / z.sum()))
    return float(np.mean(shares)) if shares else np.nan


def _collision_energy(group, cfg):
    from .census import ce_scalar
    if 'collision_energy_ev' not in group:
        return np.nan
    vals = [ce_scalar(v) for v in group.collision_energy_ev]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else np.nan


def _n_spectra(group, cfg):
    """Spectra the ranker saw. Capped at `spectra_eval`, so it saturates and says little."""
    return float(len(group))


def _n_spectra_available(group, cfg, full=None):
    """Spectra the molecule HAS, before the `spectra_eval` cap.

    exp_041 v1 measured only the capped count, which is `spectra_eval` for almost every molecule
    and therefore constant at its own median — the association cell could say nothing about it.
    The uncapped count is the one that varies, and it is also the one a spectrum-selection lever
    would act on.
    """
    return float(len(full if full is not None else group))


def _n_adducts(group, cfg):
    return float(group.adduct.nunique()) if 'adduct' in group else np.nan


def _usable_adduct_share(group, cfg):
    """The share of this molecule's eval spectra whose adduct yields a finite neutral mass.

    idea_080 measured this at the molecule level and found zero molecules with none usable; the
    share is the finer reading, because a molecule whose first spectra are unusable is ranked from
    whatever is left.
    """
    from . import ranker_prod as rp
    ok = [bool(np.isfinite(rp.query_mass(r, cfg))) for _, r in group.iterrows()]
    return float(np.mean(ok)) if ok else np.nan


def _precursor_mz(group, cfg):
    v = _num(group.precursor_mz) if 'precursor_mz' in group else np.array([np.nan])
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan


def _tims_share(group, cfg):
    """The test spectra are timsTOF; a query with no timsTOF spectrum is off-instrument."""
    if 'instrument_type' not in group:
        return np.nan
    s = group.instrument_type.fillna('').astype(str).str.strip().str.lower()
    return float(s.eq('timstof').mean())


#: Features needing the molecule's full spectrum set, not just the ones the ranker scored.
NEEDS_FULL_GROUP = ('n_spectra_available',)

FEATURES = {
    'n_spectra': _n_spectra,
    'n_spectra_available': _n_spectra_available,
    'median_num_peaks': _peak_count,
    'base_peak_share': _base_peak_share,
    'mean_collision_energy': _collision_energy,
    'n_adducts': _n_adducts,
    'usable_adduct_share': _usable_adduct_share,
    'median_precursor_mz': _precursor_mz,
    'timstof_share': _tims_share,
}


def query_features(groups, keys, cfg, features=None, progress=lambda it: it):
    """One row per molecule: `canonical_key` plus every feature in `features`.

    `groups` maps key -> that molecule's spectra, exactly as the ranking notebooks build it, and
    only the spectra the ranker actually saw are profiled (`ranker_prod.eval_spectra`), so a
    feature describes the evidence the model had rather than everything the library holds.
    """
    from . import ranker_prod as rp
    features = dict(features or FEATURES)
    rows = []
    for key in progress(list(keys)):
        full = groups[key]
        group = rp.eval_spectra(full, cfg)
        row = dict(canonical_key=key)
        for name, fn in features.items():
            try:
                row[name] = float(fn(group, cfg, full=full) if name in NEEDS_FULL_GROUP
                                  else fn(group, cfg))
            except Exception:
                row[name] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def feature_association(frame, feature, outcome='hit', stratum='library', seed=42, draws=2000):
    """How much the outcome differs between the top and bottom half of a feature.

    Crude and library-standardised, by splitting at the feature's median and reusing
    `standardised_gap`. A median split rather than a correlation because the outcome is binary and
    the gap is then in the outcome's own units — the same units as the reach wall it is meant to
    explain — instead of a unitless coefficient nobody can price.
    """
    usable = frame[np.isfinite(pd.to_numeric(frame[feature], errors='coerce'))]
    if len(usable) < 2 * MIN_STRATUM:
        return dict(feature=feature, n=int(len(usable)), verdict='UNDECIDED',
                    reason=('the feature was never measured — its column is missing from the '
                            'input' if not len(usable) else
                            'too few molecules with this feature measured'))
    cut = float(pd.to_numeric(usable[feature], errors='coerce').median())
    half = usable.assign(_half=np.where(
        pd.to_numeric(usable[feature], errors='coerce') > cut, 'high', 'low'))
    if half._half.nunique() < 2:
        return dict(feature=feature, n=int(len(usable)), verdict='UNDECIDED',
                    reason='the feature is constant at its median')
    gap = standardised_gap(half, '_half', outcome, 'high', 'low', stratum, seed, draws)
    return dict(feature=feature, n=int(len(usable)), median=cut, **gap)


def rank_features(associations, bar):
    """Features ordered by the part of their effect that survives holding library fixed."""
    rows = []
    for a in associations:
        s = a.get('standardised_gap')
        ci = a.get('ci95')
        rows.append(dict(
            feature=a['feature'], n=a.get('n'),
            crude_gap=a.get('crude_gap'), standardised_gap=s, ci95=ci,
            real=bool(s is not None and ci and (ci[0] > 0 or ci[1] < 0) and abs(s) >= bar),
            confounded=bool(s is not None and a.get('crude_gap') is not None
                            and abs(s) < abs(a['crude_gap']) * 0.5)))
    table = pd.DataFrame(rows)
    if len(table):
        table = table.reindex(
            table.standardised_gap.abs().sort_values(ascending=False, na_position='last').index)
    return table.reset_index(drop=True)
