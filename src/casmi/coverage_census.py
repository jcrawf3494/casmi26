"""Full-population coverage census: the honest-CV reach term at n=274,186 (idea_101, 2026-10-21).

Every bar we have set on the honest pool rests on 900 query molecules, and exp_037 showed the
binding term is reach, not ranking: 0.781 of the budget sits on molecules no re-ordering can
reach. exp_041 then found the per-library spread is a *coverage* spread, not a ranking one.

Coverage needs no model and no spectra. Under the exp_029/031/032 construction the deployment
pool is `train minus the held-out fold, plus the external source as it is`, and holding a fold
out removes exactly those structures' own keys — so a held-out structure is reachable if and
only if the external source holds its key:

    reachable(key)  <=>  key in external

That is a set membership over 274,186 structures, not 900, and it is independent of which fold
was held out. So the quantity that dominates the score can be measured on the whole labelled
population, per library and per novelty class, in minutes of CPU and with no ranker involved.
`coverage_at` reproduces any existing run's coverage from its own query keys, which is how a
census run proves it is measuring the same thing the scored runs measured.

The module also answers the question that decides whether the 900 is worth rebuilding:
`eligible_mix` reports what each library and class *would* contribute at the full report half,
so the choice is made on counts rather than on an estimate of them.

Nothing here is a hypothesis test. `decide_mix` carries the one pre-registered rule: a library
needs `min_n` molecules before a mix-weighted bar may be quoted on it, so if the full report
half still leaves the headline library under that count, raising `select_per_class` does not fix
the mix and only rotating the report fold can.
"""
import numpy as np
import pandas as pd

from . import experiment_validation as ev


def structure_libraries(train, key='canonical_key', lib='ingest_lib'):
    """canonical_key -> sorted tuple of the libraries that hold a spectrum of it.

    A structure routinely sits in several libraries, so these tuples do not partition the
    population and per-library counts sum to more than the number of structures. That is a
    property of the data, not a bug: exp_037's library table sums to 1,448 over 900 molecules.
    """
    grouped = train.groupby(key, sort=True)[lib].agg(lambda s: tuple(sorted(set(s.dropna()))))
    return grouped.to_dict()


def np_eligible(train, exclude, key='canonical_key', lib='ingest_lib'):
    """Keys with at least one spectrum outside `exclude` — the CV's own NP-library filter.

    Identical in meaning to `NP_KEYS` in cell 05 of exp_029/031/032, lifted here so a census
    and a scored run cannot drift apart on what "in an NP library" means.
    """
    kept = train[~train[lib].isin(list(exclude))]
    return set(kept[key])


def reachable(keys, external_keys):
    """The honest-CV reach flag per key: present in the external source, nothing else.

    Derivation is in the module docstring. Holding a fold out deletes exactly the held-out
    structures' own keys from the train component, so the external source is the only remaining
    way for one to be in the pool.
    """
    external = set(external_keys)
    keys = list(keys)
    return pd.Series([k in external for k in keys], index=pd.Index(keys, name='canonical_key'))


def coverage_table(reach, groups, min_n=30):
    """Coverage per group with a Wilson interval, plus `small` where n is below `min_n`.

    `reach` is the boolean Series from `reachable`; `groups` maps key -> a group label or an
    iterable of them (a library tuple). A key with several labels is counted under each, so the
    rows overlap by construction and their n values do not sum to len(reach).
    """
    rows = []
    bucket = {}
    for key, hit in reach.items():
        labels = groups.get(key)
        if labels is None:
            labels = ('(none)',)
        elif isinstance(labels, str):
            labels = (labels,)
        for label in (labels or ('(none)',)):
            bucket.setdefault(label, []).append(bool(hit))
    for label in sorted(bucket):
        stats = ev.recall_interval(np.asarray(bucket[label], dtype=float))
        rows.append(dict(group=label, n=stats['n'], reachable=stats['hits'],
                         coverage=stats['rate'], ci95=stats['ci95'],
                         small=bool(stats['n'] < min_n)))
    return pd.DataFrame(rows)


def spread(table, min_n=30):
    """Ratio of the highest to the lowest coverage among groups large enough to quote.

    `separated` is the honest form of the claim: it is true only when the top group's Wilson
    lower bound is above the bottom group's upper bound, so a ratio driven by two overlapping
    intervals cannot be reported as a spread.
    """
    use = table[(~table.small) & table.coverage.notna() & (table.n > 0)]
    if len(use) < 2:
        return dict(ratio=None, high=None, low=None, separated=None, n_groups=int(len(use)))
    top = use.loc[use.coverage.idxmax()]
    bot = use.loc[use.coverage.idxmin()]
    ratio = float(top.coverage / bot.coverage) if bot.coverage else None
    return dict(ratio=ratio,
                high=dict(group=top.group, coverage=float(top.coverage), n=int(top.n),
                          ci95=list(top.ci95)),
                low=dict(group=bot.group, coverage=float(bot.coverage), n=int(bot.n),
                         ci95=list(bot.ci95)),
                separated=bool(top.ci95[0] > bot.ci95[1]),
                n_groups=int(len(use)))


def coverage_at(reach, query_keys):
    """Coverage over one existing run's own query keys, for agreement with a scored run.

    A census that cannot reproduce exp_031's 0.280 on exp_031's own 900 molecules is measuring
    something else, so this is the check that makes the full-population numbers citable.
    """
    keys = [k for k in query_keys if k in reach.index]
    missing = len(list(query_keys)) - len(keys)
    stats = ev.recall_interval(reach.loc[keys].to_numpy(dtype=float))
    return dict(coverage=stats['rate'], ci95=stats['ci95'], n=stats['n'], missing_keys=missing)


def eligible_mix(keys, groups):
    """What each group would contribute if the query cap were lifted to all of `keys`.

    This is the count the mix decision turns on. `select_per_class` is the only step in the
    funnel with no scientific reason behind it, and the counts here say what lifting it buys per
    library before any hours are spent lifting it.
    """
    counts = {}
    for key in keys:
        labels = groups.get(key) or ('(none)',)
        if isinstance(labels, str):
            labels = (labels,)
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def stratum_distortion(reach, novelty):
    """Population novelty shares against the 300-per-class query shares the harness imposes.

    `selection_queries` takes up to `select_per_class` from each exp_004 stratum, which forces an
    equal split onto a population that is not equally split. The ratio printed here is how much
    each class is over- or under-represented in every bar set on the 900.
    """
    labels = [novelty.get(k, 'C?') for k in reach.index]
    counts = pd.Series(labels).value_counts().sort_index()
    total = int(counts.sum())
    classes = sorted(counts.index)
    rows = []
    for cls in classes:
        population = float(counts[cls] / total) if total else None
        queried = 1.0 / len(classes) if classes else None
        rows.append(dict(novelty=cls, n_population=int(counts[cls]),
                         population_share=population, queried_share=queried,
                         oversampled=float(queried / population)
                         if population else None))
    return pd.DataFrame(rows)


def precision_projection(rr, n_target, seed=42, draws=2000):
    """The bootstrap half-width now, and what it becomes at `n_target`, on observed values.

    Resampling cannot manufacture molecules we have not scored, so the projection is the
    1/sqrt(n) scaling of the measured half-width and is labelled as a projection, not a
    measurement. It is here so the cost of raising the cap can be weighed against what the
    tighter interval would decide.
    """
    rr = np.asarray(rr, dtype=float)
    if len(rr) < 2 or n_target <= 0:
        return dict(n=int(len(rr)), half_width=None, n_target=int(n_target),
                    projected_half_width=None, factor=None)
    rng = np.random.default_rng(seed)
    boot = rng.choice(rr, size=(draws, len(rr)), replace=True).mean(1)
    lo, hi = np.quantile(boot, [.025, .975])
    half = float((hi - lo) / 2)
    factor = float(np.sqrt(len(rr) / n_target))
    return dict(n=int(len(rr)), mean=float(rr.mean()), half_width=half,
                n_target=int(n_target), projected_half_width=half * factor, factor=factor)


def decide_mix(mix, cfg):
    """Pre-registered: does lifting the query cap make the headline library quotable?

    The bar is a count, fixed before any count was read, and it is the same `min_n` that
    `pool_cv.library_mrr` uses to stamp a library `small`. CAP-SUFFICIENT means raising
    `select_per_class` is enough to put a mix-weighted bar on the test's own chemistry.
    ROTATION-REQUIRED means it is not, and only rotating the report fold accumulates that
    library — which costs a ranker per fold and is a different decision.
    """
    library = cfg['headline_library']
    bar = int(cfg['mix_min_molecules'])
    have = int(mix.get(library, 0))
    verdict = 'CAP-SUFFICIENT' if have >= bar else 'ROTATION-REQUIRED'
    return dict(verdict=verdict, headline_library=library, mix_min_molecules=bar,
                at_full_report_half=have)
