"""exp_054: ranking on the test's own chemistry, and the bar that chemistry implies.

Every honest-CV bar in this project is set on a query population that is ~99% `pluskal_ms2` and
`gnps`, the two libraries COCONUT covers worst (0.171 and 0.349, exp_029 v2). The headline those
runs report is the product

    honest MRR = coverage x ranking given reach

so on a population whose coverage is 0.2656 (exp_042, NP-eligible) roughly three quarters of the
queries score 0 under every arm and contribute nothing to any paired difference. A lever that
lifts ranking by X therefore shows up as 0.2656*X, and a +0.02 honest bar is really a demand for
**+0.075 ranking given reach**. On `enveda-np-examples`, the one library matching the test's
instrument and chemistry, coverage is 0.9833 (exp_042, all 240) and the same bar is +0.0203.
`bar_in_ranking_units` and `rescale_gain` make that conversion explicit so a run cannot quote a
gain against a bar measured on a different population again.

The number this module exists to pin down is the other half: ranking given reach on that
chemistry. exp_029 v2 measured it at **0.384 on 27 molecules**, because the honest harness draws
its report half from one held-out fold and that fold holds only 27 `enveda-np-examples`
identities (exp_042's ROTATION-REQUIRED). Scoring all 240 needs molecules the ranker trained on,
so the straightforward version of that measurement is not honest.

What is honest, and cheap, is to measure the exposure itself. The pool is restricted the same way
for both arms -- every query key is removed from the train side, so reachability is COCONUT-only
and `pool_cv.assert_honest` holds -- and the arms differ in one respect only:

    unseen: query molecules in the held-out fold; the ranker never saw them (n ~ 27)
    seen:   query molecules outside it; the ranker trained on their structures (n ~ 210)

If the two rank alike, the exposure is not worth four A100 retrains and the 240-molecule number
can be quoted. If `seen` ranks far better, the rotation is required and this run has priced it.
That is the whole decision, and it needs no training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---- the query set ---------------------------------------------------------------------------

def library_keys(train, library, key='canonical_key', lib='ingest_lib'):
    """Keys with at least one spectrum in `library`.

    A structure sits in several libraries, so this is membership, not a partition: the same key
    can be returned for two libraries and per-library counts do not sum to the population.
    """
    held = train[train[lib] == library]
    return set(held[key])


def fold_split(keys, fold_of, heldout_fold):
    """`keys` split by whether the ranker's training fold excluded them.

    `unseen` is the honest arm. `seen` is every other fold, where the exp_027 run had the
    structure in its training slates, so its ranking is an upper bound rather than a measurement.
    A key with no fold assignment is dropped rather than guessed at.
    """
    unseen, seen = [], []
    for k in sorted(keys):
        fold = fold_of.get(k)
        if fold is None or (isinstance(fold, float) and np.isnan(fold)):
            continue
        (unseen if int(fold) == int(heldout_fold) else seen).append(k)
    return unseen, seen


# ---- intervals -------------------------------------------------------------------------------

def mean_interval(values, seed=42, draws=2000):
    """Bootstrap mean and 95% interval over one sample."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(n=0, mean=None, ci95=None)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(draws, len(values)), replace=True).mean(1)
    return dict(n=int(len(values)), mean=float(values.mean()),
                ci95=np.quantile(boot, [.025, .975]).tolist())


def difference(a, b, seed=42, draws=2000):
    """Unpaired bootstrap difference of means, `a` minus `b`.

    The arms hold different molecules, so there is nothing to pair: each side is resampled
    independently and the difference taken draw by draw.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not len(a) or not len(b):
        return dict(n_a=int(len(a)), n_b=int(len(b)), estimate=None, ci95=None)
    rng = np.random.default_rng(seed)
    boot = (rng.choice(a, size=(draws, len(a)), replace=True).mean(1)
            - rng.choice(b, size=(draws, len(b)), replace=True).mean(1))
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(n_a=int(len(a)), n_b=int(len(b)),
                estimate=float(a.mean() - b.mean()),
                ci95=[float(lo), float(hi)],
                half_width=float((hi - lo) / 2))


# ---- the bar, on whichever population is being measured --------------------------------------

def bar_in_ranking_units(honest_bar, coverage):
    """What an honest-MRR bar demands of ranking given reach, at this coverage.

    Unreachable queries score 0 under every arm, so they enter the honest mean as a constant and
    divide any ranking gain by the coverage. Returns None for a coverage of 0, where no ranking
    change can move the honest mean at all.
    """
    coverage = float(coverage)
    if coverage <= 0:
        return None
    return float(honest_bar) / coverage


def rescale_gain(honest_gain, coverage, target_coverage=None):
    """One measured honest gain, re-expressed in ranking units and at another coverage.

    `honest_gain` is what a run reported over its whole query population; dividing by that
    population's coverage recovers the gain among the queries that could move, and multiplying by
    `target_coverage` says what the same ranking improvement would be worth on a population with
    that reach. Both coverages are inputs, so the result inherits their status: this is a
    conversion of someone else's measurement, never a new measurement.
    """
    coverage = float(coverage)
    if coverage <= 0:
        return dict(honest_gain=float(honest_gain), ranking_gain=None, at_target=None)
    ranking = float(honest_gain) / coverage
    return dict(honest_gain=float(honest_gain), ranking_gain=ranking,
                at_target=None if target_coverage is None
                else float(ranking) * float(target_coverage))


def rescale_table(records, coverage, target_coverage, honest_bar):
    """A table of past honest gains re-read at `target_coverage`, with pass/fail against the bar.

    `records` is a list of `{'run': ..., 'honest_gain': ...}` taken from CONFIG — the numbers are
    quoted from the executed runs named there and are inputs to this notebook, not findings of it.
    The point of printing it is that the conversion is arithmetic and reviewable, so a rejection
    measured on the wrong population cannot keep standing by inertia.
    """
    rows = []
    for rec in records:
        scaled = rescale_gain(rec['honest_gain'], coverage, target_coverage)
        clears = (None if scaled['at_target'] is None
                  else bool(scaled['at_target'] > float(honest_bar)))
        rows.append(dict(run=rec['run'], honest_gain=scaled['honest_gain'],
                         ranking_gain=scaled['ranking_gain'],
                         at_target_coverage=scaled['at_target'],
                         clears_bar_at_target=clears, note=rec.get('note', '')))
    return pd.DataFrame(rows)


# ---- the decision ----------------------------------------------------------------------------

def decide(unseen, seen, cfg):
    """Is the ranker's training exposure small enough to quote the full-library number?

    `unseen` and `seen` are the per-molecule reciprocal ranks of the reachable queries in each
    arm. The verdict is about the exposure, not about the score:

    LEAK-SMALL    the difference interval lies inside +-`leak_tolerance`, so the exposure cannot
                  carry the headline and the pooled ranking over both arms is quotable.
    LEAK-LARGE    the interval lies entirely outside it, so only `unseen` is a measurement and
                  the fold rotation is required to do better than its n.
    INCONCLUSIVE  too few unseen molecules to say either way, or an interval straddling the
                  tolerance. The honest arm still stands on its own n.

    This gate is deliberately coarse and `half_width` says how coarse. One library's held-out
    fold supplies a few dozen molecules, and reciprocal ranks on a real window have a spread of
    roughly 0.4, so the difference of means carries a half-width of about 0.12 at those counts.
    A tolerance tighter than that cannot return LEAK-SMALL whatever the data, which is why the
    pre-registered value is loose: the question it can answer is whether exposure grossly
    inflates the full-library figure, not whether it moves it a little. `half_width` is reported
    beside the verdict so an INCONCLUSIVE is never mistaken for evidence of a gap.
    """
    unseen_stats = mean_interval(unseen, cfg['seed'], cfg['bootstrap_draws'])
    seen_stats = mean_interval(seen, cfg['seed'], cfg['bootstrap_draws'])
    gap = difference(seen, unseen, cfg['seed'], cfg['bootstrap_draws'])
    tol = float(cfg['leak_tolerance'])
    ci = gap['ci95']
    enough = unseen_stats['n'] >= int(cfg['leak_min_unseen']) and cfg['tier'] != 'Good'
    if not enough or ci is None:
        verdict = 'INCONCLUSIVE'
    elif ci[0] >= -tol and ci[1] <= tol:
        verdict = 'LEAK-SMALL'
    elif ci[0] > tol or ci[1] < -tol:
        verdict = 'LEAK-LARGE'
    else:
        verdict = 'INCONCLUSIVE'
    pooled = mean_interval(list(unseen) + list(seen), cfg['seed'], cfg['bootstrap_draws'])
    return dict(verdict=verdict,
                ranking_given_reach_unseen=unseen_stats,
                ranking_given_reach_seen=seen_stats,
                ranking_given_reach_pooled=pooled,
                exposure_gap=gap, leak_tolerance=tol,
                leak_min_unseen=int(cfg['leak_min_unseen']),
                resolvable=(None if gap.get('half_width') is None
                            else bool(gap['half_width'] <= tol)),
                power_note=('The difference half-width is '
                            f"{gap.get('half_width')} against a tolerance of {tol}: "
                            'a verdict of INCONCLUSIVE here is a statement about n, not '
                            'evidence that the arms differ.'),
                quotable=('pooled' if verdict == 'LEAK-SMALL' else 'unseen'),
                headline=(pooled if verdict == 'LEAK-SMALL' else unseen_stats),
                scope='The pool is restricted identically in both arms, so this compares the '
                      'RANKER TRAINING EXPOSURE only and says nothing about pool honesty. '
                      'LEAK-LARGE does not invalidate the unseen arm; it bounds how far the n '
                      'can be pushed without the per-fold retrain.')


def bar_report(cfg, measured_coverage=None):
    """The honest bar restated on the CV population and on this chemistry, side by side.

    `cv_coverage` and `np_coverage` are CONFIG inputs quoted from exp_042; `measured_coverage` is
    this run's own if it has one. The ratio is how much harsher the CV population makes every
    ranking bar, which is the thing that was never printed.
    """
    bar = float(cfg['honest_bar'])
    cv = bar_in_ranking_units(bar, cfg['cv_coverage'])
    np_cov = float(measured_coverage if measured_coverage is not None else cfg['np_coverage'])
    on_np = bar_in_ranking_units(bar, np_cov)
    return dict(honest_bar=bar,
                cv_coverage=float(cfg['cv_coverage']),
                np_coverage=np_cov,
                bar_in_ranking_units_cv=cv,
                bar_in_ranking_units_np=on_np,
                harshness_ratio=None if not on_np else float(cv / on_np),
                scope='Coverage figures are inputs quoted from exp_042, not findings of this '
                      'run. The ratio is arithmetic, not a hypothesis test.')
