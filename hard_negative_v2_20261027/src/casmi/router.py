"""The pool-failure router (idea_090): will train + COCONUT fail on this molecule?

Why this is not a novelty router, and why that is the point
-----------------------------------------------------------
A class-3 molecule is absent from both PubChem and COCONUT (host 742274), so no database reaches
it and generation is the only instrument. Handing a molecule's **lead** slots to a generator pays
only if we can tell in advance which molecules the database cannot reach: exp_037 measured rank 1
at 64.8% of the score and the whole 11-25 tail at 1.9%, so a generated candidate that does not land
in the top 3 buys nothing, and a lead slot spent on a molecule we *could* have retrieved costs its
whole retrieval RR.

exp_041 killed the two labels this was going to be trained on. `pool_cv.restrict_pool` and
`analog_pool.honest_frame` delete **every** held-out structure identically, whatever its exp_004
novelty label, so neither the novelty stratum nor the honest-pool holdout has any operational
effect on reachability: both are novelty-blind by construction, and a router sized on either is
sized on nothing.

What survives is a different question, and it is the one a lead-slot decision actually turns on:
**not** "is this molecule the competition's class 3" but "will *our* pool fail on it". Our pool is
train + COCONUT with no PubChem in it, and pool failure in that pool is a natural fact about a
molecule, not something we impose by deleting rows. `enveda-180` exhibits it at scale on the test's
own instrument -- COCONUT holds 50 of its 182,939 structures (exp_005 v2), so ~182,889 are pool
absent without anyone deleting anything -- while `enveda-np-examples` is 0.983 covered. That spread
is the label, and it is why this module never takes a holdout key set.

Two hazards this module exists to make visible rather than to hide
-----------------------------------------------------------------
1. **A feature constant on the test can carry no information at deployment.** exp_041's strongest
   association was `timstof_share` (-0.223), and the test spectra are all timsTOF, so a router
   leaning on it would score well in CV and do nothing on the board. `deployable_features` drops
   any feature without spread on the instrument-matched libraries before a model sees it.
2. **Pool failure is correlated with library, and the deployment library is one we cannot train
   on.** The pool-failure examples we hold are drug-like (`enveda-180`); the hidden test is
   NP-like. A router validated by random CV reads library identity and inverts under that shift,
   so the primary arm here is trained on one set of libraries and evaluated on another
   (`library_holdout`), with `lolo_table` as the per-library detail and `permutation_null` as the
   floor a meaningless router would reach.

Nothing in this module is a measurement of the competition's class 3. It measures pool failure, on
chemistry we hold, and the gap between the two is a domain shift that stays in the caveats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import experiment_validation as ev

#: Smallest pool key set this module will accept as "our pool". exp_005 v2 packaged 454,845 COCONUT
#: keys and the union pool is 654,295 structures, so anything much under this is a holdout-restricted
#: pool -- the exact mistake exp_041 found, arriving by a different door.
MIN_POOL_KEYS = 400_000

#: Average retrieval reciprocal rank of a molecule that is NOT class 3, from the recorded
#: decomposition: (0.16*0.9306 + 0.45*0.196)/0.61. This is what a wrongly flagged molecule loses.
RETRIEVAL_RR = 0.389

MIN_STRATUM = 30


def pool_failure_labels(keys, pool_keys, min_pool=MIN_POOL_KEYS):
    """One row per molecule: `canonical_key` and `pool_failure`, from natural pool absence.

    `pool_keys` must be **COCONUT's** metric keys -- the only part of the train + COCONUT
    deployment pool that can reach a molecule the model was never trained on. A genuine test
    molecule is never among the training structures (the competition holds every test structure
    out), so retrieval reaches it only if COCONUT holds it; the train side of the pool is
    irrelevant to a novel molecule. Do NOT pass the full union (train + COCONUT) pool: its train
    structures include the query molecules themselves, which makes the label self-referential --
    almost everything comes out reachable and the fit has one class (found running exp_038 v1).
    COCONUT absence is a natural property of a structure, not something we create by deleting rows,
    so it does not reintroduce exp_041's novelty-blindness; the floor below refuses a pool small
    enough to have been fold- or holdout-restricted.
    """
    pool = set(pool_keys)
    if len(pool) < min_pool:
        raise ValueError(
            f'pool_keys holds {len(pool):,} keys, under the {min_pool:,} floor: this looks like a '
            'restricted pool. The label must come from the full COCONUT pool, because absence '
            'created by our own deletion carries no novelty signal (exp_041), and a novel molecule '
            'is reachable only through COCONUT. Pass COCONUT, not a restricted pool.')
    keys = pd.Index(pd.unique(pd.Series(list(keys), dtype=object)))
    return pd.DataFrame({'canonical_key': keys,
                         'pool_failure': (~keys.isin(pool)).astype(int)})


def balanced_panel(keys_by_library, cap, always=(), seed=42):
    """A molecule panel capped at `cap` per library, taking every molecule of `always` libraries.

    train's library sizes are not the test's, so a panel sampled uniformly follows the big
    poorly-covered libraries (exp_032's 467 `pluskal_ms2` / 433 `gnps` against 5 instrument-matched)
    and the router would be fitted almost entirely on chemistry the test does not have. Capping
    each library and taking all of the instrument-matched ones keeps the pool-failure signal from
    being swamped by one library's size. Deterministic: the draw is seeded and the keys are sorted.

    `keys_by_library` maps a library name to its molecule keys. A molecule in several libraries is
    returned under each; `single_library` is what later drops the ones that would leak a holdout.
    """
    rng = np.random.default_rng(seed)
    always = set(always)
    rows = []
    for lib in sorted(keys_by_library):
        keys = sorted(set(keys_by_library[lib]))
        if lib not in always and len(keys) > cap:
            keys = sorted(rng.choice(keys, int(cap), replace=False).tolist())
        rows += [dict(canonical_key=k, library=lib) for k in keys]
    return pd.DataFrame(rows)


def label_table(frame, label='pool_failure', stratum='library', min_n=MIN_STRATUM):
    """Base rate of pool failure per stratum, with a Wilson interval and a size flag.

    This table is a result on its own: it says how common pool failure is in each chemistry, which
    is the base rate every precision number below has to be read against.
    """
    rows = []
    for name, grp in frame.groupby(stratum, sort=True):
        y = pd.to_numeric(grp[label], errors='coerce').dropna().to_numpy(float)
        w = ev.recall_interval(y)
        rows.append(dict(stratum=str(name), n=w['n'], failures=w['hits'],
                         base_rate=w['rate'], ci95=w['ci95'], small=w['n'] < min_n))
    return pd.DataFrame(rows).sort_values('base_rate', ascending=False).reset_index(drop=True)


def single_library(frame, stratum='library'):
    """Molecules belonging to exactly one library, which is what a library holdout can be honest about.

    A molecule present in both the training libraries and the held-out one leaks across the split,
    so it is dropped here rather than silently averaged over. The caller reports how many went.
    """
    counts = frame.groupby('canonical_key', sort=True)[stratum].nunique()
    keep = set(counts[counts == 1].index)
    return frame[frame.canonical_key.isin(keep)].drop_duplicates('canonical_key').reset_index(drop=True)


def deployable_features(frame, features, instrument_libraries, stratum='library',
                        min_iqr=1e-9, min_measured=MIN_STRATUM):
    """Split `features` into those with spread on instrument-matched chemistry, and those without.

    A feature that is constant where the test lives cannot separate anything at deployment however
    well it separates in CV -- `timstof_share` and `usable_adduct_share` are both ~1.0 on the
    instrument-matched libraries, and `timstof_share` was exp_041's strongest association.
    """
    sub = frame[frame[stratum].astype(str).isin(list(instrument_libraries))]
    rows = []
    for f in features:
        v = pd.to_numeric(sub.get(f, pd.Series(dtype=float)), errors='coerce')
        v = v[np.isfinite(v)]
        iqr = float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) else np.nan
        enough = len(v) >= min_measured
        rows.append(dict(feature=f, n_measured=int(len(v)),
                         median=float(v.median()) if len(v) else np.nan, iqr=iqr,
                         deployable=bool(enough and np.isfinite(iqr) and iqr > min_iqr),
                         reason=('' if enough and np.isfinite(iqr) and iqr > min_iqr else
                                 'never measured on the instrument-matched libraries'
                                 if not enough else
                                 'constant where the test lives, so it cannot act at deployment')))
    table = pd.DataFrame(rows)
    return table, [f for f in table[table.deployable].feature]


def _design(frame, features):
    X = np.column_stack([pd.to_numeric(frame.get(f, np.nan), errors='coerce').to_numpy(float)
                         for f in features]) if features else np.zeros((len(frame), 0))
    return X.reshape(len(frame), len(features))


def _impute_scale(X):
    med = np.nanmedian(X, axis=0) if X.size else np.zeros(X.shape[1])
    med = np.where(np.isfinite(med), med, 0.0)
    Z = np.where(np.isfinite(X), X, med)
    sd = Z.std(axis=0) if X.size else np.ones(X.shape[1])
    sd = np.where(sd > 1e-12, sd, 1.0)
    return med, sd


def fit_logistic(X, y, l2=1.0, steps=50, tol=1e-9):
    """Ridge logistic regression by Newton steps. Deterministic, no rng, no new dependency.

    Newton rather than gradient descent because the design is at most a dozen standardised columns,
    so the Hessian is tiny and the fit converges in under ten iterations with nothing to tune --
    one less knob between a feature set and a precision number.
    """
    X, y = np.asarray(X, float), np.asarray(y, float).reshape(-1)
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    R = l2 * np.eye(A.shape[1])
    R[0, 0] = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - y) + R @ w
        H = A.T @ (A * np.clip(p * (1 - p), 1e-6, None)[:, None]) + R
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < tol:
            break
    if not np.all(np.isfinite(w)):
        raise FloatingPointError('the router fit diverged; check the feature columns for infinities')
    return w


def score_rows(w, X, med, sd):
    Z = (np.where(np.isfinite(X), X, med) - med) / sd
    return 1.0 / (1.0 + np.exp(-np.clip(np.column_stack([np.ones(len(Z)), Z]) @ w, -30, 30)))


def fit_and_score(train, test, features, label='pool_failure', l2=1.0):
    """Fit on `train`, return the predicted pool-failure probability for each row of `test`.

    Standardisation and median imputation are learned on the training libraries only, so nothing
    about the evaluation libraries reaches the model -- including their feature distribution, which
    is the part a domain shift moves.
    """
    Xtr, ytr = _design(train, features), pd.to_numeric(train[label]).to_numpy(float)
    med, sd = _impute_scale(Xtr)
    Ztr = (np.where(np.isfinite(Xtr), Xtr, med) - med) / sd
    w = fit_logistic(Ztr, ytr, l2=l2)
    return score_rows(w, _design(test, features), med, sd), w


def precision_at_recall(y, score, target_recall, g3=None, retrieval_rr=RETRIEVAL_RR):
    """Precision of the flagged set at the smallest flag count reaching `target_recall`.

    Ties in the score are broken by flagging all of them, so the number cannot be improved by an
    arbitrary ordering inside a tie. `net` prices the handover the way 2b of the plan does: per
    flagged molecule we gain `precision * g3` and lose `(1 - precision) * retrieval_rr`, and the
    leaderboard delta is that times the flagged fraction.
    """
    y = np.asarray(y, float).reshape(-1)
    score = np.asarray(score, float).reshape(-1)
    n, positives = len(y), float(y.sum())
    out = dict(n=int(n), positives=int(positives), target_recall=float(target_recall),
               base_rate=float(y.mean()) if n else None)
    if not n or positives == 0:
        return dict(out, flagged=0, recall=None, precision=None, ci95=None, lift=None,
                    threshold=None, flagged_fraction=None, net=None,
                    reason='no pool-failure molecule in this evaluation set')
    order = np.argsort(-score, kind='stable')
    hits = np.cumsum(y[order])
    k = int(np.searchsorted(hits, target_recall * positives - 1e-12) + 1)
    k = min(k, n)
    cut = score[order][k - 1]
    flag = score >= cut                      # take every tie at the cut, never a subset of one
    tp = float(y[flag].sum())
    w = ev.recall_interval(y[flag])
    precision = w['rate']
    net = (None if g3 is None else
           float(flag.mean() * (precision * g3 - (1 - precision) * retrieval_rr)))
    return dict(out, flagged=int(flag.sum()), recall=float(tp / positives),
                precision=float(precision), ci95=w['ci95'],
                lift=float(precision / y.mean()) if y.mean() > 0 else None,
                threshold=float(cut), flagged_fraction=float(flag.mean()), net=net, reason='')


def library_holdout(frame, holdout_libraries, features, label='pool_failure', stratum='library',
                    target_recall=0.30, g3=None, l2=1.0):
    """The primary arm: train on every other library, evaluate on the held-out ones.

    The held-out set should be the chemistry the hidden test actually has (the NP-like libraries),
    because that is the shift the router has to survive and the one random CV hides.
    """
    held = frame[frame[stratum].astype(str).isin(list(holdout_libraries))]
    train = frame[~frame[stratum].astype(str).isin(list(holdout_libraries))]
    if not len(held) or not len(train) or train[label].nunique() < 2:
        why = ('no evaluation molecules — the holdout libraries are absent from the panel, or all '
               'their molecules were dropped for crossing more than one library' if not len(held)
               else 'no training molecules — the holdout took every library' if not len(train)
               else f'the training side has one class only (all pool_failure='
                     f'{int(train[label].iloc[0])}), so there is nothing to separate')
        return dict(arm='library_holdout', n_train=int(len(train)), n_eval=int(len(held)),
                    train_failures=int(pd.to_numeric(train[label]).sum()) if len(train) else 0,
                    precision=None, ci95=None,
                    reason=f'the primary arm did not fit: {why}')
    score, w = fit_and_score(train, held, features, label, l2=l2)
    res = precision_at_recall(held[label].to_numpy(float), score, target_recall, g3=g3)
    return dict(res, arm='library_holdout', n_train=int(len(train)), n_eval=int(len(held)),
                train_base_rate=float(pd.to_numeric(train[label]).mean()),
                holdout=list(holdout_libraries),
                coefficients=dict(zip(['_intercept'] + list(features), w.tolist())))


def lolo_table(frame, features, label='pool_failure', stratum='library', target_recall=0.30,
               min_n=MIN_STRATUM, g3=None, l2=1.0):
    """Leave-one-library-out: the per-library detail behind the primary arm.

    Libraries under the size floor are flagged, not dropped -- a precision on fifteen molecules is
    a number worth seeing and not worth believing, and `enveda-180`'s 15 in exp_041 was read as a
    population once already.
    """
    rows = []
    for name in sorted(frame[stratum].astype(str).unique()):
        res = library_holdout(frame, [name], features, label, stratum, target_recall, g3=g3, l2=l2)
        rows.append(dict(stratum=name, n=res.get('n') or 0, small=(res.get('n') or 0) < min_n,
                         base_rate=res.get('base_rate'), precision=res.get('precision'),
                         ci95=res.get('ci95'), recall=res.get('recall'), lift=res.get('lift'),
                         flagged_fraction=res.get('flagged_fraction'), net=res.get('net'),
                         reason=res.get('reason', '')))
    return pd.DataFrame(rows)


def permutation_null(frame, holdout_libraries, features, label='pool_failure', stratum='library',
                     target_recall=0.30, seed=42, draws=200, l2=1.0):
    """What precision the same arm reaches with the labels shuffled inside each library.

    The floor to beat. Shuffling *within* library keeps each library's base rate intact, so the
    null says what a router reaches from the library mix alone -- which is the thing exp_041's
    verdict says is doing most of the work in every library-cut number we hold.
    """
    rng = np.random.default_rng(seed)
    out = []
    shuffled = frame.copy()
    for _ in range(int(draws)):
        y = shuffled[label].to_numpy(float).copy()
        for _, idx in shuffled.groupby(stratum, sort=True).groups.items():
            pos = shuffled.index.get_indexer(list(idx))
            y[pos] = rng.permutation(y[pos])
        shuffled[label] = y
        res = library_holdout(shuffled, holdout_libraries, features, label, stratum, target_recall,
                              l2=l2)
        if res.get('precision') is not None:
            out.append(res['precision'])
    if not out:
        return dict(draws=0, mean=None, p95=None,
                    reason='every permutation draw left an arm that could not be fitted')
    out = np.sort(np.asarray(out, float))
    return dict(draws=int(len(out)), mean=float(out.mean()),
                p95=float(np.quantile(out, 0.95)), max=float(out[-1]), reason='')


def router_verdict(primary, null, precision_bar=0.70, recall_bar=0.30, lift_bar=1.8):
    """The pre-registered gate, decided only on the primary arm.

    PASS needs all four: the achieved recall reaches the bar, the precision interval's whole lower
    bound clears `precision_bar` (the project's standing whole-interval rule), the lift over this
    evaluation set's own base rate clears `lift_bar`, and the precision beats the permutation
    null's 95th percentile. KILL is reserved for an interval whose upper bound is under the bar --
    a router that cannot reach it even generously read.
    """
    p, ci = primary.get('precision'), primary.get('ci95')
    recall, lift = primary.get('recall'), primary.get('lift')
    p95 = (null or {}).get('p95')
    bars = dict(precision_bar=precision_bar, recall_bar=recall_bar, lift_bar=lift_bar, null_p95=p95)
    # Every return carries the same keys, so a reader (cell 08's METRICS, a later arm) never has to
    # guess whether the fit happened: on the no-fit path the checks are all False, not absent.
    if p is None or ci is None:
        return dict(verdict='INCONCLUSIVE', note=primary.get('reason') or
                    'the primary arm produced no precision to judge',
                    checks=dict(recall_reached=False, interval_clears_bar=False,
                                lift_clears_bar=False, beats_null=False), **bars)
    checks = dict(
        recall_reached=bool(recall is not None and recall >= recall_bar - 1e-9),
        interval_clears_bar=bool(ci[0] >= precision_bar),
        lift_clears_bar=bool(lift is not None and lift >= lift_bar),
        beats_null=bool(p95 is None or p > p95))
    if all(checks.values()):
        verdict, note = 'PASS', (
            f'precision {p:.3f} CI [{ci[0]:.3f}, {ci[1]:.3f}] at recall {recall:.2f} over a '
            f'{primary["base_rate"]:.3f} base rate (lift {lift:.2f}x); lead slots can be handed over')
    elif ci[1] < precision_bar:
        verdict, note = 'KILL', (
            f'precision {p:.3f} CI [{ci[0]:.3f}, {ci[1]:.3f}] -- the whole interval is under the '
            f'{precision_bar} bar, so the handover cannot pay at any threshold on this arm; the '
            'class-3 track caps at the 1.9% tail and the effort belongs on the C2 pool')
    else:
        verdict, note = 'INCONCLUSIVE', (
            f'precision {p:.3f} CI [{ci[0]:.3f}, {ci[1]:.3f}] straddles the {precision_bar} bar'
            + ('' if checks['beats_null'] else '; and it does not beat the permutation null')
            + ('' if checks['recall_reached'] else f'; and recall {recall} never reached {recall_bar}'))
    return dict(verdict=verdict, note=note, checks=checks, **bars)
