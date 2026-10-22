"""idea_090: the pool-failure router.

The properties worth testing hardest are the ones that killed the two previous labels, not the
arithmetic. A router module can be perfectly correct and still be useless if it accepts a
holdout-restricted pool as a label source, keeps a feature that is constant where the test lives,
or lets a molecule leak across a library holdout -- so those three are tested first, and the
precision arithmetic after.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from casmi import router as rt


def _pool(n=rt.MIN_POOL_KEYS + 10):
    return {f'POOLKEY{i:09d}' for i in range(n)}


# --- the label must come from natural absence, never from our own deletion -------------------

def test_pool_failure_label_is_natural_absence():
    pool = _pool()
    keys = ['POOLKEY000000001', 'POOLKEY000000002', 'ABSENT00000001', 'ABSENT00000002']
    out = rt.pool_failure_labels(keys, pool)
    assert out.pool_failure.tolist() == [0, 0, 1, 1]


def test_a_restricted_pool_is_refused_not_labelled():
    """exp_041's finding, enforced: absence we created by deleting rows carries no novelty signal.

    A fold-restricted or holdout-restricted pool is far smaller than the real one, so the floor
    catches the mistake at the point where the label is built rather than in the verdict.
    """
    with pytest.raises(ValueError, match='holdout-restricted'):
        rt.pool_failure_labels(['A', 'B'], {'A'})


def test_duplicate_keys_collapse_to_one_row_each():
    pool = _pool()
    out = rt.pool_failure_labels(['ABSENT1', 'ABSENT1', 'POOLKEY000000000'], pool)
    assert len(out) == 2 and out.pool_failure.sum() == 1


# --- the panel must not be swamped by one library's size --------------------------------------

def test_balanced_panel_caps_big_libraries_and_takes_all_of_the_instrument_matched_ones():
    keys = {'pluskal_ms2': [f'p{i}' for i in range(500)],
            'gnps': [f'g{i}' for i in range(400)],
            'enveda-180': [f'e{i}' for i in range(182)],
            'enveda-np-examples': [f'n{i}' for i in range(240)]}
    panel = rt.balanced_panel(keys, cap=100, always=['enveda-180', 'enveda-np-examples'])
    counts = panel.library.value_counts().to_dict()
    assert counts['pluskal_ms2'] == 100 and counts['gnps'] == 100
    assert counts['enveda-180'] == 182 and counts['enveda-np-examples'] == 240
    # deterministic
    again = rt.balanced_panel(keys, cap=100, always=['enveda-180', 'enveda-np-examples'])
    assert panel.equals(again)


# --- a feature that is constant on the test's chemistry cannot act at deployment --------------

def test_a_feature_constant_on_instrument_matched_libraries_is_dropped():
    """timstof_share was exp_041's strongest association and is ~1.0 on every test spectrum."""
    frame = pd.DataFrame({
        'canonical_key': [f'K{i}' for i in range(80)],
        'library': ['enveda-np-examples'] * 40 + ['pluskal_ms2'] * 40,
        'timstof_share': [1.0] * 40 + list(np.linspace(0, 1, 40)),
        'median_num_peaks': list(np.linspace(5, 90, 40)) + list(np.linspace(5, 90, 40)),
    })
    table, kept = rt.deployable_features(frame, ['timstof_share', 'median_num_peaks'],
                                         ['enveda-np-examples'])
    assert kept == ['median_num_peaks']
    assert 'constant where the test lives' in table.set_index('feature').loc['timstof_share'].reason


def test_a_feature_never_measured_on_the_test_chemistry_is_dropped_with_its_own_reason():
    frame = pd.DataFrame({'canonical_key': ['K0'], 'library': ['enveda-np-examples'],
                          'median_num_peaks': [np.nan]})
    table, kept = rt.deployable_features(frame, ['median_num_peaks'], ['enveda-np-examples'])
    assert kept == []
    assert 'never measured' in table.iloc[0].reason


# --- a library holdout has to actually hold out -----------------------------------------------

def test_single_library_drops_molecules_that_would_leak_across_the_holdout():
    frame = pd.DataFrame({
        'canonical_key': ['A', 'A', 'B', 'C'],
        'library': ['mona', 'gnps', 'gnps', 'mona'],
        'pool_failure': [1, 1, 0, 1],
    })
    out = rt.single_library(frame)
    assert sorted(out.canonical_key) == ['B', 'C']


# --- the precision arithmetic -----------------------------------------------------------------

def _scored(n_pos=20, n_neg=80, separation=3.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    s = np.r_[rng.normal(separation, 1, n_pos), rng.normal(0, 1, n_neg)]
    return y, s


def test_precision_at_recall_reaches_the_target_recall():
    y, s = _scored()
    res = rt.precision_at_recall(y, s, 0.30)
    assert res['recall'] >= 0.30
    assert 0.0 < res['precision'] <= 1.0
    assert res['lift'] > 1.0


def test_a_perfect_score_gives_precision_one_at_the_requested_recall():
    y = np.r_[np.ones(10), np.zeros(90)]
    res = rt.precision_at_recall(y, y, 0.30)
    assert res['precision'] == pytest.approx(1.0)
    # the whole tie at the cut is flagged, so a perfect score flags all ten positives, not three
    assert res['flagged'] == 10


def test_ties_at_the_cut_are_all_flagged_so_the_number_cannot_be_gamed_by_ordering():
    y = np.r_[np.ones(2), np.zeros(8)]
    res = rt.precision_at_recall(y, np.ones(10), 0.50)   # every score identical
    assert res['flagged'] == 10 and res['precision'] == pytest.approx(0.2)


def test_an_evaluation_set_with_no_pool_failure_returns_a_reason_not_a_zero():
    res = rt.precision_at_recall(np.zeros(50), np.linspace(0, 1, 50), 0.30)
    assert res['precision'] is None and 'no pool-failure molecule' in res['reason']


def test_net_prices_the_handover_against_the_retrieval_rr_it_destroys():
    """Precision 0.70 with g3 0.20 must come out positive, and 0.30 must come out negative."""
    y = np.r_[np.ones(7), np.zeros(3)]
    good = rt.precision_at_recall(y, np.ones(10), 1.0, g3=0.20)
    assert good['precision'] == pytest.approx(0.7)
    assert good['net'] == pytest.approx(1.0 * (0.7 * 0.20 - 0.3 * rt.RETRIEVAL_RR))
    assert good['net'] > 0
    y2 = np.r_[np.ones(3), np.zeros(7)]
    bad = rt.precision_at_recall(y2, np.ones(10), 1.0, g3=0.20)
    assert bad['net'] < 0


# --- the fit ----------------------------------------------------------------------------------

def test_the_fit_recovers_a_separable_signal_and_is_deterministic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] > 0).astype(float)
    w1 = rt.fit_logistic(X, y)
    w2 = rt.fit_logistic(X, y)
    assert np.allclose(w1, w2)
    assert w1[1] > 0 and abs(w1[1]) > abs(w1[2]) and abs(w1[1]) > abs(w1[3])


def test_missing_features_are_imputed_from_the_training_libraries_only():
    """A NaN in the evaluation fold must not be filled from the evaluation fold's own median."""
    train = pd.DataFrame({'f': [0.0, 0.0, 10.0, 10.0], 'pool_failure': [0, 0, 1, 1]})
    test = pd.DataFrame({'f': [np.nan, 10.0]})
    score, _ = rt.fit_and_score(train, test, ['f'])
    assert score[1] > score[0]           # the measured 10.0 outranks the imputed one
    assert np.all(np.isfinite(score))


# --- the verdict ------------------------------------------------------------------------------

def _primary(precision, lo, hi, recall=0.30, base=0.20):
    return dict(precision=precision, ci95=[lo, hi], recall=recall, base_rate=base,
                lift=precision / base, reason='')


def test_pass_needs_the_whole_interval_above_the_bar():
    v = rt.router_verdict(_primary(0.80, 0.72, 0.88), dict(p95=0.4))
    assert v['verdict'] == 'PASS'
    near = rt.router_verdict(_primary(0.75, 0.66, 0.84), dict(p95=0.4))
    assert near['verdict'] == 'INCONCLUSIVE'


def test_a_no_fit_primary_arm_still_returns_the_full_verdict_shape():
    """The crash J hit in cell 08: router_verdict's no-fit path must carry `checks` and the bars,
    so a reader never indexes a key that is present only on success."""
    nofit = dict(precision=None, ci95=None, reason='the primary arm did not fit: no evaluation molecules')
    v = rt.router_verdict(nofit, None)
    assert v['verdict'] == 'INCONCLUSIVE'
    assert set(v) >= {'checks', 'precision_bar', 'recall_bar', 'lift_bar', 'null_p95'}
    assert v['checks'] == dict(recall_reached=False, interval_clears_bar=False,
                               lift_clears_bar=False, beats_null=False)


def test_kill_is_reserved_for_an_interval_entirely_under_the_bar():
    v = rt.router_verdict(_primary(0.35, 0.28, 0.44), dict(p95=0.3))
    assert v['verdict'] == 'KILL' and '1.9% tail' in v['note']


def test_a_router_that_does_not_beat_the_permutation_null_cannot_pass():
    v = rt.router_verdict(_primary(0.80, 0.72, 0.88), dict(p95=0.95))
    assert v['verdict'] == 'INCONCLUSIVE' and v['checks']['beats_null'] is False


def test_a_router_that_never_reached_the_recall_bar_cannot_pass():
    v = rt.router_verdict(_primary(0.90, 0.80, 0.96, recall=0.10), dict(p95=0.4))
    assert v['verdict'] == 'INCONCLUSIVE' and v['checks']['recall_reached'] is False


def test_high_precision_at_a_high_base_rate_fails_the_lift_bar():
    """Precision 0.72 where 0.65 of molecules already fail is not a router, it is the base rate."""
    v = rt.router_verdict(_primary(0.72, 0.71, 0.76, base=0.65), dict(p95=0.4))
    assert v['verdict'] == 'INCONCLUSIVE' and v['checks']['lift_clears_bar'] is False


# --- the arms ---------------------------------------------------------------------------------

def _panel(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lib, rate in (('enveda-180', 0.9), ('pluskal_ms2', 0.5),
                      ('mona', 0.2), ('enveda-np-examples', 0.1)):
        for i in range(120):
            fail = int(rng.random() < rate)
            rows.append(dict(canonical_key=f'{lib}-{i}', library=lib, pool_failure=fail,
                             median_num_peaks=float(rng.normal(40 + 20 * fail, 10)),
                             median_precursor_mz=float(rng.normal(400, 80))))
    return pd.DataFrame(rows)


def test_the_library_holdout_trains_and_evaluates_on_disjoint_libraries():
    panel = _panel()
    res = rt.library_holdout(panel, ['mona', 'enveda-np-examples'],
                             ['median_num_peaks', 'median_precursor_mz'], g3=0.20)
    assert res['n_eval'] == 240 and res['n_train'] == 240
    assert res['precision'] is not None and res['net'] is not None
    assert set(res['coefficients']) == {'_intercept', 'median_num_peaks', 'median_precursor_mz'}


def test_a_degenerate_holdout_says_which_condition_failed_not_a_generic_reason():
    """The crash J hit was a None train_base_rate; the arm must name why it did not fit."""
    panel = _panel()
    # A holdout naming a library absent from the panel leaves no evaluation molecules.
    res = rt.library_holdout(panel, ['not_a_real_library'], ['median_num_peaks'])
    assert res['precision'] is None and res['n_eval'] == 0
    assert 'no evaluation molecules' in res['reason']
    assert res.get('train_base_rate') is None     # the field the print must not format blindly


def test_lolo_flags_small_libraries_rather_than_dropping_them():
    panel = pd.concat([_panel(), pd.DataFrame([
        dict(canonical_key=f'tiny-{i}', library='tiny', pool_failure=i % 2,
             median_num_peaks=float(i), median_precursor_mz=300.0) for i in range(8)])])
    table = rt.lolo_table(panel, ['median_num_peaks', 'median_precursor_mz'])
    tiny = table.set_index('stratum').loc['tiny']
    assert bool(tiny.small) is True
    assert set(table.stratum) >= {'tiny', 'mona', 'enveda-180'}


def test_the_permutation_null_keeps_each_librarys_base_rate():
    panel = _panel()
    null = rt.permutation_null(panel, ['mona'], ['median_num_peaks'], draws=5)
    assert null['draws'] == 5 and 0.0 <= null['p95'] <= 1.0


def test_label_table_reports_a_base_rate_per_library_with_an_interval():
    table = rt.label_table(_panel())
    assert list(table.stratum)[0] == 'enveda-180'          # sorted by base rate, highest first
    assert table.set_index('stratum').loc['enveda-180'].base_rate > 0.7
    assert all(len(c) == 2 for c in table.ci95)
