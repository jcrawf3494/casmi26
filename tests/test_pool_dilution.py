"""exp_048 (idea_115): the dilution curve, its decay fit and the build decision it gates."""
import numpy as np
import pandas as pd
import pytest

from casmi import pool_dilution as pd_


CFG = dict(candidate_ppm=20, n_slots=25, seed=42, bootstrap_draws=300, gain_bar=0.02,
           decision_min_queries=30, tier='Better', pad_mode='nearest',
           dilution_factors=(1.0, 2.0, 4.0), target_window=3000, current_coverage=0.269,
           target_coverage=0.60)


def _pool(n=200):
    from casmi import ranker_prod as rp
    mass = np.linspace(90.0, 110.0, n)
    mass[0:3] = [100.0, 100.0005, 100.001]          # three rows inside one +-20 ppm window
    mass = np.sort(mass)
    frame = pd.DataFrame(dict(canonical_key=[f'k{i}' for i in range(n)], mass=mass,
                              smiles=['C'] * n))
    return rp.Pool(frame, np.zeros((n, 4), dtype=np.uint8), 32)


def test_dilute_keeps_the_real_window_as_a_subset():
    pool = _pool()
    window = pool.window(100.0, 20)
    bigger = pd_.dilute(window, pool, 4.0, np.random.default_rng(0), 'nearest', 100.0)
    assert set(window).issubset(set(bigger))
    assert len(bigger) == 4 * len(window)


def test_dilute_at_factor_one_changes_nothing():
    pool = _pool()
    window = pool.window(100.0, 20)
    assert list(pd_.dilute(window, pool, 1.0, np.random.default_rng(0))) == list(window)


def test_dilute_never_repeats_a_row():
    pool = _pool()
    window = pool.window(100.0, 20)
    for mode in pd_.PAD_MODES:
        out = pd_.dilute(window, pool, 8.0, np.random.default_rng(1), mode, 100.0)
        assert len(set(out.tolist())) == len(out)


def test_dilute_nearest_adds_mass_neighbours_not_distant_rows():
    pool = _pool()
    window = pool.window(100.0, 20)
    out = pd_.dilute(window, pool, 5.0, np.random.default_rng(0), 'nearest', 100.0)
    added = [i for i in out if i not in set(window)]
    assert max(abs(pool.mass[i] - 100.0) for i in added) < 1.0


def test_dilute_is_bounded_by_the_pool_size():
    pool = _pool(n=12)
    window = pool.window(100.0, 20)
    out = pd_.dilute(window, pool, 1000.0, np.random.default_rng(0), 'random', 100.0)
    assert len(out) <= 12


def test_dilute_on_an_empty_window_stays_empty():
    pool = _pool()
    assert len(pd_.dilute(np.asarray([], dtype='int64'), pool, 4.0,
                          np.random.default_rng(0))) == 0


def test_dilute_rejects_an_unknown_padding_mode():
    pool = _pool()
    with pytest.raises(ValueError, match='mode must be'):
        pd_.dilute(pool.window(100.0, 20), pool, 2.0, np.random.default_rng(0), 'clever')


def _queries(keys):
    return [dict(canonical_key=k, mass=100.0) for k in keys]


def _decaying_scorer(pool, answer):
    """Scores the answer top in a small window and progressively worse as the window grows.

    A scorer whose discrimination degrades with density is what the published PubChem-whole
    result implies, so the curve must be able to see it.
    """
    def score_fn(query, indices):
        penalty = len(indices) / 100.0
        return [(1.0 - penalty) if pool.keys[i] == answer else 0.5 for i in indices]
    return score_fn


def test_curve_requires_the_undiluted_baseline():
    pool = _pool()
    with pytest.raises(ValueError, match='1.0'):
        pd_.curve(lambda q, i: np.zeros(len(i)), _queries(['k0']), pool,
                  dict(CFG, dilution_factors=(2.0, 4.0)))


def test_curve_reports_one_row_per_query_and_factor():
    pool = _pool()
    answer = pool.keys[int(pool.window(100.0, 20)[0])]
    result = pd_.curve(_decaying_scorer(pool, answer), _queries([answer] * 3), pool, CFG)
    assert len(result) == 3 * len(CFG['dilution_factors'])
    assert set(result.factor) == set(CFG['dilution_factors'])
    assert (result.groupby('factor').window.first().diff().dropna() > 0).all()


def test_curve_skips_a_query_with_no_window_at_all():
    pool = _pool()
    result = pd_.curve(lambda q, i: np.zeros(len(i)),
                       [dict(canonical_key='k0', mass=9999.0)], pool, CFG)
    assert len(result) == 0


def _result(values_by_factor, reachable=True, n=40):
    rows = []
    for i in range(n):
        for factor, rr in values_by_factor.items():
            rows.append(dict(canonical_key=f'q{i}', factor=float(factor),
                             window=int(60 * factor), reachable=reachable, rr=rr))
    return pd.DataFrame(rows)


def test_decay_table_measures_ranking_on_reachable_queries_only():
    mixed = pd.concat([_result({1.0: 0.8, 2.0: 0.4}, reachable=True, n=10),
                       _result({1.0: 0.0, 2.0: 0.0}, reachable=False, n=90)],
                      ignore_index=True)
    table = pd_.decay_table(mixed, CFG)
    assert table.loc[table.factor == 1.0, 'ranking_given_reach'].iloc[0] == pytest.approx(0.8)
    assert table.loc[table.factor == 1.0, 'n'].iloc[0] == 10


def test_decay_table_reports_relative_decay_and_a_paired_interval():
    table = pd_.decay_table(_result({1.0: 0.8, 2.0: 0.4}), CFG)
    assert table.loc[table.factor == 2.0, 'relative'].iloc[0] == pytest.approx(0.5)
    paired = table.loc[table.factor == 2.0, 'paired_vs_undiluted'].iloc[0]
    assert paired['ci95'][1] < 0            # the loss is real, not noise


def test_decay_table_is_empty_when_nothing_is_reachable():
    table = pd_.decay_table(_result({1.0: 0.0}, reachable=False), CFG)
    assert len(table) == 0


def test_fit_decay_returns_a_negative_slope_when_ranking_falls_with_density():
    fit = pd_.fit_decay(pd_.decay_table(_result({1.0: 0.8, 2.0: 0.7, 4.0: 0.6}), CFG))
    assert fit['per_doubling'] < 0
    assert fit['doublings_measured'] == pytest.approx(2.0)


def test_fit_decay_needs_two_window_sizes():
    assert pd_.fit_decay(pd_.decay_table(_result({1.0: 0.8}), CFG)) is None


def test_project_says_how_far_past_the_data_it_reached():
    table = pd_.decay_table(_result({1.0: 0.8, 2.0: 0.7, 4.0: 0.6}), CFG)
    out = pd_.project(pd_.fit_decay(table), table, 3000)
    assert 0.0 <= out['projected'] <= 1.0
    assert out['extrapolation_doublings'] > 3     # 240 measured -> 3000 is several doublings
    assert out['clipped'] is False                # -0.05/doubling still lands above zero


def test_project_clips_a_decay_steep_enough_to_cross_zero():
    table = pd_.decay_table(_result({1.0: 0.42, 2.0: 0.21, 4.0: 0.10}), CFG)
    out = pd_.project(pd_.fit_decay(table), table, 3000)
    assert out['projected'] == 0.0 and out['clipped'] is True


def test_project_is_none_without_a_fit():
    assert pd_.project(None, pd.DataFrame(), 3000) is None


def test_decide_rejects_when_a_denser_pool_loses_more_ranking_than_it_gains():
    """A scorer that collapses under density must not pass, however much coverage is assumed."""
    table = pd_.decay_table(_result({1.0: 0.42, 2.0: 0.21, 4.0: 0.10}), CFG)
    out = pd_.decide(table, pd_.fit_decay(table), CFG)
    assert out['verdict'] == 'REJECTED'
    assert out['projected_gain'] < 0


def test_decide_supports_a_scorer_that_holds_up_under_density():
    table = pd_.decay_table(_result({1.0: 0.42, 2.0: 0.42, 4.0: 0.42}), CFG)
    out = pd_.decide(table, pd_.fit_decay(table), CFG)
    assert out['verdict'] == 'SUPPORTED'
    assert out['honest_c2_projected'] > out['honest_c2_today']


def test_decide_is_inconclusive_below_the_query_minimum_and_on_good():
    table = pd_.decay_table(_result({1.0: 0.42, 2.0: 0.42}, n=5), CFG)
    assert pd_.decide(table, pd_.fit_decay(table), CFG)['verdict'] == 'INCONCLUSIVE'
    full = pd_.decay_table(_result({1.0: 0.42, 2.0: 0.42}), CFG)
    assert pd_.decide(full, pd_.fit_decay(full), dict(CFG, tier='Good'))['verdict'] == 'INCONCLUSIVE'


def test_decide_names_its_coverage_assumptions_as_assumptions():
    table = pd_.decay_table(_result({1.0: 0.42, 2.0: 0.42}), CFG)
    out = pd_.decide(table, pd_.fit_decay(table), CFG)
    assert out['assumed_coverage'] == dict(today=0.269, target=0.60)
    assert 'PROJECTION' in out['scope']


def test_decide_is_inconclusive_without_a_fit():
    assert pd_.decide(pd.DataFrame(), None, CFG)['verdict'] == 'INCONCLUSIVE'
