"""exp_047 (idea_114): the formula filter's windows, its honest cost and its verdicts."""
import numpy as np
import pandas as pd
import pytest

from casmi import formula_window as fw


CFG = dict(candidate_ppm=20, n_slots=25, seed=42, bootstrap_draws=400, gain_bar=0.02,
           decision_min_queries=30, tier='Better')


def test_canonical_formula_gives_one_spelling_to_both_sides():
    assert fw.canonical_formula('C21H30O2') == fw.canonical_formula('O2C21H30')
    assert fw.canonical_formula('C6H6') == 'C6H6'


def test_canonical_formula_strips_a_charge_suffix():
    assert fw.canonical_formula('C6H7O+') == fw.canonical_formula('C6H7O')


def test_canonical_formula_refuses_an_unsupported_element_instead_of_mismatching():
    assert fw.canonical_formula('C6H6Fe') is None
    assert fw.canonical_formula(None) is None
    assert fw.canonical_formula('not a formula') is None


def test_structure_formula_matches_the_train_column_spelling():
    assert fw.structure_formula('CCO') == fw.canonical_formula('C2H6O')
    assert fw.structure_formula('nonsense') is None


def _pool():
    from casmi import ranker_prod as rp
    # Four structures inside one +-20 ppm window at 100 Da, two formulas between them.
    frame = pd.DataFrame(dict(canonical_key=['a', 'b', 'c', 'd'],
                              mass=[100.0, 100.0005, 100.001, 500.0],
                              smiles=['CCO', 'CCO', 'CCC', 'CCCC']))
    packed = np.zeros((4, 4), dtype=np.uint8)
    return rp.Pool(frame, packed, 32)


FORMULAS = np.asarray(['C2H6O', 'C2H6O', 'C3H8', None], dtype=object)


def test_restrict_keeps_only_the_allowed_formula():
    pool = _pool()
    base = fw.mass_window(pool, 100.0, 20)
    assert len(base) == 3
    kept = fw.restrict(base, FORMULAS, {'C2H6O'})
    assert [pool.keys[i] for i in kept] == ['a', 'b']


def test_restrict_excludes_a_row_with_no_usable_formula():
    pool = _pool()
    kept = fw.restrict(np.asarray([3]), FORMULAS, {'C2H6O', 'C3H8'})
    assert len(kept) == 0


def test_restrict_on_an_empty_allowed_set_is_empty_not_everything():
    pool = _pool()
    assert len(fw.restrict(fw.mass_window(pool, 100.0, 20), FORMULAS, set())) == 0


def test_arm_windows_nest_inside_the_mass_window():
    pool = _pool()
    arms = fw.arm_windows(pool, 100.0, 20, FORMULAS, 'C2H6O', ['C2H6O', 'C3H8'])
    assert set(arms['oracle']).issubset(set(arms['mass']))
    assert set(arms['predicted']).issubset(set(arms['mass']))
    assert len(arms['oracle']) == 2 and len(arms['predicted']) == 3


def test_unsupported_share_counts_the_unusable_pool_rows():
    assert fw.unsupported_share(FORMULAS) == pytest.approx(0.25)
    assert fw.unsupported_share([]) == 0.0


def _queries(n, truth='C2H6O', predicted=('C2H6O',)):
    return [dict(canonical_key=k, mass=100.0, truth_formula=truth,
                 predicted_formulas=list(predicted))
            for k in (['a'] * n)]


def _score_by_key(pool, winner):
    """A scorer that puts `winner` first and is otherwise indifferent — arm-blind by construction."""
    def score_fn(query, indices):
        return [1.0 if pool.keys[i] == winner else 0.0 for i in indices]
    return score_fn


def test_evaluate_scores_every_arm_with_the_same_scorer():
    pool = _pool()
    result = fw.evaluate(_score_by_key(pool, 'a'), _queries(2), pool, FORMULAS, CFG)
    assert set(result.columns) >= {'mass_rr', 'oracle_rr', 'predicted_rr', 'mass_window',
                                   'oracle_window', 'predicted_window'}
    assert (result.mass_rr == 1.0).all() and (result.oracle_rr == 1.0).all()
    assert (result.mass_window == 3).all() and (result.oracle_window == 2).all()


def test_evaluate_records_an_empty_arm_as_zero_and_unreachable():
    pool = _pool()
    queries = _queries(1, truth='C9H20', predicted=['C9H20'])      # a formula nothing in the pool has
    result = fw.evaluate(_score_by_key(pool, 'a'), queries, pool, FORMULAS, CFG)
    assert result.oracle_window.iloc[0] == 0
    assert result.oracle_rr.iloc[0] == 0.0
    assert not result.oracle_reachable.iloc[0]


def _result(mass_rr, oracle_rr, mass_window=10, oracle_window=2, reach=True):
    n = len(mass_rr)
    return pd.DataFrame(dict(canonical_key=[f'k{i}' for i in range(n)],
                             mass_rr=mass_rr, oracle_rr=oracle_rr, predicted_rr=oracle_rr,
                             mass_window=[mass_window] * n, oracle_window=[oracle_window] * n,
                             predicted_window=[oracle_window] * n,
                             mass_reachable=[reach] * n, oracle_reachable=[reach] * n,
                             predicted_reachable=[reach] * n))


def test_shrink_reports_the_slate_reduction_and_the_lost_answers():
    result = _result([1.0] * 4, [1.0] * 4)
    result.loc[0, 'oracle_reachable'] = False          # the filter dropped this answer
    sizes = fw.shrink(result)
    assert sizes['oracle']['median_shrink'] == pytest.approx(0.2)
    assert sizes['oracle']['lost_answer'] == 1
    assert sizes['oracle']['lost_answer_share'] == pytest.approx(0.25)


def test_shrink_survives_an_all_empty_mass_window():
    sizes = fw.shrink(_result([0.0], [0.0], mass_window=0, oracle_window=0, reach=False))
    assert np.isnan(sizes['oracle']['median_shrink'])
    assert sizes['oracle']['empty_windows'] == 1


def test_report_labels_the_oracle_arm_as_a_ceiling():
    out = fw.report(_result([0.2] * 60, [0.8] * 60), CFG)
    assert 'CEILING' in out['scope']
    assert out['verdict_ceiling'] == 'SUPPORTED'


def test_report_rejects_a_ceiling_that_is_wholly_below_the_bar():
    out = fw.report(_result([0.5] * 60, [0.5] * 60), CFG)
    assert out['verdict_ceiling'] == 'REJECTED'   # a zero gain is below a +0.02 bar


def test_report_is_inconclusive_below_the_query_minimum_and_on_good():
    assert fw.report(_result([0.2] * 5, [0.9] * 5), CFG)['verdict_ceiling'] == 'INCONCLUSIVE'
    out = fw.report(_result([0.2] * 60, [0.9] * 60), dict(CFG, tier='Good'))
    assert out['verdict_ceiling'] == 'INCONCLUSIVE'


def test_paired_gain_is_the_arm_minus_the_mass_baseline():
    gain = fw.paired_gain(_result([0.25] * 50, [0.75] * 50), 'oracle', CFG)
    assert gain['estimate'] == pytest.approx(0.5)
    assert gain['ci95'][0] > 0.02


def test_hypotheses_takes_the_top_k_in_rank_order_and_canonicalises():
    frame = pd.DataFrame(dict(canonical_key=['a', 'a', 'a', 'b'],
                              formula=['O2C21H30', 'C3H8', 'C6H6Fe', 'C2H6O'],
                              rank=[1, 2, 3, 1]))
    out = fw.hypotheses(frame, top_k=2)
    assert out['a'] == [fw.canonical_formula('C21H30O2'), 'C3H8']   # unsupported row dropped
    assert out['b'] == ['C2H6O']


def test_hypotheses_handles_an_absent_predictor_table():
    assert fw.hypotheses(None, top_k=5) == {}
    assert fw.hypotheses(pd.DataFrame(columns=['canonical_key', 'formula']), top_k=5) == {}
