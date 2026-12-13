"""exp_202: the weak-group tail flood keeps rank 1, hedges formulas and fills 25 places."""
import pytest

from casmi import tail_flood as tf


def identity(smiles):
    """One letter per identity; 'bad' parses to nothing."""
    return None if smiles == 'bad' else smiles[0]


POOL = {
    'C10H12N2': ['p1', 'q1', 'r1', 's1'],
    'C9H10N2': ['t1', 'u1'],
    'C1H1': [],
}


def pool_for(formula):
    return POOL.get(formula, [])


def test_interleave_spreads_places_across_hypotheses():
    assert tf.interleave([['a', 'b', 'c'], ['x', 'y']]) == ['a', 'x', 'b', 'y', 'c']


def test_interleave_handles_empty_groups():
    assert tf.interleave([[], ['x'], []]) == ['x']
    assert tf.interleave([]) == []


def test_rank1_is_copied_and_tail_is_replaced():
    new, counts = tf.flood_one(['a1', 'b1', 'c1'], ['C10H12N2'], pool_for, identity, limit=5)
    assert new[0] == 'a1'
    assert new[1:] == ['p1', 'q1', 'r1', 's1']
    assert counts['added'] == 4


def test_old_entries_backfill_when_the_pool_runs_out():
    new, counts = tf.flood_one(['a1', 'b1', 'c1'], ['C9H10N2'], pool_for, identity, limit=5)
    assert new == ['a1', 't1', 'u1', 'b1', 'c1']
    assert counts['added'] == 2
    assert counts['dropped'] == 0


def test_keep_holds_original_entries_below_rank1():
    new, counts = tf.flood_one(['a1', 'b1', 'c1'], ['C10H12N2'], pool_for, identity,
                               keep=1, limit=4)
    assert new == ['a1', 'b1', 'p1', 'q1']
    assert counts['kept'] == 1


def test_hypotheses_are_hedged_not_stacked():
    new, _ = tf.flood_one(['a1'], ['C10H12N2', 'C9H10N2'], pool_for, identity, limit=5)
    assert new == ['a1', 'p1', 't1', 'q1', 'u1']


def test_order_by_sorts_within_a_hypothesis():
    new, _ = tf.flood_one(['a1'], ['C10H12N2'], pool_for, identity,
                          order_by=lambda leader, cand: {'p1': 0, 'q1': 3, 'r1': 2, 's1': 1}[cand],
                          limit=3)
    assert new == ['a1', 'q1', 'r1']


def test_pool_entries_already_listed_are_not_repeated():
    new, counts = tf.flood_one(['p1', 'b1'], ['C10H12N2'], pool_for, identity, limit=5)
    assert new[0] == 'p1'
    assert new.count('p1') == 1
    assert counts['added'] == 3


def test_unparseable_pool_entries_are_skipped():
    new, _ = tf.flood_one(['a1'], ['X'], lambda f: ['bad', 'z1'], identity, limit=3)
    assert new == ['a1', 'z1']


def test_strong_molecules_pass_through_untouched():
    lists = {'weak': ['a1', 'b1'], 'strong': ['c1', 'd1', 'e1']}
    out, report = tf.flood(lists, ['weak'], {'weak': ['C10H12N2']}, pool_for, identity, limit=4)
    assert out['strong'] == ['c1', 'd1', 'e1']
    assert out['weak'] == ['a1', 'p1', 'q1', 'r1']
    assert report.flooded == 1 and report.weak_molecules == 1


def test_a_molecule_without_a_formula_is_left_alone():
    out, report = tf.flood({'m': ['a1', 'b1']}, ['m'], {'m': []}, pool_for, identity)
    assert out['m'] == ['a1', 'b1']
    assert report.skipped_no_formula == 1 and report.flooded == 0


def test_a_formula_with_an_empty_pool_is_left_alone():
    out, report = tf.flood({'m': ['a1', 'b1']}, ['m'], {'m': ['C1H1']}, pool_for, identity)
    assert out['m'] == ['a1', 'b1']
    assert report.skipped_no_pool == 1 and report.flooded == 0


def test_report_counts_dropped_identities():
    out, report = tf.flood({'m': ['a1', 'b1', 'c1']}, ['m'], {'m': ['C10H12N2']},
                           pool_for, identity, limit=3)
    assert out['m'] == ['a1', 'p1', 'q1']
    assert report.identities_dropped == 2
    assert report.entries_added == 2


def test_check_leaders_intact_accepts_a_flood():
    lists = {'m': ['a1', 'b1', 'c1']}
    out, _ = tf.flood(lists, ['m'], {'m': ['C10H12N2']}, pool_for, identity, limit=4)
    tf.check_leaders_intact(lists, out, identity, limit=4)


def test_check_leaders_intact_rejects_a_moved_leader():
    with pytest.raises(AssertionError, match='rank 1 changed'):
        tf.check_leaders_intact({'m': ['a1', 'b1']}, {'m': ['b1', 'a1']}, identity)


def test_check_leaders_intact_rejects_a_shortened_list():
    with pytest.raises(AssertionError, match='got shorter'):
        tf.check_leaders_intact({'m': ['a1', 'b1', 'c1']}, {'m': ['a1', 'b1']}, identity)


def test_check_leaders_intact_rejects_a_duplicate_identity():
    with pytest.raises(AssertionError, match='duplicate metric identity'):
        tf.check_leaders_intact({'m': ['a1']}, {'m': ['a1', 'a2']}, identity)


def test_full_25_places_are_used_when_the_pool_is_deep():
    deep = [f's{i}' for i in range(40)]
    new, counts = tf.flood_one(['a1', 'b1'], ['F'], lambda f: deep,
                               lambda s: s, limit=25)
    assert len(new) == 25
    assert new[0] == 'a1'
    assert counts['added'] == 24


# ── Coverage portfolio ───────────────────────────────────────────────────────────────────────

def streams(*pairs):
    return list(pairs)


def test_portfolio_spreads_the_tail_across_streams():
    new, counts = tf.portfolio_one(
        ['a1'],
        streams(('isomers_f1', ['p1', 'q1', 'r1']), ('generator', ['x1', 'y1'])),
        identity, limit=5)
    assert new == ['a1', 'p1', 'x1', 'q1', 'y1']
    assert counts['by_stream'] == {'isomers_f1': 2, 'generator': 2}


def test_portfolio_keeps_rank1_and_counts_what_each_stream_offered():
    new, counts = tf.portfolio_one(
        ['a1', 'b1'], streams(('iso', ['p1']), ('gen', ['x1', 'y1'])), identity, limit=4)
    assert new[0] == 'a1'
    assert counts['offered'] == {'iso': 1, 'gen': 2}


def test_portfolio_a_wrong_stream_costs_only_its_share():
    """One stream of junk already listed must not eat the places of the good stream."""
    new, counts = tf.portfolio_one(
        ['a1'], streams(('wrong', ['a2', 'a3']), ('right', ['p1', 'q1'])), identity, limit=3)
    assert new == ['a1', 'p1', 'q1']
    assert counts['by_stream'] == {'wrong': 0, 'right': 2}


def test_portfolio_keep_holds_original_entries():
    new, counts = tf.portfolio_one(
        ['a1', 'b1', 'c1'], streams(('iso', ['p1', 'q1'])), identity, keep=1, limit=4)
    assert new == ['a1', 'b1', 'p1', 'q1']
    assert counts['kept'] == 1


def test_portfolio_backfills_from_the_original_tail():
    new, _ = tf.portfolio_one(['a1', 'b1', 'c1'], streams(('iso', ['p1'])), identity, limit=5)
    assert new == ['a1', 'p1', 'b1', 'c1']


def test_portfolio_leaves_strong_molecules_alone():
    lists = {'w': ['a1', 'b1'], 's': ['c1', 'd1']}
    out, report = tf.portfolio(
        lists, ['w'], lambda m: streams(('iso', ['p1', 'q1'])), identity, limit=3)
    assert out['s'] == ['c1', 'd1']
    assert out['w'] == ['a1', 'p1', 'q1']
    assert report.filled == 1
    assert report.by_stream == {'iso': 2}


def test_portfolio_skips_a_molecule_with_no_streams():
    out, report = tf.portfolio({'m': ['a1', 'b1']}, ['m'], lambda m: [], identity)
    assert out['m'] == ['a1', 'b1']
    assert report.skipped_no_streams == 1 and report.filled == 0


def test_portfolio_result_passes_the_leader_guard():
    lists = {'m': ['a1', 'b1', 'c1']}
    out, _ = tf.portfolio(lists, ['m'], lambda m: streams(('iso', ['p1', 'q1'])),
                          identity, limit=4)
    tf.check_leaders_intact(lists, out, identity, limit=4)


def test_portfolio_report_serializes():
    out, report = tf.portfolio({'m': ['a1']}, ['m'], lambda m: streams(('iso', ['p1'])),
                               identity, limit=2)
    payload = report.as_dict()
    assert payload['filled'] == 1
    assert payload['by_stream'] == {'iso': 1}
    assert 'm' in payload['per_molecule']


# ── Formula hypotheses ───────────────────────────────────────────────────────────────────────

FORMULAS = {'a': 'C6H6', 'b': 'C7H8', 'c': 'C7H8', 'd': None, 'e': 'C8H10'}


def fake_formula(smiles):
    return FORMULAS[smiles]


def test_hypotheses_collapse_an_agreeing_list_to_one_formula():
    assert tf.formula_hypotheses(['a', 'a'], formula=fake_formula) == ['C6H6']


def test_leader_formula_leads_even_when_outvoted():
    assert tf.formula_hypotheses(['a', 'b', 'c'], formula=fake_formula) == ['C6H6', 'C7H8']


def test_remaining_hypotheses_follow_by_vote_count():
    got = tf.formula_hypotheses(['a', 'e', 'b', 'c'], formula=fake_formula)
    assert got == ['C6H6', 'C7H8', 'C8H10']


def test_unparseable_entries_do_not_become_hypotheses():
    assert tf.formula_hypotheses(['d', 'a'], formula=fake_formula) == ['C6H6']


def test_hypotheses_respect_top_n():
    assert tf.formula_hypotheses(['a', 'b'], top_n=1, formula=fake_formula) == ['C6H6']


def test_hypotheses_of_an_unreadable_list_are_empty():
    assert tf.formula_hypotheses(['d'], formula=fake_formula) == []


# ── Pools without a formula column ───────────────────────────────────────────────────────────

def test_index_by_formula_restricts_to_the_formulas_asked_for(tmp_path):
    import pandas as pd
    path = tmp_path / 'p.parquet'
    pd.DataFrame({'smiles': ['a', 'b', 'c', 'a']}).to_parquet(path)
    got = tf.index_by_formula([str(path)], wanted=['C7H8'], formula=fake_formula)
    assert got == {'C7H8': ['b', 'c']}


def test_index_by_formula_without_a_restriction_keeps_everything_readable(tmp_path):
    import pandas as pd
    path = tmp_path / 'p.parquet'
    pd.DataFrame({'smiles': ['a', 'b', 'd']}).to_parquet(path)
    got = tf.index_by_formula([str(path)], formula=fake_formula)
    assert got == {'C6H6': ['a'], 'C7H8': ['b']}


def test_index_by_formula_stops_at_max_rows(tmp_path):
    import pandas as pd
    path = tmp_path / 'p.parquet'
    pd.DataFrame({'smiles': ['a', 'b', 'c']}).to_parquet(path)
    got = tf.index_by_formula([str(path)], max_rows=1, formula=fake_formula)
    assert got == {'C6H6': ['a']}


# ── Ordering inside a stream ─────────────────────────────────────────────────────────────────

def test_order_streams_sorts_each_stream_and_caps_it():
    scored = lambda leader, cand: {'x': 1.0, 'y': 3.0, 'z': 2.0}[cand]
    got = tf.order_streams('L', [('s', ['x', 'y', 'z'])], order_by=scored, cap=2)
    assert got == [('s', ['y', 'z'])]


def test_order_streams_without_a_scorer_keeps_source_priority():
    got = tf.order_streams('L', [('s', ['x', 'y'])], order_by=None)
    assert got == [('s', ['x', 'y'])]


def test_order_streams_leaves_an_empty_stream_empty():
    assert tf.order_streams('L', [('s', [])], order_by=lambda a, b: 1.0) == [('s', [])]


def test_similarity_to_prefers_the_closer_relative():
    pytest.importorskip('rdkit')
    caffeine = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'
    theobromine = 'Cn1cnc2[nH]c(=O)n(C)c(=O)c12'
    glucose = 'OCC1OC(O)C(O)C(O)C1O'
    score = tf.similarity_to(caffeine)
    assert score is not None
    assert score(caffeine, theobromine) > score(caffeine, glucose)


def test_similarity_to_returns_none_for_an_unparseable_leader():
    pytest.importorskip('rdkit')
    assert tf.similarity_to('not a molecule at all [[[') is None


def test_similarity_to_scores_an_unparseable_candidate_last():
    pytest.importorskip('rdkit')
    score = tf.similarity_to('c1ccccc1')
    assert score('c1ccccc1', 'nonsense [[[') == -1.0
