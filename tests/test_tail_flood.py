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
