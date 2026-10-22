"""idea_101: the honest-CV reach term, measured on the whole labelled population (2026-10-21)."""
import numpy as np
import pandas as pd

from casmi import coverage_census as cc

# Three libraries with deliberately different coverage: `rich` is fully held by the external
# source, `poor` barely at all, `tiny` is below any quotable n. Two keys sit in two libraries,
# because real structures do and the per-library rows must overlap rather than partition.
TRAIN = pd.DataFrame({
    'canonical_key': (['R%02d' % i for i in range(40)] + ['P%02d' % i for i in range(40)]
                      + ['T0', 'T1', 'R00', 'P00'] + ['X0', 'X1']),
    'ingest_lib': (['rich'] * 40 + ['poor'] * 40 + ['tiny'] * 2 + ['tiny'] * 2
                   + ['drug-like'] * 2),
})
EXTERNAL = ({'R%02d' % i for i in range(36)}          # rich: 36/40 = 0.90
            | {'P%02d' % i for i in range(4)}         # poor:  4/40 = 0.10
            | {'T0'})                                 # tiny:  1/2
NOVELTY = {k: ('C1' if k.startswith('R') else 'C2' if k.startswith('P') else 'C3')
           for k in set(TRAIN.canonical_key)}
CFG = dict(headline_library='tiny', mix_min_molecules=30)


def libs():
    return cc.structure_libraries(TRAIN)


def test_a_structure_in_two_libraries_is_counted_under_both():
    """Per-library rows overlap by construction: exp_037's table sums to 1,448 over 900 rows."""
    mapping = libs()
    assert mapping['R00'] == ('rich', 'tiny')
    table = cc.coverage_table(cc.reachable(sorted(set(TRAIN.canonical_key)), EXTERNAL), mapping)
    assert int(table.n.sum()) > len(set(TRAIN.canonical_key)), 'rows must overlap, not partition'
    assert int(table.loc[table.group == 'rich', 'n'].iloc[0]) == 40


def test_reach_is_external_membership_and_nothing_else():
    """The honest-pool identity the whole module rests on, asserted rather than assumed."""
    reach = cc.reachable(['R00', 'P39', 'T0', 'X0'], EXTERNAL)
    assert reach.to_dict() == {'R00': True, 'P39': False, 'T0': True, 'X0': False}


def test_coverage_table_marks_a_library_too_thin_to_quote():
    table = cc.coverage_table(cc.reachable(sorted(set(TRAIN.canonical_key)), EXTERNAL), libs())
    tiny = table[table.group == 'tiny'].iloc[0]
    assert tiny.n == 4 and bool(tiny.small), 'a 4-molecule library must be flagged small'
    assert not bool(table[table.group == 'rich'].iloc[0].small)


def test_spread_ignores_small_groups_and_reports_whether_intervals_separate():
    table = cc.coverage_table(cc.reachable(sorted(set(TRAIN.canonical_key)), EXTERNAL), libs())
    out = cc.spread(table)
    assert out['high']['group'] == 'rich' and out['low']['group'] == 'poor'
    assert out['ratio'] > 5 and out['separated'] is True
    assert out['n_groups'] == 2, 'tiny and drug-like are below min_n and must not set the spread'


def test_spread_refuses_a_ratio_built_from_overlapping_intervals():
    """Two groups whose Wilson intervals overlap are not a spread, however far the point estimates sit."""
    train = pd.DataFrame({'canonical_key': ['A%d' % i for i in range(30)]
                                           + ['B%d' % i for i in range(30)],
                          'ingest_lib': ['a'] * 30 + ['b'] * 30})
    external = {'A%d' % i for i in range(16)} | {'B%d' % i for i in range(11)}
    table = cc.coverage_table(cc.reachable(sorted(set(train.canonical_key)), external),
                              cc.structure_libraries(train))
    assert cc.spread(table)['separated'] is False


def test_coverage_at_reproduces_a_scored_runs_own_number():
    """The agreement check: a census that cannot reproduce exp_031's 0.280 is measuring something else."""
    reach = cc.reachable(sorted(set(TRAIN.canonical_key)), EXTERNAL)
    queries = ['R%02d' % i for i in range(10)] + ['P%02d' % i for i in range(10)]
    out = cc.coverage_at(reach, queries)
    assert out['n'] == 20 and out['missing_keys'] == 0
    assert out['coverage'] == 0.7                       # 10 of 10 rich in, 4 of 10 poor in
    assert cc.coverage_at(reach, queries + ['NOT-A-KEY'])['missing_keys'] == 1


def test_np_eligible_matches_the_harness_filter():
    keys = cc.np_eligible(TRAIN, ['drug-like'])
    assert 'X0' not in keys and 'R00' in keys
    assert len(keys) == len(set(TRAIN.canonical_key)) - 2


def test_eligible_mix_counts_what_lifting_the_cap_would_buy():
    mix = cc.eligible_mix(sorted(cc.np_eligible(TRAIN, ['drug-like'])), libs())
    assert mix['rich'] == 40 and mix['poor'] == 40 and mix['tiny'] == 4
    assert 'drug-like' not in mix, 'the excluded library must not appear in the eligible mix'


def test_decide_mix_is_a_count_rule_both_ways():
    assert cc.decide_mix({'tiny': 4}, CFG)['verdict'] == 'ROTATION-REQUIRED'
    assert cc.decide_mix({'tiny': 30}, CFG)['verdict'] == 'CAP-SUFFICIENT'
    assert cc.decide_mix({}, CFG)['at_full_report_half'] == 0


def test_stratum_distortion_prices_the_300_per_class_cap():
    """The harness queries 1/3 per class; the population is not 1/3 per class."""
    reach = cc.reachable(sorted(set(TRAIN.canonical_key)), EXTERNAL)
    table = cc.stratum_distortion(reach, NOVELTY).set_index('novelty')
    assert table.loc['C3', 'n_population'] == 4
    # C3 is 4 of 84 keys, so an equal-share query set oversamples it by ~7x.
    assert table.loc['C3', 'oversampled'] > 5
    assert table.loc['C1', 'oversampled'] < 1, 'the majority class is under-represented'
    assert abs(table.population_share.sum() - 1.0) < 1e-9


def test_precision_projection_scales_as_one_over_root_n_and_degrades_safely():
    rng = np.random.default_rng(0)
    rr = rng.choice([0.0, 1.0, 0.5], size=900)
    out = cc.precision_projection(rr, 9383)
    assert out['projected_half_width'] < out['half_width']
    assert abs(out['factor'] - np.sqrt(900 / 9383)) < 1e-12
    assert cc.precision_projection([0.5], 100)['half_width'] is None
