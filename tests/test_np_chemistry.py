"""exp_054 (`casmi.np_chemistry`): the exposure gate and the bar rescaling.

Imports only numpy/pandas through the module under test, so these run in a container without
rdkit or torch — which is what this one is.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import np_chemistry as npc


CFG = dict(seed=42, bootstrap_draws=400, tier='Better', leak_tolerance=0.15,
           leak_min_unseen=20, honest_bar=0.02, cv_coverage=0.2656, np_coverage=0.9833)


# ---- the query set ---------------------------------------------------------------------------

def test_library_keys_is_membership_not_a_partition():
    train = pd.DataFrame({'canonical_key': ['A', 'A', 'B', 'C'],
                          'ingest_lib': ['np', 'gnps', 'np', 'gnps']})
    assert npc.library_keys(train, 'np') == {'A', 'B'}
    assert npc.library_keys(train, 'gnps') == {'A', 'C'}       # A is in both


def test_fold_split_separates_the_trained_folds_and_drops_unassigned():
    folds = {'A': 4, 'B': 0, 'C': 4, 'D': 2, 'E': float('nan')}
    unseen, seen = npc.fold_split(['A', 'B', 'C', 'D', 'E'], folds, 4)
    assert unseen == ['A', 'C']
    assert seen == ['B', 'D']                                   # E has no fold, so it is dropped


def test_fold_split_is_sorted_and_ignores_keys_without_a_fold_entry():
    unseen, seen = npc.fold_split(['Z', 'Y'], {'Y': 4, 'Z': 4}, 4)
    assert unseen == ['Y', 'Z'] and seen == []


# ---- intervals -------------------------------------------------------------------------------

def test_mean_interval_brackets_the_mean_and_is_empty_safe():
    stats = npc.mean_interval([0.0, 0.5, 1.0, 0.25], 42, 400)
    assert stats['n'] == 4
    assert stats['ci95'][0] <= stats['mean'] <= stats['ci95'][1]
    assert npc.mean_interval([], 42, 400) == dict(n=0, mean=None, ci95=None)


def test_difference_is_unpaired_and_signed_a_minus_b():
    gap = npc.difference([1.0] * 40, [0.0] * 40, 42, 400)
    assert gap['estimate'] == pytest.approx(1.0)
    assert gap['n_a'] == 40 and gap['n_b'] == 40
    flipped = npc.difference([0.0] * 40, [1.0] * 40, 42, 400)
    assert flipped['estimate'] == pytest.approx(-1.0)


def test_difference_handles_unequal_sample_sizes():
    gap = npc.difference(np.full(7, 0.4), np.full(90, 0.4), 42, 400)
    assert gap['n_a'] == 7 and gap['n_b'] == 90
    assert gap['estimate'] == pytest.approx(0.0)


# ---- the bar ---------------------------------------------------------------------------------

def test_bar_in_ranking_units_is_the_bar_divided_by_coverage():
    assert npc.bar_in_ranking_units(0.02, 0.2656) == pytest.approx(0.075301, rel=1e-4)
    assert npc.bar_in_ranking_units(0.02, 0.9833) == pytest.approx(0.020340, rel=1e-4)
    assert npc.bar_in_ranking_units(0.02, 0.0) is None


def test_rescale_gain_recovers_the_ranking_gain_and_re_reads_it():
    out = npc.rescale_gain(0.0173, 0.2656, 0.9833)
    assert out['ranking_gain'] == pytest.approx(0.06513, rel=1e-3)
    assert out['at_target'] == pytest.approx(0.06404, rel=1e-3)
    assert npc.rescale_gain(0.01, 0.0)['ranking_gain'] is None


def test_rescale_table_flags_which_recorded_gains_clear_the_bar():
    records = [{'run': 'formula oracle', 'honest_gain': 0.0173},
               {'run': 'window sweep', 'honest_gain': 0.00338}]
    table = npc.rescale_table(records, 0.2656, 0.9833, 0.02)
    assert list(table.run) == ['formula oracle', 'window sweep']
    assert table.clears_bar_at_target.tolist() == [True, False]


def test_bar_report_prefers_a_measured_coverage_over_the_config_figure():
    report = npc.bar_report(CFG, measured_coverage=0.5)
    assert report['np_coverage'] == 0.5
    assert report['bar_in_ranking_units_np'] == pytest.approx(0.04)
    assert report['harshness_ratio'] == pytest.approx(0.5 / 0.2656, rel=1e-6)


# ---- the decision ----------------------------------------------------------------------------

def test_decide_calls_a_matched_exposure_leak_small():
    rng = np.random.default_rng(0)
    unseen = rng.uniform(0, 1, 60)
    seen = rng.uniform(0, 1, 200)
    out = npc.decide(unseen, seen, CFG)
    assert out['verdict'] == 'LEAK-SMALL'
    assert out['quotable'] == 'pooled'
    assert out['headline']['n'] == 260


def test_leak_small_needs_the_tolerance_to_be_resolvable_at_this_n():
    """The spread of real reciprocal ranks is what sets the gate's power, not the effect size.

    At a few dozen molecules a tolerance of 0.05 is below the difference half-width, so the
    arms can be identical and the verdict is still INCONCLUSIVE. That is why the notebook
    pre-registers 0.15; this test pins the behaviour so the tolerance cannot be tightened
    later without someone seeing why it was loose.
    """
    rng = np.random.default_rng(0)
    arms = (rng.uniform(0, 1, 60), rng.uniform(0, 1, 200))
    assert npc.decide(*arms, dict(CFG, leak_tolerance=0.05))['verdict'] == 'INCONCLUSIVE'
    assert npc.decide(*arms, CFG)['verdict'] == 'LEAK-SMALL'


def test_decide_calls_a_large_exposure_leak_large_and_keeps_the_unseen_arm():
    unseen = np.full(60, 0.30)
    seen = np.full(200, 0.90)
    out = npc.decide(unseen, seen, CFG)
    assert out['verdict'] == 'LEAK-LARGE'
    assert out['quotable'] == 'unseen'
    assert out['headline']['mean'] == pytest.approx(0.30)
    assert out['exposure_gap']['estimate'] == pytest.approx(0.60)


def test_decide_is_inconclusive_below_the_pre_registered_unseen_count():
    out = npc.decide(np.full(5, 0.4), np.full(200, 0.4), CFG)
    assert out['verdict'] == 'INCONCLUSIVE'
    assert out['quotable'] == 'unseen'


def test_decide_is_inconclusive_on_a_smoke_tier_however_clean_the_arms():
    cfg = dict(CFG, tier='Good')
    out = npc.decide(np.full(60, 0.4), np.full(200, 0.4), cfg)
    assert out['verdict'] == 'INCONCLUSIVE'


def test_decide_straddling_the_tolerance_is_inconclusive_not_small():
    rng = np.random.default_rng(1)
    unseen = rng.uniform(0, 1, 30)
    seen = rng.uniform(0, 1, 30) + CFG['leak_tolerance']
    out = npc.decide(unseen, seen, CFG)
    ci = out['exposure_gap']['ci95']
    assert ci[0] < CFG['leak_tolerance'] < ci[1]          # the interval spans the tolerance
    assert out['verdict'] == 'INCONCLUSIVE'


def test_decide_reports_the_half_width_and_whether_the_tolerance_is_resolvable():
    rng = np.random.default_rng(3)
    tight = npc.decide(rng.uniform(0, 1, 400), rng.uniform(0, 1, 400), CFG)
    assert tight['exposure_gap']['half_width'] < CFG['leak_tolerance']
    assert tight['resolvable'] is True
    thin = npc.decide(rng.uniform(0, 1, 21), rng.uniform(0, 1, 21), CFG)
    assert thin['resolvable'] is False                    # the n cannot see the tolerance
    assert thin['verdict'] == 'INCONCLUSIVE'
    assert 'statement about n' in thin['power_note']


def test_decide_reports_both_arms_and_names_its_own_scope():
    out = npc.decide(np.full(60, 0.3), np.full(60, 0.3), CFG)
    assert out['ranking_given_reach_unseen']['n'] == 60
    assert out['ranking_given_reach_seen']['n'] == 60
    assert 'RANKER TRAINING EXPOSURE' in out['scope']


# ---- §0.9 ------------------------------------------------------------------------------------

def test_module_adds_no_hashing():
    import inspect
    source = inspect.getsource(npc)
    for banned in ('hashlib', 'sha256', 'md5', 'digest', 'crc32'):
        assert banned not in source, f'{banned} in np_chemistry (rules.md §0.9)'
