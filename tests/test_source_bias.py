"""exp_031 — path A vs path B ranker weights on one honest pool (2026-10-20)."""
import numpy as np
import pandas as pd

from casmi import source_bias as sb

ANSWERS = {'A': 'CCO', 'B': 'CCN', 'C': 'CCC'}
CFG = dict(bias_bar=0.020, decision_min_molecules=2, tier='Better')


def test_paired_rr_pairs_the_two_arms_on_the_molecule():
    pred_a = {'A': ['CCO'], 'B': ['CCC', 'CCN'], 'C': []}
    pred_b = {'A': ['CCC', 'CCO'], 'B': ['CCN'], 'C': []}
    rows = sb.paired_rr(pred_a, pred_b, ANSWERS, ['A', 'B', 'C'],
                        reachable={'A': True, 'B': True, 'C': False},
                        classes={'A': 'C2', 'B': 'C2', 'C': 'C3'})
    assert rows.canonical_key.tolist() == ['A', 'B', 'C']
    assert rows.set_index('canonical_key').loc['A'].rr_a == 1.0      # rank 1 under A
    assert rows.set_index('canonical_key').loc['A'].rr_b == 0.5      # rank 2 under B
    assert rows.set_index('canonical_key').in_pool.tolist() == [True, True, False]
    assert rows.novelty.tolist() == ['C2', 'C2', 'C3']


def test_delta_interval_is_positive_when_arm_a_ranks_higher():
    rows = pd.DataFrame({'rr_a': [1.0, 1.0, 0.5], 'rr_b': [0.5, 0.25, 0.0]})
    stats = sb.delta_interval(rows, seed=1, draws=200)
    assert stats['n'] == 3
    assert stats['estimate'] > 0 and stats['ci95'][0] > 0
    assert stats['mean_a'] > stats['mean_b']


def test_delta_interval_handles_an_empty_subset():
    stats = sb.delta_interval(pd.DataFrame({'rr_a': [], 'rr_b': []}))
    assert stats == dict(n=0, estimate=None, ci95=None, mean_a=None, mean_b=None)


def test_standardised_gap_signs_the_penalty_on_external_candidates():
    # External candidates scored below train ones -> negative gap, which is the bias.
    assert sb.standardised_gap([1.0, 1.0, -1.0, -1.0], [False, False, True, True]) < 0
    assert sb.standardised_gap([-1.0, -1.0, 1.0, 1.0], [False, False, True, True]) > 0


def test_standardised_gap_is_undefined_without_both_sources_or_any_spread():
    assert np.isnan(sb.standardised_gap([1.0, 2.0], [False, False]))   # no external candidate
    assert np.isnan(sb.standardised_gap([1.0, 2.0], [True, True]))     # no train candidate
    assert np.isnan(sb.standardised_gap([1.0, 1.0], [True, False]))    # no score spread
    assert np.isnan(sb.standardised_gap([1.0, 2.0], [True]))           # misaligned inputs


def test_gap_interval_ignores_undefined_windows():
    stats = sb.gap_interval(pd.DataFrame({'gap': [-0.5, -0.4, np.nan, -0.6]}), seed=1, draws=200)
    assert stats['n'] == 3 and stats['estimate'] < 0 and stats['ci95'][1] < 0
    assert sb.gap_interval(pd.DataFrame({'gap': [np.nan]}))['estimate'] is None


def test_decide_bias_reads_the_pre_registered_bar_only():
    real = dict(n=50, estimate=0.10, ci95=[0.05, 0.15])
    none = dict(n=50, estimate=0.00, ci95=[-0.01, 0.01])
    unclear = dict(n=50, estimate=0.02, ci95=[-0.01, 0.06])
    assert sb.decide_bias(real, CFG)['verdict'] == 'SUPPORTED'
    assert sb.decide_bias(none, CFG)['verdict'] == 'REJECTED'
    assert sb.decide_bias(unclear, CFG)['verdict'] == 'INCONCLUSIVE'


def test_decide_bias_refuses_a_smoke_run_or_too_few_molecules():
    real = dict(n=50, estimate=0.10, ci95=[0.05, 0.15])
    assert sb.decide_bias(real, dict(CFG, tier='Good'))['verdict'] == 'INCONCLUSIVE'
    assert sb.decide_bias(dict(real, n=1), CFG)['verdict'] == 'INCONCLUSIVE'
    assert sb.decide_bias(real, CFG, decision_grade=False)['verdict'] == 'INCONCLUSIVE'
