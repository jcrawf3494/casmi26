"""exp_034 — where the ranker and analog propagation disagree on one query set (2026-10-21)."""
import numpy as np
import pandas as pd
import pytest

from casmi import channel_mix as cm

ARM = pd.DataFrame({'canonical_key': ['A', 'B', 'C', 'D'],
                    'novelty': ['C1', 'C1', 'C2', 'C2'],
                    'in_pool': [True, True, True, False],
                    'rr_a': [1.0, 0.0, 0.5, 0.0],
                    'rr_b': [1.0, 0.0, 0.25, 0.0]})
PROP = pd.DataFrame({'canonical_key': ['D', 'C', 'B', 'A'],
                     'rr': [0.0, 0.5, 0.2, 0.0],
                     'rr_mass': [0.0, 0.1, 0.0, 0.0],
                     'candidates': [3, 4, 5, 6]})
CFG = dict(mix_bar=0.020, decision_min_molecules=2, tier='Better')


def test_join_reports_pairs_on_the_molecule_and_picks_the_arm():
    out = cm.join_reports(ARM, PROP, ranker='b')
    assert out.canonical_key.tolist() == ['A', 'B', 'C', 'D']
    assert out.rr_ranker.tolist() == [1.0, 0.0, 0.25, 0.0]       # arm B
    assert out.rr_analog.tolist() == [0.0, 0.2, 0.5, 0.0]
    assert cm.join_reports(ARM, PROP, ranker='a').rr_ranker.tolist() == [1.0, 0.0, 0.5, 0.0]
    assert out.novelty.tolist() == ['C1', 'C1', 'C2', 'C2']


def test_join_reports_refuses_two_different_query_sets():
    with pytest.raises(ValueError, match='same query set'):
        cm.join_reports(ARM, PROP.iloc[:3], ranker='b')


def test_hit_table_counts_the_complementarity_fusion_depends_on():
    rows = cm.join_reports(ARM, PROP, ranker='b')
    out = cm.hit_table(rows).iloc[0]
    assert (out.n, out.ranker, out.analog) == (4, 2, 2)
    assert (out.both, out.only_ranker, out.only_analog, out.neither) == (1, 1, 1, 1)
    assert out.union == 3
    per_class = cm.hit_table(rows, by='novelty')
    assert per_class.novelty.tolist() == ['C1', 'C2']
    assert per_class.only_analog.tolist() == [1, 0]


def test_oracle_frame_takes_the_better_arm_per_molecule():
    out = cm.oracle_frame(cm.join_reports(ARM, PROP, ranker='b'))
    assert out.rr_oracle.tolist() == [1.0, 0.2, 0.5, 0.0]
    assert out.better.tolist() == ['ranker', 'analog', 'analog', 'tie']


def test_oracle_gain_is_measured_against_the_better_channel_overall():
    rows = cm.join_reports(ARM, PROP, ranker='b')
    stats = cm.oracle_gain_interval(rows, seed=1, draws=200)
    assert stats['n'] == 4
    assert stats['best_channel'] == 'ranker'      # ranker mean 0.3125 beats analog's 0.175
    assert stats['mean_oracle'] == pytest.approx(0.425)
    assert stats['mean_best'] == pytest.approx(0.3125)
    assert stats['estimate'] > 0
    assert cm.oracle_gain_interval(rows.iloc[:0])['estimate'] is None


def test_decide_mix_reads_the_pre_registered_ceiling_bar():
    clears = dict(n=200, estimate=0.08, ci95=[0.05, 0.11])
    flat = dict(n=200, estimate=0.00, ci95=[-0.01, 0.01])
    unclear = dict(n=200, estimate=0.02, ci95=[-0.01, 0.06])
    assert cm.decide_mix(clears, CFG)['verdict'] == 'SUPPORTED'
    assert cm.decide_mix(flat, CFG)['verdict'] == 'REJECTED'
    assert cm.decide_mix(unclear, CFG)['verdict'] == 'INCONCLUSIVE'
    assert cm.decide_mix(clears, dict(CFG, tier='Good'))['verdict'] == 'INCONCLUSIVE'
    assert cm.decide_mix(dict(clears, n=1), CFG)['verdict'] == 'INCONCLUSIVE'
    assert cm.decide_mix(dict(clears, ci95=None), CFG)['verdict'] == 'INCONCLUSIVE'
