"""Honest pool CV — the C2 estimate that can see a coverage failure (2026-10-18)."""
import numpy as np
import pandas as pd
import pytest

from casmi import pool_cv as pc

TRAIN = pd.DataFrame({'canonical_key': ['A', 'B', 'C', 'D'],
                      'smiles': ['CCO', 'CCN', 'CCC', 'CCCl'],
                      'mass': [46.0, 45.0, 44.0, 64.0], 'source': 'train'})
EXTERNAL = pd.DataFrame({'canonical_key': ['A', 'E'], 'smiles': ['OCC', 'CCBr'],
                         'mass': [46.0, 108.0]})
CFG = dict(honest_bar=0.20, decision_min_molecules=100, tier='Better')


def test_deployment_pool_drops_the_holdout_from_train_only():
    pool = pc.deployment_pool(TRAIN, EXTERNAL, ['A', 'B'])
    assert sorted(pool.canonical_key) == ['A', 'C', 'D', 'E']   # A survives via COCONUT, B does not
    assert pool.set_index('canonical_key').loc['A', 'source'] == 'external'
    assert pool.mass.is_monotonic_increasing


def test_assert_honest_catches_a_leaked_structure():
    pool = pc.deployment_pool(TRAIN, EXTERNAL, ['A', 'B'])
    report = pc.assert_honest(pool.canonical_key, ['A', 'B'], EXTERNAL.canonical_key)
    assert report.set_index('canonical_key').in_pool.tolist() == [True, False]
    assert not report.leaked.any()
    with pytest.raises(ValueError, match='PROJECT_STATE'):
        pc.assert_honest(['A', 'B'], ['A', 'B'], EXTERNAL.canonical_key)


def test_inflated_pool_is_the_old_biased_comparator():
    pool = pc.inflated_pool(TRAIN, EXTERNAL, ['A', 'B'])
    assert sorted(pool.canonical_key) == ['A', 'B', 'C', 'D', 'E']
    with pytest.raises(ValueError, match='PROJECT_STATE'):
        pc.assert_honest(pool.canonical_key, ['A', 'B'], EXTERNAL.canonical_key)


def test_restrict_pool_reuses_the_packaged_fingerprints():
    inflated = pc.inflated_pool(TRAIN, EXTERNAL, ['A', 'B'])
    packed = np.arange(len(inflated) * 2, dtype=np.uint8).reshape(len(inflated), 2)
    honest, kept = pc.restrict_pool(inflated, packed, ['A', 'B'], EXTERNAL.canonical_key)
    assert sorted(honest.canonical_key) == ['A', 'C', 'D', 'E']
    assert honest.set_index('canonical_key').loc['A', 'source'] == 'external'
    assert honest.mass.is_monotonic_increasing and len(kept) == len(honest)
    row = int(inflated.index[inflated.canonical_key == 'C'][0])
    assert np.array_equal(kept[int(honest.index[honest.canonical_key == 'C'][0])], packed[row])
    pc.assert_honest(honest.canonical_key, ['A', 'B'], EXTERNAL.canonical_key)


def test_honest_mrr_keeps_unreachable_molecules_in_the_denominator():
    answers = {'A': 'CCO', 'B': 'CCN'}
    predictions = {'A': ['CCC', 'CCO'], 'B': []}          # B is unreachable, so it scores 0
    stats = pc.honest_mrr(predictions, answers, ['A', 'C', 'D', 'E'])
    assert stats['n'] == 2 and stats['n_reachable'] == 1
    assert stats['coverage']['rate'] == 0.5
    assert stats['mrr_given_reachable'] == pytest.approx(0.5)
    assert stats['honest_mrr'] == pytest.approx(0.25)     # coverage x MRR given reach
    assert stats['honest_ci95'][0] <= stats['honest_mrr'] <= stats['honest_ci95'][1]


def test_honest_mrr_refuses_a_hit_on_an_unreachable_structure():
    with pytest.raises(ValueError, match='unreachable'):
        pc.honest_mrr({'B': ['CCN']}, {'B': 'CCN'}, ['A'])


def test_blind_spot_reports_the_overstatement():
    answers = {'A': 'CCO', 'B': 'CCN'}
    honest = pc.honest_mrr({'A': ['CCO'], 'B': []}, answers, ['A'])
    inflated = pc.honest_mrr({'A': ['CCO'], 'B': ['CCN']}, answers, ['A', 'B'])
    gap = pc.blind_spot(honest, inflated)
    assert gap['overstatement'] == pytest.approx(0.5) and gap['coverage'] == 0.5


def test_decide_pool_bar():
    def stats(mrr, n):
        rr = np.r_[np.ones(int(round(mrr * n))), np.zeros(n - int(round(mrr * n)))]
        answers = {f'K{i}': 'CCO' for i in range(n)}
        preds = {f'K{i}': (['CCO'] if rr[i] else []) for i in range(n)}
        return pc.honest_mrr(preds, answers, [f'K{i}' for i in range(n) if rr[i]])
    assert pc.decide_pool(stats(0.45, 250), CFG)['verdict'] == 'SUPPORTED'
    assert pc.decide_pool(stats(0.05, 250), CFG)['verdict'] == 'REJECTED'
    assert pc.decide_pool(stats(0.22, 250), CFG)['verdict'] == 'INCONCLUSIVE'
    assert pc.decide_pool(stats(0.45, 250), dict(CFG, tier='Good'))['verdict'] == 'INCONCLUSIVE'
    assert pc.decide_pool(stats(0.45, 20), CFG)['verdict'] == 'INCONCLUSIVE'
