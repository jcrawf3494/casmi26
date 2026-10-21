"""idea_091: separate "we rank badly" from "we rarely reach", exactly and with no model.

The identity the whole module rests on: reorder every list perfectly and each hit it already
contains moves to rank 1, so MRR becomes the hit rate. Therefore 1 = (1 - hit_rate) +
(hit_rate - MRR) + MRR, and those three terms are unreachable headroom, re-rankable headroom,
and what we already hold. Every ranking experiment in the project aims at the middle term.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import rank_profile as rpf


def test_rank_is_recovered_exactly_from_the_reciprocal_rank():
    rr = np.array([1.0, 0.5, 1 / 3, 0.25, 1 / 21, 1 / 25])
    assert list(rpf.ranks_from_rr(rr)) == [1.0, 2.0, 3.0, 4.0, 21.0, 25.0]


def test_a_miss_has_no_rank_rather_than_rank_zero_or_infinity():
    out = rpf.ranks_from_rr([0.0, 1.0])
    assert np.isnan(out[0]) and out[1] == 1.0
    assert rpf.band_of(out[0]) is None


def test_bands_separate_the_ranks_whose_score_difference_is_largest():
    assert rpf.band_of(1) == '1' and rpf.band_of(2) == '2' and rpf.band_of(3) == '3'
    assert rpf.band_of(4) == '4-5' and rpf.band_of(5) == '4-5'
    assert rpf.band_of(10) == '6-10' and rpf.band_of(25) == '11-25'


def test_histogram_counts_molecules_and_the_score_they_carry_separately():
    # Two hits at rank 1 and ten at rank 20: the minority of molecules holds most of the score.
    rr = np.array([1.0, 1.0] + [1 / 20] * 10)
    h = rpf.histogram(rr).set_index('band')
    assert h.loc['1', 'n'] == 2 and h.loc['11-25', 'n'] == 10
    assert h.loc['1', 'share_of_molecules'] == pytest.approx(2 / 12)
    assert h.loc['1', 'share_of_score'] == pytest.approx(2.0 / 2.5)
    assert h.loc['1', 'share_of_score'] > h.loc['11-25', 'share_of_score']


def test_histogram_bands_and_misses_account_for_every_molecule():
    rr = np.array([1.0, 0.5, 1 / 7, 0.0, 0.0])
    h = rpf.histogram(rr)
    assert h.n.sum() == 5
    assert h.share_of_molecules.sum() == pytest.approx(1.0)
    assert h[h.band == 'miss'].n.iloc[0] == 2


def test_the_three_headroom_terms_sum_to_one():
    rr = np.array([1.0, 0.5, 0.2, 0.0, 0.0, 1 / 11])
    out = rpf.headroom(rr)
    assert out['from_reach'] + out['from_ranking'] + out['mrr'] == pytest.approx(1.0)


def test_perfect_ranking_leaves_no_ranking_headroom():
    out = rpf.headroom([1.0, 1.0, 0.0, 0.0])
    assert out['from_ranking'] == pytest.approx(0.0)
    assert out['from_reach'] == pytest.approx(0.5)
    assert out['mrr'] == pytest.approx(0.5)


def test_a_buried_answer_is_all_ranking_headroom_and_no_reach_headroom():
    out = rpf.headroom([1 / 25] * 4)
    assert out['from_reach'] == pytest.approx(0.0)
    assert out['from_ranking'] == pytest.approx(1 - 1 / 25)
    assert out['mean_rank_of_hits'] == pytest.approx(25.0)


def test_headroom_is_empty_rather_than_zero_on_no_molecules():
    assert rpf.headroom([])['mrr'] is None


def test_profile_cuts_by_a_column_without_changing_the_arithmetic():
    frame = pd.DataFrame(dict(rr=[1.0, 0.0, 1 / 10, 1 / 10], novelty=['C1', 'C1', 'C2', 'C2']))
    out = rpf.profile(frame, by='novelty').set_index('group')
    assert out.loc['C1', 'hit_rate'] == pytest.approx(0.5)
    assert out.loc['C2', 'from_ranking'] == pytest.approx(1.0 - 0.1)
    assert rpf.profile(frame).iloc[0]['group'] == 'all'


CFG = dict(gain_bar=0.020, decision_min_molecules=3)


def test_verdict_says_ranking_only_when_the_headroom_clears_the_bar():
    buried = rpf.headroom([1 / 10] * 200)          # everything found, all of it buried
    assert rpf.verdict(buried, CFG)['verdict'] == 'RANKING'


def test_verdict_says_reach_when_the_hits_are_already_at_rank_one():
    perfect = rpf.headroom([1.0] * 50 + [0.0] * 150)
    out = rpf.verdict(perfect, CFG)
    assert out['verdict'] == 'REACH' and out['binding'] == 'reach'
    assert out['from_ranking'] == pytest.approx(0.0)


def test_verdict_refuses_to_rule_on_too_few_molecules():
    assert rpf.verdict(rpf.headroom([1.0, 0.5]), CFG)['verdict'] == 'UNDECIDED'
