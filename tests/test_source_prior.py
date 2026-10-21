"""idea_085: the provenance prior is tunable at inference, and it is read at the right mix.

The two things these tests exist to stop:
  1. a prior whose size means something different in a 30-candidate window than in a 500-candidate
     one, which would make `lam` incomparable to exp_031's -0.508 sd;
  2. reading the prior's value off the honest CV's own population mix, when the hidden test's mix
     is what pays — class 2 is external by definition. That is idea_082's mistake in a new costume.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import ranker_prod as rp
from casmi import source_prior as sp


# ---------------------------------------------------------------- apply_prior

def test_prior_is_measured_in_the_window_s_own_spread():
    tight = np.array([0.10, 0.11, 0.12])
    wide = np.array([1.0, 5.0, 9.0])
    ext = np.array([0, 1, 0])
    assert sp.apply_prior(tight, ext, 1.0)[1] - tight[1] == pytest.approx(tight.std())
    assert sp.apply_prior(wide, ext, 1.0)[1] - wide[1] == pytest.approx(wide.std())
    # which is the point: one lam is one sd in both, so it compares to exp_031's -0.508
    assert wide.std() > tight.std()


def test_prior_only_moves_external_candidates():
    scores = np.array([1.0, 2.0, 3.0])
    out = sp.apply_prior(scores, [False, True, False], 0.5)
    assert out[0] == 1.0 and out[2] == 3.0 and out[1] > 2.0


def test_zero_lam_and_a_flat_window_are_both_no_ops():
    scores = np.array([1.0, 2.0, 3.0])
    assert np.array_equal(sp.apply_prior(scores, [1, 1, 1], 0.0), scores)
    flat = np.array([2.0, 2.0, 2.0])
    assert np.array_equal(sp.apply_prior(flat, [0, 1, 0], 5.0), flat)


def test_a_large_enough_prior_reorders_the_window():
    scores = np.array([3.0, 1.0])
    assert sp.apply_prior(scores, [False, True], 0.0).argmax() == 0
    assert sp.apply_prior(scores, [False, True], 5.0).argmax() == 1


# ---------------------------------------------------------- order_from_scores

class FakePool:
    def __init__(self, keys, smiles, masses):
        self.keys, self.smiles = keys, smiles
        self.mass = np.asarray(masses, dtype=float)
        self.at = {k: i for i, k in enumerate(keys)}

    def nearest(self, mass, n):
        return np.argsort(np.abs(self.mass - mass), kind='stable')[:n]


POOL = FakePool(['k0', 'k1', 'k2'], ['CCO', 'CCC', 'CCN'], [300.0, 300.1, 400.0])


def test_order_from_scores_sorts_by_score_then_breaks_ties_on_the_metric_key():
    assert rp.order_from_scores(np.array([0, 1]), np.array([0.1, 0.9]), POOL, 300.0, 2)[:2] == [1, 0]
    tied = rp.order_from_scores(np.array([1, 0]), np.array([0.5, 0.5]), POOL, 300.0, 2)
    assert tied[:2] == [0, 1]          # 'k0' < 'k1', not input order


def test_order_from_scores_falls_back_to_the_nearest_mass_filler():
    out = rp.order_from_scores(np.empty(0, dtype=int), None, POOL, 300.0, 2)
    assert out[0] == 0 and 2 in out    # no window at all, filler still returns candidates


# ------------------------------------------------------------- the curve logic

def curve_frame():
    # A positive lam helps external answers and hurts train ones. Which way the sum goes
    # depends entirely on the mix, which is exactly what this module refuses to assume.
    return pd.DataFrame([
        dict(canonical_key='t1', lam=0.0, rr=1.0, answer_source='train', window=10),
        dict(canonical_key='t1', lam=0.5, rr=0.5, answer_source='train', window=10),
        dict(canonical_key='e1', lam=0.0, rr=0.2, answer_source='external', window=10),
        dict(canonical_key='e1', lam=0.5, rr=1.0, answer_source='external', window=10),
        dict(canonical_key='a1', lam=0.0, rr=0.0, answer_source='absent', window=10),
        dict(canonical_key='a1', lam=0.5, rr=0.0, answer_source='absent', window=10),
    ])


def test_curve_keeps_the_two_populations_apart():
    c = sp.curve_by_source(curve_frame()).set_index(['lam', 'answer_source'])
    assert c.loc[(0.5, 'train'), 'mean_rr'] == pytest.approx(0.5)
    assert c.loc[(0.5, 'external'), 'mean_rr'] == pytest.approx(1.0)
    assert c.loc[(0.5, 'absent'), 'n'] == 1


def test_the_best_lam_depends_on_the_mix_which_is_the_whole_point():
    c = sp.curve_by_source(curve_frame())
    cv_like = sp.reweight(c, {'train': 0.8, 'external': 0.2})      # library-heavy, like our CV
    board_like = sp.reweight(c, {'train': 0.16, 'external': 0.45})  # the competition's own split
    assert cv_like['best_lam'] == 0.0
    assert board_like['best_lam'] == 0.5


def test_reweight_renormalises_and_names_what_it_dropped():
    out = sp.reweight(sp.curve_by_source(curve_frame()),
                      {'train': 0.16, 'external': 0.45, 'de_novo_only': 0.39})
    assert out['dropped'] == ['de_novo_only']
    assert sum(out['weights'].values()) == pytest.approx(1.0)
    assert out['weights']['external'] == pytest.approx(0.45 / 0.61)


def test_reweight_is_empty_rather_than_wrong_when_no_named_source_is_present():
    out = sp.reweight(sp.curve_by_source(curve_frame()), {'nothing_like_this': 1.0})
    assert out['best_lam'] is None and out['curve'] == {}


# ------------------------------------------------------------------ the gate

def test_paired_delta_can_be_cut_to_one_population():
    f = curve_frame()
    assert sp.paired_delta(f, 0.5, 0.0, subset='external')['estimate'] == pytest.approx(0.8)
    assert sp.paired_delta(f, 0.5, 0.0, subset='train')['estimate'] == pytest.approx(-0.5)


CFG = dict(gain_bar=0.020, decision_min_molecules=2)


def test_decide_prior_needs_the_whole_interval_above_the_bar():
    clears = {0.5: dict(n=900, estimate=0.05, ci95=[0.03, 0.07])}
    straddles = {0.5: dict(n=900, estimate=0.05, ci95=[0.01, 0.09])}
    losing = {0.5: dict(n=900, estimate=-0.02, ci95=[-0.05, 0.01])}
    assert sp.decide_prior(clears, CFG)['verdict'] == 'SUPPORTED'
    assert sp.decide_prior(straddles, CFG)['verdict'] == 'INCONCLUSIVE'
    out = sp.decide_prior(losing, CFG)
    assert out['verdict'] == 'REJECTED' and out['best_lam'] is None


def test_decide_prior_will_not_rule_on_too_few_molecules():
    assert sp.decide_prior({0.5: dict(n=1, estimate=0.9, ci95=[0.8, 1.0])}, CFG)['verdict'] == 'REJECTED'


# ------------------------------------------- the gate must be read at the right mix, not ours

def mixed_frame():
    """Three train answers the prior hurts, one external answer it helps a lot.

    Unweighted, the prior loses. At the board's mix, where external answers are the larger
    population, it wins. A gate that reads the unweighted number answers the wrong question.
    """
    rows = []
    for i in range(3):
        rows += [dict(canonical_key=f't{i}', lam=0.0, rr=1.0, answer_source='train'),
                 dict(canonical_key=f't{i}', lam=0.5, rr=0.9, answer_source='train')]
    rows += [dict(canonical_key='e0', lam=0.0, rr=0.0, answer_source='external'),
             dict(canonical_key='e0', lam=0.5, rr=1.0, answer_source='external')]
    return pd.DataFrame(rows)


def test_weighted_delta_reads_the_target_mix_not_this_query_set_s():
    f = mixed_frame()
    plain = sp.paired_delta(f, 0.5, 0.0)
    assert plain['estimate'] == pytest.approx((3 * -0.1 + 1.0) / 4)     # +0.175, our mix
    board = sp.paired_delta(f, 0.5, 0.0, weights={'train': 0.16, 'external': 0.45})
    assert board['estimate'] == pytest.approx((0.16 * -0.1 + 0.45 * 1.0) / 0.61)
    assert board['estimate'] > plain['estimate']
    assert board['mix']['external'] == pytest.approx(0.45 / 0.61)


def test_weighted_delta_names_the_shares_it_could_not_use():
    out = sp.paired_delta(mixed_frame(), 0.5, 0.0,
                          weights={'train': 0.16, 'external': 0.45, 'absent': 0.39})
    assert out['dropped'] == ['absent']        # this frame holds no unreachable molecules
    assert sum(out['mix'].values()) == pytest.approx(1.0)


def test_weighted_delta_gives_an_interval_and_brackets_its_estimate():
    out = sp.paired_delta(mixed_frame(), 0.5, 0.0, weights={'train': 0.16, 'external': 0.45})
    assert out['ci95'][0] <= out['estimate'] <= out['ci95'][1]


def test_weighted_delta_is_empty_when_no_named_source_is_present():
    out = sp.paired_delta(mixed_frame(), 0.5, 0.0, weights={'absent': 1.0})
    assert out['n'] == 0 and out['estimate'] is None
