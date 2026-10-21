"""idea_077: the window sweep measures both halves of the trade, not just the MRR half.

The thing these tests exist to stop: reporting a ranking gain from a tighter window without
reporting how many answers the tighter window pushed out of the slate, which is the half
exp_024 measured and the half exp_016's extrapolation ignored.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import window_sweep as ws


class FakePool:
    """Mass-sorted pool with the two methods the sweep touches."""

    def __init__(self, masses, keys):
        self.mass = np.asarray(masses, dtype=float)
        self.at = {k: i for i, k in enumerate(keys)}

    def window(self, mass, ppm):
        tol = mass * ppm * 1e-6
        return np.flatnonzero(np.abs(self.mass - mass) <= tol)


POOL = FakePool([299.9990, 300.0000, 300.0030, 301.0], ['near', 'exact', 'far', 'other'])


def test_answer_in_window_narrows_with_ppm():
    assert ws.answer_in_window(POOL, 300.0, 'far', 10.0)      # 10 ppm of 300 is 3.0 mDa
    assert not ws.answer_in_window(POOL, 300.0, 'far', 5.0)   # 5 ppm is 1.5 mDa
    assert ws.answer_in_window(POOL, 300.0, 'exact', 3.0)


def test_answer_in_window_is_false_for_a_structure_the_pool_lacks():
    assert not ws.answer_in_window(POOL, 300.0, 'absent', 10.0)


def test_answer_in_window_is_false_when_the_adduct_gave_no_mass():
    assert not ws.answer_in_window(POOL, float('nan'), 'exact', 10.0)


def frame():
    # 'a' gains from tightening, 'b' loses its answer out of the 5 ppm window but the
    # nearest-mass filler still catches it at rank 10, 'c' is unreachable either way.
    return pd.DataFrame([
        dict(canonical_key='a', ppm=10.0, window=50, rr=0.25, in_window=True, reachable=True),
        dict(canonical_key='a', ppm=5.0, window=30, rr=1.00, in_window=True, reachable=True),
        dict(canonical_key='b', ppm=10.0, window=50, rr=0.50, in_window=True, reachable=True),
        dict(canonical_key='b', ppm=5.0, window=30, rr=0.10, in_window=False, reachable=True),
        dict(canonical_key='c', ppm=10.0, window=50, rr=0.00, in_window=False, reachable=False),
        dict(canonical_key='c', ppm=5.0, window=30, rr=0.00, in_window=False, reachable=False),
    ])


def test_paired_delta_pairs_on_the_molecule():
    d = ws.paired_delta(frame(), 5.0, 10.0)
    assert d['n'] == 3
    assert d['estimate'] == pytest.approx(((1.00 - 0.25) + (0.10 - 0.50) + 0.0) / 3)
    assert d['mean_base'] == pytest.approx(0.25)


def test_paired_delta_is_empty_when_a_setting_was_never_measured():
    assert ws.paired_delta(frame(), 3.0, 10.0)['n'] == 0


def test_summary_reports_the_in_window_loss_and_who_the_filler_rescued():
    s = ws.window_summary(frame()).set_index('ppm')
    assert s.loc[10.0, 'in_window_rate'] == pytest.approx(1.0)   # both reachable answers in-window
    assert s.loc[5.0, 'in_window_rate'] == pytest.approx(0.5)    # 'b' fell out
    assert s.loc[5.0, 'rescued_by_filler'] == 1                  # and the filler still found it
    assert s.loc[10.0, 'rescued_by_filler'] == 0
    assert s.loc[5.0, 'median_window'] == 30.0


def test_in_window_rate_ignores_molecules_the_pool_cannot_answer():
    # 'c' is unreachable, so counting it would make every setting look worse than it is.
    s = ws.window_summary(frame()).set_index('ppm')
    assert s.loc[10.0, 'n'] == 3 and s.loc[10.0, 'n_reachable'] == 2


CFG = dict(base_ppm=10.0, gain_bar=0.020, decision_min_molecules=2)


def test_decide_window_needs_the_whole_interval_above_the_bar():
    summary = ws.window_summary(frame())
    clears = {5.0: dict(n=900, estimate=0.05, ci95=[0.03, 0.07])}
    straddles = {5.0: dict(n=900, estimate=0.05, ci95=[0.01, 0.09])}
    assert ws.decide_window(clears, summary, CFG)['verdict'] == 'SUPPORTED'
    assert ws.decide_window(straddles, summary, CFG)['verdict'] == 'INCONCLUSIVE'
    negative = {5.0: dict(n=900, estimate=-0.01, ci95=[-0.04, 0.02])}
    assert ws.decide_window(negative, summary, CFG)['verdict'] == 'REJECTED'


def test_decide_window_will_not_rule_on_too_few_molecules():
    thin = {5.0: dict(n=1, estimate=0.9, ci95=[0.8, 1.0])}
    out = ws.decide_window(thin, ws.window_summary(frame()), CFG)
    assert out['verdict'] == 'REJECTED' and out['best_ppm'] is None


def test_decide_window_carries_the_in_window_rates_it_was_not_gated_on():
    out = ws.decide_window({5.0: dict(n=900, estimate=0.05, ci95=[0.03, 0.07])},
                           ws.window_summary(frame()), CFG)
    assert out['in_window_at_best'] == pytest.approx(0.5)
    assert out['in_window_at_base'] == pytest.approx(1.0)


def test_decide_window_prefers_the_largest_gain_that_clears():
    summary = ws.window_summary(frame())
    deltas = {5.0: dict(n=900, estimate=0.05, ci95=[0.03, 0.07]),
              3.0: dict(n=900, estimate=0.08, ci95=[0.06, 0.10])}
    assert ws.decide_window(deltas, summary, CFG)['best_ppm'] == 3.0
