"""Regression tests for the three defects found reviewing exp_024/025/026 (2026-10-18).

Each test fails against the code as it was first written, which is the only reason any of
them is here. The slate test in particular replaces one that ASSERTED the bug: it checked
that a one-hydrogen slack accepted a peak 0.5 Da away from every sub-composition and called
that a pass, which is exactly the over-acceptance that made the filter unselective.
"""
import numpy as np
import pytest

from casmi import slate
from casmi.formula_model import ELEMENTS, MASS

H = MASS[ELEMENTS.index('H')]
CFG = dict(explain_tol_da=0.01, explain_h_shifts=[-1, 0, 1])


def _table(*masses):
    return np.sort(np.asarray(masses, dtype=float))


def test_discrete_shifts_accept_exactly_minus_one_zero_and_plus_one_hydrogen():
    table = _table(100.0)
    for n in (-1, 0, 1):
        # a fragment whose neutral mass sits n hydrogens BELOW the sub-composition is
        # explained, because probing target + n*H lands on the table entry
        target = np.array([100.0 - n * H])
        got = slate.explained_fraction(table, target, np.ones(1), CFG)
        assert got == pytest.approx(1.0), n


@pytest.mark.parametrize('offset', [0.3, 0.5, 0.7, 0.9, 1.3, 2.5])
def test_a_peak_between_or_beyond_the_hydrogen_shifts_is_rejected(offset):
    """The defect: a continuous +-(tol + 1*H) window passed all of these.

    0.5 Da from a sub-composition matches none of -H, 0 or +H, so the composition does not
    explain that peak and must score zero. Anything else makes the filter accept almost
    every candidate and retain almost the whole slate.
    """
    table = _table(100.0)
    target = np.array([100.0 + offset])
    assert slate.explained_fraction(table, target, np.ones(1), CFG) == 0.0


def test_shift_list_is_what_controls_acceptance():
    table = _table(100.0)
    target = np.array([100.0 + H])
    tight = dict(CFG, explain_h_shifts=[0])
    assert slate.explained_fraction(table, target, np.ones(1), tight) == 0.0
    assert slate.explained_fraction(table, target, np.ones(1), CFG) == pytest.approx(1.0)


def test_fraction_is_sqrt_intensity_weighted_not_peak_counted():
    table = _table(100.0)
    targets = np.array([100.0, 150.0])          # second peak explained by nothing
    weights = np.array([3.0, 1.0])
    assert slate.explained_fraction(table, targets, weights, CFG) == pytest.approx(0.75)


def test_unjudgeable_candidate_returns_nan_so_the_caller_retains_it():
    assert np.isnan(slate.explained_fraction(None, np.array([100.0]), np.ones(1), CFG))


def test_threshold_is_selected_on_calibration_and_only_one_is_spent_on_report():
    """B: `decide_slate` must evaluate the frozen calibration threshold, not rescan."""
    import pandas as pd
    cal = pd.DataFrame([
        dict(key='a', novelty='C2', candidate=0, is_truth=1, explained=0.9, unfiltered=0),
        dict(key='b', novelty='C2', candidate=1, is_truth=1, explained=0.4, unfiltered=0)])
    curve = pd.DataFrame([dict(novelty='C2', threshold=t, retained=r)
                          for t, r in [(0.1, 0.9), (0.5, 0.5), (0.95, 0.1)]])
    cfg = dict(decision_class='C2', explain_thresholds=[0.1, 0.5, 0.95], max_recall_loss=0.05)
    selection = slate.select_threshold(cal, curve, cfg)
    # 0.5 drops molecule b (recall 0.5, outside the 5% bar); 0.1 keeps both and retains least
    # among the admissible settings, so it is the one frozen.
    assert selection['chosen']['threshold'] == 0.1
    assert [r['admissible'] for r in selection['scan']] == [True, False, False]


def test_no_admissible_calibration_threshold_is_inconclusive_not_a_report_rescan(tmp_path):
    import pandas as pd
    selection = dict(chosen=None, scan=[], decision_class='C2')
    curve = pd.DataFrame([dict(novelty='C2', threshold=0.1, retained=0.9)])
    scores = pd.DataFrame([dict(key='a', novelty='C2', candidate=0, is_truth=1,
                                explained=0.9, unfiltered=0)])
    cfg = dict(decision_class='C2', tier='Better', bootstrap_seed=1, bootstrap_draws=10,
               decision_min_per_class=1, max_recall_loss=0.05, max_retained=0.5,
               slate_ppm=10.0)
    results = slate.decide_slate(scores, curve, selection, cfg, tmp_path)
    assert results['verdict'] == 'INCONCLUSIVE'


def test_ssl_transfer_is_an_allow_list_of_what_the_pretext_stepped_on():
    """A3: `meta`/`attn` were never trained by the pretext and must not transfer."""
    import inspect
    source = inspect.getsource(__import__('casmi.masked_peak', fromlist=['x']).train_arms)
    assert "startswith(('inp.', 'body.'))" in source
    assert 'bit.' not in source.split('state =')[1].split('\n')[0]


def test_only_mz_derived_columns_are_blanked():
    """A2: sqrt intensity stays visible, or every masked token in a spectrum is identical."""
    from casmi import masked_peak as mp
    assert mp.FEATURE_SQRT_INTENSITY not in mp.MZ_DERIVED_COLUMNS
    assert len(mp.MZ_DERIVED_COLUMNS) == 16
    assert set(mp.MZ_DERIVED_COLUMNS) | {mp.FEATURE_SQRT_INTENSITY} == set(range(17))


def test_tie_fraction_counts_masked_peaks_that_share_an_intensity():
    from casmi import masked_peak as mp
    feats = np.zeros((1, 4, 17), dtype=np.float32)
    feats[0, :, mp.FEATURE_SQRT_INTENSITY] = [0.5, 0.5, 0.25, 0.125]
    hidden = np.array([[True, True, True, False]])
    assert mp.tie_fraction(feats, hidden) == pytest.approx(2 / 3)
    assert np.isnan(mp.tie_fraction(feats, np.zeros((1, 4), dtype=bool)))


def test_best_tier_overrides_are_applied_and_recorded():
    """C: Better and Best were identical, so a 'Best uses more' header was unexecutable."""
    from casmi import experiment_validation as ev
    base = dict(fold_ids=(0, 1, 2, 3, 4), report_fold=3, calibration_fold=4,
                smoke_train_keys=10, smoke_report_per_class=5, report_per_class=40,
                ssl_max_spectra=200000, best_overrides={'ssl_max_spectra': 600000})
    better = ev.configure(dict(base, tier='Better'))
    best = ev.configure(dict(base, tier='Best'))
    assert better['ssl_max_spectra'] == 200000 and better['applied_best_overrides'] == {}
    assert best['ssl_max_spectra'] == 600000
    assert best['applied_best_overrides'] == {'ssl_max_spectra': 600000}


def test_best_overrides_cannot_introduce_a_key_no_config_declares():
    from casmi import experiment_validation as ev
    cfg = dict(fold_ids=(0, 1, 2, 3, 4), report_fold=3, calibration_fold=4, tier='Best',
               smoke_train_keys=10, smoke_report_per_class=5, report_per_class=40,
               best_overrides={'typo_key': 1})
    with pytest.raises(ValueError, match='best_overrides'):
        ev.configure(cfg)
