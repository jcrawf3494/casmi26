"""exp_032 — analog propagation against the union pool, on the honest CV (2026-10-20)."""
import numpy as np
import pandas as pd
import pytest

from casmi import analog_pool as ap

FRAME = pd.DataFrame({'canonical_key': ['A', 'B', 'C', 'D'],
                      'smiles': ['CCO', 'CCN', 'CCC', 'CCCl'],
                      'mass': [44.0, 45.0, 46.0, 64.0],
                      'source': ['train', 'train', 'external', 'train']})
CFG = dict(gain_bar=0.020, decision_min_molecules=2, tier='Better')


def test_analog_frame_renames_to_the_columns_analog_uses():
    out = ap.analog_frame(FRAME)
    assert list(out.columns) == ['ckey', 'normalized_smiles', 'mass', 'source']
    assert out.ckey.tolist() == ['A', 'B', 'C', 'D']


def test_honest_frame_keeps_a_holdout_only_where_the_external_source_has_it():
    out = ap.honest_frame(FRAME, ['A', 'B'], ['A', 'Z'])
    assert out.canonical_key.tolist() == ['A', 'C', 'D']        # B is unreachable and gone
    assert out.set_index('canonical_key').loc['A', 'source'] == 'external'
    assert out.mass.is_monotonic_increasing


def test_honest_frame_matches_pool_cv_on_the_same_inputs():
    from casmi import pool_cv as pc
    packed = np.arange(len(FRAME), dtype=np.uint8).reshape(len(FRAME), 1)
    reference, _ = pc.restrict_pool(FRAME, packed, ['A', 'B'], ['A', 'Z'])
    out = ap.honest_frame(FRAME, ['A', 'B'], ['A', 'Z'])
    pd.testing.assert_frame_equal(out, reference)


def test_window_union_is_every_row_any_query_can_reach_once():
    masses = FRAME['mass'].to_numpy(dtype=float)
    ids = ap.window_union(masses, [44.0, 64.0], ppm=10.0)
    assert ids.tolist() == [0, 3]
    assert ap.window_union(masses, [44.0, 44.0], ppm=10.0).tolist() == [0]   # deduped
    assert ap.window_union(masses, [np.nan], ppm=10.0).tolist() == []


def test_library_representatives_refuses_to_keep_a_held_out_structure():
    train = pd.DataFrame({'ckey': ['A', 'A', 'B'], 'normalized_smiles': ['CCO', 'CCO', 'CCN'],
                          'molecular_formula': ['C2H6O', 'C2H6O', 'C2H7N'],
                          'precursor_mz': [45.0, 45.0, 46.1], 'adduct': ['[M+H]+'] * 3,
                          'instrument_type': ['timsTOF', 'QTOF', 'timsTOF'],
                          'num_peaks': [5, 9, 7]})
    cfg = dict(instrument='timsTOF', adduct_shifts={'[M+H]+': (1.007276, 1)})
    reps, mass, n_formula = ap.library_representatives(train, ['B'], cfg)
    assert reps.ckey.tolist() == ['A']                      # B held out, A keeps one spectrum
    assert reps.instrument_type.tolist() == ['timsTOF']     # instrument match wins over peak count
    assert len(mass) == 1 and n_formula == 1


def test_query_mass_is_the_median_over_usable_spectra():
    rows = [pd.Series(dict(precursor_mz=101.007276, adduct='[M+H]+')),
            pd.Series(dict(precursor_mz=103.007276, adduct='[M+H]+')),
            pd.Series(dict(precursor_mz=500.0, adduct='[M+Mystery]+'))]
    cfg = dict(adduct_shifts={'[M+H]+': (1.007276, 1)})
    assert ap.query_mass(rows, cfg) == pytest.approx(101.0)
    assert np.isnan(ap.query_mass(rows[2:], cfg))           # no usable adduct shift


def test_propagate_query_returns_empty_lists_without_a_query_mass():
    out = ap.propagate_query([], np.nan, None, None, None, None, None, None, None, None,
                             dict(candidate_ppm=10.0, n_rank=25, sim_power=3.0))
    assert out == dict(predicted=[], baseline=[], candidates=0, analogs=0, top_similarity=0.0)


def test_gain_interval_is_paired_and_positive_when_propagation_wins():
    rows = pd.DataFrame({'rr': [1.0, 0.5, 0.25], 'rr_mass': [0.2, 0.1, 0.0]})
    stats = ap.gain_interval(rows, seed=1, draws=200)
    assert stats['n'] == 3 and stats['estimate'] > 0 and stats['ci95'][0] > 0
    assert stats['mean_propagation'] > stats['mean_mass_only']
    assert ap.gain_interval(pd.DataFrame({'rr': [], 'rr_mass': []}))['estimate'] is None


def test_decide_channel_reads_the_gain_bar_and_the_decision_grade():
    honest = dict(n=200, honest_mrr=0.31, coverage=dict(rate=0.74))
    win = dict(n=200, estimate=0.10, ci95=[0.05, 0.15])
    flat = dict(n=200, estimate=0.00, ci95=[-0.01, 0.01])
    assert ap.decide_channel(honest, win, CFG)['verdict'] == 'SUPPORTED'
    assert ap.decide_channel(honest, flat, CFG)['verdict'] == 'REJECTED'
    assert ap.decide_channel(honest, win, dict(CFG, tier='Good'))['verdict'] == 'INCONCLUSIVE'
    assert ap.decide_channel(dict(honest, n=1), win, CFG)['verdict'] == 'INCONCLUSIVE'
    assert ap.decide_channel(honest, dict(win, ci95=None), CFG)['verdict'] == 'INCONCLUSIVE'


def test_runtime_projection_scales_by_spectra_not_molecules():
    out = ap.runtime_projection(seconds=400.0, n_queries=100, test_spectra=1500, spectra_per_query=4)
    assert out['seconds_per_query'] == pytest.approx(4.0)
    assert out['projected_hours'] == pytest.approx(4.0 * 375 / 3600)
    assert ap.runtime_projection(10.0, 0)['projected_hours'] is None


def test_deployment_library_keeps_every_structure_and_drops_empty_spectra():
    train = pd.DataFrame({'ckey': ['A', 'A', 'B', 'C'],
                          'normalized_smiles': ['CCO', 'CCO', 'CCN', 'CCC'],
                          'molecular_formula': ['C2H6O', 'C2H6O', 'C2H7N', 'C3H8'],
                          'precursor_mz': [47.049, 47.049, 46.065, 45.070],
                          'adduct': ['[M+H]+'] * 4,
                          'instrument_type': ['QTOF', 'timsTOF', 'timsTOF', 'timsTOF'],
                          'num_peaks': [3, 2, 2, 0],
                          'ms2_mzs': [[29.0, 31.0, 45.0], [29.0, 31.0], [30.0, 44.0], []],
                          'ms2_normalized_intensities': [[1.0, .5, .2], [1.0, .5], [1.0, .3], []]})
    cfg = dict(instrument='timsTOF', adduct_shifts={'[M+H]+': (1.007276, 1)}, fp_bits=256,
               fp_radius=2, screen_peaks=8, screen_bin_da=0.5, max_fragment_mz=100.)
    lib = ap.deployment_library(train, cfg)
    assert lib['reps'].ckey.tolist() == ['A', 'B']           # C has no peaks; nothing held out
    assert lib['reps'].instrument_type.tolist() == ['timsTOF', 'timsTOF']
    assert lib['index'].shape[0] == 2 and len(lib['rep_fp']) == 2 and lib['n_formula'] == 2
