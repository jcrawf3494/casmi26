"""idea_099: the query-side diagnostic.

The property worth testing hardest is the one the whole module exists for — that direct
standardisation removes a difference that is only a difference in mix, and keeps one that is not.
A test that only checked the arithmetic would pass on a module that standardised to the wrong
thing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from casmi import query_profile as qp


def _frame(rows):
    return pd.DataFrame(rows)


def test_explode_libraries_counts_a_molecule_in_every_library_it_appears_in():
    out = qp.explode_libraries(_frame([
        dict(canonical_key='a', libraries='gnps;mona', hit=1),
        dict(canonical_key='b', libraries='gnps', hit=0)]))
    assert len(out) == 3
    assert sorted(out[out.canonical_key == 'a'].library) == ['gnps', 'mona']


def test_explode_libraries_drops_blanks_instead_of_making_them_a_stratum():
    out = qp.explode_libraries(_frame([
        dict(canonical_key='a', libraries=None, hit=1),
        dict(canonical_key='b', libraries='', hit=0),
        dict(canonical_key='c', libraries=';gnps;', hit=1)]))
    assert list(out.library) == ['gnps']


def test_reach_split_factorises_exactly():
    rows = [dict(library='x', hit=1, reachable=1) for _ in range(3)]
    rows += [dict(library='x', hit=0, reachable=1) for _ in range(3)]
    rows += [dict(library='x', hit=0, reachable=0) for _ in range(4)]
    table = qp.reach_split(_frame(rows), min_n=1, draws=50)
    row = table.iloc[0]
    assert row.hit_rate == pytest.approx(0.3)
    assert row.reachable_rate == pytest.approx(0.6)
    assert row.hit_given_reachable == pytest.approx(0.5)
    assert row.hit_rate == pytest.approx(row.reachable_rate * row.hit_given_reachable)


def test_hit_given_reachable_is_none_not_zero_when_nothing_was_reachable():
    """We cannot say how well we rank what we never saw, and a 0 would say we rank it worst."""
    table = qp.reach_split(_frame([dict(library='x', hit=0, reachable=0)] * 5),
                           min_n=1, draws=20)
    assert table.iloc[0].hit_given_reachable is None
    assert table.iloc[0].hgr_ci95 is None


def test_reach_split_flags_a_stratum_too_thin_for_a_bar_rather_than_dropping_it():
    rows = [dict(library='thin', hit=1, reachable=1)] * 4
    rows += [dict(library='thick', hit=1, reachable=1)] * 40
    table = qp.reach_split(_frame(rows), min_n=30, draws=20).set_index('stratum')
    assert bool(table.loc['thin'].small) and not bool(table.loc['thick'].small)


def test_spread_verdict_names_the_pool_when_coverage_is_what_differs():
    rows = []
    for lib, reach in (('a', 0.9), ('b', 0.2)):
        for i in range(100):
            r = int(i < reach * 100)
            rows.append(dict(library=lib, reachable=r, hit=r * int(i % 2 == 0)))
    out = qp.spread_verdict(qp.reach_split(_frame(rows), draws=50))
    assert out['verdict'] == 'POOL'
    assert out['fold_reachable'] > out['fold_given_reachable']


def test_spread_verdict_names_the_query_when_ranking_given_reach_is_what_differs():
    rows = []
    for lib, given in (('a', 0.9), ('b', 0.1)):
        for i in range(100):
            rows.append(dict(library=lib, reachable=1, hit=int(i < given * 100)))
    out = qp.spread_verdict(qp.reach_split(_frame(rows), draws=50))
    assert out['verdict'] == 'QUERY'


def test_spread_verdict_is_undecided_on_one_stratum_rather_than_guessing():
    rows = [dict(library='only', reachable=1, hit=1)] * 50
    assert qp.spread_verdict(qp.reach_split(_frame(rows), draws=20))['verdict'] == 'UNDECIDED'


# --- the point of the module -------------------------------------------------

def _confounded():
    """Two classes with IDENTICAL behaviour in every library, but different library mixes.

    Within `good` both classes hit 80%; within `bad` both hit 20%. `C1` sits mostly in `good` and
    `C3` mostly in `bad`, so the crude means differ by a lot and the truth is that nothing does.
    """
    rows = []
    for cls, n_good, n_bad in (('C1', 90, 10), ('C3', 10, 90)):
        for lib, n, rate in (('good', n_good, 0.8), ('bad', n_bad, 0.2)):
            for i in range(n):
                rows.append(dict(novelty=cls, library=lib, hit=int(i < rate * n)))
    return _frame(rows)


def test_standardisation_erases_a_gap_that_is_only_a_difference_in_mix():
    frame = _confounded()
    table = qp.standardise(frame, 'novelty', 'hit').set_index('group')
    crude = table.loc['C1'].crude - table.loc['C3'].crude
    standardised = table.loc['C1'].standardised - table.loc['C3'].standardised
    assert crude > 0.4, 'the fixture should look like a large effect before standardisation'
    assert abs(standardised) < 0.02, 'and like nothing after it'


def test_standardisation_keeps_a_gap_that_is_real_within_every_library():
    rows = []
    for cls, rate in (('C1', 0.8), ('C3', 0.3)):
        for lib in ('good', 'bad'):
            for i in range(100):
                rows.append(dict(novelty=cls, library=lib, hit=int(i < rate * 100)))
    table = qp.standardise(_frame(rows), 'novelty', 'hit').set_index('group')
    assert table.loc['C1'].standardised - table.loc['C3'].standardised == pytest.approx(0.5)


def test_standardise_reports_coverage_so_a_group_on_half_the_mix_cannot_pass_as_comparable():
    rows = [dict(novelty='C1', library='good', hit=1)] * 50
    rows += [dict(novelty='C1', library='bad', hit=0)] * 50
    rows += [dict(novelty='C3', library='good', hit=1)] * 50
    table = qp.standardise(_frame(rows), 'novelty', 'hit').set_index('group')
    assert table.loc['C1'].coverage == pytest.approx(1.0)
    assert table.loc['C3'].coverage < 0.7
    assert table.loc['C3'].n_strata == 1


def test_standardised_gap_interval_covers_zero_on_the_confounded_fixture():
    out = qp.standardised_gap(_confounded(), 'novelty', 'hit', 'C1', 'C3', draws=500)
    assert out['crude_gap'] > 0.4
    assert abs(out['standardised_gap']) < 0.05
    assert out['ci95'][0] < 0 < out['ci95'][1]


def test_standardised_gap_interval_excludes_zero_on_a_real_effect():
    rows = []
    for cls, rate in (('C1', 0.8), ('C3', 0.3)):
        for lib in ('good', 'bad'):
            for i in range(100):
                rows.append(dict(novelty=cls, library=lib, hit=int(i < rate * 100)))
    out = qp.standardised_gap(_frame(rows), 'novelty', 'hit', 'C1', 'C3', draws=500)
    assert out['ci95'][0] > 0


def test_standardised_gap_ignores_a_stratum_holding_only_one_of_the_two_groups():
    """A library only `C1` appears in says nothing about C1 versus C3 and must not be weighed."""
    rows = [dict(novelty='C1', library='shared', hit=1)] * 50
    rows += [dict(novelty='C3', library='shared', hit=1)] * 50
    rows += [dict(novelty='C1', library='solo', hit=0)] * 200
    out = qp.standardised_gap(_frame(rows), 'novelty', 'hit', 'C1', 'C3', draws=200)
    assert out['standardised_gap'] == pytest.approx(0.0, abs=1e-9)
    assert out['unpaired_gap'] is not None and out['unpaired_gap'] < -0.4


def test_novelty_verdict_calls_a_vanished_gap_confounded_and_says_why():
    gaps = [qp.standardised_gap(_confounded(), 'novelty', 'hit', 'C1', 'C3', draws=400)]
    out = qp.novelty_verdict(gaps, bar=0.02)
    assert out['verdict'] == 'NOVELTY-NOT-USABLE'
    assert out['confounded'] is True
    assert out['halved_by_standardisation'] == ['C1-C3']
    assert 'query quality' in out['note']


def test_novelty_verdict_calls_a_surviving_gap_real():
    rows = []
    for cls, rate in (('C1', 0.8), ('C3', 0.3)):
        for lib in ('good', 'bad'):
            for i in range(100):
                rows.append(dict(novelty=cls, library=lib, hit=int(i < rate * 100)))
    gaps = [qp.standardised_gap(_frame(rows), 'novelty', 'hit', 'C1', 'C3', draws=400)]
    assert qp.novelty_verdict(gaps, bar=0.02)['verdict'] == 'NOVELTY-REAL'


def test_a_gap_below_the_bar_does_not_count_as_real_however_tight_its_interval():
    rows = []
    for cls, rate in (('C1', 0.990), ('C3', 0.975)):
        for lib in ('good', 'bad'):
            for i in range(2000):
                rows.append(dict(novelty=cls, library=lib, hit=int(i < rate * 2000)))
    gaps = [qp.standardised_gap(_frame(rows), 'novelty', 'hit', 'C1', 'C3', draws=300)]
    out = qp.novelty_verdict(gaps, bar=0.02)
    assert out['verdict'] == 'NOVELTY-NOT-USABLE', 'significant is not worth acting on'
    assert out['significant_but_below_bar'] == ['C1-C3']


def test_a_small_gap_is_called_uninformative_and_NOT_confounded():
    """Standardisation did not destroy this gap; there was never a gap to destroy."""
    rows = []
    for cls, rate in (('C1', 0.505), ('C3', 0.50)):
        for lib in ('good', 'bad'):
            for i in range(400):
                rows.append(dict(novelty=cls, library=lib, hit=int(i < rate * 400)))
    gaps = [qp.standardised_gap(_frame(rows), 'novelty', 'hit', 'C1', 'C3', draws=300)]
    out = qp.novelty_verdict(gaps, bar=0.02)
    assert out['confounded'] is False
    assert out['halved_by_standardisation'] == []
    assert 'uninformative' in out['note']


# --- features ----------------------------------------------------------------

def _spectra(n, peaks=20, adduct='[M+H]+', mz=300.0, intensities=None, instrument='timsTOF'):
    return pd.DataFrame([dict(num_peaks=peaks, adduct=adduct, precursor_mz=mz,
                              instrument_type=instrument, collision_energy_ev=[20.0, 40.0],
                              ms2_normalized_intensities=(intensities
                                                          if intensities is not None
                                                          else [1.0, 1.0, 1.0, 1.0]))
                         for _ in range(n)])


CFG = dict(spectra_eval=8, adduct_shifts=None)


def test_query_features_describes_the_spectra_the_ranker_actually_saw():
    groups = {'a': _spectra(12)}
    cfg = dict(spectra_eval=3)
    out = qp.query_features(groups, ['a'], cfg)
    assert out.iloc[0].n_spectra == 3, 'spectra_eval caps what the ranker saw, so it caps this'


def test_base_peak_share_separates_a_dominant_peak_from_an_even_spectrum():
    even = qp.query_features({'a': _spectra(1, intensities=[1.0] * 4)}, ['a'], CFG)
    spike = qp.query_features({'a': _spectra(1, intensities=[97.0, 1.0, 1.0, 1.0])}, ['a'], CFG)
    assert even.iloc[0].base_peak_share == pytest.approx(0.25)
    assert spike.iloc[0].base_peak_share == pytest.approx(0.97)


def test_a_missing_column_gives_nan_not_zero():
    """A zero is a measurement; a missing column is not, and the two must not look alike."""
    bare = pd.DataFrame([dict(adduct='[M+H]+', precursor_mz=300.0)])
    out = qp.query_features({'a': bare}, ['a'], CFG).iloc[0]
    assert np.isnan(out.median_num_peaks)
    assert np.isnan(out.base_peak_share)
    assert np.isnan(out.timstof_share)
    assert out.n_spectra == 1


def test_timstof_share_reads_the_instrument_not_the_library():
    mixed = pd.concat([_spectra(1, instrument='timsTOF'), _spectra(1, instrument='Orbitrap')],
                      ignore_index=True)
    out = qp.query_features({'a': mixed}, ['a'], CFG)
    assert out.iloc[0].timstof_share == pytest.approx(0.5)


def test_feature_association_is_undecided_rather_than_wrong_on_too_few_molecules():
    frame = _frame([dict(library='x', hit=1, f=1.0)] * 10)
    assert qp.feature_association(frame, 'f', draws=20)['verdict'] == 'UNDECIDED'


def test_feature_association_is_undecided_when_the_feature_is_constant():
    frame = _frame([dict(library='x', hit=i % 2, f=5.0) for i in range(200)])
    out = qp.feature_association(frame, 'f', draws=20)
    assert out['verdict'] == 'UNDECIDED' and 'constant' in out['reason']


def test_feature_association_finds_a_within_library_effect():
    rows = []
    for lib in ('good', 'bad'):
        for i in range(200):
            high = i >= 100
            rows.append(dict(library=lib, f=float(i), hit=int(high and i % 10 < 8)))
    out = qp.feature_association(_frame(rows), 'f', draws=300)
    assert out['standardised_gap'] > 0.5 and out['ci95'][0] > 0


def test_rank_features_puts_the_surviving_effect_first_and_marks_the_confounded_one():
    assoc = [dict(feature='weak', n=100, crude_gap=0.01, standardised_gap=0.01,
                  ci95=[0.005, 0.015]),
             dict(feature='strong', n=100, crude_gap=0.30, standardised_gap=0.28,
                  ci95=[0.20, 0.36]),
             dict(feature='fake', n=100, crude_gap=0.40, standardised_gap=0.02,
                  ci95=[-0.05, 0.09])]
    table = qp.rank_features(assoc, bar=0.02)
    assert list(table.feature) == ['strong', 'fake', 'weak']
    assert bool(table.set_index('feature').loc['strong'].real)
    assert not bool(table.set_index('feature').loc['fake'].real)
    assert bool(table.set_index('feature').loc['fake'].confounded)
    assert not bool(table.set_index('feature').loc['weak'].real), 'below the bar is not real'


def test_extras_are_carried_descriptively_and_never_enter_the_factorisation():
    rows = [dict(library='x', hit=1, reachable=1, window=100),
            dict(library='x', hit=0, reachable=1, window=300)]
    table = qp.reach_split(_frame(rows), min_n=1, draws=20, extras=('window',))
    row = table.iloc[0]
    assert row.mean_window == pytest.approx(200.0)
    assert row.hit_rate == pytest.approx(row.reachable_rate * row.hit_given_reachable)


def test_an_extra_column_that_is_absent_is_none_rather_than_an_error():
    table = qp.reach_split(_frame([dict(library='x', hit=1, reachable=1)]),
                           min_n=1, draws=20, extras=('window',))
    assert table.iloc[0].mean_window is None


def test_spread_verdict_applies_its_own_size_floor_not_the_table_s():
    """The table may have been built with a different floor; the gate must not inherit it."""
    rows = []
    for lib, reach, n in (('big', 0.9, 100), ('tiny', 0.1, 10)):
        for i in range(n):
            r = int(i < reach * n)
            rows.append(dict(library=lib, reachable=r, hit=r))
    table = qp.reach_split(_frame(rows), min_n=1, draws=20)
    assert not table.small.any(), 'the table was built with no floor'
    assert qp.spread_verdict(table, min_n=30)['verdict'] == 'UNDECIDED'
    assert qp.spread_verdict(table, min_n=1)['verdict'] == 'POOL'


def test_n_spectra_available_counts_past_the_eval_cap():
    """exp_041 v1 measured only the capped count, which saturates and says nothing."""
    groups = {'a': _spectra(12)}
    cfg = dict(spectra_eval=3)
    out = qp.query_features(groups, ['a'], cfg).iloc[0]
    assert out.n_spectra == 3, 'what the ranker saw'
    assert out.n_spectra_available == 12, 'what the molecule has'


def test_a_feature_whose_column_is_absent_says_so_rather_than_just_undecided():
    frame = _frame([dict(library='x', hit=i % 2, f=np.nan) for i in range(200)])
    out = qp.feature_association(frame, 'f', draws=20)
    assert out['verdict'] == 'UNDECIDED'
    assert 'column is missing' in out['reason'], 'never measured is not the same as too few'
