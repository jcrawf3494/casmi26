"""exp_055 (`casmi.external_spectra`): the §5.4 provenance gate, the leak guard and the census.

Imports only numpy/pandas through the module under test, so these run in a container without
rdkit or torch.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import external_spectra as es


CFG = dict(tier='Better', added_structures_bar=5000)
COLS = ['source', 'library', 'origin', 'dataset', 'collection', 'ingest_lib']


# ---- provenance (rules.md §5.4) ---------------------------------------------------------------

@pytest.mark.parametrize('label', ['NIST20', 'nist', 'nist_hybrid', 'METLIN', 'Thermo mzCloud',
                                   'Bruker library', 'SciEx', 'Wiley'])
def test_classify_source_rejects_every_banned_family(label):
    assert es.classify_source(label) == 'prohibited'


def test_classify_source_lets_the_grandfathered_set_through_despite_holding_nist():
    assert es.classify_source('GNPS-NIST14-MATCHES') == 'grandfathered'
    assert es.classify_source('gnps-nist14-matches') == 'grandfathered'


@pytest.mark.parametrize('label', ['GNPS', 'MassBank', 'MoNA', 'pluskal_ms2', 'HMDB'])
def test_classify_source_permits_the_open_libraries(label):
    assert es.classify_source(label) == 'permitted'


def test_classify_source_calls_an_empty_label_unknown_not_permitted():
    assert es.classify_source('') == 'unknown'
    assert es.classify_source('   ') == 'unknown'


def test_provenance_check_passes_a_clean_library():
    frame = pd.DataFrame({'source': ['GNPS', 'MassBank', 'GNPS-NIST14-MATCHES']})
    report = es.provenance_check(frame, COLS)
    assert report['verdict'] == 'PASS'
    assert report['column'] == 'source'
    assert es.assert_permitted(report) is report


def test_provenance_check_fails_and_names_the_prohibited_label():
    frame = pd.DataFrame({'source': ['GNPS'] * 10 + ['NIST20'] * 2})
    report = es.provenance_check(frame, COLS)
    assert report['verdict'] == 'FAIL'
    assert report['prohibited_labels'] == ['NIST20']
    assert report['counts']['prohibited'] == 2
    with pytest.raises(ValueError, match='§5.4'):
        es.assert_permitted(report)


def test_a_missing_provenance_column_is_unknown_and_stops_the_run():
    report = es.provenance_check(pd.DataFrame({'smiles': ['CCO']}), COLS)
    assert report['verdict'] == 'UNKNOWN'
    assert report['column'] is None
    with pytest.raises(ValueError, match='provenance gate UNKNOWN'):
        es.assert_permitted(report)


def test_an_empty_source_label_is_unknown_and_also_stops_the_run():
    frame = pd.DataFrame({'source': ['GNPS', '']})
    report = es.provenance_check(frame, COLS)
    assert report['verdict'] == 'UNKNOWN'
    with pytest.raises(ValueError):
        es.assert_permitted(report)


def test_provenance_column_preference_follows_the_configured_order():
    frame = pd.DataFrame({'library': ['GNPS'], 'source': ['MoNA']})
    assert es.provenance_check(frame, COLS)['column'] == 'source'
    assert es.provenance_check(frame, ['library', 'source'])['column'] == 'library'


# ---- schema ----------------------------------------------------------------------------------

def test_normalise_peaks_sorts_by_mz_and_scales_the_base_peak_to_one():
    mzs, ints = es.normalise_peaks([300.0, 100.0, 200.0], [1.0, 4.0, 2.0])
    assert mzs == [100.0, 200.0, 300.0]
    assert ints == [1.0, 0.5, 0.25]
    assert max(ints) == 1.0


def test_normalise_peaks_drops_nonpositive_and_nonfinite_points():
    mzs, ints = es.normalise_peaks([100.0, 150.0, float('nan'), 200.0], [2.0, 0.0, 1.0, 1.0])
    assert mzs == [100.0, 200.0] and ints == [1.0, 0.5]


@pytest.mark.parametrize('mzs,ints', [([], []), ([100.0], [0.0]), ([100.0, 200.0], [1.0])])
def test_normalise_peaks_returns_empty_for_unusable_spectra(mzs, ints):
    assert es.normalise_peaks(mzs, ints) == ([], [])


def test_harmonise_writes_the_train_schema_and_tags_the_library():
    raw = pd.DataFrame({'smiles': ['CCO', 'CCC'], 'mzs': [[100.0], [200.0, 100.0]],
                        'intensities': [[1.0], [1.0, 2.0]], 'collision_energy': [20.0, None]})
    out = es.harmonise(raw, {'normalized_smiles': 'smiles', 'ms2_mzs': 'mzs',
                             'ms2_normalized_intensities': 'intensities',
                             'collision_energy_ev': 'collision_energy'}, 'massspecgym')
    assert list(out.columns) == list(es.TRAIN_COLUMNS)
    assert (out.ingest_lib == 'massspecgym').all()
    assert out.num_peaks.tolist() == [1, 2]
    assert out.collision_energy_ev.tolist() == [[20.0], []]   # always a list, per docs/DATA.md
    assert out.ms2_mzs.iloc[1] == [100.0, 200.0]              # sorted even when the source isn't
    assert out.molecular_formula.isna().all()                 # unmapped column: None, not guessed


def test_harmonise_drops_rows_whose_spectrum_is_unusable():
    raw = pd.DataFrame({'smiles': ['CCO', 'CCC'], 'mzs': [[100.0], []], 'intensities': [[1.0], []]})
    out = es.harmonise(raw, {'normalized_smiles': 'smiles', 'ms2_mzs': 'mzs',
                             'ms2_normalized_intensities': 'intensities'}, 'lib')
    assert len(out) == 1 and out.normalized_smiles.tolist() == ['CCO']


# ---- leak guard ------------------------------------------------------------------------------

def test_drop_blocked_removes_report_identities_and_counts_them():
    frame = pd.DataFrame({'canonical_key': ['A', 'A', 'B', 'C'], 'x': [1, 2, 3, 4]})
    kept, report = es.drop_blocked(frame, {'A', 'C'})
    assert kept.canonical_key.tolist() == ['B']
    assert report == dict(rows_removed=3, structures_removed=2, blocked_keys_supplied=2,
                          rows_kept=1)


def test_drop_blocked_reports_a_zero_rather_than_staying_silent():
    frame = pd.DataFrame({'canonical_key': ['A', 'B']})
    kept, report = es.drop_blocked(frame, set())
    assert len(kept) == 2
    assert report['rows_removed'] == 0 and report['structures_removed'] == 0


# ---- census ----------------------------------------------------------------------------------

def test_overlap_census_counts_what_the_library_adds_not_what_it_contains():
    census = es.overlap_census({'A', 'B', 'C', 'D'}, {'A', 'B', 'Z'})
    assert census['library_structures'] == 4
    assert census['shared_structures'] == 2
    assert census['added_structures'] == 2
    assert census['added_share'] == pytest.approx(0.5)


def test_overlap_census_is_empty_safe():
    assert es.overlap_census(set(), {'A'})['added_share'] is None


def test_spectra_per_structure_counts_only_the_added_keys():
    frame = pd.DataFrame({'canonical_key': ['A', 'A', 'A', 'B', 'Z']})
    supply = es.spectra_per_structure(frame, {'A', 'B'})
    assert supply['added_structures'] == 2
    assert supply['added_spectra'] == 4            # Z is already in train, so it is not counted
    assert supply['singletons'] == 1


# ---- the decision ----------------------------------------------------------------------------

def test_decide_supports_a_library_that_clears_the_added_structures_bar():
    census = es.overlap_census(set(range(20000)), set(range(5000)))
    out = es.decide(census, dict(added_spectra=60000), CFG)
    assert out['verdict'] == 'SUPPORTED'
    assert out['added_structures'] == 15000


def test_decide_rejects_a_library_that_mostly_duplicates_train():
    census = es.overlap_census(set(range(10000)), set(range(9000)))
    out = es.decide(census, dict(added_spectra=4000), CFG)
    assert out['verdict'] == 'REJECTED'
    assert out['added_structures'] == 1000


def test_decide_is_inconclusive_on_a_smoke_tier_however_large_the_count():
    census = es.overlap_census(set(range(50000)), set())
    out = es.decide(census, dict(added_spectra=1), dict(CFG, tier='Good'))
    assert out['verdict'] == 'INCONCLUSIVE'


def test_decide_states_that_it_is_counts_only():
    out = es.decide(es.overlap_census({'A'}, set()), dict(added_spectra=1), CFG)
    assert 'Counts only' in out['scope']
    assert 'not that the score will move' in out['scope']


# ---- §0.9 ------------------------------------------------------------------------------------

def test_module_adds_no_hashing():
    import inspect
    source = inspect.getsource(es)
    for banned in ('hashlib', 'sha256', 'md5', 'hexdigest', 'crc32'):
        assert banned not in source, f'{banned} in external_spectra (rules.md §0.9)'


# ---- documented certification (rules.md §5.4) -------------------------------------------------

CERT = dict(sources=['MoNA', 'MassBank', 'GNPS', 'MSnLib'],
            publication='MassSpecGym, NeurIPS 2024 (arXiv:2410.23326), data collection section',
            read_on='2026-11-03', ruling='742991',
            statement='spectra collected from the largest publicly available spectral libraries '
                      'MoNA, MassBank and GNPS, plus the authors in-house MSnLib; NIST is named '
                      'only in related work as for-purchase and unavailable for machine learning')


def _unknown():
    return es.provenance_check(pd.DataFrame({'identifier': ['MassSpecGymID0000001']}), COLS)


def test_documentation_certifies_an_unknown_verdict_and_records_the_whole_basis():
    report = es.assert_permitted(_unknown(), CERT)
    assert report['verdict'] == 'PASS-BY-DOCUMENTATION'
    assert report['certified_sources'] == CERT['sources']
    assert report['certification']['ruling'] == '742991'
    assert '2410.23326' in report['reason'] and '742991' in report['reason']
    assert 'not a per-row check' in report['scope']


def test_documentation_cannot_rescue_a_fail_because_the_data_itself_named_a_banned_source():
    report = es.provenance_check(pd.DataFrame({'source': ['GNPS', 'NIST20']}), COLS)
    assert report['verdict'] == 'FAIL'
    with pytest.raises(ValueError, match='not a documentation question'):
        es.assert_permitted(report, CERT)


@pytest.mark.parametrize('field', es.CERTIFICATION_FIELDS)
def test_an_incomplete_certification_is_refused_field_by_field(field):
    with pytest.raises(ValueError, match='incomplete'):
        es.assert_permitted(_unknown(), {**CERT, field: ''})


def test_a_documented_composition_naming_nist_is_refused_like_a_source_column_would_be():
    with pytest.raises(ValueError, match='prohibited sources'):
        es.assert_permitted(_unknown(), {**CERT, 'sources': ['GNPS', 'NIST20']})


def test_a_documented_composition_with_an_unnameable_source_is_refused():
    with pytest.raises(ValueError, match='unreadable sources'):
        es.assert_permitted(_unknown(), {**CERT, 'sources': ['GNPS', '  ']})


def test_the_grandfathered_set_still_passes_inside_a_documented_composition():
    report = es.assert_permitted(_unknown(), {**CERT, 'sources': ['GNPS', 'GNPS-NIST14-MATCHES']})
    assert report['certified_kinds']['GNPS-NIST14-MATCHES'] == 'grandfathered'


def test_no_certification_keeps_the_strict_gate():
    with pytest.raises(ValueError, match='provenance gate UNKNOWN'):
        es.assert_permitted(_unknown())
    with pytest.raises(ValueError, match='provenance gate UNKNOWN'):
        es.assert_permitted(_unknown(), None)


def test_a_passing_data_check_is_returned_untouched_even_with_a_certification_present():
    report = es.provenance_check(pd.DataFrame({'source': ['GNPS', 'MassBank']}), COLS)
    assert es.assert_permitted(report, CERT)['verdict'] == 'PASS'


# ---- polarity read off the adduct (the v1.5 schema ships no ionmode column) ---------------------

@pytest.mark.parametrize('adduct,expected', [
    ('[M+H]+', 'positive'), ('[M+Na]+', 'positive'), ('[M+K]+', 'positive'),
    ('[M+NH4]+', 'positive'), ('[M+2H]2+', 'positive'), ('[M]+', 'positive'),
    ('[M-H]-', 'negative'), ('[M+Cl]-', 'negative'), ('[M-2H]2-', 'negative'),
    ('  [M+H]+  ', 'positive'),
])
def test_polarity_comes_off_the_charge_token_for_every_adduct_we_index(adduct, expected):
    assert es.ionization_mode_from_adduct(adduct) == expected


@pytest.mark.parametrize('adduct', ['[M+H]', 'M+H', 'M-H', '', '   ', None, float('nan'),
                                    'unknown', '[M+H]+-'])
def test_an_adduct_without_a_lone_trailing_sign_resolves_to_none_rather_than_a_guess(adduct):
    assert es.ionization_mode_from_adduct(adduct) is None


def test_an_internal_plus_is_an_addition_and_never_read_as_a_charge():
    # 'M+H' holds a '+', but not as a charge token; defaulting it to positive is the bug this
    # guards. layer_a compares modes by exact equality, so a wrong mode is a silent mismatch.
    assert es.ionization_mode_from_adduct('M+H') is None
    assert es.ionization_mode_from_adduct('[M+H]') is None


def test_add_ionization_mode_fills_the_column_and_counts_what_it_could_not_resolve():
    frame = pd.DataFrame({'adduct': ['[M+H]+', '[M+Na]+', '[M-H]-', '[M+H]', 'junk']})
    out, report = es.add_ionization_mode(frame, 'adduct')
    assert list(out['ionization_mode']) == ['positive', 'positive', 'negative', None, None]
    assert report['resolved'] == 3 and report['unresolved'] == 2
    assert report['by_mode'] == {'positive': 2, 'negative': 1, 'unresolved': 2}
    assert report['derived_from'] == 'adduct' and report['column'] == 'ionization_mode'
    assert report['distinct_unresolved_adducts'] == 2
    assert report['unresolved_adducts'] == ['[M+H]', 'junk']


def test_add_ionization_mode_leaves_the_caller_s_frame_alone():
    frame = pd.DataFrame({'adduct': ['[M+H]+']})
    out, _ = es.add_ionization_mode(frame, 'adduct')
    assert 'ionization_mode' not in frame.columns
    assert out is not frame


def test_the_derived_column_name_is_the_caller_s_to_choose():
    frame = pd.DataFrame({'adduct': ['[M-H]-']})
    out, report = es.add_ionization_mode(frame, 'adduct', column='polarity')
    assert list(out['polarity']) == ['negative'] and report['column'] == 'polarity'


def test_the_derived_values_are_exactly_the_strings_layer_a_matches_on():
    # layer_a does `self.mode[sel] == mode`, so these strings have to be the train convention
    # ('positive'/'negative', lowercase) or every ingested row drops out of every match.
    frame = pd.DataFrame({'adduct': ['[M+H]+', '[M-H]-']})
    out, _ = es.add_ionization_mode(frame, 'adduct')
    assert set(out['ionization_mode']) == {'positive', 'negative'}


def test_a_derived_mode_survives_harmonise_into_the_train_schema():
    frame = pd.DataFrame({'adduct': ['[M+H]+', '[M-H]-'], 'smiles': ['CCO', 'CCO'],
                          'mzs': [[10.0, 20.0], [10.0]], 'ints': [[1.0, 0.5], [1.0]]})
    frame, _ = es.add_ionization_mode(frame, 'adduct')
    out = es.harmonise(frame, {'ms2_mzs': 'mzs', 'ms2_normalized_intensities': 'ints',
                               'normalized_smiles': 'smiles', 'adduct': 'adduct',
                               'ionization_mode': 'ionization_mode'}, 'massspecgym')
    assert list(out['ionization_mode']) == ['positive', 'negative']
    assert set(out['ingest_lib']) == {'massspecgym'}


# ---- peak lists arrive as delimited strings in a TSV -------------------------------------------

def test_a_comma_separated_string_is_parsed_as_numbers_not_characters():
    assert es.parse_peak_list('91.0542,125.0233,154.0499') == [91.0542, 125.0233, 154.0499]


@pytest.mark.parametrize('shipped', ['10.0,20.0', '10.0, 20.0', '10.0;20.0', '10.0 20.0',
                                     '[10.0,20.0]', ' 10.0,20.0 '])
def test_the_delimiters_a_library_might_use_all_parse_the_same(shipped):
    assert es.parse_peak_list(shipped) == [10.0, 20.0]


@pytest.mark.parametrize('empty', [None, '', '   ', '[]', float('nan')])
def test_nothing_shipped_parses_to_no_peaks(empty):
    assert es.parse_peak_list(empty) == []


def test_a_sequence_is_passed_through_untouched():
    assert es.parse_peak_list([10.0, 20.0]) == [10.0, 20.0]
    assert es.parse_peak_list(np.array([10.0, 20.0])) == [10.0, 20.0]


def test_a_single_number_becomes_a_one_peak_spectrum():
    assert es.parse_peak_list(10.0) == [10.0]


def test_an_unreadable_token_is_skipped_rather_than_failing_the_whole_ingest():
    assert es.parse_peak_list('10.0,junk,20.0') == [10.0, 20.0]


def test_a_string_spectrum_normalises_exactly_as_the_list_form_does():
    # The bug this guards: list('10.0,20.0') yields characters, so the spectrum read as nonsense
    # instead of raising, and 231k rows would have trained on it.
    assert es.normalise_peaks('10.0,20.0', '0.5,1.0') == es.normalise_peaks([10.0, 20.0], [0.5, 1.0])
    assert es.normalise_peaks('20.0,10.0', '1.0,0.5') == ([10.0, 20.0], [0.5, 1.0])


def test_harmonise_reads_the_string_peak_columns_a_tsv_actually_ships():
    frame = pd.DataFrame({'adduct': ['[M+H]+'], 'smiles': ['CCO'],
                          'mzs': ['91.0542,125.0233'], 'ints': ['0.25,1.0']})
    out = es.harmonise(frame, {'ms2_mzs': 'mzs', 'ms2_normalized_intensities': 'ints',
                               'normalized_smiles': 'smiles', 'adduct': 'adduct'}, 'massspecgym')
    assert len(out) == 1
    assert out.ms2_mzs.iloc[0] == [91.0542, 125.0233]
    assert out.ms2_normalized_intensities.iloc[0] == [0.25, 1.0]
    assert out.num_peaks.iloc[0] == 2
