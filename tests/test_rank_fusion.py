"""exp_057 / exp_058 (`casmi.rank_fusion`): leader-locked RRF and gated same-formula swaps."""
import math
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import fusion_gate as fg
from casmi import rank_fusion as rf
from casmi import ranker_prod as rp


SETTING = dict(fusion_tau=0.7, offset=3.0, conf_ranker_top=0.0, conf_ranker_mid=0.75,
               unc_layer_a_top=0.0, unc_layer_a_mid=0.25)


# ---- RRF -------------------------------------------------------------------------------------

def test_ranks_of_keeps_the_first_position():
    assert rf.ranks_of(['a', 'b', 'a', 'c']) == {'a': 1, 'b': 2, 'c': 4}


def test_rrf_scores_sum_channels_and_skip_zero_weights():
    ranks = {'x': {'a': 1, 'b': 2}, 'y': {'b': 1}}
    s = rf.rrf_scores(ranks, {'x': 1.0, 'y': 0.5}, offset=3.0)
    assert s['a'] == pytest.approx(1 / 4)
    assert s['b'] == pytest.approx(1 / 5 + 0.5 / 4)
    assert rf.rrf_scores(ranks, {'x': 0.0, 'y': 0.0}, 3.0) == {'a': 0.0, 'b': 0.0}


def test_zero_rank1_weight_locks_the_anchor_channels_leader():
    lists = {'layer_a': ['A1', 'A2', 'A3'], 'ranker': ['A3', 'A2', 'R1']}
    out = rf.rrf_order(lists, {'layer_a': 1.0, 'ranker': 0.0},
                       {'layer_a': 1.0, 'ranker': 1.0}, offset=3.0, n=25)
    assert out[0] == 'A1'                         # rank 1 is Layer A's, whatever the ranker says
    assert set(out) == {'A1', 'A2', 'A3', 'R1'}   # a re-ordering of the union, nothing invented
    assert out[1] in ('A2', 'A3')                 # both channels list them, so they lead the tail


def test_tail_weight_lets_the_ranker_sort_ranks_2_onwards():
    lists = {'layer_a': ['L', 'a', 'b', 'c'], 'ranker': ['c', 'b', 'a']}
    soft = rf.rrf_order(lists, {'layer_a': 1, 'ranker': 0}, {'layer_a': 1, 'ranker': 0.01}, 3.0)
    hard = rf.rrf_order(lists, {'layer_a': 1, 'ranker': 0}, {'layer_a': 1, 'ranker': 5.0}, 3.0)
    assert soft == ['L', 'a', 'b', 'c']
    assert hard[0] == 'L' and hard[1:] == ['c', 'b', 'a']


def test_all_zero_rank1_weights_fall_back_to_the_tail_weights():
    lists = {'layer_a': ['A'], 'ranker': ['R', 'A']}
    out = rf.rrf_order(lists, {'layer_a': 0.0, 'ranker': 0.0}, {'layer_a': 1.0, 'ranker': 1.0})
    assert out[0] == 'A'                          # listed by both, so it wins on the tail weights


def test_rrf_order_is_deterministic_on_ties_and_truncates():
    lists = {'layer_a': ['b', 'a'], 'ranker': ['a', 'b']}
    w = {'layer_a': 1.0, 'ranker': 1.0}
    # equal scores and equal best rank: the first-named channel's order breaks the tie
    assert rf.rrf_order(lists, w, w) == rf.rrf_order(lists, w, w) == ['b', 'a']
    assert rf.rrf_order({'layer_a': list('abcdef'), 'ranker': []}, w, w, n=3) == ['a', 'b', 'c']
    assert rf.rrf_order({'layer_a': [], 'ranker': []}, w, w) == []


def test_gate_switches_regime_and_none_top_is_not_confident():
    layer_a, ranker = ['A1', 'A2'], ['R1', 'R2']
    assert rf.gated_rrf(layer_a, 0.9, ranker, SETTING)[0] == 'A1'
    assert rf.gated_rrf(layer_a, 0.5, ranker, SETTING)[0] == 'R1'
    assert rf.gated_rrf(layer_a, None, ranker, SETTING)[0] == 'R1'
    assert not rf.is_confident(float('nan'), 0.7)


def test_unconfident_zero_layer_a_weight_is_the_ranker_list_then_layer_a():
    s = dict(SETTING, unc_layer_a_mid=0.0)
    out = rf.gated_rrf(['A1', 'A2'], 0.1, ['R1', 'R2', 'R3'], s)
    assert out == ['R1', 'R2', 'R3', 'A1', 'A2']


def test_gate_order_is_the_champions_fuse_order():
    gate = dict(fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3)
    layer_a, ranker = [f'A{i}' for i in range(10)], [f'R{i}' for i in range(10)]
    for top in (0.9, 0.3):
        expect = fg.dedupe_keys(rp.fuse_order(layer_a, top, ranker, gate), 25)
        assert rf.gate_order(layer_a, top, ranker, gate) == expect


def test_rrf_grid_is_the_full_product_in_order():
    cfg = dict(rrf_tau_grid=[0.6, 0.7], rrf_offset_grid=[3], rrf_conf_ranker_top=[0, 0.25],
               rrf_conf_ranker_mid=[0.5], rrf_unc_layer_a_top=[0], rrf_unc_layer_a_mid=[0, 0.5])
    grid = rf.rrf_grid(cfg)
    assert len(grid) == 8
    assert set(grid[0]) == set(rf.RRF_FIELDS)
    assert grid[0] == dict(fusion_tau=0.6, offset=3.0, conf_ranker_top=0.0, conf_ranker_mid=0.5,
                           unc_layer_a_top=0.0, unc_layer_a_mid=0.0)


# ---- isomer swaps ----------------------------------------------------------------------------

class FakeEvidence:
    """Formulas and profiles from dicts, so the gate logic is tested without fragmenting."""

    def __init__(self, formulas, profiles):
        self.formulas, self.profiles = formulas, profiles
        self.cfg = dict(supported_adducts=('[M+H]+',))

    def formula(self, key):
        return self.formulas.get(key)

    def profile(self, query, key, spectra):
        return np.asarray(self.profiles[key], dtype=float)


SPECTRA = [SimpleNamespace(adduct='[M+H]+')] * 3
ISO = dict(mode='both', margin=0.1, votes=0.75, depth=6, lib_gate=0.87, min_spectra=3,
           swap_window=11, max_swaps=2)


def test_margin_votes():
    assert rf.margin_votes([0.5, 0.6, np.nan], [0.3, 0.7, 0.1]) == pytest.approx((0.05, 0.5))
    assert rf.margin_votes([np.nan], [0.2]) == (-math.inf, 0.0)


def test_adjacent_same_formula_swap_needs_margin_and_votes():
    ev = FakeEvidence({'L': 'F0', 'a': 'F1', 'b': 'F1', 'c': 'F2'},
                      {'L': [.1] * 3, 'a': [.2, .2, .2], 'b': [.5, .5, .5], 'c': [.9] * 3})
    out, diag = rf.isomer_overlay(['L', 'a', 'b', 'c'], 'q', SPECTRA, 0.95, {}, ev,
                                  dict(ISO, mode='swaps'))
    assert out == ['L', 'b', 'a', 'c'] and diag == dict(leader_moved=False, swaps=1)
    weak = dict(ISO, mode='swaps', margin=0.5)
    assert rf.isomer_overlay(['L', 'a', 'b'], 'q', SPECTRA, 0.95, {}, ev, weak)[0] == ['L', 'a', 'b']


def test_swaps_never_cross_formulas_or_touch_the_leader_or_leave_the_window():
    ev = FakeEvidence({'L': 'F1', 'a': 'F1', 'b': 'F2', 'x': 'F3', 'y': 'F3'},
                      {'L': [0] * 3, 'a': [.9] * 3, 'b': [0] * 3, 'x': [0] * 3, 'y': [.9] * 3})
    order = ['L', 'a', 'b', 'x', 'y']
    s = dict(ISO, mode='swaps', swap_window=4)                 # ranks 2..4 only
    assert rf.isomer_overlay(order, 'q', SPECTRA, 0.95, {}, ev, s)[0] == order


def test_leader_move_needs_low_library_match_enough_spectra_and_ranker_support():
    ev = FakeEvidence({'L': 'F1', 'a': 'F2', 'b': 'F1'},
                      {'L': [.1] * 3, 'a': [.9] * 3, 'b': [.6] * 3})
    order = ['L', 'a', 'b']
    support = {'b': 1, 'L': 5}
    s = dict(ISO, mode='leader')
    out, diag = rf.isomer_overlay(order, 'q', SPECTRA, 0.5, support, ev, s)
    assert out == ['b', 'L', 'a'] and diag['leader_moved']    # old leader drops to rank 2
    assert rf.isomer_overlay(order, 'q', SPECTRA, 0.95, support, ev, s)[0] == order   # library hit
    assert rf.isomer_overlay(order, 'q', SPECTRA[:2], 0.5, support, ev, s)[0] == order  # 2 spectra
    assert rf.isomer_overlay(order, 'q', SPECTRA, 0.5, {'b': 9, 'L': 5}, ev, s)[0] == order


def test_after_a_leader_move_swaps_leave_rank_2_alone():
    ev = FakeEvidence({'L': 'F1', 'b': 'F1', 'c': 'F1'},
                      {'L': [.1] * 3, 'b': [.6] * 3, 'c': [.95] * 3})
    out, diag = rf.isomer_overlay(['L', 'b', 'c'], 'q', SPECTRA, 0.5, {'b': 1, 'c': 2, 'L': 9},
                                  ev, ISO)
    assert out[0] == 'c' and out[1] == 'L' and diag['swaps'] == 0


def test_isomer_grid():
    cfg = dict(isomer_modes=['swaps', 'both'], isomer_margins=[0.05, 0.1], isomer_votes=0.75,
               isomer_depth=6, isomer_lib_gate=0.87, isomer_min_spectra=3, isomer_swap_window=11,
               isomer_max_swaps=2)
    grid = rf.isomer_grid(cfg)
    assert len(grid) == 4 and grid[0]['mode'] == 'swaps' and grid[1]['margin'] == 0.1


def test_explanation_profile_is_per_spectrum_and_nan_on_unsupported_adducts():
    cfg = dict(max_cuts=1, max_bonds=64, max_fragments=4096, hydrogen_transfer=2,
               fragment_da=0.02, fragment_ppm=20.0, score_peaks=30,
               supported_adducts=('[M+H]+', '[M-H]-'))
    from casmi import parallel_avenues as pa
    neutral = pa.fragment_masses('CCOC(=O)c1ccccc1', 1, 64, 4096, 2)
    hit = float(neutral[len(neutral) // 2] + pa.PROTON_MASS)
    rows = [SimpleNamespace(adduct='[M+H]+', ionization_mode='positive',
                            ms2_mzs=[hit, 999.0], ms2_normalized_intensities=[1.0, 1.0]),
            SimpleNamespace(adduct='[M+Na]+', ionization_mode='positive',
                            ms2_mzs=[hit], ms2_normalized_intensities=[1.0])]
    prof = rf.explanation_profile('CCOC(=O)c1ccccc1', rows, cfg)
    assert prof[0] == pytest.approx(0.5) and np.isnan(prof[1])
    mean = pa.fragment_explanation_score('CCOC(=O)c1ccccc1', rows, cfg)
    assert mean == pytest.approx(np.nanmean(prof))             # agrees with the averaged form


def test_fragment_evidence_caches_and_handles_unknown_smiles():
    calls = []
    cfg = dict(max_cuts=1, max_bonds=64, max_fragments=4096, hydrogen_transfer=2,
               fragment_da=0.02, fragment_ppm=20.0, score_peaks=30, supported_adducts=('[M+H]+',))

    def smiles_of(key):
        calls.append(key)
        return {'k': 'CCO'}.get(key)

    ev = rf.FragmentEvidence(cfg, smiles_of)
    assert ev.formula('k') == 'C2H6O' and ev.formula('k') == 'C2H6O'
    assert ev.formula('missing') is None
    assert np.isnan(ev.profile('q', 'missing', SPECTRA)).all()
    assert calls.count('k') == 1


# ---- evaluation ------------------------------------------------------------------------------

def test_rr_matrix_and_choose():
    records = [dict(answer='a', keys=['a', 'b']), dict(answer='b', keys=['a', 'b'])]
    rules = [lambda r: r['keys'], lambda r: r['keys'][::-1]]
    rr = rf.rr_matrix(records, rules)
    assert rr.tolist() == [[1.0, 0.5], [0.5, 1.0]]
    assert rf.choose([0.1, 0.3, 0.3]) == 1


def test_weighted_paired_gain_matches_the_weighting():
    new = np.array([1.0, 1.0, 0.5, 0.5])
    base = np.array([0.5, 0.5, 0.5, 0.0])
    scen = np.array(['in_library', 'in_library', 'not_in_library', 'not_in_library'])
    g = rf.weighted_paired_gain(new, base, scen, {'in_library': 0.16, 'not_in_library': 0.45},
                                draws=200)
    assert g['estimate'] == pytest.approx(0.16 * 0.5 + 0.45 * 0.25)
    assert g['n'] == {'in_library': 2, 'not_in_library': 2}
    assert g['ci95'][0] <= g['estimate'] <= g['ci95'][1]


def test_given_reach_drops_rows_neither_channel_reaches():
    out = rf.given_reach([1.0, 0.0, 0.5], [0.5, 0.0, 0.5], [True, False, True])
    assert out == dict(n=2, new=0.75, base=0.5, gain=0.25)
    assert rf.given_reach([0.0], [0.0], [False])['n'] == 0


def test_changed_top1():
    assert rf.changed_top1([['a'], ['b']], [['a'], ['c']]) == 0.5


def test_module_obeys_the_no_hashing_rule():
    text = pathlib.Path(rf.__file__).read_text(encoding='utf-8')
    for banned in ('hashlib', 'sha256', 'md5', 'hexdigest', 'file_digest'):
        assert banned not in text


# ---- exp_058's shipped order -----------------------------------------------------------------

def test_shipped_order_follows_the_settings_exactly():
    gate = dict(fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3)
    layer_a, ranker = [f'A{i}' for i in range(10)], [f'R{i}' for i in range(10)]
    as_gate, _ = rf.shipped_order(layer_a, 0.9, ranker, dict(fusion_rule='gate'), gate)
    assert as_gate == rf.gate_order(layer_a, 0.9, ranker, gate)
    as_rrf, _ = rf.shipped_order(layer_a, 0.9, ranker, dict(fusion_rule='rrf', rrf=SETTING), gate)
    assert as_rrf == rf.gated_rrf(layer_a, 0.9, ranker, SETTING)
    with pytest.raises(ValueError):
        rf.shipped_order(layer_a, 0.9, ranker, dict(fusion_rule='bogus'), gate)
    with pytest.raises(ValueError):
        rf.shipped_order(layer_a, 0.9, ranker, dict(fusion_rule='gate', isomer=ISO), gate)


def test_shipped_order_applies_the_overlay():
    ev = FakeEvidence({'A0': 'F0', 'A1': 'F1', 'A2': 'F1'},
                      {'A0': [0] * 3, 'A1': [.1] * 3, 'A2': [.9] * 3})
    out, diag = rf.shipped_order(['A0', 'A1', 'A2'], 0.95, [], dict(fusion_rule='gate',
                                 isomer=dict(ISO, mode='swaps')),
                                 dict(fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3),
                                 evidence=ev, query='q', spectra=SPECTRA)
    assert out == ['A0', 'A2', 'A1'] and diag['swaps'] == 1
