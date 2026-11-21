"""exp_136–144 helpers (2026-11-21 aggressive ideas), without the judge, Kaggle or FRIGID themselves."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from casmi import slot1_checks as sc, router_board as rb, list_arms as la, frigid_plus as fpl, duel, delta_fp

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- exp_136 arithmetic

def test_demotion_losses_and_break_even():
    losses = sc.demotion_losses({1: .5, 2: .5})
    assert losses['L1'] == pytest.approx(.5 * .5 + .5 * (1 / 2 - 1 / 3))
    assert losses['L2'] == pytest.approx(.5 * (1 / 2 - 1 / 3))
    assert losses['implied_non_c3_mrr'] == pytest.approx(.75)
    # pi * g = (1 - pi) * L at break-even; slot 2 halves the gain.
    pi = sc.break_even(.24, .38)
    assert pi * .24 == pytest.approx((1 - pi) * .38)
    assert sc.break_even(.24, .015, .5) < .2 < pi
    assert sc.break_even(0., 0.) is None


def test_operating_points_restate_precision_at_the_hidden_base_rate():
    p = np.array([.9, .8, .7, .6, .5, .4, .3, .2])
    c3 = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool); hit = np.array([1, 0, 0, 0, 0, 0, 0, 0], bool)
    out = sc.operating_points(p, c3, hit, [40, 400], 400, .5)
    assert out[1]['share'] == pytest.approx(1.)
    first = out[0]
    assert first['share'] <= .1 + 1e-12 and (first['threshold'] is None or first['threshold'] >= .8)
    top = sc.operating_points(p, c3, hit, [200], 400, .5)[0]
    assert top['precision'] == pytest.approx(.5 * top['tpr'] / top['share'])
    assert top['g'] == pytest.approx(float(hit[c3 & (p >= top['threshold'])].mean()))


def test_window_and_proposer_features():
    f = sc.window_features([1., 5., 3.])
    assert f['top1'] == 5. and f['gap12'] == 2. and f['missing_window'] == 0.
    assert np.isnan(sc.window_features([])['top1'])
    pf = sc.proposer_features([6., 2.], [1., 3.], 5.)
    assert pf['mined_best_minus_top1'] == 1. and pf['mined_top_count'] == 3.
    assert sc.proposer_features([], [], 5.)['mined_log_count'] == 0.
    assert sc.tanimoto(sc.morgan4096('CCO'), sc.morgan4096('CCO')) == 1.
    assert sc.morgan4096('not a smiles') is None


# --------------------------------------------------------------------------- exp_137 promotion

def test_router_promote_and_select():
    lists = {'a': ['A1', 'A2', 'A3'], 'b': ['B1', 'B2']}
    one = rb.promote(lists, {'a': 'X'}, 1)
    assert one['a'] == ['X', 'A1', 'A2', 'A3'] and one['b'] == lists['b']
    two = rb.promote(lists, {'a': 'A3'}, 2)
    assert two['a'] == ['A1', 'A3', 'A2']
    frame = pd.DataFrame(dict(molecule_id=['a', 'b', 'c', 'd'], p=[.9, .95, np.nan, .5], has_proposal=[True, False, True, True]))
    assert rb.select(frame, 2).molecule_id.tolist() == ['a', 'd']


# --------------------------------------------------------------------------- exp_139/140 list arms

def test_distinct_answers_keep_the_shared_leader_where_the_margin_is_largest():
    lists = {'m1': ['CCO', 'CCN'], 'm2': ['OCC', 'CCC'], 'm3': ['c1ccccc1', 'CC']}
    assert list(la.collisions(lists).values()) == [['m1', 'm2']]
    out, swapped = la.distinct_lists(lists, {'m1': .2, 'm2': 3.})
    assert swapped == ['m1'] and out['m1'] == ['CCN', 'CCO'] and out['m2'] == lists['m2'] and out['m3'] == lists['m3']


def test_rrf_bag_keeps_the_leader_and_reorders_the_rest():
    final = ['CCO', 'CCN', 'CCC', 'CCCl']
    variants = [['CCCl', 'CCC', 'CCO'], ['CCCl', 'CCC']]
    out = la.rrf_bag(final, variants, 60, 1.)
    assert out[0] == 'CCO' and out[1] == 'CCCl' and set(out) == set(final)
    assert la.rrf_bag(final, [], 60, 2.) == final


def test_hedge_list_adds_alternative_metric_keys_after_unstable_candidates():
    cache = {'CCO': {'K_ALT': 'C(O)C'}}
    out, added = la.hedge_list(['CCO', 'CCN', 'CCC'], 1, 2, cache)
    assert out == ['CCO', 'C(O)C', 'CCN', 'CCC'] and added == 1
    deep, n = la.hedge_list(['CCO', 'CCO', 'CCN'], 0, 2, {})
    assert deep == ['CCO', 'CCN'] and n == 0


def test_variant_files_and_read_lists(tmp_path):
    (tmp_path / 'stage' / 'variants').mkdir(parents=True)
    pd.DataFrame(dict(molecule_id=['1'], smiles=['CCO;CCN'])).to_csv(tmp_path / 'stage' / 'variants' / 'submission_V1.csv', index=False)
    files = la.variant_files(tmp_path)
    assert list(files) == ['V1'] and la.read_lists(files['V1']) == {'1': ['CCO', 'CCN']}


# --------------------------------------------------------------------------- exp_138 margin override

def test_margin_ladder_override_is_wired_and_absent_by_default():
    text = (ROOT / 'src/casmi/mined_pilot.py').read_text()
    assert "cfg.get('delta_override') is not None" in text
    cfg129 = json.loads((ROOT / 'configs/exp_129.json').read_text())
    cfg138 = json.loads((ROOT / 'configs/exp_138.json').read_text())
    assert 'delta_override' not in cfg129 and cfg138['delta_override'] == 4.0 and cfg138['protect_leader'] is False


# --------------------------------------------------------------------------- exp_141 FRIGID arms

def cfg141(**kw):
    return dict(json.loads((ROOT / 'configs/exp_141.json').read_text()), **kw)


def test_frigid_arms_validate_and_gate_on_provenance():
    cfg = cfg141()
    assert fpl.arm_config(cfg, 'base')['encoder'] == 'adapted' and fpl.arm_config(cfg, 'base')['levels'] == [3]
    seeded = fpl.arm_config(cfg, 'refine_seeded')
    assert seeded['scaling']['B'] == 32 and seeded['seeds'] == 'relatives_mined'
    assert 'ICEBERG' in fpl.blocked(seeded) and 'canopus' in fpl.blocked(fpl.arm_config(cfg, 'canopus'))
    assert fpl.blocked(fpl.arm_config(dict(cfg, iceberg_cleared=True), 'refine')) is None
    assert fpl.blocked(fpl.arm_config(cfg, 'blend25')) is None
    bad = dict(cfg, arms={'x': dict(seeds='relatives')})
    with pytest.raises(ValueError):
        fpl.arm_config(bad, 'x')
    with pytest.raises(KeyError):
        fpl.arm_config(dict(cfg, arms={'x': dict(nope=1)}), 'x')
    assert fpl.arms_for_tier(cfg) == cfg['tier_arms']['Good']
    with pytest.raises(ValueError):
        fpl.arms_for_tier(dict(cfg, tier_arms={'Good': ['token']}))


def test_frigid_jobs_carry_blend_seed_and_override_extras():
    cfg = cfg141()
    frame = pd.DataFrame(dict(ms2_mzs=[np.array([50., 60.]), np.array([70.])], ms2_normalized_intensities=[np.array([1., .5]), np.array([1.])],
                              adduct=['[M+H]+', '[M-H]-'], instrument=['tof', 'tof'], precursor_mz=[100., 98.], collision_energy=[20., None]))
    bench = SimpleNamespace(frame=lambda mid: frame, formulas=lambda mid: [('C2H6O', 0.), ('C3H8', -1.)])
    answers = pd.DataFrame(dict(molecule_id=['m'], smiles=['CCO']))
    extras = dict(relative_bits={'m': [1, 2]}, override={}, relatives={'m': ['CCN']}, mined={'m': ['CCC', 'CCN']})
    jobs = fpl.arm_jobs(bench, answers, fpl.arm_config(cfg, 'refine_seeded_blend'), {'m'}, extras)
    assert len(jobs) == 1 and jobs[0]['formula'] == 'C2H6O' and jobs[0]['weight'] == 1.
    assert jobs[0]['relative_bits'] == [1, 2] and jobs[0]['seeds'] == ['CCN', 'CCC'] and len(jobs[0]['spectra']) == 1
    assert jobs[0]['spectra'][0]['collision_energy'] == 20. and jobs[0]['precursor_mz'] == 100.
    # The delta fingerprint arm skips molecules exp_142 did not cover.
    assert fpl.arm_jobs(bench, answers, fpl.arm_config(cfg, 'delta_fp'), {'m'}, extras) == []


def test_frigid_decide_needs_a_paired_recall_gain():
    cfg = cfg141(budget_seconds=1000)

    def arm(cal, lower, lost=0):
        return dict(projected_hidden_seconds=10., recall_vs_reference=dict(ci95=[lower, .1]),
                    promotion=dict(rule=dict(calibration_mrr25=cal, tau=.7, slot=1), report=dict(paired=dict(ci95=[.01, .1]), rank1_lost=lost)))
    assert fpl.decide({'base': arm(.5, 0.), 'token': arm(.6, .01)}, cfg) == ('IMPROVES_FRIGID', 'token')
    assert fpl.decide({'base': arm(.5, 0.), 'token': arm(.6, -.01)}, cfg)[0] == 'NO_ARM_BEATS_REFERENCE'
    assert fpl.decide({'base': arm(.7, 0.), 'token': arm(.6, .02)}, cfg) == ('NO_ARM_BEATS_REFERENCE', 'base')
    hits = fpl.paired_recall({'a', 'b'}, {'a'}, {'a', 'b', 'c'}, 42, 200)
    assert hits['delta'] == pytest.approx(1 / 3)


def test_driver_fingerprints_override_blend_and_ms_file(tmp_path):
    spec = importlib.util.spec_from_file_location('frigid_driver', ROOT / 'src/casmi/frigid_driver.py')
    drv = importlib.util.module_from_spec(spec); spec.loader.exec_module(drv)
    settings = dict(fp_bits=8, fp_threshold=.5, fp_blend=.5)
    binarize = lambda p, t: (np.asarray(p) > t).astype(np.float32)
    job = dict(fp_override=[1, 0, 0, 0, 0, 0, 0, .6], relative_bits=[1, 7])
    fps, used = drv._fingerprints(np, None, None, job, 'C2H6O', tmp_path, settings, 'cpu', binarize)
    # (1 - w) * override + w * relative: bit 0 -> .5 (off), bit 1 -> .5 (off), bit 7 -> .8 (on).
    assert used == 0 and fps[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
    assert drv._token_model({}) == {}
    path = drv._ms_file(dict(molecule_id='m1', formula='C2H6O', precursor_mz=47.05, spectra=[
        dict(ion='[M+H]+', mz=[29.0], inten=[1.], collision_energy=None), dict(ion='[M+H]+', mz=[31.0], inten=[.5], collision_energy=35.)]), tmp_path)
    text = path.read_text()
    assert '>parentmass 47.05' in text and '>collision 20' in text and '>collision 35.0' in text


# --------------------------------------------------------------------------- exp_142 delta fingerprint

def test_delta_fp_helpers():
    rel = pd.DataFrame(dict(candidate_key=['SELF', 'OTHER'], smiles=['CCO', 'CCN']))
    assert delta_fp.top_relative(rel, 'SELF').candidate_key == 'OTHER'
    assert delta_fp.top_relative(rel).candidate_key == 'SELF'
    assert delta_fp.top_relative(rel.iloc[:1], 'SELF') is None
    a = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], bool); b = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], bool)
    assert delta_fp.tanimoto_rows(a, b).tolist() == [.5, 0.]


def test_delta_model_starts_at_copy_the_relative():
    torch = pytest.importorskip('torch')
    model = delta_fp.Model(5, 16, 0., 2.)
    rel = torch.zeros(3, delta_fp.BITS); rel[:, :10] = 1
    p = torch.sigmoid(model(torch.randn(3, 5), rel))
    assert (p[:, :10] > .8).all() and (p[:, 10:] < .2).all()


# --------------------------------------------------------------------------- exp_143/144 duel

def test_fragment_explanation_matches_cleavage_ions():
    frags = duel.fragment_masses('CCO')
    assert len(frags) and np.all(np.diff(frags) > 0)
    cfg = dict(max_pairs=300, h_shifts=2, ppm=20., min_da=.005)
    ion = float(frags[0]) + duel.PROTON
    full = duel.explained('CCO', [(np.array([ion]), np.array([1.]))], True, cfg)
    none = duel.explained('CCO', [(np.array([500.]), np.array([1.]))], True, cfg)
    half = duel.explained('CCO', [(np.array([ion, 500.]), np.array([1., 1.]))], True, cfg)
    assert full == 1. and none == 0. and half == .5
    assert np.isnan(duel.explained('not a smiles', [(np.array([ion]), np.array([1.]))], True, cfg))


def test_pair_features_peaks_and_swap_table():
    f = duel.pair_features(dict(judge=3., rank=1, frag=.2), dict(judge=4., rank=3, frag=.5), 2)
    assert list(f) == duel.FEATURES and f['judge_b_minus_a'] == 1. and f['frag_b_minus_a'] == pytest.approx(.3)
    assert np.isnan(duel.pair_features(dict(judge=1., rank=1, frag=np.nan), dict(judge=0., rank=2, frag=.1), 1)['frag_b_minus_a'])
    x = np.zeros((2, 4, 4), np.float32); x[0, :2] = [[50., .5, 0, 1], [60., 1., 0, 1]]
    meta = np.zeros((2, 8), np.float32); meta[1, 3] = 1
    peaks, positive = duel.peaks_from(x, meta)
    assert positive and peaks[0][0].tolist() == [50., 60.] and peaks[0][1].tolist() == [.25, 1.] and len(peaks[1][0]) == 0
    frame = pd.DataFrame(dict(molecule_id=['a', 'b', 'c', 'd'], p=[.9, .8, .7, .4], gain=[.5, -.5, 0., .5]))
    table = duel.swap_table(frame, [1, 3], .5, 100)
    assert table[0] == dict(K=1, swapped=1, helped=1, hurt=0, mrr_delta=.005, precision=1.)
    assert table[1]['swapped'] == 3 and table[1]['mrr_delta'] == 0. and table[1]['precision'] == .5


# --------------------------------------------------------------------------- notebooks

@pytest.mark.parametrize('name', ['exp_136_class3-decision-checks', 'exp_137_router-board-read', 'exp_138_margin-ladder',
                                  'exp_139_list-arms-audit', 'exp_140_list-arms-submission', 'exp_141_frigid-done-properly',
                                  'exp_142_delta-fingerprint', 'exp_143_top-two-duel', 'exp_144_duel-board-read'])
def test_notebooks_are_thin_and_authored_by_j(name):
    nb = json.loads((ROOT / 'notebooks' / f'{name}.ipynb').read_text())
    header = ''.join(nb['cells'][0]['source'])
    assert '**Author:** J' in header and 'Claude' not in header
    exp = name[:7]
    cfg = json.loads((ROOT / 'configs' / f'{exp}.json').read_text())
    assert cfg['exp_id'] == exp and cfg['seed'] == 42
    code = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    assert 'hashlib' not in code and 'experiments.csv' not in code
    if cfg['runs_on'] == 'kaggle':
        assert 'Attach on Kaggle:** casmi26-code' in header and cfg['predicted_lb'] is not None
        assert 'urllib' not in code and 'kaggle datasets download' not in code
