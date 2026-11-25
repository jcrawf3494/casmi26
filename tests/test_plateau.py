"""exp_145–147 helpers (taxonomy prior, class 3 ranker, board wiring), without LOTUS, the judge or Kaggle."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import taxonomy_prior as tp, class3_ranker as cr, plateau_board as pb, external_pool as xp

ROOT = Path(__file__).resolve().parents[1]


def lotus_rows():
    """Five structures: A/B/C from Rutaceae (Citrus), D from Fabaceae, E from both families."""
    return pd.DataFrame(dict(
        key=['AAAAAAAAAAAAAA', 'AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'CCCCCCCCCCCCCC', 'DDDDDDDDDDDDDD', 'EEEEEEEEEEEEEE', 'EEEEEEEEEEEEEE'],
        family=['Rutaceae', 'Rutaceae', 'Rutaceae', 'Rutaceae', 'Fabaceae', 'Rutaceae', 'Fabaceae'],
        genus=['Citrus', 'Citrus', 'Citrus', 'Ruta', 'Glycine', 'Citrus', 'Glycine'],
        smiles=['C', 'C', 'CC', 'CCC', 'CCCC', 'CCCCC', 'CCCCC']))


# --------------------------------------------------------------------------- taxonomy prior

def test_find_columns_matches_the_lotus_header_and_names_what_is_missing():
    header = ['structure_wikidata', 'structure_inchikey', 'structure_smiles_2D', 'structure_smiles', 'organism_name',
              'organism_taxonomy_06family', 'organism_taxonomy_07tribe', 'organism_taxonomy_08genus', 'organism_taxonomy_09species']
    cols = tp.find_columns(header)
    assert cols == dict(inchikey='structure_inchikey', smiles='structure_smiles_2D', family='organism_taxonomy_06family',
                        genus='organism_taxonomy_08genus')
    with pytest.raises(ValueError, match='genus'):
        tp.find_columns(['structure_inchikey', 'organism_taxonomy_06family'])


def test_read_lotus_reduces_the_frozen_metadata(tmp_path):
    raw = pd.DataFrame(dict(structure_inchikey=['AAAAAAAAAAAAAA-XXXXXXXXXX-N', 'BBBBBBBBBBBBBB-YYYYYYYYYY-N', 'short'],
                            structure_smiles_2D=['C', 'CC', 'CCC'], organism_taxonomy_06family=['Rutaceae', '', 'Fabaceae'],
                            organism_taxonomy_08genus=['Citrus', 'Ruta', None]))
    path = tmp_path / 'lotus.csv.gz'; raw.to_csv(path, index=False, compression='gzip')
    frame, cols = tp.read_lotus(path, chunksize=2)
    assert cols['family'] == 'organism_taxonomy_06family'
    assert frame.key.tolist() == ['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB']  # the malformed key is dropped
    assert frame.family.tolist()[0] == 'Rutaceae' and frame.family.isna().tolist()[1]


def test_table_background_and_profile_terms():
    table = tp.build_table(lotus_rows())
    assert table.set_index('key').loc['EEEEEEEEEEEEEE', 'family'] == 'Fabaceae|Rutaceae'
    assert table.set_index('key').loc['AAAAAAAAAAAAAA', 'records'] == 2
    tax = tp.Taxonomy(table)
    # Background: A, B, C give Rutaceae 1 each, D gives Fabaceae 1, E splits 0.5 / 0.5.
    assert tax.background['family']['Rutaceae'] == pytest.approx(3.5 / 5)
    assert tax.has('DDDDDDDDDDDDDD') and not tax.has('ZZZZZZZZZZZZZZ')
    profile = tp.Profile(tax, ['DDDDDDDDDDDDDD'], smoothing=1.)
    p_b = 1.5 / 5
    expected = math.log((1 + 1. * p_b) / (1 + 1.) / p_b)
    assert profile.level_term('DDDDDDDDDDDDDD', 'family') == pytest.approx(expected)
    # A structure from the depleted family scores below zero; one not in LOTUS scores exactly zero.
    assert profile.level_term('AAAAAAAAAAAAAA', 'family') < 0 < profile.level_term('DDDDDDDDDDDDDD', 'family')
    assert profile.terms('ZZZZZZZZZZZZZZ') == (0., 0.)
    # E averages its two ratios, not the larger one.
    r_f = (1 + p_b) / 2 / p_b; r_r = (0 + 3.5 / 5) / 2 / (3.5 / 5)
    assert profile.level_term('EEEEEEEEEEEEEE', 'family') == pytest.approx(math.log((r_f + r_r) / 2))


def test_leave_one_out_equals_the_profile_built_without_that_structure():
    tax = tp.Taxonomy(tp.build_table(lotus_rows()))
    keys = ['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'DDDDDDDDDDDDDD', 'EEEEEEEEEEEEEE']
    full, without = tp.Profile(tax, keys, 2.), tp.Profile(tax, [k for k in keys if k != 'DDDDDDDDDDDDDD'], 2.)
    for cand in keys + ['CCCCCCCCCCCCCC']:
        assert full.terms(cand, exclude=('DDDDDDDDDDDDDD',)) == pytest.approx(without.terms(cand))
    both = tp.Profile(tax, keys[:2], 2.).add(tp.Profile(tax, keys[2:], 2.))
    assert both.n == full.n and both.size == 4
    assert both.terms('CCCCCCCCCCCCCC') == pytest.approx(full.terms('CCCCCCCCCCCCCC'))


def test_combine_floor_and_cap():
    assert tp.combine([1., -1.], [1., 0.], .5, False, 3.).tolist() == [1.5, 0.]
    assert tp.combine([1., -1.], [1., 0.], .5, True, 3.).tolist() == [1.5, -1.]
    assert tp.combine([10.], [0.], 0., True, 3.).tolist() == [3.]


def test_rerank_only_inside_depth_and_lambda_zero_is_the_identity():
    rank = np.arange(1, 8)
    t = np.array([0., 0., 0., 5., 0., 0., 9.])
    assert np.argsort(-tp.rerank_order(rank, t, 0., 5), kind='stable').tolist() == list(range(7))
    order = np.argsort(-tp.rerank_order(rank, t, .1, 5), kind='stable').tolist()
    assert order[0] == 3 and order[-1] == 6  # rank 4 moves up; rank 7 is outside depth and stays last
    lists = {'m': [('s1', 'K1'), ('s2', 'K2'), ('s3', 'K3')], 'n': [('x', 'X')]}
    out, moves = tp.apply_lists(lists, {'m': [(0., 0.), (0., 0.), (1., 0.)], 'n': [(0., 0.)]},
                                dict(lam=.2, depth=3, w_genus=0., signed=False, cap=3.))
    assert out['m'] == ['s3', 's1', 's2'] and out['n'] == ['x'] and moves == dict(changed=1, leaders_changed=1)


def test_mrr_table_counts_only_the_top_25():
    frame = pd.DataFrame(dict(molecule_id=['a'] * 3 + ['b'] * 2, candidate_key=['x', 'A', 'y', 'z', 'w']))
    rr = tp.mrr_table(frame, [3., 2., 1., 2., 1.], pd.Series({'a': 'A', 'b': 'B'}))
    assert rr.to_dict() == {'a': .5, 'b': 0.}


class FakePool:
    def __init__(self, keys, masses, formulas):
        self.frame = pd.DataFrame(dict(key=keys, mass=masses, formula=formulas))
        self.keys = list(keys); self.mass = np.asarray(masses, float); self.at = {k: i for i, k in enumerate(keys)}

    def window(self, mass, ppm):
        return np.flatnonzero(np.abs(self.mass - mass) <= mass * ppm * 1e-6)


def test_information_test_scores_truth_against_same_formula_decoys():
    tax = tp.Taxonomy(tp.build_table(lotus_rows()))
    pool = FakePool(['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'DDDDDDDDDDDDDD', 'QQQQQQQQQQQQQQ'], [100., 100., 100.0001, 300.],
                    ['C5', 'C5', 'C5', 'C9'])
    frame, summary, profile = tp.information_test(tax, ['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'CCCCCCCCCCCCCC'], pool, 10., 1., 0, 50)
    fam = frame[frame.score.eq('family')].set_index('key')
    # A's leave-one-out profile is B and C (Rutaceae): A ties B and beats D (Fabaceae).
    assert fam.loc['AAAAAAAAAAAAAA', 'decoys'] == 2 and fam.loc['AAAAAAAAAAAAAA', 'auc'] == pytest.approx(.75)
    assert set(summary) == {'family', 'family_genus', 'membership'}
    assert summary['membership']['auc'] == pytest.approx(.5)  # every candidate is in LOTUS here
    assert profile.size == 3


def test_grid_skips_duplicate_lambda_zero_settings():
    cfg = dict(lambda_grid=[0., .01], depth_grid=[5, 10], genus_grid=[0., 1.], signed_grid=[False, True])
    rows = list(tp.grid_rows(cfg))
    assert sum(r['lam'] == 0 for r in rows) == 1 and len(rows) == 1 + 8


def test_replay_picks_lambda_on_selection_roles_and_reads_report_once():
    tax = tp.Taxonomy(tp.build_table(lotus_rows()))
    mols, rows = [], []
    for i in range(12):
        mid = f'm{i:02d}'; role = 'report' if i >= 8 else 'train'
        # Rank 1 is a Fabaceae decoy, rank 2 the Rutaceae truth: a Rutaceae profile should swap them.
        rows += [dict(molecule_id=mid, candidate_key='DDDDDDDDDDDDDD', baseline_rank=1),
                 dict(molecule_id=mid, candidate_key=f'T{i:013d}', baseline_rank=2)]
        mols.append(dict(molecule_id=mid, answer_key=f'T{i:013d}', role=role, novelty_proxy='C2', source='gnps',
                         in_database=True, in_window=True))
    table = tp.build_table(lotus_rows())
    extra = pd.DataFrame(dict(key=[m['answer_key'] for m in mols], family='Rutaceae', genus='Citrus', records=1))
    tax = tp.Taxonomy(pd.concat([table, extra], ignore_index=True))
    frame, queries = pd.DataFrame(rows), pd.DataFrame(mols)
    profiles = dict(enveda=tp.Profile(tax, ['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'CCCCCCCCCCCCCC'], 2.))
    cfg = dict(arms=['enveda'], select_roles=['train'], smoothing=2., cap=3., lambda_grid=[0., .1], depth_grid=[5],
               genus_grid=[0.], signed_grid=[True], seed=0, bootstrap_draws=20)
    results, grid, tables = tp.replay(cfg, frame, queries, tax, profiles)
    r = results['enveda']
    assert r['chosen']['lam'] == .1 and r['metrics']['all']['mrr25'] == 1. and r['baseline']['all']['mrr25'] == .5
    assert r['leaders'] == dict(gained=4, lost=0) and r['verdict'] == 'SUPPORTED'
    assert set(tables['enveda'].molecule_id) == {f'm{i:02d}' for i in range(8, 12)}


def test_taxonomy_package_round_trip(tmp_path):
    table = tp.build_table(lotus_rows())
    table.assign(metric_key=None)[['key', 'metric_key', 'family', 'genus', 'records']].to_parquet(tmp_path / tp.TABLE, index=False)
    pd.DataFrame(dict(key=['DDDDDDDDDDDDDD'])).to_parquet(tmp_path / tp.ENVEDA_KEYS, index=False)
    (tmp_path / tp.MANIFEST).write_text(json.dumps(dict(complete=True, revision=tp.REVISION, smoothing=1.,
                                                        settings={'enveda': dict(lam=.01, depth=5, w_genus=0., signed=False, cap=3.)})))
    manifest, tax, profile = tp.load_package(tmp_path)
    assert profile.size == 1 and profile.terms('DDDDDDDDDDDDDD')[0] > 0
    assert tp.unpack(tmp_path, tmp_path) == tmp_path


def test_metric_keys_index_lotus_under_both_keys_without_touching_the_background():
    table = tp.build_table(lotus_rows())
    plain = tp.Taxonomy(table)
    # B's metric key is its own standard key's tautomer twin C; D's is a key LOTUS does not have
    keyed = tp.Taxonomy(table.assign(metric_key=[None, 'CCCCCCCCCCCCCC', 'CCCCCCCCCCCCCC', 'MMMMMMMMMMMMMM', 'short']))
    assert keyed.background == plain.background and keyed.aliases == 2
    assert keyed.names['family']['MMMMMMMMMMMMMM'] == plain.names['family']['DDDDDDDDDDDDDD']
    assert keyed.names['genus']['CCCCCCCCCCCCCC'] == ('Citrus', 'Ruta')  # union of B (Citrus) and C (Ruta)
    assert keyed.names['genus']['BBBBBBBBBBBBBB'] == ('Citrus',) and not keyed.has('short')
    profile = tp.Profile(keyed, ['AAAAAAAAAAAAAA'], 1.)
    assert profile.terms('MMMMMMMMMMMMMM') == profile.terms('DDDDDDDDDDDDDD')


def test_add_metric_keys_uses_the_metric_and_reports_agreement():
    table = pd.DataFrame(dict(key=['LFQSCWFLJHTTHZ', 'XXXXXXXXXXXXXX', 'YYYYYYYYYYYYYY'], smiles=['CCO', 'CCCO', 'not a smiles'],
                              family='F', genus='G', records=1))
    for workers in (1, 2):
        out, agreement = tp.add_metric_keys(table, workers)
        assert out.metric_key.tolist()[:2] == ['LFQSCWFLJHTTHZ', 'BDERNNFJNOPAEC'] and out.metric_key.isna().tolist() == [False, False, True]
        assert agreement == dict(n=3, parsed=2, agreement=.5, aliases=1)


def test_a_revision_1_table_without_metric_keys_is_refused(tmp_path):
    table = tp.build_table(lotus_rows())
    table[['key', 'family', 'genus', 'records']].to_parquet(tmp_path / tp.TABLE, index=False)
    pd.DataFrame(dict(key=['DDDDDDDDDDDDDD'])).to_parquet(tmp_path / tp.ENVEDA_KEYS, index=False)
    (tmp_path / tp.MANIFEST).write_text(json.dumps(dict(complete=True, revision=tp.REVISION, smoothing=1., settings={})))
    with pytest.raises(ValueError, match='metric_key'):
        tp.validate_package(tmp_path)


def test_lotus_is_registered_and_its_dataset_counts_as_external():
    assert 'lotus' in xp.REGISTERED_ASSETS and 'casmi26-taxonomy-v1' in xp.EXTERNAL_OWN_DATASETS
    assert xp.check_external_policy(dict(external_data=True, external_assets=['lotus', 'coconut']))
    state = (ROOT / 'PROJECT_STATE.md').read_text(encoding='utf-8')
    assert '| LOTUS frozen metadata' in state


# --------------------------------------------------------------------------- class 3 ranker

def test_featurize_matches_seeds_and_fragments():
    cfg = dict(max_pairs=300, h_shifts=2, ppm=20., min_da=.005)
    from casmi import duel
    ion = float(duel.fragment_masses('CCO')[0]) + duel.PROTON
    peaks = [(np.array([ion]), np.array([1.]))]
    props = [dict(smiles='CCO', key='K1', packed=None, proposer_score=1., judge=2.),
             dict(smiles='c1ccccc1O', key='K2', packed=None, proposer_score=.5, judge=1.)]
    mid, rows, err = cr._featurize(('m', props, [('CCC', 3.), ('c1ccccc1', 1.)], peaks, True, cfg))
    assert err == '' and len(rows) == 2
    assert rows[0]['seed_index'] == 0 and rows[1]['seed_index'] == 1  # phenol's closest seed is benzene
    assert rows[0]['frag'] == 1. and rows[0]['seed_judge'] == 3.
    mid, rows, err = cr._featurize(('m', [dict(smiles='CCO', key='K', packed=None, proposer_score=0., judge=0.)], [], peaks, True, cfg))
    assert np.isnan(rows[0]['seed_sim'])


def test_feature_frame_ranks_within_molecule():
    rows = [dict(molecule_id='m', smiles=s, candidate_key=k, judge=j, proposer_score=0., frag=f, seed_sim=.5, seed_index=0,
                 seed_key='S', seed_judge=1., seed_frag=.1) for s, k, j, f in [('a', 'A', 1., .3), ('b', 'B', 3., .1)]]
    f = cr.feature_frame(rows, {'m': 2.}, lambda key: .7)
    assert f.candidate_key.tolist() == ['B', 'A'] and f.log_judge_rank.tolist() == pytest.approx([math.log(2), math.log(3)])
    assert f.judge_minus_top1.tolist() == [1., -1.] and f.frag_gain.tolist() == pytest.approx([0., .2])
    assert f.tax_seed.tolist() == [.7, .7] and set(cr.FULL_FEATURES) <= set(f.columns)
    assert len(cr.feature_frame([], {}, None)) == 0


def synthetic_proposals(n_mol=60, per=6, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for m in range(n_mol):
        truth = int(rng.integers(per))
        for p in range(per):
            right = p == truth and m % 3 != 0  # a third of molecules have no right proposal
            rows.append(dict(molecule_id=f'm{m:03d}', smiles=f's{m}_{p}', candidate_key=f'k{m}_{p}', judge=float(rng.normal()),
                             y=float(right), **{n: float(rng.normal()) for n in cr.FULL_FEATURES}))
            if right:
                rows[-1]['frag_gain'] += 3.  # the localization feature carries the signal; judge does not
    return pd.DataFrame(rows)


def test_ranker_learns_a_signal_the_judge_does_not_have_and_oof_keeps_molecules_together():
    frame = synthetic_proposals()
    cfg = dict(l2_grid=[.1, 1.], folds=4, seed=0)
    record, oof = cr.fit_ranker(frame, cr.FULL_FEATURES, frame.y.to_numpy(), cfg)
    answers = frame[frame.y.eq(1)].set_index('molecule_id').candidate_key
    assert record['oof_top1'] > .5 and len(record['calibrator']) == 2
    judge_hit = cr.top1_hit(frame, frame.judge.to_numpy(), answers).mean()
    assert cr.top1_hit(frame, cr.apply_ranker(record, frame), answers).mean() > judge_hit
    oof2 = cr.grouped_oof(frame, cr.FULL_FEATURES, frame.y.to_numpy(), 1., 4, 0)
    assert np.isfinite(oof2).all() and len(oof2) == len(frame)


def test_prior_shift_decision_and_board_gain():
    assert cr.shift_prior([.3, .7], .5, .5) == pytest.approx([.3, .7])
    assert cr.shift_prior([.5], .5, .39)[0] == pytest.approx(.39)
    losses = dict(L1=.38, L2=.015)
    slot = cr.decide([.95, .6, .6, .9], [.5, .05, np.nan, .02], losses, 1.)
    # pi*q - (1-pi)L1 = .475 - .019 > 0 -> slot 1; .03 - .152 < 0 but .015 - .006 > 0 -> slot 2; NaN q -> none.
    assert slot.tolist() == [1, 2, 0, 2]
    assert cr.decide([.6], [.05], losses, 5.).tolist() == [0]  # a larger safety multiplier closes slot 2
    g = cr.board_gain(np.array([1, 2, 1, 0]), np.array([1, 1, 0, 0], bool), np.array([1, 1, 0, 0], bool), losses, .4)
    assert g == pytest.approx(.4 * (1 + .5) / 2 - .6 * .38 / 2)
    ci = cr.gain_ci(np.array([1, 2, 1, 0]), np.array([1, 1, 0, 0], bool), np.array([1, 1, 0, 0], bool), losses, .4, 0, 50)
    assert ci[0] <= g <= ci[1]


def test_simulate_chooses_safety_on_calibration_only():
    rng = np.random.default_rng(1); n = 200
    c3 = rng.random(n) < .5
    per = pd.DataFrame(dict(molecule_id=[f'm{i}' for i in range(n)], split=np.where(np.arange(n) < 100, 'calibration_oof', 'report'),
                            p=np.where(c3, .9, .2), c3=c3.astype(float), q=np.where(c3, .4, .05), hit=c3 & (rng.random(n) < .4)))
    cfg = dict(hidden_c3_rate=.39, safety_grid=[.5, 1., 5.], hidden_molecules=400, seed=0, bootstrap_draws=50)
    result, grid = cr.simulate(per, dict(L1=.38, L2=.015), cfg, .5)
    assert set(grid.m) == {.5, 1., 5.} and result['m'] in (.5, 1., 5.)
    assert result['report_gain'] > 0 and result['report_precision'] > .8


def test_calibrator_is_monotone():
    a, b = cr.platt(np.array([.1, .2, .8, .9, .7, .3]), np.array([0, 0, 1, 1, 1, 0]))
    out = cr.calibrate(np.array([.2, .5, .8]), (a, b))
    assert np.all(np.diff(out) > 0)


# --------------------------------------------------------------------------- board wiring

def test_promote_slots_inserts_at_the_slot_and_keeps_25():
    lists = {'a': [f's{i}' for i in range(25)], 'b': ['x', 'y'], 'c': ['p']}
    out = pb.promote_slots(lists, {'a': ('new', 1), 'b': ('y', 2), 'c': ('q', 2)})
    assert out['a'][0] == 'new' and len(out['a']) == 25 and out['a'][-1] == 's23'
    assert out['b'] == ['x', 'y'] and out['c'] == ['p', 'q']


def test_board_refuses_the_transductive_source_without_a_host_ruling(tmp_path):
    table = tp.build_table(lotus_rows())
    table.assign(metric_key=None)[['key', 'metric_key', 'family', 'genus', 'records']].to_parquet(tmp_path / tp.TABLE, index=False)
    pd.DataFrame(dict(key=['DDDDDDDDDDDDDD'])).to_parquet(tmp_path / tp.ENVEDA_KEYS, index=False)
    (tmp_path / tp.MANIFEST).write_text(json.dumps(dict(complete=True, revision=tp.REVISION, smoothing=1., settings={
        s: dict(lam=.2, depth=3, w_genus=0., signed=False, cap=3.) for s in tp.DEPLOYABLE})))
    with pytest.raises(RuntimeError, match='host_ruling'):
        pb.taxonomy_lists({'m': ['CCO']}, tmp_path, dict(taxonomy_source='consensus', host_ruling=None))
    out, report = pb.taxonomy_lists({'m': ['CCO', 'CCCO']}, tmp_path, dict(taxonomy_source='enveda'))
    assert out['m'] == ['CCO', 'CCCO'] and report['changed'] == 0 and report['source'] == 'enveda'
    out, report = pb.taxonomy_lists({'m': ['CCO', 'CCCO'], 'n': ['CCCCO']}, tmp_path, dict(taxonomy_source='both', host_ruling='test ruling'))
    assert report['host_ruling'] == 'test ruling' and report['profile_structures'] == 3  # 1 enveda key + 2 leaders


def test_canary_blocks_an_arm_that_did_not_run():
    cfg = dict(min_taxonomy_changed=10, min_class3_complete_fraction=.8)
    with pytest.raises(RuntimeError, match='Taxonomy changed 3'):
        pb.canary(dict(taxonomy=dict(changed=3)), cfg)
    with pytest.raises(RuntimeError, match='Class 3 scored only'):
        pb.canary(dict(class3=dict(complete=10, molecules=400, fallback_counts={})), cfg)
    pb.canary(dict(taxonomy=dict(changed=40), class3=dict(complete=390, molecules=400, fallback_counts={})), cfg)


# --------------------------------------------------------------------------- notebooks

@pytest.mark.parametrize('name', ['exp_145_taxonomy-prior_v2', 'exp_146_class3-ranker', 'exp_147_plateau-board-read_v2'])
def test_notebooks_are_thin_and_authored_by_j(name):
    nb = json.loads((ROOT / 'notebooks' / f'{name}.ipynb').read_text())
    header = ''.join(nb['cells'][0]['source'])
    assert '**Author:** J' in header and 'Claude' not in header
    exp = name[:7]
    cfg = json.loads((ROOT / 'configs' / f'{exp}.json').read_text())
    assert cfg['exp_id'] == exp and cfg['seed'] == 42 and 'lotus' in cfg['external_assets']
    code = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    assert 'hashlib' not in code and 'experiments.csv' not in code
    if cfg['runs_on'] == 'kaggle':
        assert 'Attach on Kaggle:** casmi26-code' in header and set(cfg['predicted_lb']) == set(pb.ARMS)
        assert 'urllib' not in code and 'download_lotus' not in code and cfg['host_ruling'] is None
        assert 'casmi26-taxonomy-v1' in header and 'casmi26-class3-ranker-v1' in header


def test_exp147_v2_lambda_can_swap_slots_1_and_2_only_past_the_break_even():
    nb = json.loads((ROOT / 'notebooks/exp_147_plateau-board-read_v2.ipynb').read_text())
    header = ''.join(nb['cells'][0]['source'])
    cfg = json.loads((ROOT / 'configs/exp_147.json').read_text())
    assert cfg['revision'] == 'v2' and '## Changelog' in header and '- v2 (2026-11-25)' in header
    lam = cfg['taxonomy_override']['lam']
    rank = np.arange(1, 6)
    # exp_145's packaged 0.005 cannot move a leader even at the largest signed difference (cap 3 each way)
    assert tp.rerank_order(rank, np.array([-3., 3., 0., 0., 0.]), 0.005, 5).argmax() == 0
    # at v2's lambda the runner-up takes slot 1 just past the rank-odds break-even dT = 2.5, not before
    assert tp.rerank_order(rank, np.array([0., 2.6, 0., 0., 0.]), lam, 5).argmax() == 1
    assert tp.rerank_order(rank, np.array([0., 2.4, 0., 0., 0.]), lam, 5).argmax() == 0


# --------------------------------------------------------------------------- end-to-end smoke runs on synthetic inputs

def build_cfg(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location('bp', ROOT / 'tools/build_plateau_notebooks.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return json.loads(json.dumps(getattr(module, name)))


def test_exp145_run_end_to_end_on_synthetic_inputs(tmp_path):
    work = tmp_path / 'work'; (work / 'pool').mkdir(parents=True)
    fams = ['Rutaceae', 'Fabaceae', 'Asteraceae', 'Lamiaceae']
    keys = [f'{chr(65 + i // 26)}{chr(65 + i % 26)}' + 'X' * 12 for i in range(80)]
    lotus = pd.DataFrame(dict(structure_inchikey=[k + '-YYYYYYYYYY-N' for k in keys], structure_smiles_2D='CCO',
                              organism_taxonomy_06family=[fams[i % 4] for i in range(80)],
                              organism_taxonomy_08genus=[f'G{i % 7}' for i in range(80)]))
    lotus_path = work / 'external/lotus/lotus.csv.gz'; lotus_path.parent.mkdir(parents=True)
    lotus.to_csv(lotus_path, index=False, compression='gzip')
    # Enveda structures are the Rutaceae keys 0, 4, ..., 36; gnps the rest.
    train = pd.DataFrame(dict(inchikey14=keys[:60], ingest_lib=['enveda-np-examples' if i % 4 == 0 and i < 40 else 'gnps' for i in range(60)]))
    train.to_parquet(work / 'train.parquet', index=False)
    order = np.argsort([100. + (i % 10) * 1e-4 for i in range(80)], kind='stable')
    pool = pd.DataFrame(dict(key=[keys[i] for i in order], smiles='CCO', mass=[100. + (i % 10) * 1e-4 for i in order],
                             formula='C2H6O', scaffold='x'))
    pool.to_parquet(work / 'pool/pool.parquet', index=False); np.save(work / 'pool/fingerprints.npy', np.zeros((80, 256), np.uint8))
    union = work / 'union'; union.mkdir()
    q, f = [], []
    for m in range(24):
        truth = keys[40 + (m % 10) * 4] if m % 2 else keys[41 + m % 10]
        q.append(dict(molecule_id=f'q{m}', answer_key=truth, role=['train', 'calibration', 'report'][m % 3], novelty_proxy='C2',
                      source='gnps', in_database=True, in_window=True))
        cands = [keys[(m * 3 + j) % 80] for j in range(4) if keys[(m * 3 + j) % 80] != truth]
        for r, k in enumerate([cands[0], truth] + cands[1:], start=1):
            f.append(dict(molecule_id=f'q{m}', candidate_key=k, baseline_rank=r))
    pd.DataFrame(q).to_parquet(union / 'queries.parquet', index=False); pd.DataFrame(f).to_parquet(union / 'features.parquet', index=False)
    cfg = build_cfg('CFG_145')
    cfg.update(union_run=str(union), pool='pool', train_path='train.parquet', lotus_path='external/lotus/lotus.csv.gz', publish=False,
               bootstrap_draws=20, key_workers=1, lambda_grid=[0., .02], depth_grid=[5], genus_grid=[0., 1.], signed_grid=[True])
    paths = SimpleNamespace(WORK=str(work), TRAIN_PARQUET=str(work / 'train.parquet'))
    out = tmp_path / 'out'; out.mkdir()
    metrics = tp.run(cfg, paths, out, dict(version='test'))
    assert set(metrics['replay']) == {'enveda', 'library', 'consensus', 'both'} and metrics['lotus_structures'] == 80
    # every synthetic structure is ethanol, so all 80 metric keys differ from the made-up standard keys
    assert metrics['key_agreement'] == dict(n=80, parsed=80, agreement=0., aliases=80) and set(metrics['settings']) == set(tp.DEPLOYABLE)
    assert (out / 'package' / tp.MANIFEST).is_file() and (work / tp.POINTER).is_file()
    manifest, tax, profile = tp.load_package(out / 'package')
    assert profile.size == 10 and manifest['enveda_structures'] == 10
    assert manifest['lotus']['metric_key_aliases'] == 80 and tax.has('LFQSCWFLJHTTHZ')
    for name in ('exp145_information_test.parquet', 'exp145_replay_grid.parquet', 'exp145_enveda_report_scores.parquet', 'exp145_publication.json'):
        assert (out / name).is_file()


def test_exp146_run_end_to_end_on_a_fake_benchmark(tmp_path, monkeypatch):
    from casmi import class3_bench as cb, duel
    rng = np.random.default_rng(0)
    smiles = ['CCO', 'CCCO', 'CCCCO', 'CC(C)O', 'CCOC', 'OCCO', 'CC(=O)O', 'CCN', 'CCCN', 'c1ccccc1O']
    mols = [f'm{i:02d}' for i in range(40)]
    judge = tmp_path / 'judge'; judge.mkdir(); mined = tmp_path / 'mined'; mined.mkdir()
    base, rel, props, answers = [], [], [], []
    from casmi.metric import smiles_to_inchikey14
    keyed = {s: smiles_to_inchikey14(s) for s in smiles}
    for i, mid in enumerate(mols):
        truth = smiles[i % len(smiles)]
        base.append(dict(molecule_id=mid, candidate_key='DB' + mid, rank=1, score=1.))
        rel += [dict(molecule_id=mid, relative_rank=r + 1, smiles=s, candidate_key=keyed[s], score=1. - r * .1, mass=100.)
                for r, s in enumerate(smiles[:3])]
        for j, s in enumerate(smiles[:6]):
            props.append(dict(molecule_id=mid, smiles=s, candidate_key=keyed[s], proposer='mined_edit', proposer_rank=j,
                              proposer_score=float(rng.normal()), judge_score=float(rng.normal()) + (1. if s == truth else 0.)))
        answers.append(dict(molecule_id=mid, role='calibration' if i < 24 else 'report', cohort='absent' if i % 2 else 'present',
                            novelty_proxy='C3' if i % 2 else 'C2', answer_key=keyed[truth]))
    pd.DataFrame(base).to_parquet(judge / 'baseline.parquet', index=False); pd.DataFrame(rel).to_parquet(judge / 'relatives.parquet', index=False)
    pd.DataFrame(props).to_parquet(mined / 'proposals.parquet', index=False)
    x = np.zeros((1, 4, 4), np.float32); x[0, 0] = [float(duel.fragment_masses('CCO')[0]) + duel.PROTON, 1., 0., 1.]
    meta = np.zeros((1, 8), np.float32); meta[0, 3] = 1
    bench = SimpleNamespace(queries=pd.DataFrame(dict(molecule_id=mols)), rows={m: [0] for m in mols},
                            cache=SimpleNamespace(spectra=lambda rows: (x, meta)), answers=lambda: pd.DataFrame(answers))
    router = tmp_path / 'router'; router.mkdir()
    per = pd.DataFrame(dict(molecule_id=mols, split=['calibration_oof' if i < 24 else 'report' for i in range(40)],
                            p=[.9 if i % 2 else .2 for i in range(40)], c3=[float(i % 2) for i in range(40)]))
    per.to_parquet(router / 'exp136_router_per_molecule.parquet', index=False)
    monkeypatch.setattr(cb, 'Bench', lambda folder: bench)
    monkeypatch.setattr(cb, 'require_stages', lambda cfg, paths, stages: dict(benchmark=tmp_path, judge=judge, mined_edits=mined))
    cfg = build_cfg('CFG_146')
    cfg.update(router_run=str(router), use_taxonomy=False, workers=1, publish=False, bootstrap_draws=20, folds=3, l2_grid=[1.])  # in-process
    out = tmp_path / 'out'; out.mkdir()
    metrics = cr.run(cfg, SimpleNamespace(WORK=str(tmp_path)), out, dict(version='test'))
    assert set(metrics['models']) == {'judge', 'full'} and set(metrics['simulation']) == {'judge', 'full'}
    assert metrics['reach']['calibration']['absent_molecules'] == 12 and metrics['worker_errors'] == 0
    manifest = cr.validate_package(out / 'package')
    assert manifest['uses_taxonomy'] is False and manifest['features'] == cr.FULL_FEATURES
    assert (out / 'exp146_proposal_features.parquet').is_file() and (out / 'exp146_safety_grid.parquet').is_file()


def test_kaggle_class3_path_promotes_with_fakes_for_judge_and_proposer(tmp_path, monkeypatch):
    """plateau_board.class3_lists end to end without torch: judge, live rows and proposer are fakes."""
    from casmi import edit_pilot, mined_pilot, router_board, slot1_checks as sc, sprint_data as sd, duel
    x = np.zeros((1, 4, 4), np.float32); x[0, 0] = [float(duel.fragment_masses('CCO')[0]) + duel.PROTON, 1., 0., 1.]
    meta = np.zeros((1, 8), np.float32); meta[0, 3] = 1

    class FakeJudge:
        def __init__(self, *args):
            self.view = SimpleNamespace(groups={'a': [0], 'b': [0]}, spectra=lambda rows: (x, meta))
            self.models, self.device = [], 'cpu'

        def score(self, z, smiles):
            return np.ones(len(smiles))

    def fake_live(judge, mid, window, keep):
        return dict(rows=[0], mass=100., z=np.zeros(3), window=np.array([1., .5]), relative_score=.9, relative_mass=101.,
                    n_spectra=1, positive=True, seeds=['CCC', 'CCCC'])

    def fake_propose(items, lib, cfg, workers, deadline):
        out = {}
        for mid, _, _ in items:
            rows = []
            for s in ('CCO', 'CCCO', 'CC(C)O'):
                key, smi, _, formula, _, fp = sd.chemistry(s)
                rows.append((smi, key, formula, fp, 1.))
            out[mid] = (mid, rows, 0, 0., '')
        return out, False

    n = len(sc.GATE_FEATURES)
    gate = dict(window=dict(candidate_ppm=10., baseline_keep=200, relative_band_da=150.),
                gate=dict(names=list(sc.GATE_FEATURES), fill=[0.] * n, flag=[], mean=[0.] * n, std=[1.] * n, weights=[0.] * (n + 1)))
    k = len(cr.FULL_FEATURES)
    ranker = dict(names=list(cr.FULL_FEATURES), fill=[0.] * k, flag=[], mean=[0.] * k, std=[1.] * k,
                  weights=[0.] + [1. if f == 'judge_minus_top1' else 0. for f in cr.FULL_FEATURES], calibrator=[0., 1.])
    rk = dict(ranker=ranker, head=5, fragments=dict(max_pairs=300, h_shifts=2, ppm=20., min_da=.005), uses_taxonomy=False,
              base_rate=.5, hidden_c3_rate=.39, losses=dict(L1=.38, L2=.015), safety=1., max_promotions=100)
    monkeypatch.setattr(edit_pilot, 'LiveJudge', FakeJudge)
    monkeypatch.setattr(router_board, 'live_rows', fake_live)
    monkeypatch.setattr(mined_pilot, 'propose_all', fake_propose)
    monkeypatch.setattr(mined_pilot, 'score_packed', lambda models, z, packed, device: np.linspace(1., 0., len(packed)))
    monkeypatch.setattr(mined_pilot, 'validate_package', lambda folder: dict(mined=dict(seeds=20)))
    monkeypatch.setattr(sc, 'validate_package', lambda folder: gate)
    monkeypatch.setattr(cr, 'validate_package', lambda folder: rk)
    pd.DataFrame(dict(x=[1])).to_parquet(tmp_path / mined_pilot.LIBRARY, index=False)
    lists = {'a': ['CCCCCO', 'CCCCCCO'], 'b': ['CCO', 'CCCCCCCO'], 'c': ['CCCCCCCCO']}
    cfg = dict(exp_id='exp_147', device='cpu', pool_batch=16, reserve_seconds=0, workers=1, safety_override=None, max_promotions=None)
    import time
    final, report = pb.class3_lists(lists, None, cfg, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path,
                                    time.monotonic(), time.monotonic() + 3600)
    # pi = 0.39 after the prior shift; q clears slot 2 (> 0.047) but not slot 1 (> 0.59).
    assert report['promoted'] == 2 and report['slot2'] == 2 and report['slot1'] == 0 and report['complete'] == 2
    assert final['a'][0] == 'CCCCCO' and final['a'][1] == 'CCO'
    assert final['b'][0] == 'CCO' and final['b'][1] == 'CCCO'  # CCO is already in b's list, so the fresh pick is CCCO
    assert final['c'] == lists['c'] and report['fallback_counts'] == {'NO_ACCEPTED_SPECTRA': 1}
    frame = pd.read_parquet(tmp_path / 'exp147_class3_execution.parquet')
    assert frame.promoted.sum() == 2 and (tmp_path / 'exp147_class3_proposals.parquet').is_file()
