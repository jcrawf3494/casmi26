"""exp_059 (`casmi.evidence_ranker`): the deeper slate, its features, and the learned order."""
import math
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import evidence_ranker as er
from casmi import fusion_gate as fg
from casmi import rank_fusion as rf
from casmi import ranker_prod as rp

SMILES = ['CCO', 'OCC(=O)O', 'CC(=O)OC', 'COC(C)=O', 'OC(=O)CC', 'CCCC(=O)O', 'CC(C)C(=O)O',
          'c1ccccc1O', 'Cc1ccccc1', 'CCN', 'CCCl', 'OCCO']
BITS = 64
CFG = dict(candidate_ppm=1e6, adduct_shifts=rp.ADDUCT_SHIFTS, frag_depth=30, frag_la_depth=10,
           max_cuts=1, max_bonds=64, max_fragments=4096, hydrogen_transfer=2, fragment_da=0.02,
           fragment_ppm=20.0, score_peaks=30, supported_adducts=('[M+H]+', '[M-H]-'))


def _pool(external=()):
    from rdkit.Chem import Descriptors
    from rdkit import Chem
    rows = [dict(smiles=s, canonical_key=f'K{i:02d}', mass=Descriptors.ExactMolWt(Chem.MolFromSmiles(s)),
                 source='external' if i in external else 'train') for i, s in enumerate(SMILES)]
    frame = pd.DataFrame(rows).sort_values('mass', kind='stable').reset_index(drop=True)
    packed, _ = rp.packed_fingerprints(frame.smiles, BITS, 2)
    return rp.Pool(frame, packed, BITS)


def _row(mz=100.0, adduct='[M+H]+'):
    return SimpleNamespace(precursor_mz=mz, adduct=adduct, ionization_mode='positive',
                           ms2_mzs=[31.02, 45.03, 47.05], ms2_normalized_intensities=[1.0, 0.5, 0.2],
                           ingest_lib='x')


EMB = (np.linspace(-1, 1, BITS).astype(np.float32), np.linspace(1, -1, BITS).astype(np.float32) * 0.5)


def test_ranker_window_arms_equal_the_champions_ranker_key_arms(monkeypatch):
    pool = _pool(external={3, 7})
    monkeypatch.setattr(rp, 'embed', lambda *a, **k: EMB)
    rows = [_row()]
    mine = er.ranker_window(None, rows, pool, CFG, [0.0, 1.0])
    theirs, _ = rf.ranker_key_arms(None, rows, pool, CFG, [0.0, 1.0])
    assert mine['arms'] == theirs
    assert len(mine['ids']) == len(SMILES)


def _slate(pool, la_scores, depth=100, top_structs=50, answer='K05', **kw):
    win = er.ranker_window(None, [_row()], pool, CFG, [0.0, 1.0], embedding=EMB)
    keys, top = fg.layer_a_view(la_scores, answer, False, top_structs)
    chem = er.Chemistry(lambda k: pool.smiles[pool.at[k]] if k in pool.at else None)
    return win, er.slate_frame(win, pool, None, (keys, top, la_scores), CFG, chem, 1.0, depth,
                               top_structs, rows=[_row()], **kw)


def test_slate_contains_the_champions_25_and_layer_a_and_every_feature():
    pool = _pool(external={3})
    la = {'K01': 0.9, 'K04': 0.4, 'NOTINPOOL': 0.3}
    win, frame = _slate(pool, la)
    assert list(frame.columns) == ['key', *er.FEATURES]
    assert set(win['arms'][1.0]) <= set(frame.key)                 # never loses a champion key
    assert {'K01', 'K04', 'NOTINPOOL'} <= set(frame.key)
    nip = frame.set_index('key').loc['NOTINPOOL']
    assert math.isnan(nip.r_score) and nip.has_la == 1.0 and nip.la_sim == pytest.approx(0.3)
    k1 = frame.set_index('key').loc['K01']
    assert k1.la_rank == 0 and k1.la_gap == pytest.approx(0.0) and k1.la_top == pytest.approx(0.9)
    no_la = frame[frame.has_la == 0]
    assert (no_la.la_sim == 0).all() and (no_la.la_rank == 50).all()
    assert frame.r_rank_prior.dropna().min() == 0


def test_depth_truncates_the_window_but_keeps_layer_a_outside_it_scored():
    pool = _pool()
    la = {pool.keys[-1]: 0.8}
    win, frame = _slate(pool, la, depth=3)
    inwin = frame[frame.in_window == 1]
    assert len(inwin) == 3 and sorted(inwin.r_rank_prior) == [0, 1, 2]
    if pool.keys[-1] not in set(inwin.key):
        extra = frame.set_index('key').loc[pool.keys[-1]]
        assert extra.in_window == 0 and np.isfinite(extra.r_score)    # scored with the same embedding


def test_prior_rank_moves_external_candidates_up():
    pool = _pool(external=set(range(len(SMILES))) - {0})
    win, frame = _slate(pool, {})
    f = frame.set_index('key')
    ext = f[f.is_external == 1]
    assert (ext.r_rank_prior <= ext.r_rank).all()


def test_formula_features_and_isomer_groups():
    c = er.composition('CC(=O)OC')                                   # C3H6O2
    assert (c['n_C'], c['n_H'], c['n_O'], c['heavy']) == (3.0, 6.0, 2.0, 5.0)
    assert c['dbe'] == pytest.approx(1.0)
    assert er.composition('CCCl')['n_hal'] == 1.0
    assert math.isnan(er.composition('not a smiles')['n_C'])
    pool = _pool()
    _, frame = _slate(pool, {})
    f = frame.set_index('key')
    iso = [pool.keys[pool.smiles.index(s)] for s in ('CC(=O)OC', 'COC(C)=O', 'OC(=O)CC')]
    assert set(f.loc[iso, 'isomer_group']) == {3.0}
    assert sorted(f.loc[iso, 'isomer_rank']) == [1.0, 2.0, 3.0]


def test_fragment_features_only_for_the_top_and_nan_elsewhere():
    pool = _pool()
    ev = rf.FragmentEvidence(CFG, lambda k: pool.smiles[pool.at[k]] if k in pool.at else None)
    cfg = dict(CFG, frag_depth=2, frag_la_depth=0)
    win = er.ranker_window(None, [_row()], pool, CFG, [1.0], embedding=EMB)
    chem = er.Chemistry(lambda k: pool.smiles[pool.at[k]])
    frame = er.slate_frame(win, pool, None, ([], None, {}), cfg, chem, 1.0, 100, 50,
                           rows=[_row()], evidence=ev, query='Q')
    done = frame[frame.r_rank_prior < 2]
    assert done.frag_cover.notna().all() and frame[frame.r_rank_prior >= 2].frag_cover.isna().all()
    assert (frame.frag_rel.dropna() <= 1e-12).all()


def _toy_stack(n_groups=60, seed=0):
    """Groups where the answer has the best `la_sim` but a middling `r_score`: learnable."""
    rng = np.random.default_rng(seed)
    slates, fallback = {}, {}
    for g in range(n_groups):
        n = 20
        f = pd.DataFrame({name: rng.normal(size=n) for name in er.FEATURES})
        f['key'] = [f'G{g}C{i}' for i in range(n)]
        f['r_rank_prior'] = np.arange(n, dtype=float)
        ans = int(rng.integers(n))
        f.loc[ans, 'la_sim'] = f.la_sim.max() + 1.0
        slates[er.group_id(f'M{g}', 'not_in_library')] = (f, f.key.iat[ans])
        fallback[er.group_id(f'M{g}', 'not_in_library')] = list(f.key)
    return er.stack(slates), fallback


LGB_CFG = dict(seed=42, lgb_learning_rate=0.1, lgb_num_leaves=15, lgb_min_data_in_leaf=5,
               lgb_feature_fraction=1.0, lgb_bagging_fraction=1.0, lgb_lambda_l2=0.0,
               lgb_rounds=60, lgb_early_stopping=20, lgb_log_every=0)


def test_fit_learns_the_signal_and_orders_are_valid_25_lists():
    pytest.importorskip('lightgbm')
    train, _ = _toy_stack(80, seed=1)
    test, fallback = _toy_stack(30, seed=2)
    booster = er.fit(train, LGB_CFG, valid=test)
    orders = er.predict_orders(booster, test, fallback)
    answers = {g: test[(test.group == g) & (test.label == 1)].key.iat[0] for g in fallback}
    rr = [fg.reciprocal_rank(orders[g], answers[g]) for g in fallback]
    assert np.mean(rr) > 0.8
    assert all(len(o) == len(set(o)) == 20 for o in orders.values())
    imp = er.importance(booster)
    assert next(iter(imp)) == 'la_sim' and sum(imp.values()) == pytest.approx(1.0)


def test_fit_is_deterministic():
    pytest.importorskip('lightgbm')
    train, _ = _toy_stack(40, seed=3)
    a = er.fit(train, LGB_CFG).predict(train[list(er.FEATURES)].astype(float))
    b = er.fit(train, LGB_CFG).predict(train[list(er.FEATURES)].astype(float))
    assert np.array_equal(a, b)


def test_model_order_pads_with_the_fallback_and_dedupes():
    f = pd.DataFrame({'key': ['a', 'b'], 'r_rank_prior': [1.0, 0.0]})
    assert er.model_order(f, np.array([0.0, 0.0]), ['c', 'a', 'd'], n=4) == ['b', 'a', 'c', 'd']
    assert er.model_order(f, np.array([2.0, 1.0]), [], n=25) == ['a', 'b']
    assert er.model_order(f.iloc[:0], np.array([]), ['x', 'y'], n=1) == ['x']


def test_inner_split_keeps_both_scenarios_of_a_molecule_together():
    groups = [er.group_id(f'M{i}', s) for i in range(50) for s in ('in_library', 'not_in_library')]
    tr, va = er.inner_split(groups, 0.2, seed=42)
    assert not ({er.molecule_of(g) for g in tr} & {er.molecule_of(g) for g in va})
    assert len({er.molecule_of(g) for g in va}) == 10 and len(tr) + len(va) == len(groups)


def test_save_model_round_trips(tmp_path):
    lgb = pytest.importorskip('lightgbm')
    train, _ = _toy_stack(20, seed=4)
    booster = er.fit(train, dict(LGB_CFG, lgb_rounds=5))
    folder = er.save_model(booster, tmp_path / 'm', {'exp_id': 'exp_059'})
    again = lgb.Booster(model_file=str(folder / 'evidence_ranker.txt'))
    x = train[list(er.FEATURES)].astype(float)
    assert np.allclose(again.predict(x), booster.predict(x))
    import json
    assert json.loads((folder / 'evidence_ranker_meta.json').read_text())['features'] == list(er.FEATURES)


def test_module_obeys_the_no_hashing_rule():
    text = pathlib.Path(er.__file__).read_text()
    assert 'hashlib' not in text and 'hexdigest' not in text


def test_slate_always_contains_the_champion_list_including_its_filler():
    pool = _pool()
    win = er.ranker_window(None, [_row()], pool, dict(CFG, candidate_ppm=1.0), [1.0], embedding=EMB)
    assert len(win['ids']) <= 1 and len(win['arms'][1.0]) > 1          # a short window, padded
    chem = er.Chemistry(lambda k: pool.smiles[pool.at[k]])
    frame = er.slate_frame(win, pool, None, ([], None, {}), CFG, chem, 1.0, 100, 50, rows=[_row()])
    assert set(win['arms'][1.0]) <= set(frame.key)


def test_fit_without_a_usable_validation_set_still_trains():
    pytest.importorskip('lightgbm')
    train, _ = _toy_stack(20, seed=5)
    empty = train.assign(label=0)                     # no group contains its answer
    booster = er.fit(train, dict(LGB_CFG, lgb_rounds=5), valid=empty)
    assert booster.num_trees() > 0


def test_scenario_weights_give_each_scenario_its_share():
    f = pd.DataFrame({'group': [er.group_id(f'M{i}', 'in_library') for i in range(8)] * 2
                      + [er.group_id(f'N{i}', 'not_in_library') for i in range(2)] * 3})
    w = er.scenario_weights(f, {'in_library': 0.16, 'not_in_library': 0.45})
    g = f.assign(w=w).drop_duplicates('group')
    by = g.groupby(g.group.map(er.scenario_of)).w.sum()
    assert by['not_in_library'] / by['in_library'] == pytest.approx(0.45 / 0.16)
    assert g.w.mean() == pytest.approx(1.0)
    assert er.scenario_weights(f, None) is None


def test_weighted_fit_trains_and_predicts_with_a_feature_subset():
    pytest.importorskip('lightgbm')
    train, fallback = _toy_stack(40, seed=6)
    feats = [f for f in er.FEATURES if f != 'frag_mean']
    booster = er.fit(train, LGB_CFG, valid=train, features=feats,
                     shares={'in_library': 0.16, 'not_in_library': 0.45})
    assert booster.feature_name() == feats
    assert len(er.predict_orders(booster, train, fallback)) == len(fallback)


def test_load_run_round_trips_what_exp_059_saves(tmp_path):
    from casmi import next72 as n72
    import json
    stacked = pd.DataFrame({'key': ['a'], 'group': ['M|in_library'], 'label': [1]})
    groups = pd.DataFrame({'group': ['M|in_library'], 'gate': [['a', 'b']], 'ranker': [['b']], 'layer_a': [[]]})
    n72.save_frame(stacked, tmp_path / 'slates.parquet')
    n72.save_frame(groups.assign(**{c: groups[c].map(';'.join) for c in ('gate', 'ranker', 'layer_a')}),
                   tmp_path / 'groups.parquet')
    (tmp_path / 'layer_a_scores.json').write_text(json.dumps({'M': {'a': 0.5}}))
    s, g, la = er.load_run(tmp_path)
    assert g.gate.iat[0] == ['a', 'b'] and g.layer_a.iat[0] == [] and la == {'M': {'a': 0.5}}
    assert s.equals(stacked)


def test_score_groups_compare_table_and_clears():
    pytest.importorskip('lightgbm')
    stacked, fallback = _toy_stack(30, seed=7)
    booster = er.fit(stacked, dict(LGB_CFG, lgb_rounds=20))
    gids = sorted(fallback)
    answers = {g: stacked[(stacked.group == g) & (stacked.label == 1)].key.iat[0] for g in gids}
    groups = pd.DataFrame(dict(group=gids, canonical_key=[answers[g] for g in gids],
                               scenario='not_in_library', novelty='C2', gate=[fallback[g] for g in gids],
                               ranker=[fallback[g] for g in gids], layer_a=[[] for _ in gids],
                               reach_slate=True))
    t = er.score_groups(groups, stacked, {'model': booster})
    assert {'rr_model', 'rr_gate', 'rr_ranker', 'rr_layer_a'} <= set(t.columns)
    g = er.compare(t, 'model', 'gate', {'in_library': 0.16, 'not_in_library': 0.45}, draws=50)
    assert g['estimate'] > 0 and g['not_in_library']['estimate'] > 0
    by, by_cls, w = er.table(t, ['model', 'gate'], {'in_library': 0.16, 'not_in_library': 0.45})
    assert w['model'] == pytest.approx(0.45 * t.rr_model.mean())
    assert er.clears(dict(estimate=0.03, ci95=[0.01, 0.05]), 0.02)
    assert not er.clears(dict(estimate=0.03, ci95=[-0.01, 0.05]), 0.02) and not er.clears(None, 0.02)
