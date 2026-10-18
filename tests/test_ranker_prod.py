"""Production ranker packaging and the fused submission (2026-10-18)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from casmi import ranker_prod as rp, ownweights as ow
from casmi.metric import smiles_to_inchikey14

SMILES = ['CC(=O)Oc1ccccc1C(=O)O', 'COC(=O)c1ccccc1OC(C)=O', 'CC(=O)Oc1ccc(C(=O)O)cc1',
          'Cn1cnc2c1c(=O)n(C)c(=O)n2C', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'OC1=CC=C(C=C1)C=O']
CFG = dict(candidate_ppm=20.0, n_decoys=3, bin_da=0.5, n_bins=400, max_peaks=32, fp_bits=256,
           fp_radius=2, hidden=32, dropout=0.0, lr=1e-3, weight_decay=0.0, grad_clip=1.0,
           batch_size=4, max_steps=4, val_every=2, checkpoint_minutes=60, merged_spectra=2,
           spectra_eval=2, select_metric='C2', select_per_class=5, seed=0,
           fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3)


def frame():
    rows = []
    for s in SMILES:
        m = ow.structure_mass(s)
        for j in range(2):
            rows.append(dict(normalized_smiles=s, canonical_key=smiles_to_inchikey14(s),
                             precursor_mz=m + 1.007276, adduct='[M+H]+',
                             ms2_mzs=[50.0 + j, 100.0, m * 0.5], ms2_normalized_intensities=[0.2, 1.0, 0.5]))
    return pd.DataFrame(rows)


def pool_for(f):
    tp = rp.train_structures(f)
    pf = rp.ranking_pool(tp)
    packed, valid = rp.packed_fingerprints(pf.smiles, CFG['fp_bits'], CFG['fp_radius'])
    return rp.Pool(pf[valid].reset_index(drop=True), packed[valid], CFG['fp_bits']), pf, packed


def test_chloride_shift_has_the_correct_sign():
    row = pd.Series(dict(precursor_mz=300.0 + 34.969402, adduct='[M+Cl]-'))
    assert abs(rp.query_mass(row, {}) - 300.0) < 1e-6


def test_ranking_pool_prefers_train_rows_and_is_mass_sorted():
    train = pd.DataFrame({'canonical_key': ['A', 'B'], 'smiles': ['CCO', 'CCN'], 'mass': [46.0, 45.0],
                          'source': 'train'})
    ext = pd.DataFrame({'canonical_key': ['A', 'C'], 'smiles': ['OCC', 'CCC'], 'mass': [46.0, 44.0]})
    pool = rp.ranking_pool(train, ext)
    assert pool.canonical_key.tolist() == ['C', 'B', 'A']
    assert pool.set_index('canonical_key').loc['A', 'source'] == 'train'


def test_packed_fingerprints_round_trip():
    packed, valid = rp.packed_fingerprints(['CCO', 'bad'], 256, 2)
    assert valid.tolist() == [True, False] and packed.shape == (2, 32)
    from casmi.fp_ranker import make_fps
    assert np.array_equal(rp.unpack(packed, [0], 256)[0], make_fps(['CCO'], 256, 2)[0])
    assert rp.unpack(packed, [1], 256).sum() == 0


def test_pool_window_and_nearest():
    f = frame()
    pool, pf, _ = pool_for(f)
    asp = pool.at[smiles_to_inchikey14(SMILES[0])]
    ids = pool.window(pool.mass[asp], 20.0)
    assert asp in ids.tolist() and len(ids) == 2       # aspirin and its C9H8O4 regioisomer
    assert len(pool.nearest(pool.mass[asp], 4)) == 4


def test_fuse_routes_on_layer_a_confidence():
    a = ['CCO', 'CCN', 'CCC', 'CCCl']; r = ['c1ccccc1', 'CC(=O)O', 'CO', 'CCO']
    confident = rp.fuse(a, 0.9, r, CFG)
    assert confident[:3] == a[:3] and len(confident) == 7      # CCO deduped
    unsure = rp.fuse(a, 0.1, r, CFG)
    assert unsure[:3] == r[:3]
    assert rp.fuse(a, None, r, CFG)[:3] == r[:3]


def test_train_rank_export_load(tmp_path):
    f = frame()
    pool, pf, packed = pool_for(f)
    keys = np.array(sorted(f.canonical_key.unique()), dtype=object)
    groups = rp.molecule_groups(f, set(keys))
    x, fps = rp.sample_batch(groups, keys, pool, CFG, np.random.default_rng(0), 'merged')
    assert x.shape[1] == CFG['n_bins'] * 2 and fps.shape[1:] == (CFG['n_decoys'] + 1, CFG['fp_bits'])
    novelty = {k: 'C2' for k in keys}
    select = rp.selection_queries(groups, novelty, CFG, np.random.default_rng(0))
    states = {}
    for view in ('single', 'merged'):
        states[view], log = rp.train_view(view, groups, keys, pool, CFG, tmp_path, select, groups, 'cpu')
        assert log and (tmp_path / f'{view}_best.ckpt').exists()
    # resume is a no-op at max_steps and returns the same best state
    again, _ = rp.train_view('single', groups, keys, pool, CFG, tmp_path, select, groups, 'cpu')
    assert again['step'] == states['single']['step']
    meta = dict(external_data=False, config={k: CFG[k] for k in ('candidate_ppm', 'n_bins', 'bin_da',
                'max_peaks', 'fp_bits', 'fp_radius', 'hidden', 'dropout', 'spectra_eval', 'merged_spectra')})
    rp.export_dataset(tmp_path / 'pkg', {v: states[v]['model'] for v in states}, pf, packed, meta)
    models, loaded, got = rp.load_dataset(tmp_path / 'pkg')
    assert got['external_data'] is False and len(loaded.keys) == len(pool.keys)
    rows = [r for _, r in groups[keys[0]].iterrows()]
    ranked, n_window = rp.rank_molecule(models, rows, loaded, dict(got['config']))
    assert len(ranked) == len(SMILES) and n_window >= 1
    with pytest.raises(ValueError, match='external_data'):
        rp.export_dataset(tmp_path / 'bad', {v: states[v]['model'] for v in states}, pf, packed, {})
