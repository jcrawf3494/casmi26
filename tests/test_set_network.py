"""exp_152 network layers (N-1c, D-L1 anchors, dual-mode mass sync, linked analogues) on a tiny synthetic world."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import set_network as sn

Chem = pytest.importorskip('rdkit.Chem')
pytest.importorskip('scipy')

KAEMPFEROL = 'O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12'
QUERCETIN = 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12'
LUTEOLIN = 'O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12'
MORIN = 'O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12'
MYRICETIN = 'O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12'
FRAGS = [121.0284, 137.0233, 153.0182, 165.0182, 213.0546, 229.0495, 241.0495, 258.0523]


def mass(s):
    from rdkit.Chem.Descriptors import ExactMolWt
    return ExactMolWt(Chem.MolFromSmiles(s))


def spectrum_row(key, smiles, lib, adduct, shift=0.):
    prec = mass(smiles) + (1.007276 if adduct == '[M+H]+' else -1.007276)
    mz = [f + shift for f in FRAGS] if adduct == '[M+H]+' else [f - 2.0146 for f in FRAGS]
    return dict(inchikey14=key, normalized_smiles=smiles, ingest_lib=lib, adduct=adduct, precursor_mz=prec,
                ms2_mzs=mz, ms2_normalized_intensities=list(np.linspace(1, .3, len(mz))))


def key(s):
    from casmi.metric import smiles_to_inchikey14
    return smiles_to_inchikey14(s)


@pytest.fixture
def world(tmp_path):
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    rows = []
    for s in (KAEMPFEROL, QUERCETIN):
        rows += [spectrum_row(key(s), s, 'enveda-np-examples', '[M+H]+'), spectrum_row(key(s), s, 'enveda-np-examples', '[M-H]-')]
        rows += [spectrum_row(key(s), s, 'gnps', '[M+H]+')]  # own key elsewhere: must be excluded from anchors
    rows += [spectrum_row(key(MYRICETIN), MYRICETIN, 'gnps', '[M+H]+')]
    train = tmp_path / 'train.parquet'; pd.DataFrame(rows).to_parquet(train, index=False)
    pool = tmp_path / 'work' / 'workflow' / 'pool_v1'; pool.mkdir(parents=True)
    pool_rows = [dict(key=key(s), smiles=s, mass=mass(s), formula=CalcMolFormula(Chem.MolFromSmiles(s)), source='external')
                 for s in (KAEMPFEROL, QUERCETIN, LUTEOLIN, MORIN, MYRICETIN)]
    pd.DataFrame(pool_rows).to_parquet(pool / 'pool.parquet', index=False)
    return SimpleNamespace(WORK=str(tmp_path / 'work'), TRAIN_PARQUET=str(train))


CFG = dict(seed=42, workers=1, pool='workflow/pool_v1', train_path=None, decoy_ppm=10.0, max_len=25, net_tau=0.6, net_min_matches=6,
           anchor_k=5, net_lam=0.35, sync_ppm=3.0, linked_ppm=10.0, linked_max=2, linked_slot=3, base_top1=0.4,
           bootstrap_draws=20, replay_draws=3, auc_bar=0.55, linked_min_reached=1,
           lib_tau_rank1=0.80, lib_tau_rank2=0.72, lib_min_matches=4, lib_ppm=15.0, lib_precision_bar=0.7, lib_prec_ppm=20.0,
           linked_seed_cos=0.80, linked_max_displacement=0.002)


def test_spectrum_and_cosine():
    s = sn.merge_spectrum([(FRAGS, np.linspace(1, .3, 8), 287.055)])
    c, n = sn.mcos(s, s)
    assert c == pytest.approx(1.0) and n == 8
    shifted = sn.merge_spectrum([([f + 15.995 for f in FRAGS], np.linspace(1, .3, 8), 303.05)])
    assert sn.mcos(s, shifted)[1] == 8  # precursor-shifted matches count
    assert sn.edit_plausible(15.995, 287.05, 303.05) and not sn.edit_plausible(7.3, 287.05, 294.35)


def test_rerank_locks_rank_one_and_ignores_flat_scores():
    assert sn.rerank(['a', 'b', 'c'], np.zeros(3), .35) == ['a', 'b', 'c']
    assert sn.rerank(['a', 'b', 'c'], np.array([0., 0., 100.]), 5.)[:2] == ['a', 'c']
    assert sn.rerank(['a', 'b', 'c'], np.array([0., 0., 100.]), 5., lock1=False)[0] == 'c'


def test_mass_sync_moves_only_wrong_mass_tail():
    cache = {}
    got = sn.mass_sync([KAEMPFEROL, MYRICETIN, LUTEOLIN], mass(LUTEOLIN), 3.0, cache)
    assert got == [KAEMPFEROL, LUTEOLIN, MYRICETIN]


def test_linked_proposes_the_one_step_relative():
    graph = {'k': [('q', .9)], 'q': [('k', .9)]}
    props = sn.linked_proposals(graph, {'k': KAEMPFEROL}, {'k': mass(KAEMPFEROL), 'q': mass(QUERCETIN)})
    assert key(QUERCETIN) in {p[1] for p in props['q']}
    new, added = sn.insert_linked(['x', 'y', 'z'], ['X', 'Y', 'Z'], props['q'], slot=3, max_new=2)
    assert new[:2] == ['x', 'y'] and added >= 1


def test_library_overlay_tiers():
    hit = ('K', 'new', .85)
    assert sn.library_overlay(['a', 'b'], ['A', 'B'], hit, .8, .72) == (['new', 'a', 'b'], 'rank1')
    assert sn.library_overlay(['a', 'b'], ['A', 'B'], ('K', 'new', .75), .8, .72) == (['a', 'new', 'b'], 'rank2')
    assert sn.library_overlay(['a', 'b', 'c'], ['A', 'B', 'K'], hit, .8, .72) == (['c', 'a', 'b'], 'rank1')
    assert sn.library_overlay(['a', 'b'], ['K', 'B'], hit, .8, .72) == (['a', 'b'], '')
    assert sn.library_overlay(['a'], ['A'], ('K', 'x', .5), .8, .72) == (['a'], '')


def test_check_runs_end_to_end(world, tmp_path):
    metrics = sn.check(CFG, world, tmp_path / 'out152', {})
    assert metrics['molecules'] == 2 and metrics['graph_edges'] == 1
    assert metrics['mass_sync']['truth_sunk'] == 0
    assert metrics['linked']['masked']['max'] >= 1  # a library-backed solved neighbour recovers a masked answer
    assert metrics['linked']['present']['mean_delta'] <= 0  # nothing to gain when the answer is already listed
    assert metrics['library']['rank1']['n'] == 2 and metrics['library']['rank1']['right'] == 2
    assert metrics['library']['rank1']['by_source'] == {'gnps': {'n': 2, 'right': 2}}
    assert metrics['with_anchors'] == 2  # myricetin only: the examples' own keys are not anchors
    assert set(metrics['replay']) == {'network', 'anchors', 'mass_sync', 'library', 'network_free', 'all'}
    assert metrics['verdict'] in ('NETWORK_READY', 'NETWORK_NOT_READY')
    assert (tmp_path / 'out152' / 'exp152_votes.parquet').exists()


def test_board_canary_and_order():
    from casmi import layer_board as lb
    cfg = dict(min_changed=2, max_leader_share=0.1)
    lb.canary(dict(changed=5, leaders_changed=1, molecules=100), cfg)
    with pytest.raises(RuntimeError):
        lb.canary(dict(changed=1, leaders_changed=0, molecules=100), cfg)
    with pytest.raises(RuntimeError):
        lb.canary(dict(changed=50, leaders_changed=11, molecules=100), cfg)
    assert set(lb.ORDER) == set(sn.LAYERS) | {'aprior', 'npx', 'e180x'}


def test_backed_seeds_need_the_leader_itself():
    from casmi.metric import smiles_to_inchikey14 as k
    hits = {'a': (key(QUERCETIN), QUERCETIN, .9), 'b': (key(QUERCETIN), QUERCETIN, .9), 'c': (key(KAEMPFEROL), KAEMPFEROL, .7)}
    lists = {'a': [QUERCETIN, LUTEOLIN], 'b': [LUTEOLIN, QUERCETIN], 'c': [KAEMPFEROL]}
    assert sn.backed_seeds(lists, hits, k, .8) == {'a': QUERCETIN}


def test_library_search_filters_mass_before_the_top_hits():
    q = {'m': {'[M+H]+': sn.merge_spectrum([(FRAGS, np.linspace(1, .3, 8), mass(KAEMPFEROL) + 1.007276)])}}
    wrong = [sn.merge_spectrum([(FRAGS, np.linspace(1, .3, 8), 400. + i)]) for i in range(6)]
    right = sn.merge_spectrum([(FRAGS[:6], np.linspace(1, .3, 6), mass(KAEMPFEROL) + 1.007276)])
    library = {'[M+H]+': dict(keys=[f'W{i}' for i in range(6)] + [key(KAEMPFEROL)], spectra=wrong + [right])}
    structures = {key(KAEMPFEROL): KAEMPFEROL, **{f'W{i}': MYRICETIN for i in range(6)}}
    hits = sn.library_search(q, library, structures, {'m': mass(KAEMPFEROL)}, dict(CFG, lib_tau_rank2=0.5))
    assert hits['m'][0] == key(KAEMPFEROL)
