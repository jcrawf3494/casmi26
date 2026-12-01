"""exp_150/151 priors (APRIOR, NPX, E180X) on a small synthetic world, without the competition data."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import np_priors as npp

Chem = pytest.importorskip('rdkit.Chem')
pytest.importorskip('sklearn')

ACIDS = ['OC(=O)c1ccccc1', 'OC(=O)CCc1ccccc1', 'OC(=O)c1ccc(Cl)cc1', 'OC(=O)c1ccc(C)cc1', 'OC(=O)CCCCc1ccccc1',
         'OC(=O)c1cccc(F)c1', 'OC(=O)c1ccc(Br)cc1', 'OC(=O)Cc1ccc(F)cc1', 'OC(=O)c1ccc(N(C)C)cc1', 'OC(=O)c1cc(Cl)cc(Cl)c1']
BASES = ['CN(C)CCc1ccccc1', 'CN(C)CCCc1ccc(Cl)cc1', 'NCCc1ccc(F)cc1', 'CN1CCN(c2ccccc2)CC1', 'CCN(CC)CCc1ccccc1',
         'c1ccc(CN2CCCC2)cc1', 'CN(C)Cc1ccc(Br)cc1', 'NCc1ccc(Cl)cc1', 'CN1CCC(c2ccccc2)CC1', 'c1ccc(N2CCNCC2)cc1']
NATURAL = ['O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12', 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12',
           'OCC1OC(Oc2ccccc2CO)C(O)C(O)C1O', 'COc1cc(C=CC(=O)O)ccc1O', 'CC(C)=CCc1c(O)cc(O)c2c1OC(c1ccccc1)CC2=O',
           'OC1CC(O)(C(=O)O)CC(O)C1O', 'CC1CCC2(C)CCC3(C)C(=CCC4C3CCC3C(C)(C)C(O)CCC34C)C2C1C',
           'O=C(O)C=Cc1ccc(O)c(O)c1', 'Oc1cc(O)c2c(c1)OC(c1ccc(O)c(O)c1)C(O)C2', 'CC(=O)OC1CC2CCC1(C)C2(C)C']
ENVEDA = ['O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12', 'COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O']


def key(s):
    return npp._key_job(s)


@pytest.fixture
def world(tmp_path):
    rows = []
    for s in ACIDS:
        rows += [dict(inchikey14=key(s), normalized_smiles=s, ingest_lib='enveda-180', adduct='[M-H]-'),
                 dict(inchikey14=key(s), normalized_smiles=s, ingest_lib='enveda-180', adduct='[M+H]+')]
    for s in BASES:
        rows += [dict(inchikey14=key(s), normalized_smiles=s, ingest_lib='enveda-180', adduct='[M+H]+')]
    for s in ENVEDA:
        rows += [dict(inchikey14=key(s), normalized_smiles=s, ingest_lib='enveda-np-examples', adduct='[M+H]+'),
                 dict(inchikey14=key(s), normalized_smiles=s, ingest_lib='enveda-np-examples', adduct='[M-H]-')]
    train = tmp_path / 'train.parquet'; pd.DataFrame(rows).to_parquet(train, index=False)
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    pool_smiles = [(s, 'external') for s in NATURAL] + [(s, 'competition') for s in ACIDS + BASES]
    # same-formula decoys for the two Enveda examples
    pool_smiles += [('O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12', 'external'), ('COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O)cc1O', 'external'),
                    ('O=C(O)c1ccc(O)c(-c2cc(O)cc(O)c2)c1O', 'competition'), ('O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12', 'external'),
                    ('COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O', 'external')]
    frame = []
    for s, src in pool_smiles:
        m = Chem.MolFromSmiles(s)
        frame.append(dict(key=key(s), smiles=s, mass=ExactMolWt(m), formula=CalcMolFormula(m), source=src))
    pool = tmp_path / 'work' / 'workflow' / 'pool_v1'; pool.mkdir(parents=True)
    pd.DataFrame(frame).drop_duplicates('key').to_parquet(pool / 'pool.parquet', index=False)
    # registered COCONUT table: the naturals, the Enveda answers, and ACIDS[1], an enveda-180 structure that is
    # also a natural product (the union pool keeps its competition row, so its source column would miss it)
    coconut = tmp_path / 'work' / 'candidates' / 'casmi26-coconut-pool'; coconut.mkdir(parents=True)
    nat = NATURAL + ENVEDA + [ACIDS[1]]
    pd.DataFrame(dict(canonical_key=[key(s) for s in nat], smiles=nat)).to_parquet(coconut / 'coconut_pool.parquet', index=False)
    # a frozen exp_089-style union: 0.481 lists with the answer at rank 2, roles calibration and report
    union = tmp_path / 'work' / 'union'; bench = tmp_path / 'work' / 'bench' / 'baseline_input'; bench.mkdir(parents=True); union.mkdir()
    feats, queries, spectra = [], [], []
    for i, (answer, decoys) in enumerate([(NATURAL[0], [ACIDS[2], NATURAL[3]]), (NATURAL[1], [BASES[2], NATURAL[4]]),
                                          (NATURAL[2], [ACIDS[4], NATURAL[5]]), (NATURAL[7], [BASES[4], NATURAL[6]])]):
        mid = f'u{i}'; order = [decoys[0], answer, decoys[1]]
        feats += [dict(molecule_id=mid, candidate_key=key(s), smiles=s, baseline_rank=r + 1) for r, s in enumerate(order)]
        queries.append(dict(molecule_id=mid, answer_key=key(answer), role='calibration' if i < 2 else 'report', novelty_proxy='C2',
                            in_database=True, in_window=True, source='gnps'))
        spectra.append(dict(molecule_id=mid, adduct='[M+H]+'))
    pd.DataFrame(feats).to_parquet(union / 'features.parquet', index=False)
    pd.DataFrame(queries).to_parquet(union / 'queries.parquet', index=False)
    pd.DataFrame(spectra).to_parquet(bench / 'test.parquet', index=False)
    import json
    (union / 'inputs.json').write_text(json.dumps(dict(benchmark=str(bench.parent))))
    return SimpleNamespace(WORK=str(tmp_path / 'work'), TRAIN_PARQUET=str(train))


CFG = dict(seed=42, workers=1, fp_bits=256, aprior_train=1000, gbm_rounds=30, min_leaf=2, npx_train_per_class=1000, npx_holdout=4,
           aprior_lam=0.5, npx_lam=0.35, clip=4.0, npx_leader_p=0.02, npx_swap_p=0.6, pool='workflow/pool_v1',
           train_path=None, decoy_ppm=10.0, max_len=25, bootstrap_draws=50, replay_draws=3, auc_bar=0.55,
           coconut_pool='candidates/casmi26-coconut-pool/coconut_pool.parquet', union_run='union', aprior_mode='observed',
           npx_leader_swap=False)


def coconut(world):
    return npp.coconut_table(world.WORK + '/candidates/casmi26-coconut-pool/coconut_pool.parquet')


def test_features_have_the_declared_width_and_fail_soft():
    x, mask = npp.featurize(['CCO', 'not a smiles', ''], bits=256)
    assert x.shape == (3, npp.n_features(256)) and list(mask) == [True, False, False]


def test_auc_and_adduct_ll():
    assert npp.auc([0.9, 0.8, 0.1], [1, 0, 0]) == 1.0
    assert npp.auc([0.5, 0.5], [1, 0]) == 0.5
    p = np.array([[0.9, 0.9, np.nan, 0.1], [0.9, 0.1, np.nan, 0.1]])
    ll = npp.adduct_ll(p, {'[M+H]+', '[M-H]-'})
    assert ll[0] > ll[1]
    # observed-only: a missing adduct the model expects costs nothing
    q = np.array([[0.9, np.nan, np.nan, 0.9], [0.9, np.nan, np.nan, 0.1]])
    assert npp.adduct_ll(q, {'[M+H]+'}, mode='observed')[0] == npp.adduct_ll(q, {'[M+H]+'}, mode='observed')[1]
    assert npp.adduct_ll(q, {'[M+H]+'}, mode='full')[0] < npp.adduct_ll(q, {'[M+H]+'}, mode='full')[1]


def test_reorder_tail_locks_rank_one():
    assert npp.reorder_tail(4, np.array([0., 0., 0., 10.]))[:2] == [0, 3]
    assert npp.reorder_tail(3, np.zeros(3)) == [0, 1, 2]


def test_priors_learn_adducts_np_and_the_e180x_set(world):
    train = npp.read_train(world.TRAIN_PARQUET)
    pri = npp.Priors(CFG, train, coconut(world), exclude={key(s) for s in ENVEDA} | {key(ACIDS[0])})
    assert key(ACIDS[0]) in pri.e180x and key(NATURAL[0]) not in pri.e180x  # held out of fits, still in the deploy set
    assert key(ACIDS[1]) not in pri.e180x  # in COCONUT even though the union pool tags it competition
    p, pnp = pri.score([ACIDS[3], BASES[3], NATURAL[1]])
    j = npp.ADDUCTS.index('[M-H]-')
    assert p[0, j] > p[1, j]
    assert pnp[2] > pnp[1]


def test_apply_sinks_synthetic_and_keeps_the_leader_for_aprior(world):
    train = npp.read_train(world.TRAIN_PARQUET)
    pri = npp.Priors(CFG, train, coconut(world))
    lists = {'m1': [NATURAL[0], ACIDS[0], NATURAL[3], BASES[0]], 'm2': [BASES[1], NATURAL[1], ACIDS[2]]}
    new, rep = npp.apply(lists, {'m1': {'[M+H]+'}, 'm2': {'[M+H]+'}}, pri, CFG, ('aprior',))
    assert new['m1'][0] == NATURAL[0] and new['m2'][0] == BASES[1] and sorted(new['m1']) == sorted(lists['m1'])
    new, rep = npp.apply(lists, {}, pri, CFG, ('e180x',))
    assert new['m1'][-2:] == [ACIDS[0], BASES[0]] and new['m2'][0] == NATURAL[1] and rep['e180x_leader'] == 1


def test_check_runs_end_to_end(world, tmp_path):
    metrics = npp.check(CFG, world, tmp_path / 'out150', {})
    assert metrics['enveda']['molecules'] >= 1 and metrics['enveda']['e180x']['true_answers_in_set'] == 0
    assert set(metrics['frozen']) == {'aprior_observed', 'aprior_full', 'npx', 'e180x', 'aprior_npx', 'chosen_aprior_mode'}
    e = metrics['frozen']['e180x']['report']
    assert e['leaders']['lost'] == 0 and e['paired']['delta'] >= 0  # decoys at rank 1 are enveda-180: E180X helps here
    assert metrics['aprior_mode'] in ('observed', 'full')
    assert metrics['verdict'] in ('PRIORS_READY', 'PRIORS_NOT_READY')
    assert (tmp_path / 'out150' / 'exp150_candidates.parquet').exists()
