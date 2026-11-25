"""exp_148 (test-set families) and exp_149 (glycoside cover) on small flavonoid sets, without the competition data."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import glycoside_cover as gc, set_families as tf

Chem = pytest.importorskip('rdkit.Chem')

QUERCETIN = 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12'
KAEMPFEROL = 'O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12'
ISORHAMNETIN = 'COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O'
ISOQUERCITRIN = 'OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O'
RUTIN = 'CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O'
VITEXIN = 'OCC1OC(c2c(O)cc(O)c3c(=O)cc(-c4ccc(O)cc4)oc23)C(O)C(O)C1O'
DIGLUCOSIDE = 'OCC1OC(Oc2cc(O)c3c(=O)c(OC4OC(CO)C(O)C(O)C4O)c(-c4ccc(O)c(O)c4)oc3c2)C(O)C(O)C1O'
SALICIN = 'OCc1ccccc1OC1OC(CO)C(O)C(O)C1O'
SUCROSE = 'OCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O'
CAFFEINE = 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'


def key(smiles):
    return tf.mol_key(Chem.MolFromSmiles(smiles))


def mass(smiles):
    from rdkit.Chem.Descriptors import ExactMolWt
    return ExactMolWt(Chem.MolFromSmiles(smiles))


# --------------------------------------------------------------------------- exp_148 edits

def test_deltas_match_the_add_templates():
    """Each ADD template adds exactly its delta's mass to the structure it edits."""
    probes = {'hydrogenation': 'C=CCc1ccccc1O', 'methyl': 'NCCc1ccc(O)cc1'}
    for name, templates in tf.ADD.items():
        seed = tf.plain(probes.get(name, 'OCc1ccccc1'))
        products = [p for rxn in tf.reactions(name) for ps in rxn.RunReactants((seed,)) for p in ps]
        assert products, name
        for p in products:
            Chem.SanitizeMol(p)
            from rdkit.Chem.Descriptors import ExactMolWt
            assert abs(ExactMolWt(p) - ExactMolWt(seed) - tf.DELTAS[name]) < 1e-4, name


@pytest.mark.parametrize('light, heavy, name', [
    (QUERCETIN, ISOQUERCITRIN, 'hexose'), (QUERCETIN, ISORHAMNETIN, 'methyl'), (KAEMPFEROL, QUERCETIN, 'oxygen'),
    (ISOQUERCITRIN, RUTIN, 'deoxyhexose')])
def test_one_step_edits_make_the_partner_both_ways(light, heavy, name):
    up = tf.edit_keys(tf.plain(light), name, 'add')
    down = tf.edit_keys(tf.plain(heavy), name, 'remove')
    assert key(heavy) in up and key(light) in down
    assert 1 <= len(up) <= 25


def test_edits_do_not_invent_partners():
    assert key(CAFFEINE) not in tf.edit_keys(tf.plain(QUERCETIN), 'hexose', 'add')
    assert tf.edit_keys(tf.plain(QUERCETIN), 'hydrogenation', 'remove') == set()
    assert tf.edit_keys(tf.plain(QUERCETIN), 'hexose', 'remove') == set()


def test_expected_rr_of_a_uniform_cover():
    assert tf.expected_rr(1) == 1.0 and tf.expected_rr(0) == 0.0
    assert tf.expected_rr(4) == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert tf.expected_rr(4, 1) == pytest.approx((1 / 2 + 1 / 3 + 1 / 4 + 1 / 5) / 4)


def test_delta_hits_orders_seed_and_target():
    hits = tf.delta_hits([mass(QUERCETIN), mass(ISOQUERCITRIN), mass(CAFFEINE)], 0.003)
    assert set(hits) == {(0, 1, 'hexose', 'add'), (1, 0, 'hexose', 'remove')}


# --------------------------------------------------------------------------- exp_148 spectra

def test_modified_cosine_matches_direct_and_shifted_peaks():
    a = tf.clean_peaks([153.018, 229.050, 257.045, 303.050], [0.3, 0.2, 0.4, 1.0], 465.103) + (465.103,)
    assert tf.modified_cosine(a, a) == pytest.approx(1.0)
    shifted = tf.clean_peaks([153.018 + 162.053, 229.050 + 162.053, 257.045 + 162.053, 303.050 + 162.053],
                             [0.3, 0.2, 0.4, 1.0], 627.156) + (627.156,)
    assert tf.modified_cosine(a, shifted) == pytest.approx(1.0)
    other = tf.clean_peaks([100.0, 120.0], [1.0, 1.0], 465.103) + (465.103,)
    assert tf.modified_cosine(a, other) == 0.0


def test_clean_peaks_drops_the_precursor_and_keeps_unit_norm():
    mz, w = tf.clean_peaks([100.0, 200.0, 464.9, 465.1], [1.0, 4.0, 9.0, 9.0], 465.1)
    assert list(mz) == [100.0, 200.0] and np.linalg.norm(w) == pytest.approx(1.0)


def test_best_cosine_compares_only_the_same_mode():
    a = tf.clean_peaks([100.0, 150.0], [1.0, 1.0], 300.0) + (300.0,)
    assert tf.best_cosine([('positive', a)], [('negative', a)], 0.02) == 0.0
    assert tf.best_cosine([('positive', a)], [('negative', a), ('positive', a)], 0.02) == pytest.approx(1.0)


# --------------------------------------------------------------------------- exp_149 split and cover

@pytest.mark.parametrize('smiles, blocks, k', [
    (ISOQUERCITRIN, 1, 5), (RUTIN, 1, 5), (VITEXIN, 1, 5), (DIGLUCOSIDE, 2, 10), (SALICIN, 1, 2)])
def test_cover_holds_the_answer(smiles, blocks, k):
    mol = tf.plain(smiles)
    parts = gc.split(mol)
    assert parts is not None and parts['n_blocks'] == blocks
    keys, sites, capped = gc.cover(parts)
    assert key(smiles) in keys and len(keys) == k and not capped


def test_rutin_keeps_its_disaccharide_whole():
    """The rhamnose on glucose C6 is part of the block: the C5 CH2 and the 1->6 oxygen are not cut."""
    parts = gc.split(tf.plain(RUTIN))
    assert parts['site_types'] == ['O'] and parts['sugars'] == 2
    assert key(Chem.MolToSmiles(parts['aglycone'])) == key(QUERCETIN)


def test_vitexin_is_a_c_glycoside_on_an_aromatic_carbon():
    parts = gc.split(tf.plain(VITEXIN))
    assert parts['site_types'] == ['Car'] and key(Chem.MolToSmiles(parts['aglycone'])) == key('O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12')


@pytest.mark.parametrize('smiles', [QUERCETIN, CAFFEINE, 'OCC1OC(O)C(O)C(O)C1O', SUCROSE])
def test_non_glycosides_are_not_split(smiles):
    assert gc.split(tf.plain(smiles)) is None


def test_sugar_loss_visible_reads_the_aglycone_ion():
    spec = [('positive', tf.clean_peaks([153.018, 303.050], [0.2, 1.0], 465.103) + (465.103,))]
    assert gc.sugar_loss_visible(spec, [tf.DELTAS['hexose']], 0.02, 0.05)
    assert not gc.sugar_loss_visible(spec, [tf.DELTAS['pentose']], 0.02, 0.05)
    assert not gc.sugar_loss_visible(spec, [tf.DELTAS['hexose']], 0.02, 1.5)


# --------------------------------------------------------------------------- end to end

AGLY = [153.018, 229.050, 257.045]


def spectrum_rows():
    """[M+H]+ spectra: the glycosides show the quercetin ion and its fragments; caffeine shares nothing."""
    def row(smiles, peaks, ints, lib=tf.ENVEDA, adduct='[M+H]+', mode='positive'):
        return dict(inchikey14=key(smiles), normalized_smiles=smiles, ingest_lib=lib, precursor_mz=mass(smiles) + 1.007276,
                    adduct=adduct, ionization_mode=mode, ms2_mzs=list(peaks), ms2_normalized_intensities=list(ints))
    q = mass(QUERCETIN) + 1.007276
    return pd.DataFrame([
        row(QUERCETIN, AGLY, [0.4, 0.3, 1.0]),
        row(QUERCETIN, AGLY, [0.4, 0.3, 1.0], lib='MSnLib'),
        row(ISOQUERCITRIN, AGLY + [q], [0.4, 0.3, 0.5, 1.0]),
        row(RUTIN, AGLY + [q, q + tf.DELTAS['hexose']], [0.4, 0.3, 0.5, 1.0, 0.1]),
        row(ISORHAMNETIN, [167.034, 243.066, 271.061], [0.4, 0.3, 1.0]),
        row(KAEMPFEROL, [153.018, 121.029, 213.055], [1.0, 0.4, 0.3]),
        row(CAFFEINE, [138.066, 110.071], [1.0, 0.2]),
        row(CAFFEINE, [138.066], [1.0], lib='MSnLib'),
    ])


FAMILY_CFG = dict(library=tf.ENVEDA, train_path=None, structure_tol_da=0.003, pair_ppm=10.0, fragment_tol_da=0.02,
                  related_tanimoto=0.5, cosine_thresholds=[0.5, 0.7], scenario_cosine=0.5, hidden_c3_share=0.39,
                  partner_solve_rates=[0.5, 0.75], common_bar=0.2, some_bar=0.08)
COVER_CFG = dict(library=tf.ENVEDA, train_path=None, pool='workflow/pool_v1', fragment_tol_da=0.02, min_intensity=0.02,
                 enumeration_limit=2000, max_k=12, hidden_c3_share=0.39, aglycone_pick_rates=[0.5, 0.75], worth_bar=0.15,
                 narrow_bar=0.05)


@pytest.fixture
def world(tmp_path):
    train = tmp_path / 'train.parquet'
    spectrum_rows().to_parquet(train, index=False)
    pool = tmp_path / 'work' / 'workflow' / 'pool_v1'
    pool.mkdir(parents=True)
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    pd.DataFrame(dict(key=[key(s) for s in (QUERCETIN, CAFFEINE)],
                      formula=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in (QUERCETIN, CAFFEINE)])).to_parquet(pool / 'pool.parquet', index=False)
    return SimpleNamespace(WORK=str(tmp_path / 'work'), TRAIN_PARQUET=str(train))


def test_load_cohort_reads_one_row_per_structure(world):
    cohort = tf.load_cohort(world.TRAIN_PARQUET)
    assert len(cohort) == 6 and cohort.metric_key.notna().all()
    proxy = dict(zip(cohort.smiles, cohort.proxy))
    assert proxy[QUERCETIN] == 'C1_other_library' and proxy[RUTIN] == 'C2C3_enveda_only'
    assert np.allclose(cohort.observed_mass, cohort.exact_mass, atol=1e-3)


def test_families_run_finds_the_flavonol_family(world, tmp_path):
    metrics = tf.run(FAMILY_CFG, world, tmp_path / 'out148', {})
    per = pd.read_parquet(tmp_path / 'out148' / 'exp148_per_molecule.parquet')
    seedable = dict(zip(per.key, per.seedable))
    for s in (QUERCETIN, ISOQUERCITRIN, RUTIN, ISORHAMNETIN, KAEMPFEROL):
        assert seedable[key(s)], s
    assert not seedable[key(CAFFEINE)]
    assert metrics['groups']['all']['seedable'] == pytest.approx(5 / 6) and metrics['verdict'] == 'FAMILIES_COMMON'
    spectral = pd.read_parquet(tmp_path / 'out148' / 'exp148_spectral_pairs.parquet')
    pair = spectral[(spectral.light == key(QUERCETIN)) & (spectral.heavy == key(ISOQUERCITRIN))]
    assert len(pair) == 1 and 0.5 < pair.cosine.iloc[0] < 1  # the aglycone ion matches only quercetin's dropped precursor
    assert metrics['spectral']['0.5']['recall'] > 0 and set(metrics['scenario']['gain_by_partner_solve_rate']) == {'0.5', '0.75'}


def test_glycoside_run_measures_share_and_cover(world, tmp_path):
    metrics = gc.run(COVER_CFG, world, tmp_path / 'out149', {})
    table = pd.read_parquet(tmp_path / 'out149' / 'exp149_glycosides.parquet').set_index('key')
    assert list(table.columns) == [c for c in gc.COLUMNS if c != 'key']
    assert table.loc[key(ISOQUERCITRIN), 'glycoside'] and table.loc[key(RUTIN), 'glycoside']
    assert not table.loc[key(QUERCETIN), 'glycoside']
    assert table.loc[key(ISOQUERCITRIN), 'aglycone_in_pool'] and table.loc[key(ISOQUERCITRIN), 'own_loss_visible']
    assert table.loc[key(RUTIN), 'k'] == 5 and table.loc[key(RUTIN), 'answer_in_cover']
    assert metrics['glycosides'] == 2 and metrics['cover_check'] == 1.0 and metrics['usable'] == 2
    assert metrics['usable_share'] == pytest.approx(2 / 6) and metrics['verdict'] == 'COVER_WORTH_BUILDING'
    assert metrics['sugar_flag']['tpr'] == 1.0


def test_workers_give_the_serial_answer(world):
    cohort = tf.load_cohort(world.TRAIN_PARQUET)
    serial = tf.structure_pairs(cohort, 0.003, workers=1)
    forked = tf.structure_pairs(cohort, 0.003, workers=2)
    pd.testing.assert_frame_equal(serial, forked)
    pool = pd.read_parquet(Path(world.WORK) / 'workflow' / 'pool_v1' / 'pool.parquet')
    a = gc.analyse(cohort, pool, dict(COVER_CFG, workers=1))
    b = gc.analyse(cohort, pool, dict(COVER_CFG, workers=2))
    pd.testing.assert_frame_equal(a, b)
