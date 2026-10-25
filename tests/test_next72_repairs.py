"""PR #114 follow-ups: seeded 2-switch order, fair beam budget, real blind baseline (2026-10-25)."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi import ranker_prod as rp, ranking_probe as rk, repair_probe as rep
from casmi.metric import smiles_to_inchikey14

RCFG = dict(fp_bits=256, fp_radius=2, candidate_ppm=10)
SMI = 'OC(=O)CCc1ccc(O)c(OC)c1'          # ferulic-acid-like: enough bonds to truncate


def test_seeded_switch_order_is_reproducible_formula_preserving_and_not_the_prefix():
    formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(SMI))
    a, _ = rep.switches(SMI, 10000, 12, 60., seed=42)
    b, _ = rep.switches(SMI, 10000, 12, 60., seed=42)
    prefix, diag = rep.switches(SMI, 10000, 12, 60.)
    assert a == b and len(a) == 12 and diag['truncated']
    assert all(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) == formula for s in a)
    assert set(a) != set(prefix)           # a capped seeded expansion is a sample, not the head
    assert rep.switches(SMI, 10000, 12, 60., seed=7)[0] != a


def test_beam_reaches_its_nominal_depth_when_depth_one_could_spend_the_whole_budget():
    rng = np.random.default_rng(0)
    embedding = (rng.normal(size=256), rng.normal(size=256))
    mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(SMI))
    cfg = dict(seed=42, search_depth=2, beam_width=4, search_evaluations=40, search_seconds=60.,
               switch_attempts=10000, switch_unique=64, expansion_seconds=10., include_h=True)
    out, diag = rep.beam([SMI, 'COc1cc(CCC(=O)O)ccc1O'], embedding, mass, 'switch', cfg, RCFG)
    assert diag['depth_reached'] == 2 and diag['evaluations'] <= 40
    assert {r['depth'] for r in out} == {1, 2}


def test_blind_baseline_is_a_structure_prior_not_key_order():
    smiles = ['CCCCCCO', 'CCCCC(C)O', 'CCCC(C)CO', 'CC(C)(C)CCO', 'CCC(C)(C)CO', 'OCC(C)C(C)C']
    keys = [smiles_to_inchikey14(s) for s in smiles]
    mass = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in smiles]
    frame = pd.DataFrame(dict(canonical_key=keys, smiles=smiles, mass=mass,
                              source=['train'] * 4 + ['external'] * 2)).sort_values('mass', kind='stable')
    packed, _ = rp.packed_fingerprints(frame.smiles.tolist(), 256, 2)
    pool = rp.Pool(frame.reset_index(drop=True), packed, 256)
    weights = rk.prevalence_weights(pool)
    assert weights.shape == (256,) and np.isfinite(weights).all()
    ids = np.arange(len(pool.keys))
    row = rk.same_formula_row(pool.keys[0], pool.smiles[0], ids, np.zeros(len(ids)), pool, 256, 2, weights)
    prior = pool.fps(ids) @ weights
    expected = sorted(ids, key=lambda i: (-float(prior[i]), pool.keys[i]))
    assert row['blind_rr'] == 1. / (expected.index(0) + 1)
    assert row['keyorder_rr'] == 1. / (sorted(ids, key=lambda i: pool.keys[i]).index(0) + 1)
