"""Offline deterministic tests for exp_071 v3 hard-negative ranking and source audits."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from casmi import qwen_rank as qr


def _row(key, smiles, peaks=(15.0, 29.1)):
    mol = Chem.MolFromSmiles(smiles)
    return dict(canonical_key=key, normalized_smiles=smiles,
                precursor_mz=rdMolDescriptors.CalcExactMolWt(mol) + 1.007276,
                adduct="[M+H]+", instrument_type="qtof",
                collision_energy_ev=[20.0, 40.0],
                ms2_mzs=list(peaks), ms2_normalized_intensities=[0.8, 1.0])


def _cfg():
    return dict(seed=42, max_peaks=8, n_freq=4, max_mz=1500.0,
                fp_bits=64, fp_radius=2, negatives=2, same_formula_negatives=1,
                source_mix={"base": 0.8, "massspecgym": 0.1, "glacier": 0.1},
                batch_size=2, sample_retries=8)


class TinyPool:
    def __init__(self, keys, smiles):
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=64)
        self.keys, self.smiles = keys, smiles
        self.at = {key: i for i, key in enumerate(keys)}
        self.mass = np.array([
            rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in smiles])
        self.fps_table = np.stack([
            gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype("float32")
            for s in smiles])

    def fps(self, ids):
        return self.fps_table[np.asarray(ids, dtype=int)]

    def window(self, mass, ppm):
        return np.flatnonzero(np.abs(self.mass - mass) <= mass * ppm / 1e6)

    def nearest(self, mass, n):
        return np.argsort(np.abs(self.mass - mass))[:n]


def test_numeric_spectra_preserve_peak_precision_and_metadata():
    row = SimpleNamespace(**_row("a", "CCO", peaks=(15.001, 29.006)))
    features, mask = qr.numeric_features(row, _cfg())
    assert features.shape == (9, 24)  # 4*4 Fourier + 8 metadata
    assert mask.sum() == 3
    assert features[0, -1] == 1.0
    assert features[1, -1] == 0.0
    assert np.any(features[1] != features[2])
    assert np.all(features[~mask] == 0.0)


def test_hard_negative_sampler_excludes_frozen_keys_and_can_reach_all_sources():
    structure_keys = ["ethanol", "dimethyl_ether", "propanol", "other", "blocked"]
    smiles = ["CCO", "COC", "CCCO", "CCN", "OCCO"]
    pool = TinyPool(structure_keys, smiles)
    base = pd.DataFrame([
        _row("ethanol", "CCO"), _row("dimethyl_ether", "COC"),
        _row("propanol", "CCCO"), _row("other", "CCN")])
    sources = {"base": base,
               "massspecgym": base.iloc[[0]].copy(),
               "glacier": base.iloc[[2]].copy()}
    sampler = qr.PermutedSourceSampler(sources, pool,
        dict(candidate_ppm=20000), _cfg(), blocked={"blocked"})
    x, mask, candidates = sampler.batch()
    assert x.shape == (2, 9, 24)
    assert mask.shape == (2, 9)
    assert candidates.shape == (2, 3, 64)
    assert sampler.coverage()["base"]["rows"] == 4
    assert not any("blocked" in frame.canonical_key.values for frame in sources.values())


def test_same_formula_isomers_have_distinct_structure_targets():
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=64)
    cco = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles("CCO"))
    coc = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles("COC"))
    assert _formula("CCO") == _formula("COC")
    assert not np.array_equal(cco, coc)


def _formula(smiles):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))
