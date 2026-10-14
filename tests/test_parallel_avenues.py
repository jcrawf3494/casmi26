"""Focused chemistry and split-shape tests for the parallel experiments."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi import parallel_avenues as pa
from casmi import parallel_train as pt
from casmi.metric import smiles_to_inchikey14


def test_one_edit_proposals_reach_an_unseen_exact_structure():
    target = "CCCO"
    mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(target))
    proposals = pa.mass_filtered_edits(["CCO"], mass, ppm=20, limit=256)
    keys = [key for key, _ in proposals]
    assert smiles_to_inchikey14(target) in keys
    assert len(keys) == len(set(keys))
    assert all(abs(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smi)) -
                   mass) <= mass * 20e-6 for _, smi in proposals)


def test_mass_bounded_analog_search_is_stable():
    reference = np.array([[1, 0], [0.8, 0.6], [1, 0]], dtype=np.float16)
    matches = pa.top_analogs([1, 0], reference, [100, 105, 300], 100, 10, 2,
                              block_size=1)
    assert [index for _, index in matches] == [0, 1]


def test_fragment_score_explains_a_constructed_peak():
    ions = pa.fragment_masses("CCO", max_cuts=1)
    assert len(ions)
    row = type("Row", (), {
        "adduct": "[M+H]+", "ionization_mode": "positive",
        "ms2_mzs": [float(ions[0] + pa.PROTON_MASS)],
        "ms2_normalized_intensities": [1.0],
    })()
    cfg = dict(max_cuts=1, max_bonds=64, max_fragments=4096,
               hydrogen_transfer=2, supported_adducts=("[M+H]+",),
               score_peaks=30, fragment_da=.02, fragment_ppm=20.)
    assert pa.fragment_explanation_score("CCO", [row], cfg) > 0
    cfg["supported_adducts"] = ("[M-H]-",)
    assert pa.fragment_explanation_score("CCO", [row], cfg) == 0


def test_pair_builder_uses_two_rows_without_spectrum_id_column():
    frame = pd.DataFrame({
        "adduct": ["[M+H]+", "[M+Na]+"],
        "precursor_mz": [47.049, 69.031],
        "ms2_mzs": [[31.0, 29.0], [31.0, 45.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [0.7, 1.0]],
    })
    cfg = dict(n_bins=64, bin_da=1.0, max_peaks=32)
    pairs = pt.pair_histograms([("key", frame)], cfg)
    assert len(pairs) == 1
    assert pairs[0]["a"].shape == pairs[0]["b"].shape == (128,)
    assert np.isfinite(pairs[0]["mass"])
