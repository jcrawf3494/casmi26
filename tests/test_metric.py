"""casmi.metric must agree with the host metric (Kaggle 'casmi-mean-reciprocal-rank', v14)."""
import pytest

pytest.importorskip("rdkit")

from casmi.metric import dedupe_candidates, reciprocal_rank, smiles_to_inchikey14


def test_stereo_stripped_before_tautomer_canonicalization():
    # The stereocentre pins the enone double bond. The host metric strips stereo first and
    # scores this pair as a match; canonicalizing the tautomer first gives two different keys.
    plain = "C=C(C)C1CCC2CCC(=O)C=C2C1"
    stereo = "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"
    assert smiles_to_inchikey14(plain) == smiles_to_inchikey14(stereo) == "UMCVTKGFWFSNGJ"
    assert reciprocal_rank([stereo], plain) == 1.0
    assert dedupe_candidates([plain, stereo, "CCO"]) == [plain, "CCO"]


def test_host_metric_docstring_cases():
    assert reciprocal_rank(["CCO", "CC(=O)O"], "CCO") == 1.0
    assert reciprocal_rank(["CC(=O)O", "c1ccccc1"], "c1ccccc1") == 0.5
    assert reciprocal_rank(["CC(N)C(=O)O"], "C[C@H](N)C(=O)O") == 1.0
