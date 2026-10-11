"""MRR@25 metric replicating the competition scoring.

Match rule: prediction and answer have stereochemistry removed, are tautomer-canonicalized with RDKit
(pin rdkit==2026.03.3 to match the host metric), reduced to the first
block of their InChIKey (InChIKey14), and compared.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Mapping, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
MAX_GUESSES = 25


@lru_cache(maxsize=1_000_000)
def smiles_to_inchikey14(smiles: str) -> str | None:
    """SMILES -> tautomer-canonical InChIKey14, or None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        # Strip stereo BEFORE the tautomer step, as the host metric does: a stereocentre can pin
        # a double bond, so the same skeleton with and without it can canonicalize to different
        # tautomers (different InChIKey14s).
        Chem.RemoveStereochemistry(mol)
        mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def dedupe_candidates(smiles_list: Sequence[str], max_n: int = MAX_GUESSES) -> list[str]:
    """Order-preserving dedupe by InChIKey14; drops unparseable SMILES; caps at max_n."""
    seen: set[str] = set()
    out: list[str] = []
    for smi in smiles_list:
        key = smiles_to_inchikey14(smi)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(smi)
        if len(out) == max_n:
            break
    return out


def reciprocal_rank(predictions: Sequence[str], answer_smiles: str) -> float:
    """RR for one molecule: 1/rank of first correct guess (InChIKey14 match), else 0."""
    answer_key = smiles_to_inchikey14(answer_smiles)
    if answer_key is None:
        raise ValueError(f"Unparseable answer SMILES: {answer_smiles!r}")
    for rank, smi in enumerate(predictions[:MAX_GUESSES], start=1):
        if smiles_to_inchikey14(smi) == answer_key:
            return 1.0 / rank
    return 0.0


def mrr_at_25(
    predictions: Mapping[str, Sequence[str]],
    answers: Mapping[str, str],
    classes: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """MRR@25 overall and, if `classes` (molecule_id -> 'C1'/'C2'/'C3') given, per class."""
    per_class: dict[str, list[float]] = {}
    scores: list[float] = []
    for mol_id, answer in answers.items():
        rr = reciprocal_rank(predictions.get(mol_id, ()), answer)
        scores.append(rr)
        if classes is not None:
            per_class.setdefault(classes.get(mol_id, "?"), []).append(rr)
    result = {"all": sum(scores) / len(scores) if scores else 0.0}
    for cls, vals in sorted(per_class.items()):
        result[cls] = sum(vals) / len(vals)
    return result


def _self_test() -> None:
    # Both stereo forms of glucose must reduce to the same key (per competition doc).
    a = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
    b = "OCC1OC(O)C(O)C(O)C1O"
    k1, k2 = smiles_to_inchikey14(a), smiles_to_inchikey14(b)
    assert k1 == k2 == "WQZGKKKJIJFFOK", (k1, k2)
    assert reciprocal_rank([b, "CCO"], a) == 1.0
    assert reciprocal_rank(["CCO", b], a) == 0.5
    assert reciprocal_rank(["CCO"], a) == 0.0
    assert dedupe_candidates([a, b, "CCO"]) == [a, "CCO"]
    # Host-metric regression case: the stereocentre pins the enone, so without stripping stereo
    # first these canonicalize to UMCVTKGFWFSNGJ vs PUSIBJUZNMNGHT.
    c, d = "C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"
    assert smiles_to_inchikey14(c) == smiles_to_inchikey14(d) == "UMCVTKGFWFSNGJ"
    print("metric self-test OK")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        _self_test()
