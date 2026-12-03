"""Offline checks for the Exp_161 family assignment."""
import json
from pathlib import Path
import time
import pandas as pd
from rdkit.Chem import rdMolDescriptors
from casmi import apex_board as board, apex_families, apex_fragments as frag, mined_edits
from casmi.metric import smiles_to_inchikey14

PARENT = "COc1cc(C=O)c(O)cc1F"
PRODUCT = "CCOc1cc(C=O)c(O)cc1F"
ADDUCT = "[M+H]+"


def config(experiment):
    return json.loads((Path(__file__).parents[1] / f"configs/{experiment}.json").read_text())


def exact(smiles):
    return rdMolDescriptors.CalcExactMolWt(mined_edits.prepare(smiles))


def measured(mass, precursor, energy=40):
    return {"adduct": ADDUCT, "precursor_mz": precursor + frag.PROTON,
            "ms2_mzs": [m + frag.PROTON for m in mass],
            "ms2_normalized_intensities": [1.0] * len(mass), "collision_energy_ev": [energy]}


def decoys():
    return ["C" * size + "N" for size in range(1, 26)]


def edited_pair(cfg):
    delta = exact(PRODUCT) - exact(PARENT)
    shifted, unchanged = frag.fragment_pairs(PARENT, PRODUCT, delta, cfg)
    shifted_mass = dict(shifted)
    # Pick reference signals that do not appear in the opposite category.
    changed = sorted(pair for pair in shifted if pair[0] not in dict(unchanged)
                     and pair[1] not in {b for _, b in unchanged})
    anchors = sorted(pair for pair in unchanged if pair[0] not in shifted_mass
                     and pair[1] not in set(shifted_mass.values()))
    parent_peaks, query_peaks = zip(*sorted(set(changed + anchors)))
    offset = cfg["offsets_da"][ADDUCT]
    parent = measured(parent_peaks, exact(PARENT) + offset)
    child = measured(query_peaks, exact(PRODUCT) + offset)
    edit = {"env": "O", "sub_a": "C[*:1]", "sub_b": "CC[*:1]", "delta": delta, "support": 42}
    return parent, child, edit


def test_family_promotes_an_alternate_parent_and_a_novel_child(tmp_path):
    cfg = config("exp_161")
    parent, child, edit = edited_pair(cfg)
    pd.DataFrame([{"molecule_id": "m_parent", **parent},
                  {"molecule_id": "m_child", **child}]).to_parquet(tmp_path / "test.parquet")
    pd.DataFrame([{"normalized_smiles": PARENT, **parent}]).head(0).to_parquet(tmp_path / "train.parquet")
    library = tmp_path / board.EDIT_LIBRARY
    pd.DataFrame([edit]).to_parquet(library)
    output = tmp_path / "submission.csv"
    parent_ranked = [*decoys()[:3], PARENT, *decoys()[3:24]]
    pd.DataFrame([("m_parent", ";".join(parent_ranked)), ("m_child", ";".join(decoys()))],
                 columns=["molecule_id", "smiles"]).to_csv(output, index=False)
    report = board.run(cfg, tmp_path, tmp_path, deadline=time.monotonic() + 30, library=library)
    result = board.read_candidates(output, {"m_parent", "m_child"})
    assert result["m_parent"] == [PARENT, *decoys()[:24]]
    assert smiles_to_inchikey14(result["m_child"][0]) == smiles_to_inchikey14(PRODUCT)
    assert result["m_child"][1:] == decoys()[:24]
    assert report["families_changed"] == 1
    assert report["leaders_changed"] == 2
    assert report["novel_leaders"] == 1


def test_family_requires_a_clear_winner_supported_by_the_chosen_edge():
    cfg = config("exp_161")
    slots = {"a": {"old_a": 0.1, "new_a": 0.9}, "b": {"old_b": 0.1, "new_b": 0.8, "other": 0.8}}
    old = {"a": "old_a", "b": "old_b"}
    edge = ("a", "b")
    assert apex_families.solve_family(slots, {edge: {}}, old, cfg) is None
    tied = {edge: {("new_a", "new_b"): 0.4, ("new_a", "other"): 0.4}}
    assert apex_families.solve_family(slots, tied, old, cfg) is None


def test_exact_anchor_requires_the_leaders_metric_key(tmp_path):
    cfg = config("exp_161")
    parent, _, _ = edited_pair(cfg)
    measured_parent = pd.DataFrame([{"molecule_id": "m_parent", **parent}])
    measured_parent.to_parquet(tmp_path / "test.parquet")
    pd.DataFrame([{"normalized_smiles": PARENT, **parent}]).to_parquet(tmp_path / "train.parquet")
    requests = board.parent_requests(board.test_spectra(tmp_path / "test.parquet", cfg), [0.0])
    _, anchors = board.scan_references(tmp_path / "train.parquet", requests, cfg, time.monotonic() + 30,
                                       leader_keys={"m_parent": smiles_to_inchikey14(PARENT)})
    assert anchors == {"m_parent"}
    _, anchors = board.scan_references(tmp_path / "train.parquet", requests, cfg, time.monotonic() + 30,
                                       leader_keys={"m_parent": smiles_to_inchikey14(PRODUCT)})
    assert not anchors
