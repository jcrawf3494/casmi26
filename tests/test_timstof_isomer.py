"""Tests for casmi.timstof_isomer (exp_178)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import timstof_isomer as ti  # noqa: E402

torch = pytest.importorskip("torch")

# Three isomer families (same formula within a family), each with a distinctive fragment.
FAMILIES = [
    ["CCCCO", "CCC(C)O", "CC(C)CO", "CCOCC"],                  # C4H10O
    ["CCCCCO", "CCCC(C)O", "CCC(C)CO", "CCOCCC"],              # C5H12O
    ["Cc1ccccc1O", "Cc1ccc(O)cc1", "Cc1cccc(O)c1", "COc1ccccc1"],  # cresols and anisole, C7H8O
]


def _rows(n_spectra=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for f, family in enumerate(FAMILIES):
        for i, smiles in enumerate(family):
            for s in range(n_spectra):
                frag = 40.0 + 7.3 * i + 0.01 * f
                mz = np.array([frag, frag + 13.0, 60.0 + rng.random()])
                rows.append({"ingest_lib": "enveda-np-examples" if (i == 3 and f == 0) else "enveda-180",
                             "normalized_smiles": smiles,
                             "instrument_type": "timsTOF Pro" if s < n_spectra - 1 else "Orbitrap",
                             "adduct": "[M+H]+", "precursor_mz": 200.0 + 10 * f + i,
                             "collision_energy_ev": [20.0], "ms2_mzs": mz,
                             "ms2_normalized_intensities": np.array([1.0, 0.5, 0.2])})
    return pd.DataFrame(rows)


def _cfg(**over):
    cfg = json.loads((ROOT / "configs" / "exp_178.json").read_text())
    cfg.update(dict(read_batch=7, peaks=8, width=16, layers=1, heads=2, fp_bits=256, batch=4, epochs=2,
                    train_isomers=3, eval_isomers=5, validation_molecules=10, holdout_modulus=3, min_peaks=2), **over)
    return cfg


def test_standard_structure_drops_salts_and_stereo_and_keeps_charges():
    assert ti.standard_structure("CC.O") is None
    key, smiles, formula = ti.standard_structure("C[N+](C)(C)C")
    assert formula == "C4H12N+" and len(key) == 14
    key, smiles, formula = ti.standard_structure("C[C@H](O)CC")
    assert "@" not in smiles and formula == "C4H10O" and len(key) == 14


def test_tautomers_of_one_metric_key_get_one_smiles_and_one_fingerprint():
    from casmi.metric import smiles_to_inchikey14

    keto, enol = ti.standard_structure("CC(=O)CC(C)=O"), ti.standard_structure("CC(O)=CC(C)=O")
    assert keto[0] == enol[0] == smiles_to_inchikey14("CC(=O)CC(C)=O")
    assert keto[1] == enol[1]
    pyridone, hydroxypyridine = ti.standard_structure("O=c1cccc[nH]1"), ti.standard_structure("Oc1ccccn1")
    assert pyridone[:2] == hydroxypyridine[:2]


def test_adduct_table_matches_the_shared_one_and_every_adduct_parses():
    from casmi.ranker_prod import ADDUCT_SHIFTS

    assert ti.ADDUCT_SHIFTS == ADDUCT_SHIFTS
    cfg = _cfg()
    for adduct in ti.ADDUCTS:
        row = pd.Series({"adduct": adduct, "precursor_mz": 300.0, "collision_energy_ev": [20.0, 40.0],
                         "ms2_mzs": np.array([100.0, 150.0, 299.5]),
                         "ms2_normalized_intensities": np.array([1.0, 0.5, 0.9])})
        spec = ti.parse_spectrum(row, cfg)
        assert list(spec["mz"]) == [100.0, 150.0] and spec["energy"] == 30.0
    assert abs(ti.neutral_mass(300.0, "[M+2H]2+") - (600.0 - 2.014552)) < 1e-9
    assert abs(ti.neutral_mass(300.0, "[M-H2O+H]+") - 317.003289) < 1e-9
    peaks, meta = ti.features([ti.observation(spec, cfg)], cfg)
    assert meta.shape == (1, ti.META_FEATURES) and meta[0, 2 + ti.ADDUCTS.index("[M+2H]2+")] == 1


def test_collect_indexes_isomers_from_all_instruments_and_observes_timstof_only(tmp_path):
    path = tmp_path / "train.parquet"
    _rows().to_parquet(path)
    data = ti.collect(path, _cfg())
    assert data["counts"]["timstof_spectra"] == 12 * 5

    assert all(len(v) == 4 for v in data["by_formula"].values() if len(v) > 1)
    report = data["roles"]["report"]
    assert len(report) == 1 and data["smiles_of"][report[0]] == "CCOCC"
    assert not set(report) & set(data["roles"].get("train", [])) & set(data["roles"].get("validation", []))
    rng = np.random.default_rng(0)
    assert report[0] not in ti.isomers(report[0], data, 10, rng)
    some = data["roles"]["train"][0]
    assert report[0] not in ti.isomers(some, data, 10, rng, exclude=frozenset(report))


def test_random_mrr_floor():
    assert ti.random_mrr([1]) == 1.0
    assert abs(ti.random_mrr([2]) - 0.75) < 1e-9


def test_train_runs_end_to_end_and_writes_its_files(tmp_path):
    path = tmp_path / "train.parquet"
    _rows().to_parquet(path)
    receipt = ti.train(_cfg(), path, tmp_path / "pkg")
    assert (tmp_path / "pkg" / ti.WEIGHTS_FILE).is_file()
    assert receipt["report"]["molecules"] == 1 and receipt["report"]["median_candidates"] == 4
    assert len(receipt["history"]) == 2
    model, cfg = ti.load(tmp_path / "pkg" / ti.WEIGHTS_FILE)
    assert cfg["fp_bits"] == 256


# ---- exp_186 reranking ----

def test_gate_reads_the_pre_registered_rule():
    rule = {"gate_top1": 0.45, "gate_lift": 0.20}
    assert ti.gate({"report": {"top1_contested": 0.5, "mrr": 0.7, "random_mrr": 0.4}}, rule)[0]
    assert not ti.gate({"report": {"top1_contested": 0.40, "mrr": 0.7, "random_mrr": 0.4}}, rule)[0]
    assert not ti.gate({"report": {"top1_contested": 0.5, "mrr": 0.55, "random_mrr": 0.4}}, rule)[0]
    assert not ti.gate(None, rule)[0]


def test_decide_rank1_promotes_a_clear_winner_and_pins_the_old_leader_second():
    smiles = ["A", "x", "B", "y", "C"]
    rule = {"mode": "rank1", "margin": 1.0}
    out, winner = ti.decide(smiles, [-2.0, -0.5, -1.5], [0, 2, 4], rule)
    assert out == ["B", "A", "x", "y", "C"] and winner == "B"
    out, winner = ti.decide(smiles, [-1.0, -0.5, -1.5], [0, 2, 4], rule)
    assert out == smiles and winner is None


def test_decide_group_reorders_inside_its_own_slots():
    smiles = ["A", "x", "B", "y", "C"]
    out, winner = ti.decide(smiles, [-3.0, -0.5, -1.0], [0, 2, 4], {"mode": "group", "margin": 0.0})
    assert out == ["B", "x", "C", "y", "A"] and winner == "B"
    out, winner = ti.decide(smiles, [-1.0, -0.8, -0.1], [0, 2, 4], {"mode": "group", "margin": 1.0})
    assert out == ["A", "x", "C", "y", "B"] and winner is None
    assert sorted(out) == sorted(smiles)


def _test_frame():
    train = _rows()
    timstof = train[train.instrument_type == "timsTOF Pro"].copy()
    timstof["molecule_id"] = "m_" + timstof["normalized_smiles"]
    return timstof.drop(columns=["normalized_smiles", "ingest_lib"]).reset_index(drop=True)


def _rerank_cfg(**over):
    return dict(dict(mode="group", margin=0.0, depth=10, max_spectra=8, gate_top1=0.45, gate_lift=0.20), **over)


def test_rerank_submission_keeps_every_candidate_and_reads_only_timstof(tmp_path):
    path = tmp_path / "train.parquet"
    _rows().to_parquet(path)
    ti.train(_cfg(epochs=1), path, tmp_path / "pkg")
    model, cfg = ti.load(tmp_path / "pkg" / ti.WEIGHTS_FILE)
    test = _test_frame()
    family = FAMILIES[2]
    sub = pd.DataFrame({"molecule_id": ["m_" + family[0], "m_none"],
                        "smiles": [" ".join(family[::-1] + ["CCO"]), "CCO CCCO"]})
    frame, report, decisions = ti.rerank_submission(sub, test, model, cfg, _rerank_cfg())
    assert sorted(frame.smiles[0].split()) == sorted(sub.smiles[0].split())
    assert frame.smiles[0].split()[-1] == "CCO"
    assert frame.smiles[1] == sub.smiles[1]
    assert report["scored"] == 1 and report["no_isomers"] == 1 and len(decisions) == 1


def test_apply_submission_writes_only_when_the_gate_passes(tmp_path):
    path = tmp_path / "train.parquet"
    _rows().to_parquet(path)
    ti.train(_cfg(epochs=1), path, tmp_path / "pkg")
    weights = tmp_path / "pkg" / ti.WEIGHTS_FILE
    work = tmp_path / "work"
    work.mkdir()
    test_path = tmp_path / "test.parquet"
    _test_frame().to_parquet(test_path)
    family = FAMILIES[1]
    pd.DataFrame({"molecule_id": ["m_" + family[2]], "smiles": [";".join(family)]}).to_csv(
        work / "submission.csv", index=False)
    original = (work / "submission.csv").read_bytes()
    metrics = json.loads((tmp_path / "pkg" / ti.METRICS_FILE).read_text())
    metrics["report"].update(top1_contested=0.1)
    (tmp_path / "pkg" / ti.METRICS_FILE).write_text(json.dumps(metrics))
    report = ti.apply_submission(work, test_path, weights, _rerank_cfg())
    assert report["status"] == "gate_failed_base_list_kept"
    assert (work / "submission.csv").read_bytes() == original
    report = ti.apply_submission(work, test_path, weights, _rerank_cfg(force=True))
    assert report["status"] == "applied" and report["scored"] == 1
    after = pd.read_csv(work / "submission.csv", dtype=str)
    assert sorted(after.smiles[0].split(";")) == sorted(family)
    assert (work / "exp186_submission_before.csv").read_bytes() == original
    assert (work / ti.RERANK_FILE.format(tag="exp186")).is_file()


def test_collect_reads_rarer_adducts_and_pool_isomers_in_canonical_form(tmp_path):
    rows = _rows()
    rows.loc[rows.index[:5], "adduct"] = "[M-H2O+H]+"
    path = tmp_path / "train.parquet"
    rows.to_parquet(path)
    pool = pd.DataFrame({"canonical_key": ["x", "y", "z"], "formula": ["C4H10O", "C4H10O", "C20H30O"],
                         "smiles": ["CC(C)(C)O", "COC(C)C", "CCCCCCCCCCCCCCCCCCCCO"]})
    pool.to_parquet(tmp_path / "pool.parquet")
    data = ti.collect(path, _cfg(), tmp_path / "pool.parquet")
    assert data["counts"]["timstof_spectra"] == 12 * 5
    assert data["counts"]["pool_structures"] == 2           # the C20 decoy has no observed formula
    family = data["by_formula"]["C4H10O"]
    assert len(family) == 6 and all(data["smiles_of"][k] == ti.standard_structure(data["smiles_of"][k])[1]
                                    for k in family)


def test_standardize_many_in_parallel_matches_serial():
    smiles = ["CC(=O)CC(C)=O", "CC(O)=CC(C)=O", "C[N+](C)(C)C", "CC.O", "not a smiles", None] + \
             [f"C{'C' * n}O" for n in range(30)]
    serial = ti.standardize_many(smiles, workers=1)
    parallel = ti.standardize_many(smiles, workers=2, serial_below=0)
    assert serial == parallel and serial["CC.O"] is None and serial["not a smiles"] is None
    assert serial["CC(=O)CC(C)=O"] == serial["CC(O)=CC(C)=O"]


def test_collect_skips_molecules_whose_timstof_spectra_are_all_unusable(tmp_path):
    """A molecule with timsTOF rows but no usable spectrum must not reach a role with zero observations."""
    rows = _rows()
    broken = rows.normalized_smiles == FAMILIES[1][0]
    rows.loc[broken, "ms2_mzs"] = pd.Series([np.array([])] * int(broken.sum()),
                                            index=rows.index[broken])
    rows.loc[broken, "ms2_normalized_intensities"] = pd.Series([np.array([])] * int(broken.sum()),
                                                               index=rows.index[broken])
    path = tmp_path / "train.parquet"
    rows.to_parquet(path)
    cfg = _cfg()
    data = ti.collect(path, cfg)
    missing = {ti.standard_structure(FAMILIES[1][0])[0]}
    assert not missing & set(data["observations"])
    assert all(data["observations"].values())
    assert not missing & {k for keys in data["roles"].values() for k in keys}
    # The molecule is still indexed as an isomer, so it can serve as a decoy.
    assert missing <= set(data["formula_of"])
    # Every role key can be batched and evaluated.
    rng = np.random.default_rng(0)
    fingerprints = ti.Fingerprints(cfg["fp_bits"], cfg["fp_radius"])
    keys = [k for role in ("train", "validation", "report") for k in data["roles"].get(role, [])]
    ti.candidate_batch(keys, data, fingerprints, cfg, rng, train=True)
