"""Tests for casmi.timstof_lists (exp_178 v4: training on real candidate lists)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import timstof_isomer as ti  # noqa: E402
from casmi import timstof_lists as tl  # noqa: E402

torch = pytest.importorskip("torch")

FAMILIES = [
    ["CCCCO", "CCC(C)O", "CC(C)CO", "CCOCC"],                      # C4H10O
    ["CCCCCO", "CCCC(C)O", "CCC(C)CO", "CCOCCC"],                  # C5H12O
    ["Cc1ccccc1O", "Cc1ccc(O)cc1", "Cc1cccc(O)c1", "COc1ccccc1"],  # C7H8O
]


def _rows(n_spectra=6, seed=0):
    """Six spectra per structure, the last on another instrument; one structure is the report set."""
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
    cfg = json.loads((ROOT / "configs" / "exp_178_v4.json").read_text())
    cfg.update(dict(read_batch=7, peaks=8, width=16, layers=1, heads=2, fp_bits=256, batch=4, epochs=2,
                    min_peaks=2, holdout_modulus=3, validation_molecules=10, min_validation_molecules=1,
                    list_length=6, retrieve_limit=20, retrieve_ppm=5000.0, bootstrap_draws=50),
                   **over)
    return cfg


def _train_parquet(tmp_path, rows=None):
    path = tmp_path / "train.parquet"
    (rows if rows is not None else _rows()).to_parquet(path)
    return path


def _pool_parquet(tmp_path):
    """A pool holding three C4H10O structures, one of them already a train structure."""
    keys = [ti.standard_structure(s)[0] for s in ["CC(C)(C)O", "COC(C)C", "CCCCO"]]
    pd.DataFrame({"canonical_key": keys, "formula": ["C4H10O"] * 3,
                  "smiles": ["CC(C)(C)O", "COC(C)C", "CCCCO"]}).to_parquet(tmp_path / "pool.parquet")
    return tmp_path / "pool.parquet"


# ---- formula masses and the structure index ----

def test_formula_mass_reads_formulas_and_refuses_what_it_cannot_weigh():
    assert abs(tl.formula_mass("C4H10O") - (4 * 12.0 + 10 * 1.007825 + 15.994915)) < 1e-6
    assert abs(tl.formula_mass("C4H12N+") - tl.formula_mass("C4H12N")) < 1e-9
    assert abs(tl.formula_mass("C21H20O11") - 448.100564) < 1e-4
    assert tl.formula_mass("CXy3") is None and tl.formula_mass("") is None and tl.formula_mass(None) is None


def test_extend_index_adds_pool_structures_near_an_observed_mass(tmp_path):
    cfg = _cfg(retrieve_ppm=10.0)
    data = ti.collect(_train_parquet(tmp_path), cfg, None)
    counts = tl.extend_index(data, _pool_parquet(tmp_path), cfg)
    assert counts["pool_structures_added"] == 2                 # CCCCO is already a train structure
    assert counts["pool_keys"] >= 3
    added = ti.standard_structure("CC(C)(C)O")[0]
    assert data["formula_of"][added] == "C4H10O" and added in data["pool_keys"]
    assert data["smiles_of"][added] == ti.standard_structure("CC(C)(C)O")[1]
    keys, masses = tl.mass_index(data)
    assert len(keys) == len(masses) and list(masses) == sorted(masses)
    assert added in set(keys)


# ---- the library score ----

def test_library_match_scores_an_identical_spectrum_at_one_and_never_the_query_itself(tmp_path):
    cfg = _cfg()
    data = ti.collect(_train_parquet(tmp_path), cfg, None)
    library = tl.Library(data, cfg)
    keys = sorted(data["observations"])
    scores = library.best(keys[0], keys)
    assert scores[0] == 0.0, "a molecule must not match its own library spectra"
    twin = keys[1]
    assert 0.0 <= scores[keys.index(twin)] <= 1.0
    # A structure whose spectra are identical to the query's scores 1.0 through the shared bins.
    rows = _rows()
    copy = rows[rows.normalized_smiles == FAMILIES[0][0]].copy()
    copy["normalized_smiles"] = "CCCCS"                      # a different structure, same spectra
    both = ti.collect(_train_parquet(tmp_path, pd.concat([rows, copy])), cfg, None)
    twin_key = ti.standard_structure("CCCCS")[0]
    query = ti.standard_structure(FAMILIES[0][0])[0]
    scores = tl.Library(both, cfg).best(query, [query, twin_key])
    assert scores[0] == 0.0 and scores[1] > 0.99


# ---- the candidate lists ----

def test_candidate_list_is_ordered_by_the_base_score_and_carries_the_five_features(tmp_path):
    cfg = _cfg()
    data = ti.collect(_train_parquet(tmp_path), cfg, None)
    tl.extend_index(data, _pool_parquet(tmp_path), cfg)
    index, library = tl.mass_index(data), tl.Library(data, cfg)
    key = ti.standard_structure(FAMILIES[0][1])[0]
    listed, features, truth = tl.candidate_list(key, data, index, library, cfg)
    assert len(listed) <= cfg["list_length"] and len(set(listed)) == len(listed)
    assert features.shape == (len(listed), len(tl.FEATURES))
    assert truth is not None and listed[truth] == key
    assert list(features[:, 1]) == sorted(features[:, 1], reverse=True), "lists are in base order"
    assert list(features[:, 0]) == [i / cfg["list_length"] for i in range(len(listed))]
    assert features[:, 3].max() == 1.0 and features[0, 3] == 1.0
    assert np.all(np.abs(features[:, 4]) <= 1.0)


def test_build_lists_keeps_held_molecules_out_of_other_lists_and_counts_what_it_drops(tmp_path):
    cfg = _cfg()
    data = ti.collect(_train_parquet(tmp_path), cfg, None)
    tl.extend_index(data, _pool_parquet(tmp_path), cfg)
    lists, by_role, counts = tl.build_lists(data, cfg)
    assert counts["train_lists"] == len(by_role["train"]) >= 1
    assert counts["report_lists"] == len(by_role["report"]) == 1
    held = set(data["roles"].get("validation", [])) | set(data["roles"]["report"])
    for key in by_role["train"]:
        assert not (set(lists[key]["candidates"]) - {key}) & held
    for key, entry in lists.items():
        assert entry["candidates"][entry["truth_index"]] == key
        assert entry["base_rank"] == entry["truth_index"] + 1
    # A molecule retrieves itself, so nothing is dropped here; the counters still exist.
    assert counts.get("train_truth_not_retrieved", 0) == 0
    assert counts["library_spectra"] == 12 * 5


def test_natural_product_split_prefers_pool_molecules_and_says_when_it_falls_back(tmp_path):
    cfg = _cfg(min_validation_molecules=1)
    data = ti.collect(_train_parquet(tmp_path), cfg, None)
    tl.extend_index(data, _pool_parquet(tmp_path), cfg)
    lists, by_role, _ = tl.build_lists(data, cfg)
    validation = by_role["validation"]
    in_pool = [k for k in validation if k in data["pool_keys"]]
    chosen, fallback = tl.natural_product_split(data, by_role, cfg)
    if in_pool:
        assert chosen == in_pool and not fallback
    else:
        assert chosen == validation and fallback
    chosen, fallback = tl.natural_product_split(data, by_role, _cfg(min_validation_molecules=10 ** 6))
    assert fallback and chosen == validation[: cfg["validation_molecules"]]


# ---- the gate ----

def test_gate_is_relative_to_the_base_order():
    cfg = _cfg()
    better = {"report": {"model_top1_contested": 0.30, "base_top1_contested": 0.20,
                         "delta_mrr": 0.05, "delta_low": 0.01}}
    assert tl.gate(better, cfg)[0]
    no_top1 = {"report": dict(better["report"], model_top1_contested=0.205)}
    assert not tl.gate(no_top1, cfg)[0]
    straddles = {"report": dict(better["report"], delta_low=-0.001)}
    assert not tl.gate(straddles, cfg)[0]
    assert not tl.gate(None, cfg)[0]
    # v3's rule would have passed a model that only beats random order; v4 has no such term.
    assert "random" not in tl.gate(better, cfg)[1]


def test_summarize_reads_the_paired_delta_both_ways():
    cfg = _cfg()
    rows = [{"key": "a", "candidates": 5, "contested": True, "base_rank": 3, "model_rank": 1},
            {"key": "b", "candidates": 5, "contested": True, "base_rank": 1, "model_rank": 2}]
    out = tl.summarize(rows, cfg)
    assert out["base_mrr"] == pytest.approx((1 / 3 + 1) / 2)
    assert out["model_mrr"] == pytest.approx((1 + 1 / 2) / 2)
    assert out["moved_up"] == 1 and out["moved_down"] == 1
    assert out["base_top1_contested"] == 0.5 and out["model_top1_contested"] == 0.5
    assert out["delta_low"] <= out["delta_mrr"] <= out["delta_high"]
    assert tl.summarize([], cfg) == {"molecules": 0}


# ---- the run ----

def test_train_runs_end_to_end_and_writes_the_paired_report(tmp_path):
    cfg = _cfg()
    receipt = tl.train(cfg, _train_parquet(tmp_path), tmp_path / "pkg", _pool_parquet(tmp_path))
    package = tmp_path / "pkg"
    assert (package / tl.WEIGHTS_FILE).is_file()
    for name in (tl.RECEIPT_FILE, tl.METRICS_FILE, tl.LISTS_FILE):
        assert (package / name).is_file()
    assert len(receipt["history"]) == cfg["epochs"]
    report = receipt["report"]
    assert report["molecules"] == 1
    assert {"base_mrr", "model_mrr", "delta_mrr", "delta_low", "delta_high"} <= set(report)
    assert isinstance(receipt["gate_passed"], bool) and "base" in receipt["gate"]
    metrics = json.loads((package / tl.METRICS_FILE).read_text())
    assert metrics["revision"] == "v4" and metrics["report_molecules"][0]["model_rank"] >= 1
    text = tl.results_markdown(cfg, receipt)
    assert "exp_178 v4 results" in text and "- **Author** J" in text
    assert ("GO" in text) == receipt["gate_passed"]
    model, loaded = tl.load(package / tl.WEIGHTS_FILE)
    assert loaded["list_length"] == cfg["list_length"]


def test_list_batch_pads_and_targets_the_truth(tmp_path):
    cfg = _cfg()
    data = ti.collect(_train_parquet(tmp_path), cfg, None)
    tl.extend_index(data, _pool_parquet(tmp_path), cfg)
    lists, by_role, _ = tl.build_lists(data, cfg)
    keys = by_role["train"][:3]
    fingerprints = ti.Fingerprints(cfg["fp_bits"], cfg["fp_radius"])
    rng = np.random.default_rng(0)
    peaks, meta, fps, feats, mask, target = tl.list_batch(keys, lists, data, fingerprints, cfg, rng,
                                                          train=True)
    assert peaks.shape[0] == len(keys) and fps.shape[1] == cfg["list_length"]
    assert feats.shape == (len(keys), cfg["list_length"], len(tl.FEATURES))
    assert all(mask[row].sum() == len(lists[key]["candidates"]) for row, key in enumerate(keys))
    assert all(target[row] == lists[key]["truth_index"] for row, key in enumerate(keys))
    model = tl.build_model(cfg)
    logits = model(*(torch.from_numpy(x) for x in (peaks, meta, fps, feats)))
    assert logits.shape == (len(keys), cfg["list_length"])
