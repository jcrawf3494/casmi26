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


def test_standard_structure_drops_salts_charges_and_stereo():
    assert ti.standard_structure("CC.O") is None
    assert ti.standard_structure("C[N+](C)(C)C") is None
    key, smiles, formula = ti.standard_structure("C[C@H](O)CC")
    assert "@" not in smiles and formula == "C4H10O" and len(key) == 14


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
