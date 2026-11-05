"""CPU-only regression tests for exp_065's GLACIER integration (no checkpoint required)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import glacier_ranker as gl


def test_prepare_only_protonated_and_preserve_other_molecules():
    t = pd.DataFrame([
        {"molecule_id": "a", "adduct": "[M+H]+", "ms2_mzs": [100., 150.],
         "ms2_normalized_intensities": [1., 0.3]},
        {"molecule_id": "a", "adduct": "[M-H]-", "ms2_mzs": [125.],
         "ms2_normalized_intensities": [1.]},
        {"molecule_id": "b", "adduct": "[M-H]-", "ms2_mzs": [100.],
         "ms2_normalized_intensities": [1.]},
    ])
    baseline = {"a": ["CCO", "CCN", "CCC"], "b": ["CC", "CO", "CN"]}
    labels, by_name, observed, skips = gl.prepare_labels(
        t, baseline, adduct="[M+H]+", instrument="QTOF",
        collision_energies=[20., 40.], num_bins=15000,
        upper_limit=1500, spectra_limit=4,
    )
    assert len(labels) == 3
    assert len(by_name) == 3
    assert len(observed) == 1 and "a" in observed
    assert skips == {"no_supported_adduct": 1}
    groups = list(gl.grouped_label_chunks(labels, chunk_molecules=1))
    assert len(groups) == 1 and len(groups[0][1]) == 3


def test_score_and_guarded_rerank(tmp_path: Path):
    t = pd.DataFrame({"spec": ["g000000_c00", "g000000_c01", "g000000_c02"]})
    observed = {"a": np.eye(1, 4, 1, dtype=np.float32).reshape(-1)}
    by_name = {k: ("a", i) for i, k in enumerate(t["spec"])}
    mat = np.asarray([[0., 0.1, 0., 0.],
                      [0., 0.2, 0., 0.],
                      [0., 0.8, 0., 0.]], dtype=np.float32)
    p = tmp_path / "preds.npz"
    np.savez_compressed(p, names=t["spec"].tolist(), spectra=mat)
    scores, missing, zeros = gl.score_chunk(p, t, by_name, observed, num_bins=4)
    assert missing == zeros == 0 and len(scores) == 3
    baseline = {"a": ["CC", "CO", "CN"], "b": ["CCC", "CCCC", "CCN"]}
    out, stats = gl.apply_glacier(baseline, scores, weight=0.55, min_spread=0.03)
    assert out["a"] == baseline["a"]  # cosines identical after scaling
    assert out["b"] == baseline["b"]
    assert stats["changed_molecules"] == 0

    # Stronger candidate-3 match must be able to outrank the original first choice.
    scored = {("a", 0): 0.1, ("a", 1): 0.2, ("a", 2): 0.9}
    out, stats = gl.apply_glacier(baseline, scored, weight=2.0, min_spread=0.03)
    assert out["a"][0] == "CN" and out["b"] == baseline["b"]
    assert stats["top1_changed"] == 1


def test_package_rejects_uncorrected_runner(tmp_path: Path):
    pkg = tmp_path / "casmi26-glacier"
    pkg.mkdir()
    (pkg / "glacier_meta.json").write_text(json.dumps({
        "smoke": {"go": True, "missing_predictions": 0, "zero_predictions": 0}
    }))
    (pkg / "glacier_env.tar.gz.bank").write_text("")
    (pkg / "glacier_run.py").write_text("print('old runner')")
    try:
        gl.locate_package(tmp_path)
    except ValueError as e:
        assert "predates" in str(e)
    else:
        raise AssertionError("old broken GLACIER runner was accepted")
