"""Small deterministic checks for exp_070/071 source pairing and Qwen3 preprocessing.

GPU-dependent training is exercised only after publication on Colab. The Qwen
architecture constructor is also tested separately by the CI optional torch job.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
import pytest

from casmi import combined_train as mt, qwen_spectra as qw


def sample(key, smi, peaks, precursor=None):
    if precursor is None:
        precursor = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi)) + 1.007276
    return dict(canonical_key=key, normalized_smiles=smi,
                adduct="[M+H]+", precursor_mz=precursor,
                ms2_mzs=np.asarray(peaks, dtype=float),
                ms2_normalized_intensities=np.ones(len(peaks), dtype=float))


def test_four_arm_sources_exclude_blocked_keys_and_keep_training_overlap():
    base = pd.DataFrame([sample("train", "CCO", [10, 20]),
                         sample("heldout", "CCC", [12, 22])])
    extra = pd.DataFrame([sample("train", "CCO", [13, 30])])
    synth = pd.DataFrame([sample("train", "CCO", [7, 28]),
                          sample("novel", "CCCO", [5, 33])])
    sources, report = mt.build_sources(
        base, extra, synth, train_keys={"train"}, blocked={"heldout"},
        sig_peaks=10, extra_cap=8)
    assert set(sources) == {"base", "massspecgym", "glacier"}
    assert len(sources["glacier"]) == 2
    assert report["synthetic_overlap_with_measured"] == 1
    assert set(sources["base"].canonical_key) == {"train"}
    assert set(sources["massspecgym"].canonical_key) == {"train"}
    assert "heldout" not in set(pd.concat(list(sources.values())).canonical_key)


def test_combined_sources_reject_hidden_identity():
    base = pd.DataFrame([sample("train", "CCO", [10, 20])])
    extra = pd.DataFrame([sample("train", "CCO", [13, 30])])
    synth = pd.DataFrame([sample("heldout", "CCCO", [5, 33])])
    with pytest.raises(ValueError, match="heldout"):
        mt.build_sources(base, extra, synth,
                         train_keys={"train"}, blocked={"heldout"})


def test_read_exp069_synthetic_chunks(tmp_path):
    run = tmp_path / "20261105-2020"
    output = run / "synthetic_chunks" / "chunk_0000"
    output.mkdir(parents=True)
    pd.DataFrame([sample("novel", "CCCO", [30, 40])]).to_parquet(
        output / "synthetic.parquet", index=False)
    meta = {"verdict": "CORPUS_READY", "requested": 1, "generated": 1}
    (run / "metrics.json").write_text(json.dumps(meta))
    chosen, manifest, parts = mt.resolve_run(tmp_path)
    frame = mt.read_synthetic(chosen, manifest, parts, max_structures=10)
    assert frame.source_tag.tolist() == ["glacier"]
    assert frame.synthetic.tolist() == [True]
    assert frame.canonical_key.tolist() == ["novel"]


def test_own_numeric_qwen_vocab_and_targets():
    cfg = dict(max_mz=1500.0, mass_bin_da=0.25, intensity_bins=16,
               supported_adducts=["[M+H]+", "[M+Na]+"], max_peaks=12, max_tokens=48)
    row = pd.Series(sample("a", "CCO", [21., 33., 45.]))
    ids, mask = qw.encode(row, cfg)
    v = qw.vocabulary(cfg)
    assert len(ids) == len(mask) == cfg["max_tokens"]
    assert mask.sum() == 5 + 3 * 3
    assert ids[0] == v["bos"] and ids[int(mask.sum()) - 1] == v["eos"]
    assert ids.max() < v["size"]
    a, b = qw.maccs("CCO"), qw.maccs("c1ccccc1")
    assert len(a) == 167 and len(b) == 167
    assert a[0] == 0 and b[0] == 0
    assert not np.array_equal(a, b)


def test_tokenizer_no_structure_in_input():
    cfg = dict(max_mz=1500.0,mass_bin_da=0.25,intensity_bins=16,
               supported_adducts=["[M+H]+"],max_peaks=4,max_tokens=32)
    a = pd.Series(sample("a", "CCO", [25.0, 35.0], 100.0))
    b = pd.Series(sample("b", "c1ccccc1", [25.0, 35.0], 100.0))
    assert np.array_equal(qw.encode(a, cfg)[0], qw.encode(b, cfg)[0])
