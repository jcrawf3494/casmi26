"""Tests for casmi.layer_a — the Layer A library-match core.

Covers the two things that matter for correctness: cosine behaves, and everything is
fused/ranked on the canonical key so tautomer-equivalent rows and raw-key collisions
(exp_004) don't waste slots or hide the right structure.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import layer_a
from casmi.metric import smiles_to_inchikey14


def test_cosine_basic():
    a = {100.0: 1.0, 50.0: 0.5}
    assert layer_a.cosine(a, a) == pytest.approx(1.0)
    assert layer_a.cosine(a, {200.0: 1.0}) == 0.0
    assert layer_a.cosine(a, {}) == 0.0
    assert 0.0 < layer_a.cosine(a, {100.0: 1.0}) < 1.0


def test_build_key_map_cache_then_fallback():
    cache = {"CCO": "KEYETHANOL000"}
    calls = []

    def fake_canon(s):
        calls.append(s)
        return "KEYACETIC0000" if s == "CC(=O)O" else None

    out = layer_a.build_key_map(["CCO", "CC(=O)O", "CCO", "???bad"], cache, fake_canon)
    assert out == {"CCO": "KEYETHANOL000", "CC(=O)O": "KEYACETIC0000"}
    # cache hit must not call the expensive fn; unparseable dropped
    assert calls == ["CC(=O)O", "???bad"]


def _lib():
    # two rows for the same molecule (ethanol) at the same mass but different libs,
    # plus a different molecule (acetic acid) at a nearby mass.
    eth, ace = "CCO", "CC(=O)O"
    rows = [
        dict(ingest_lib="L1", normalized_smiles=eth, ionization_mode="positive",
             adduct="[M+H]+", precursor_mz=47.05,
             ms2_mzs=[47.05, 29.0], ms2_normalized_intensities=[1.0, 0.4]),
        dict(ingest_lib="L2", normalized_smiles=eth, ionization_mode="positive",
             adduct="[M+H]+", precursor_mz=47.05,
             ms2_mzs=[47.05, 29.0], ms2_normalized_intensities=[1.0, 0.4]),
        dict(ingest_lib="L1", normalized_smiles=ace, ionization_mode="positive",
             adduct="[M+H]+", precursor_mz=47.050002,
             ms2_mzs=[61.0, 43.0], ms2_normalized_intensities=[1.0, 0.8]),
    ]
    return pd.DataFrame(rows), eth, ace


def test_match_fuses_on_canonical_key_and_finds_truth():
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    idx = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, bin_decimals=2, cand_cap=None)
    idx.build_vectors()
    # query is an ethanol spectrum
    hits = idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05, same_adduct=True)
    # the two ethanol rows collapse to ONE canonical key (not two), and it scores highest
    assert key_map[eth] in hits
    ranked = layer_a.rank_keys(hits, top_n=25)
    assert ranked[0] == key_map[eth]
    # representative SMILES canonicalizes back to the same key the metric compares on
    assert smiles_to_inchikey14(idx.best_smiles[ranked[0]]) == key_map[eth]


def test_exclude_lib_and_window():
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    idx = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None)
    idx.build_vectors()
    # excluding both ethanol libs leaves no ethanol candidate
    hits = idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05,
                     same_adduct=True, exclude_lib="L1")
    # L2 ethanol still present
    assert key_map[eth] in hits
    idx2 = layer_a.LibraryIndex(lib[lib.ingest_lib == "L1"], key_map, ppm_window=50.0, cand_cap=None)
    idx2.build_vectors()
    hits2 = idx2.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05,
                       same_adduct=True, exclude_lib="L1")
    assert key_map[eth] not in hits2


def test_fuse_max():
    fused = layer_a.fuse_max([{"a": 0.2, "b": 0.9}, {"a": 0.5, "c": 0.1}])
    assert fused == {"a": 0.5, "b": 0.9, "c": 0.1}
