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
    # excluding both ethanol libs leaves no ethanol candidate
    hits = idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05,
                     same_adduct=True, exclude_lib="L1")
    # L2 ethanol still present
    assert key_map[eth] in hits
    idx2 = layer_a.LibraryIndex(lib[lib.ingest_lib == "L1"], key_map, ppm_window=50.0, cand_cap=None)
    hits2 = idx2.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05,
                       same_adduct=True, exclude_lib="L1")
    assert key_map[eth] not in hits2


def test_fuse_max():
    fused = layer_a.fuse_max([{"a": 0.2, "b": 0.9}, {"a": 0.5, "c": 0.1}])
    assert fused == {"a": 0.5, "b": 0.9, "c": 0.1}


def test_binned_vectors_are_lazy_and_bounded():
    """match() must not precompute the whole library. Precomputing all ~2.5M binned spectra held
    11-22 GB of Python dicts and restarted the Kaggle kernel (reported 2026-10-10); it was also
    wasted work, since only rows inside a query's precursor window are ever scored."""
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    # spread the precursors far apart so a 50 ppm window genuinely excludes most rows
    far = pd.concat([lib, lib.assign(precursor_mz=lib['precursor_mz'] + 300.0)], ignore_index=True)
    idx = layer_a.LibraryIndex(far, key_map, ppm_window=50.0, cand_cap=None)
    assert idx.cache_info().currsize == 0, 'constructing the index must bin nothing'

    # a narrow query touches only its own window, not every row
    idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05, same_adduct=True)
    touched = idx.cache_info().currsize
    assert 0 < touched < len(idx.lib), (touched, len(idx.lib))

    # the same query again is served from the cache: no new work, same answer
    before = idx.cache_info()
    again = idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05, same_adduct=True)
    after = idx.cache_info()
    assert after.misses == before.misses and after.hits > before.hits
    assert again == idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05, same_adduct=True)


def test_vec_cache_size_caps_memory_without_changing_scores():
    """A cache too small to hold the window still scores identically — it just recomputes."""
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    q = ([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05)
    big = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None)
    tiny = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None, vec_cache_size=1)
    assert big.match(*q, same_adduct=True) == tiny.match(*q, same_adduct=True)
    assert tiny.cache_info().maxsize == 1 and tiny.cache_info().currsize <= 1


def test_two_indexes_do_not_share_cached_vectors():
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    a = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None)
    b = layer_a.LibraryIndex(lib[lib.ingest_lib == "L1"], key_map, ppm_window=50.0, cand_cap=None)
    a.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05, same_adduct=True)
    # b's rows are a different subset; a warm cache on `a` must not answer for `b`
    assert b.cache_info().currsize == 0


# ---- entropy similarity inside LibraryIndex (exp_010's winning config) --------------------

def test_library_index_entropy_matches_the_standalone_scorer():
    """The index's entropy path must be the same function exp_010 swept, not a re-derivation."""
    lib, eth, ace = _lib()
    # acetic acid shares no peak with ethanol within the 0.02 Da tolerance, so it would score a
    # flat 0 and never enter the dict. Give it one shared peak, so the assertion compares a
    # real number against the standalone scorer rather than an absence.
    lib.loc[lib.normalized_smiles == ace, "ms2_mzs"] = pd.Series(
        [[47.05, 43.0]], index=lib.index[lib.normalized_smiles == ace])
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    idx = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None,
                               similarity="entropy", curate_top_n=128)
    qm, qx = [47.05, 29.0], [1.0, 0.4]
    hits = idx.match(qm, qx, "positive", "[M+H]+", 47.05, same_adduct=True)
    eth_key, ace_key = smiles_to_inchikey14(eth), smiles_to_inchikey14(ace)
    assert hits[eth_key] == pytest.approx(1.0)                  # identical spectrum
    direct = layer_a.entropy_similarity(
        *layer_a.curate(qm, qx, top_n=128),
        *layer_a.curate([47.05, 43.0], [1.0, 0.8], top_n=128), tol=0.02)
    assert 0.0 < hits[ace_key] == pytest.approx(direct)         # no second implementation
    assert hits[ace_key] < hits[eth_key]


def test_entropy_records_no_key_for_a_zero_score():
    """A candidate sharing no peak scores 0 and must not occupy a slot (both scorers agree)."""
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    ace_key = smiles_to_inchikey14(ace)
    for sim in ("cosine", "entropy"):
        idx = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None,
                                   similarity=sim, curate_top_n=128)
        hits = idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05)
        assert ace_key not in hits, sim


def test_cosine_path_is_unchanged_by_the_similarity_option():
    """Default construction must stay bit-for-bit the pre-entropy behaviour (exp_002 submitted)."""
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    a = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None)
    b = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None, similarity="cosine")
    args = ([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05)
    assert a.match(*args) == b.match(*args)
    assert a.similarity == "cosine"          # the default, so nothing already scored moves


def test_unknown_similarity_is_rejected_at_construction():
    """A typo must fail where it is cheap, not silently score every spectrum with a cosine."""
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    with pytest.raises(ValueError, match="similarity"):
        layer_a.LibraryIndex(lib, key_map, similarity="entropy_similarity")


def test_entropy_index_curates_and_caches_its_own_peaks():
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    idx = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None,
                               similarity="entropy", curate_top_n=1)
    idx.match([47.05, 29.0], [1.0, 0.4], "positive", "[M+H]+", 47.05)
    # cache_info must report the cache the scorer actually used, not the unused binned one
    assert idx.cache_info().currsize == len(idx.lib)
    m, x = idx._peaks(0)
    assert len(m) == 1 and x[0] == pytest.approx(1.0)      # top_n=1 kept the base peak only


def test_entropy_empty_query_returns_no_hits():
    lib, eth, ace = _lib()
    key_map = {s: smiles_to_inchikey14(s) for s in (eth, ace)}
    idx = layer_a.LibraryIndex(lib, key_map, ppm_window=50.0, cand_cap=None,
                               similarity="entropy")
    assert idx.match([], [], "positive", "[M+H]+", 47.05) == {}
