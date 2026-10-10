"""Tests for casmi.census — the idea_037/idea_039 positive-pair census."""
import numpy as np
import pandas as pd
import pytest

from casmi import census as C


def _df():
    #  K1: 2 timsTOF + 1 other  -> cross, 2 pairs | K2: 2 other only -> not cross | K3: 1 tims only
    return pd.DataFrame({
        "ckey": ["K1", "K1", "K1", "K2", "K2", "K3"],
        "ingest_lib": ["L1", "L1", "L2", "L2", "L3", "L1"],
        "instrument_type": ["timsTOF", "timsTOF", "Orbitrap", "Orbitrap", "QTOF", "timsTOF"],
        "collision_energy_ev": [[20.0], [40.0], [22.0], [20.0], None, [30.0]],
    })


def test_ce_scalar_reduces_lists_and_rejects_junk():
    assert C.ce_scalar([20.0, 40.0]) == 30.0
    assert C.ce_scalar(np.array([10.0])) == 10.0
    assert C.ce_scalar(25) == 25.0
    assert C.ce_scalar(None) is None and C.ce_scalar([]) is None
    assert C.ce_scalar("not a number") is None
    assert C.ce_scalar(float("nan")) is None
    assert C.ce_scalar([float("nan"), 20.0]) == 20.0      # a NaN entry is dropped, not fatal


def test_per_key_counts_sides_and_cross_pairs():
    df = _df()
    pk = C.per_key_counts(df, df["instrument_type"] == "timsTOF")
    assert pk.loc["K1", ["n_spectra", "n_tims", "n_other"]].tolist() == [3, 2, 1]
    assert pk.loc["K1", "cross"] and pk.loc["K1", "cross_pairs"] == 2
    assert not pk.loc["K2", "cross"] and pk.loc["K2", "cross_pairs"] == 0   # one side only
    assert not pk.loc["K3", "cross"] and pk.loc["K3", "n_other"] == 0
    assert pk.loc["K1", "n_instruments"] == 2 and pk.loc["K1", "n_libs"] == 2


def test_library_flag_invents_a_cross_pair_the_instrument_flag_does_not():
    """exp_008's bug in miniature (idea_039). K9's two spectra are BOTH Orbitrap, but one of them
    was ingested from a timsTOF library — so the library flag calls it a cross-instrument positive
    and the instrument flag correctly does not."""
    df = pd.DataFrame({
        "ckey": ["K9", "K9"],
        "ingest_lib": ["L1", "L2"],                 # L1 is one of the 'timsTOF libraries'
        "instrument_type": ["Orbitrap", "Orbitrap"],
        "collision_energy_ev": [[20.0], [20.0]],
    })
    by_lib = C.per_key_counts(df, df["ingest_lib"] == "L1")
    by_instr = C.per_key_counts(df, df["instrument_type"] == "timsTOF")
    assert by_lib.loc["K9", "cross"] and by_lib.loc["K9", "cross_pairs"] == 1    # false positive
    assert not by_instr.loc["K9", "cross"] and by_instr.loc["K9", "cross_pairs"] == 0
    assert by_instr.loc["K9", "n_tims"] == 0 and by_instr.loc["K9", "n_other"] == 2


def test_ce_matched_pairs_counts_within_tolerance_and_tracks_known():
    df = _df()
    df["_ce"] = [C.ce_scalar(v) for v in df["collision_energy_ev"]]
    side = (df["instrument_type"] == "timsTOF").to_numpy()
    out = C.ce_matched_pairs(df, side, ["K1"], tol=5.0).set_index("ckey")
    # tims CEs {20, 40} x other CEs {22}: both pairs have a known CE, only 20-vs-22 is within 5 eV
    assert out.loc["K1", "ce_known_pairs"] == 2
    assert out.loc["K1", "ce_matched_pairs"] == 1
    wide = C.ce_matched_pairs(df, side, ["K1"], tol=25.0).set_index("ckey")
    assert wide.loc["K1", "ce_matched_pairs"] == 2        # a wider tolerance matches both


def test_ce_matched_pairs_handles_a_missing_ce_side():
    df = _df()
    df["_ce"] = [C.ce_scalar(v) for v in df["collision_energy_ev"]]
    df.loc[2, "_ce"] = None                               # K1's only non-tims spectrum loses its CE
    side = (df["instrument_type"] == "timsTOF").to_numpy()
    out = C.ce_matched_pairs(df, side, ["K1"], tol=5.0).set_index("ckey")
    assert out.loc["K1", "ce_known_pairs"] == 0           # no denominator, so no false 0% match rate
    assert out.loc["K1", "ce_matched_pairs"] == 0


def test_census_rolls_up_all_plus_each_novelty_class():
    df = _df()
    df["_ce"] = [C.ce_scalar(v) for v in df["collision_energy_ev"]]
    side = (df["instrument_type"] == "timsTOF").to_numpy()
    pk = C.per_key_counts(df, side)
    pk["novelty"] = ["C1", "C2", "C1"]                    # K1, K2, K3
    pk = pk.join(C.ce_matched_pairs(df, side, pk.index, tol=5.0).set_index("ckey")).fillna(0)
    cen = C.census(pk).set_index("novelty")
    assert cen.loc["all", "keys"] == 3 and cen.loc["all", "cross_keys"] == 1
    assert cen.loc["C1", "cross_keys"] == 1 and cen.loc["C2", "cross_keys"] == 0
    assert cen.loc["C1", "cross_pairs"] == 2
    assert cen.loc["C1", "keys_with_ce_matched_pair"] == 1
    assert cen.loc["all", "keys"] == cen.loc["C1", "keys"] + cen.loc["C2", "keys"]


def test_flag_disagreement_splits_the_two_definitions():
    lib = np.array([True, True, False, False])
    instr = np.array([True, False, True, False])
    d = C.flag_disagreement(lib, instr)
    assert d == dict(n_rows=4, lib_true=2, instr_true=2, disagree=2, lib_only=1, instr_only=1)
    same = C.flag_disagreement([True, False], [True, False])
    assert same["disagree"] == 0 and same["lib_only"] == 0 and same["instr_only"] == 0
