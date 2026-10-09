"""Tests for casmi.dupcheck — the idea_038 train/test twin detector."""
import numpy as np

from casmi import dupcheck


def test_fingerprint_order_independent_and_rounded():
    a = dupcheck.spectrum_fingerprint([100.0, 50.0], [1.0, 0.25])
    b = dupcheck.spectrum_fingerprint([50.0, 100.0], [0.25, 1.0])
    c = dupcheck.spectrum_fingerprint([50.0002, 100.0001], [0.2501, 1.0])   # below 3-dp rounding
    assert a == b == c


def test_fingerprint_detects_real_differences():
    base = dupcheck.spectrum_fingerprint([50.0, 100.0], [0.25, 1.0])
    assert base != dupcheck.spectrum_fingerprint([50.0, 100.0], [0.30, 1.0])      # intensity
    assert base != dupcheck.spectrum_fingerprint([50.0, 101.0], [0.25, 1.0])      # m/z
    assert base != dupcheck.spectrum_fingerprint([50.0], [1.0])                   # peak count
    # swapping which m/z carries which intensity is a different spectrum
    assert base != dupcheck.spectrum_fingerprint([50.0, 100.0], [1.0, 0.25])


def test_fingerprint_empty():
    assert dupcheck.spectrum_fingerprint([], []) is None
    assert dupcheck.spectrum_fingerprint(None, None) is None


def test_exact_twins_needs_fingerprint_and_precursor():
    fp = dupcheck.spectrum_fingerprint([50.0, 100.0], [0.25, 1.0])
    other = dupcheck.spectrum_fingerprint([60.0], [1.0])
    lib_mz = np.array([200.0, 200.0001, 250.0, 200.0])
    index = dupcheck.build_fingerprint_index([fp, fp, fp, other])
    # rows 0,1 share fp and precursor (0.5 ppm apart); row 2 shares fp at another precursor
    twins = dupcheck.exact_twins(fp, 200.0, index, lib_mz, ppm_tol=5.0)
    assert sorted(twins.tolist()) == [0, 1]
    assert dupcheck.exact_twins(None, 200.0, index, lib_mz, 5.0).size == 0
    unseen = dupcheck.spectrum_fingerprint([70.0], [1.0])
    assert dupcheck.exact_twins(unseen, 200.0, index, lib_mz, 5.0).size == 0


def test_window_rows_and_cap():
    mz = np.array([99.0, 99.9995, 100.0, 100.0004, 101.0])
    assert dupcheck.window_rows(mz, 100.0, ppm=10).tolist() == [1, 2, 3]
    assert dupcheck.window_rows(mz, 100.0, ppm=10, cap=1).tolist() == [2]


def test_summaries():
    lib_mz = np.array([200.0, 200.0, 200.0])
    lib = np.array(["A", "B", "B"], dtype=object)
    key = np.array(["K1", "K1", "K2"], dtype=object)
    tims = np.array([False, True, False])
    add = np.array(["[M+H]+", "[M+Na]+", "[M+H]+"], dtype=object)
    s = dupcheck.summarize_twins(np.array([0, 1]), 200.0, lib_mz, lib, key, tims)
    assert s["n_twins"] == 2 and s["twin_libs"] == "A;B" and s["twin_key"] == "K1"
    assert s["twin_any_tims"] and s["twin_min_abs_ppm"] == 0.0
    amb = dupcheck.summarize_twins(np.array([0, 2]), 200.0, lib_mz, lib, key, tims)
    assert amb["twin_nkeys"] == 2 and amb["twin_key"] is None      # ambiguous label
    assert dupcheck.summarize_twins(np.array([], dtype=int), 200.0, lib_mz, lib, key, tims)["n_twins"] == 0
    b = dupcheck.summarize_best(np.array([0.2, 0.9]), np.array([0, 1]), lib, key, tims, add, "[M+H]+")
    assert b["best_cos"] == 0.9 and b["best_lib"] == "B" and b["best_same_adduct"] is False
    assert np.isnan(dupcheck.summarize_best(np.array([]), np.array([], dtype=int),
                                            lib, key, tims, add, "[M+H]+")["best_cos"])


def test_candidate_rows_mode_exclude_cap():
    mz = np.array([100.0, 100.0002, 100.0003, 100.0004, 120.0])
    modes = np.array(["positive", "negative", "positive", "positive", "positive"], dtype=object)
    libs = np.array(["A", "A", "DEV", "B", "A"], dtype=object)
    got = dupcheck.candidate_rows(mz, modes, libs, 100.0, "positive", ppm=10, cap=None)
    assert got.tolist() == [0, 2, 3]
    assert dupcheck.candidate_rows(mz, modes, libs, 100.0, "positive", 10, None, "DEV").tolist() == [0, 3]
    assert dupcheck.candidate_rows(mz, modes, libs, 100.0, "positive", 10, cap=1).tolist() == [0]


def test_ppm_diff_sign():
    assert dupcheck.ppm_diff(100.0, 100.001) > 0
    assert abs(dupcheck.ppm_diff(100.0, 100.001) - 10.0) < 1e-6
