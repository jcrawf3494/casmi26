"""Train/test spectrum-duplication checks (idea_038, exp_009).

An *exact twin* of a query spectrum is a train spectrum with the identical peak list (m/z and
intensity, rounded to `nd` decimals, order-independent) whose precursor m/z is within a tight ppm
tolerance. Because the dataset contract base-peak-normalizes every spectrum to 1.0, a spectrum
copied from one file into another keeps the same rounded peak list, while a genuine re-measurement
of the same compound essentially never does. So exact twins separate "this spectrum is in train"
from "this compound is in train", which a similarity score near 1.0 alone cannot.

Similarity scoring (the near-exact view) is left to the caller, so this module stays free of
third-party dependencies and is identical wherever train and test are fingerprinted.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def spectrum_fingerprint(mzs: Sequence[float] | None, ints: Sequence[float] | None,
                         nd: int = 3) -> bytes | None:
    """Order-independent key for a peak list rounded to `nd` decimals; None for an empty spectrum.

    The key is the rounded, sorted peak list itself, not a digest of it (rules.md §0.9). Only
    exact equality is ever asked of it — two rows are duplicates when their rounded peaks are
    identical — so comparing the arrays directly answers the question with no collision to
    reason about. It is bigger than a 12-byte digest (16 bytes per peak), which matters only
    where one is held per spectrum for a whole library at once.
    """
    if mzs is None or ints is None or len(mzs) == 0:
        return None
    scale = 10 ** nd
    m = np.round(np.asarray(mzs, dtype="float64") * scale).astype("int64")
    x = np.round(np.asarray(ints, dtype="float64") * scale).astype("int64")
    o = np.lexsort((x, m))
    return m[o].tobytes() + b"|" + x[o].tobytes()


def build_fingerprint_index(fingerprints: Iterable[bytes | None]) -> dict[bytes, np.ndarray]:
    """fingerprint -> row indices holding it (rows with no fingerprint are skipped)."""
    groups: dict[bytes, list[int]] = {}
    for i, fp in enumerate(fingerprints):
        if fp is not None:
            groups.setdefault(fp, []).append(i)
    return {k: np.asarray(v, dtype="int64") for k, v in groups.items()}


def ppm_diff(mz: float, ref: np.ndarray | float) -> np.ndarray | float:
    """Signed precursor difference of `ref` relative to `mz`, in ppm."""
    return (np.asarray(ref, dtype="float64") - mz) / mz * 1e6


def exact_twins(fp: bytes | None, mz: float, index: dict[bytes, np.ndarray],
                lib_mz: np.ndarray, ppm_tol: float) -> np.ndarray:
    """Train rows with the same fingerprint AND a precursor within `ppm_tol` ppm of `mz`."""
    if fp is None:
        return np.empty(0, dtype="int64")
    rows = index.get(fp)
    if rows is None:
        return np.empty(0, dtype="int64")
    return rows[np.abs(ppm_diff(mz, lib_mz[rows])) <= ppm_tol]


def summarize_twins(rows: np.ndarray, mz: float, lib_mz: np.ndarray, lib_name: np.ndarray,
                    key: np.ndarray, tims: np.ndarray) -> dict:
    """One query's exact twins -> count, libraries, distinct structure keys, timsTOF flag, ppm."""
    if len(rows) == 0:
        return dict(n_twins=0, twin_libs="", twin_nkeys=0, twin_key=None,
                    twin_any_tims=False, twin_min_abs_ppm=np.nan)
    keys = sorted(set(key[rows]))
    return dict(
        n_twins=int(len(rows)),
        twin_libs=";".join(sorted(set(lib_name[rows]))),
        twin_nkeys=len(keys),
        twin_key=keys[0] if len(keys) == 1 else None,     # set only when the label is unambiguous
        twin_any_tims=bool(np.asarray(tims[rows]).any()),
        twin_min_abs_ppm=float(np.min(np.abs(ppm_diff(mz, lib_mz[rows])))),
    )


def summarize_best(scores: np.ndarray, rows: np.ndarray, lib_name: np.ndarray, key: np.ndarray,
                   tims: np.ndarray, adduct: np.ndarray, query_adduct: str | None) -> dict:
    """One query's best similarity hit among candidate `rows` (scores aligned to rows)."""
    if len(rows) == 0:
        return dict(n_cands=0, best_cos=np.nan, best_lib=None, best_key=None,
                    best_tims=None, best_same_adduct=None)
    b = int(np.argmax(scores))
    i = rows[b]
    return dict(n_cands=int(len(rows)), best_cos=float(scores[b]), best_lib=lib_name[i],
                best_key=key[i], best_tims=bool(tims[i]),
                best_same_adduct=bool(adduct[i] == query_adduct))


def window_rows(sorted_mz: np.ndarray, mz: float, ppm: float, cap: int | None = None) -> np.ndarray:
    """Rows of an ascending precursor array within ±`ppm` of `mz`, nearest `cap` kept."""
    w = ppm * 1e-6
    lo, hi = np.searchsorted(sorted_mz, [mz * (1 - w), mz * (1 + w)])
    idx = np.arange(lo, hi)
    if cap is not None and len(idx) > cap:
        idx = idx[np.argsort(np.abs(sorted_mz[idx] - mz), kind="stable")[:cap]]
    return idx


def candidate_rows(sorted_mz: np.ndarray, modes: np.ndarray, libs: np.ndarray, mz: float, mode: str,
                   ppm: float, cap: int | None, exclude_lib: str | None = None) -> np.ndarray:
    """Window rows with the query's ionization mode, minus `exclude_lib`, nearest `cap` kept."""
    idx = window_rows(sorted_mz, mz, ppm)
    keep = modes[idx] == mode
    if exclude_lib is not None:
        keep &= libs[idx] != exclude_lib
    idx = idx[keep]
    if cap is not None and len(idx) > cap:
        idx = idx[np.argsort(np.abs(sorted_mz[idx] - mz), kind="stable")[:cap]]
    return idx
