"""Positive-pair census for the contrastive encoder (idea_037, exp_008; recount in idea_039/exp_012).

A *cross-instrument positive* is one canonical structure with spectra on BOTH sides of an
instrument split — a timsTOF spectrum and a non-timsTOF one. Those pairs are what a contrastive
spectrum-structure encoder trains on, so their count is the go/no-go for the encoder run.

The side split is passed in as a boolean mask rather than computed here, because exp_008 and
exp_012 disagree about how to compute it and the whole point of exp_012 is to run the same
census under both definitions:

* **library-based** — `ingest_lib in timstof_libs`. What exp_008 used. The timsTOF libraries hold
  ~90k spectra whose own `instrument_type` is Orbitrap/QTOF/NA, so this flag mislabels them and
  counts same-instrument pairs as cross-instrument ones.
* **instrument-based** — `instrument_type == 'timsTOF'`. What idea_039 proposes. exp_009 cell 03
  measured the disagreement at 92,350 train rows.

Everything here is pandas/numpy only, so it is identical on Colab and Kaggle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ce_scalar(v) -> float | None:
    """`collision_energy_ev` is a list per spectrum — reduce it to one float (mean), or None."""
    if v is None:
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        vals = [float(x) for x in np.ravel(v) if x is not None and np.isfinite(float(x))]
        return float(np.mean(vals)) if vals else None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def per_key_counts(df: pd.DataFrame, side: np.ndarray, *, key_col: str = "ckey",
                   lib_col: str = "ingest_lib", instr_col: str = "instrument_type") -> pd.DataFrame:
    """One row per canonical key: spectra on each side of `side`, and the cross-pair count."""
    d = df.assign(_side=np.asarray(side, dtype=bool))
    gk = d.groupby(key_col, sort=True)
    out = pd.DataFrame({
        "n_spectra": gk.size(),
        "n_tims": gk["_side"].sum().astype("int64"),
        "n_libs": gk[lib_col].nunique(),
        "n_instruments": gk[instr_col].nunique(),
    })
    out["n_other"] = out["n_spectra"] - out["n_tims"]
    out["cross"] = (out["n_tims"] > 0) & (out["n_other"] > 0)
    out["cross_pairs"] = out["n_tims"] * out["n_other"]
    return out


def _ce_by_key(d: pd.DataFrame, key_col: str, ce_col: str) -> dict:
    """key -> ascending array of that key's known CE values (spectra with no CE are dropped)."""
    return {k: np.sort(s.dropna().astype("float64").to_numpy())
            for k, s in d.groupby(key_col, sort=True)[ce_col]}


def ce_matched_pairs(df: pd.DataFrame, side: np.ndarray, keys, *, tol: float,
                     key_col: str = "ckey", ce_col: str = "_ce",
                     progress=lambda x, **k: x) -> pd.DataFrame:
    """Per key in `keys`: cross pairs with a known CE on both sides, and how many match within tol.

    `known` is the denominator for `matched`: a key whose spectra have no recorded CE contributes
    0 to both, so a low matched/known ratio means genuinely different energies, not missing data.
    """
    d = df[df[key_col].isin(set(keys))]
    s = np.asarray(side, dtype=bool)[df[key_col].isin(set(keys)).to_numpy()]
    ce_t, ce_o = _ce_by_key(d[s], key_col, ce_col), _ce_by_key(d[~s], key_col, ce_col)
    empty, rows = np.empty(0), []
    for k in progress(list(keys)):
        a, b = ce_t.get(k, empty), ce_o.get(k, empty)
        m = int((np.searchsorted(b, a + tol, "right") - np.searchsorted(b, a - tol, "left")).sum()) \
            if len(a) and len(b) else 0
        rows.append((k, len(a) * len(b), m))
    return pd.DataFrame(rows, columns=[key_col, "ce_known_pairs", "ce_matched_pairs"])


def census_row(d: pd.DataFrame, label: str) -> dict:
    """Collapse a per-key table (or one novelty class of it) to the census line."""
    return dict(novelty=label, keys=len(d), keys_2plus_spectra=int((d["n_spectra"] >= 2).sum()),
                keys_with_tims=int((d["n_tims"] > 0).sum()), cross_keys=int(d["cross"].sum()),
                cross_pairs=int(d["cross_pairs"].sum()),
                ce_known_pairs=int(d["ce_known_pairs"].sum()),
                ce_matched_pairs=int(d["ce_matched_pairs"].sum()),
                keys_with_ce_matched_pair=int((d["ce_matched_pairs"] > 0).sum()))


def census(per_key: pd.DataFrame, *, novelty_col: str = "novelty") -> pd.DataFrame:
    """The 'all' line plus one line per novelty class."""
    return pd.DataFrame([census_row(per_key, "all")] +
                        [census_row(d, n) for n, d in per_key.groupby(novelty_col, sort=True)])


def flag_disagreement(lib_flag: np.ndarray, instr_flag: np.ndarray) -> dict:
    """How far the two timsTOF definitions diverge, per spectrum (idea_039's premise)."""
    a, b = np.asarray(lib_flag, dtype=bool), np.asarray(instr_flag, dtype=bool)
    return dict(n_rows=int(a.size), lib_true=int(a.sum()), instr_true=int(b.sum()),
                disagree=int((a != b).sum()),
                lib_only=int((a & ~b).sum()),      # in a timsTOF library, not a timsTOF instrument
                instr_only=int((~a & b).sum()))    # a timsTOF instrument outside the timsTOF libs
