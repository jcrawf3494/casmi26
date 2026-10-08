"""Layer A: precursor-filtered spectral library matching against the train spectra.

Numerical core for the Layer A notebooks (exp_002); the notebook orchestrates, this
module computes. Everything is keyed on the **canonical** InChIKey14 (exp_004's
`canonical_keys.parquet` map `normalized_smiles -> canonical_key`), not the raw
`inchikey14`, so tautomer-equivalent structures share one rank and the ~1,500 raw-key
collisions exp_004 found cannot silently hide the correct structure behind a different
one that shares a 14-char prefix (see exp_004 results.md).

Similarity is a self-contained binned cosine with zero third-party dependency, so it runs
on the Kaggle offline image with only rdkit attached. exp_003 established that matchms
modified cosine ranks better (same-compound median 0.1296 vs this binned control's 0.0337);
swapping it in is a follow-up that needs the matchms wheels bundled into a Dataset.
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


def binned_vec(mzs: Sequence[float], ints: Sequence[float], nd: int) -> dict[float, float]:
    """Peak list -> {m/z rounded to `nd` decimals: summed intensity}."""
    v: dict[float, float] = {}
    for m, x in zip(mzs, ints):
        k = round(float(m), nd)
        v[k] = v.get(k, 0.0) + float(x)
    return v


def cosine(a: Mapping[float, float], b: Mapping[float, float]) -> float:
    """Cosine similarity of two sparse binned spectra."""
    if not a or not b:
        return 0.0
    num = sum(w * b.get(k, 0.0) for k, w in a.items())
    na = sum(w * w for w in a.values()) ** 0.5
    nb = sum(w * w for w in b.values()) ** 0.5
    return num / (na * nb) if na and nb else 0.0


def build_key_map(
    smiles: Iterable[str],
    cache: Mapping[str, str],
    canon_fn: Callable[[str], str | None],
    *,
    progress: Callable[[Iterable], Iterable] | None = None,
) -> dict[str, str]:
    """normalized_smiles -> canonical_key for every SMILES given.

    Uses the exp_004 `cache` where present (the fast path); for any SMILES missing from
    the cache it falls back to `canon_fn` (e.g. `casmi.metric.smiles_to_inchikey14`), which
    is the expensive tautomer canonicalization the cache exists to avoid. Unparseable
    SMILES are dropped. `progress` wraps the fallback loop (pass a tqdm factory).
    """
    uniq = list(dict.fromkeys(smiles))
    out: dict[str, str] = {}
    missing: list[str] = []
    for s in uniq:
        k = cache.get(s)
        if k:
            out[s] = k
        else:
            missing.append(s)
    it = progress(missing) if progress is not None else missing
    for s in it:
        k = canon_fn(s)
        if k:
            out[s] = k
    return out


class LibraryIndex:
    """Mass-sorted train library with a per-row canonical key, for window matching.

    Candidates for a query are the rows whose precursor m/z is within `ppm_window` ppm,
    optionally restricted to the same ionization mode / adduct. Scores fuse to the max
    cosine per canonical key.
    """

    def __init__(
        self,
        lib: pd.DataFrame,
        key_map: Mapping[str, str],
        *,
        ppm_window: float = 10.0,
        bin_decimals: int = 2,
        cand_cap: int | None = 3000,
    ) -> None:
        lib = lib.dropna(subset=["precursor_mz", "normalized_smiles"]).copy()
        lib["canonical_key"] = lib["normalized_smiles"].map(key_map)
        lib = lib.dropna(subset=["canonical_key"])
        lib = lib.sort_values(["precursor_mz", "normalized_smiles"]).reset_index(drop=True)
        self.lib = lib
        self.mz = lib["precursor_mz"].to_numpy()
        self.mode = lib["ionization_mode"].to_numpy()
        self.adduct = lib["adduct"].to_numpy()
        self.key = lib["canonical_key"].to_numpy()
        self.ingest = (
            lib["ingest_lib"].to_numpy() if "ingest_lib" in lib.columns
            else np.array([None] * len(lib), dtype=object)
        )
        self.ppm_window = ppm_window
        self.bin_decimals = bin_decimals
        self.cand_cap = cand_cap
        self._vecs: list[dict[float, float]] | None = None
        # representative SMILES + popularity per canonical key (deterministic: first after
        # the (precursor_mz, normalized_smiles) sort above).
        self.best_smiles = lib.groupby("canonical_key", sort=True)["normalized_smiles"].first().to_dict()
        self.popularity = lib.groupby("canonical_key", sort=True).size()

    @property
    def n_structures(self) -> int:
        return len(self.best_smiles)

    def build_vectors(self, progress: Callable[[Iterable], Iterable] | None = None) -> None:
        """Precompute the binned spectrum for every library row (one pass, reused across queries)."""
        mzs = self.lib["ms2_mzs"].to_numpy()
        ints = self.lib["ms2_normalized_intensities"].to_numpy()
        idx = range(len(self.lib))
        it = progress(idx) if progress is not None else idx
        self._vecs = [binned_vec(mzs[i], ints[i], self.bin_decimals) for i in it]

    def _window(self, mz: float, mode: str, adduct: str | None, same_adduct: bool,
                exclude_lib: str | None, widen: float) -> np.ndarray:
        w = self.ppm_window * 1e-6 * widen
        lo, hi = np.searchsorted(self.mz, [mz * (1 - w), mz * (1 + w)])
        sel = np.arange(lo, hi)
        if len(sel) == 0:
            return sel
        keep = self.mode[sel] == mode
        if same_adduct and adduct is not None:
            keep &= self.adduct[sel] == adduct
        if exclude_lib is not None:
            keep &= self.ingest[sel] != exclude_lib
        return sel[keep]

    def match(
        self,
        mzs: Sequence[float],
        ints: Sequence[float],
        mode: str,
        adduct: str | None,
        mz: float,
        *,
        same_adduct: bool = True,
        exclude_lib: str | None = None,
    ) -> dict[str, float]:
        """One spectrum -> {canonical_key: best cosine} over the precursor window."""
        if self._vecs is None:
            raise RuntimeError("call build_vectors() before match()")
        sel = self._window(mz, mode, adduct, same_adduct, exclude_lib, 1.0)
        if self.cand_cap is not None and len(sel) > self.cand_cap:
            order = np.argsort(np.abs(self.mz[sel] - mz))[: self.cand_cap]
            sel = sel[order]
        q = binned_vec(mzs, ints, self.bin_decimals)
        out: dict[str, float] = {}
        for i in sel:
            s = cosine(q, self._vecs[i])
            k = self.key[i]
            if s > out.get(k, 0.0):
                out[k] = s
        return out

    def pad_keys(self, mz: float, mode: str, have: set[str], need: int, widen: float) -> list[str]:
        """Popularity-ranked canonical keys in a widened window, excluding `have`, to fill slots."""
        sel = self._window(mz, mode, None, same_adduct=False, exclude_lib=None, widen=widen)
        order = pd.Index(self.key[sel]).value_counts().index  # most frequent first
        return [k for k in order if k not in have][:need]


def fuse_max(per_spectrum: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Fuse several spectra's {key: score} dicts into one, taking the max per key (idea_004)."""
    fused: dict[str, float] = {}
    for hits in per_spectrum:
        for k, s in hits.items():
            if s > fused.get(k, 0.0):
                fused[k] = s
    return fused


def rank_keys(scores: Mapping[str, float], top_n: int) -> list[str]:
    """Canonical keys ranked by descending score (deterministic tie-break on the key)."""
    return sorted(scores, key=lambda k: (-scores[k], k))[:top_n]
