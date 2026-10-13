"""Layer A: precursor-filtered spectral library matching against the train spectra.

Numerical core for the Layer A notebooks (exp_002); the notebook orchestrates, this
module computes. Everything is keyed on the **canonical** InChIKey14 (exp_004's
`canonical_keys.parquet` map `normalized_smiles -> canonical_key`), not the raw
`inchikey14`, so tautomer-equivalent structures share one rank and the ~1,500 raw-key
collisions exp_004 found cannot silently hide the correct structure behind a different
one that shares a 14-char prefix (see exp_004 results.md).

Two similarities, both self-contained with zero third-party dependency, so they run on the
Kaggle offline image with only rdkit attached: a binned cosine, and the spectral entropy
similarity of Li et al. (2021). exp_010's sweep settled which to use — entropy took
cross-instrument C1 MRR@25 from 0.8840 to 0.9121, the only knob in that sweep to clear noise,
and it needs no matchms, which is why exp_011 (matchms offline wheels) was dropped. The same
sweep found matchms' modified cosine scoring 0.8840, identical to plain cosine greedy, on a
precursor-matched same-adduct dev set: the mass-shift term buys nothing there (idea_033).

Memory: the library's binned spectra are built on demand behind an LRU, never all at once.
Precomputing all ~2.5M of them held 11-22 GB of Python dicts and restarted the Kaggle kernel;
it was also wasted work, since only rows inside a query's precursor window are ever scored.
"""
from __future__ import annotations

import functools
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
        vec_cache_size: int | None = 300_000,
        similarity: str = "cosine",
        curate_top_n: int | None = None,
        curate_floor: float = 0.0,
        curate_sqrt: bool = False,
        frag_tol_da: float = 0.02,
    ) -> None:
        if similarity not in ("cosine", "entropy"):
            raise ValueError(f"similarity must be 'cosine' or 'entropy', got {similarity!r}")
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
        self.similarity = similarity
        self.frag_tol_da = frag_tol_da
        # Curation is a no-op under the default (top_n=None, floor=0, no transform), so the
        # cosine path is bit-for-bit what it was before `similarity` existed.
        self._cur = dict(top_n=curate_top_n, floor=curate_floor, sqrt_transform=curate_sqrt)
        # Binned spectra are computed ON DEMAND behind an LRU, never all at once. Precomputing
        # all ~2.5M of them needs 11-22 GB (a dict of ~50-100 boxed floats is 4-9 KB), which OOMs
        # a Kaggle notebook -- and it is wasted work besides: only rows inside a query's precursor
        # window are ever scored, so the vast majority of those dicts would never be read.
        self._mzs = lib["ms2_mzs"].to_numpy()
        self._ints = lib["ms2_normalized_intensities"].to_numpy()
        nd = bin_decimals

        @functools.lru_cache(maxsize=vec_cache_size)
        def _vec(i: int) -> dict[float, float]:
            return binned_vec(self._mzs[i], self._ints[i], nd)

        self._vec = _vec            # per-instance cache: two indexes never share entries

        # Entropy similarity scores raw peak lists, not binned dicts, so it needs its own
        # on-demand cache of curated (m/z, intensity) arrays — same LRU discipline and the same
        # reason: precomputing all ~2.5M would OOM the kernel and most would never be read.
        _cur = self._cur

        @functools.lru_cache(maxsize=vec_cache_size)
        def _peaks(i: int) -> tuple[np.ndarray, np.ndarray]:
            return curate(self._mzs[i], self._ints[i], **_cur)

        self._peaks = _peaks
        # representative SMILES + popularity per canonical key (deterministic: first after
        # the (precursor_mz, normalized_smiles) sort above).
        self.best_smiles = lib.groupby("canonical_key", sort=True)["normalized_smiles"].first().to_dict()
        self.popularity = lib.groupby("canonical_key", sort=True).size()

    @property
    def n_structures(self) -> int:
        return len(self.best_smiles)

    def cache_info(self):
        """LRU statistics for the spectrum cache this index's similarity actually uses
        (hits, misses, currsize, maxsize)."""
        return self._peaks.cache_info() if self.similarity == "entropy" else self._vec.cache_info()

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
        """One spectrum -> {canonical_key: best similarity} over the precursor window.

        The scorer is whichever this index was built with: the binned cosine, or the
        entropy similarity exp_010's sweep picked (idea_003).
        """
        sel = self._window(mz, mode, adduct, same_adduct, exclude_lib, 1.0)
        if self.cand_cap is not None and len(sel) > self.cand_cap:
            order = np.argsort(np.abs(self.mz[sel] - mz))[: self.cand_cap]
            sel = sel[order]
        out: dict[str, float] = {}
        if self.similarity == "entropy":
            qm, qx = curate(mzs, ints, **self._cur)
            if len(qm) == 0:
                return out
            for i in sel:
                s = entropy_similarity(qm, qx, *self._peaks(int(i)), tol=self.frag_tol_da)
                k = self.key[i]
                if s > out.get(k, 0.0):
                    out[k] = s
            return out
        q = binned_vec(mzs, ints, self.bin_decimals)
        for i in sel:
            s = cosine(q, self._vec(int(i)))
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


# ---- sweep knobs (exp_010): curation, similarity and per-molecule fusion variants ----------

def curate(mzs: Sequence[float], ints: Sequence[float], *, top_n: int | None = 64,
           floor: float = 0.0, sqrt_transform: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Peak curation (idea_005): drop peaks below `floor`, keep the `top_n` most intense,
    optionally sqrt-compress intensities. Returns ascending-m/z arrays (matchms requires that)."""
    m = np.asarray(mzs, dtype="float64")
    x = np.asarray(ints, dtype="float64")
    if len(m) == 0:
        return m, x
    if floor > 0.0:
        keep = x >= floor * x.max()
        m, x = m[keep], x[keep]
    if top_n is not None and len(m) > top_n:
        keep = np.argsort(x)[::-1][:top_n]
        m, x = m[keep], x[keep]
    if sqrt_transform:
        x = np.sqrt(x)
    o = np.argsort(m)
    return m[o], x[o]


def spectral_entropy(ints: np.ndarray) -> float:
    """Shannon entropy of a spectrum's intensities, normalized to sum 1."""
    x = np.asarray(ints, dtype="float64")
    s = x.sum()
    if s <= 0:
        return 0.0
    p = x[x > 0] / s
    return float(-(p * np.log(p)).sum())


def _entropy_weight(ints: np.ndarray) -> np.ndarray:
    """Li et al. (2021) low-entropy weighting: spectra below 3 nats get their intensities
    compressed by i**(0.25 + 0.25*S), which suppresses a few dominant peaks."""
    x = np.asarray(ints, dtype="float64")
    s = spectral_entropy(x)
    if s < 3.0:
        x = x ** (0.25 + 0.25 * s)
    t = x.sum()
    return x / t if t > 0 else x


def _align(mzs_a, ints_a, mzs_b, ints_b, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one peak match within `tol` Da, most intense pair first. Returns the two
    spectra as aligned vectors: matched peaks share a slot, unmatched ones get 0 in the other."""
    ma, xa = np.asarray(mzs_a, "float64"), np.asarray(ints_a, "float64")
    mb, xb = np.asarray(mzs_b, "float64"), np.asarray(ints_b, "float64")
    used_b: set[int] = set()
    pairs: list[tuple[float, float]] = []
    for i in np.argsort(xa)[::-1]:
        cand = [j for j in np.flatnonzero(np.abs(mb - ma[i]) <= tol) if j not in used_b]
        if cand:
            j = max(cand, key=lambda j: xb[j])
            used_b.add(int(j))
            pairs.append((float(xa[i]), float(xb[j])))
        else:
            pairs.append((float(xa[i]), 0.0))
    pairs += [(0.0, float(xb[j])) for j in range(len(mb)) if j not in used_b]
    arr = np.asarray(pairs, dtype="float64").reshape(-1, 2)
    return arr[:, 0], arr[:, 1]


def entropy_similarity(mzs_a, ints_a, mzs_b, ints_b, tol: float = 0.02) -> float:
    """Spectral entropy similarity (idea_003, Li et al. Nat Methods 2021), in [0, 1].

    1 for identical spectra, 0 when no peak matches. Unlike cosine it rewards agreement on the
    whole intensity distribution rather than on the dot product alone.
    """
    if len(mzs_a) == 0 or len(mzs_b) == 0:
        return 0.0
    a, b = _align(mzs_a, _entropy_weight(ints_a), mzs_b, _entropy_weight(ints_b), tol)
    sa, sb = a.sum(), b.sum()
    if sa <= 0 or sb <= 0:
        return 0.0
    a, b = a / sa, b / sb
    ab = (a + b) / 2.0
    sim = 1.0 - (2.0 * spectral_entropy(ab) - spectral_entropy(a) - spectral_entropy(b)) / np.log(4.0)
    return float(min(1.0, max(0.0, sim)))


def fuse(per_spectrum: Sequence[Mapping[str, float]], mode: str = "max") -> dict[str, float]:
    """Combine a molecule's per-spectrum {key: score} dicts into one (idea_004).

    max      — best single spectrum wins (the exp_002/exp_008 default).
    mean     — average over ALL the molecule's spectra, counting a key missing from a spectrum
               as 0, so a key seen once in ten spectra is not treated as strong evidence.
    noisy_or — 1 - prod(1 - s): independent-evidence accumulation, rewards repeated support.
    """
    hits = list(per_spectrum)
    if mode == "max":
        return fuse_max(hits)
    keys = {k for h in hits for k in h}
    n = max(len(hits), 1)
    if mode == "mean":
        return {k: sum(h.get(k, 0.0) for h in hits) / n for k in keys}
    if mode == "noisy_or":
        out = {}
        for k in keys:
            p = 1.0
            for h in hits:
                p *= 1.0 - min(max(h.get(k, 0.0), 0.0), 1.0)
            out[k] = 1.0 - p
        return out
    raise ValueError(f"unknown fusion mode {mode!r} (max | mean | noisy_or)")
