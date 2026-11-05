"""exp_066: fixed-split MassSpecGym extra-real-spectrum ablation helpers.

Never reads or creates hidden test labels; every measured spectrum has a source and
a canonical training identity. A simple observable-peak signature detects obvious
duplicate spectra without hashing/digesting files or training runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from . import next72 as n72


def _peak_signature(mzs, ints, take=12):
    mz = np.asarray(mzs, dtype=float).ravel()
    it = np.asarray(ints, dtype=float).ravel()
    if not len(mz) or len(it) != len(mz):
        return ()
    good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[good], it[good]
    if not len(mz):
        return ()
    top = np.argsort(-it, kind="stable")[:take]
    return tuple(sorted((round(float(mz[i]), 2), round(float(it[i]), 2)) for i in top))


def signature_series(frame, *, take: int, progress=lambda it, **kw: it):
    """Row-level observable signatures, no content digests/checksums."""
    out = []
    for row in progress(frame.itertuples(index=False), total=len(frame),
                        desc="observable peak dedupe", miniters=10):
        out.append((row.canonical_key, str(row.adduct),
                    round(float(row.precursor_mz), 2),
                    _peak_signature(row.ms2_mzs, row.ms2_normalized_intensities, take)))
    return out


def clean_extra(extra: pd.DataFrame, train: pd.DataFrame, allowed_keys: set,
                blocked: set, *, sig_peaks: int, max_extra_per_key: int,
                progress=lambda it, **kw: it):
    """Return filtered extra rows with identical train/extra signatures excluded."""
    need = {"canonical_key", "normalized_smiles", "ms2_mzs",
            "ms2_normalized_intensities", "adduct", "precursor_mz"}
    for label, frame in (("external", extra), ("train", train)):
        absent = need - set(frame.columns)
        if absent:
            raise ValueError(f"{label} missing {sorted(absent)}")
    keep = extra.loc[extra.canonical_key.isin(allowed_keys) &
                     ~extra.canonical_key.isin(blocked)].copy()
    before = len(keep)
    keep = keep[keep.precursor_mz.notna() & keep.adduct.notna()]
    train = train.loc[train.canonical_key.isin(allowed_keys)].copy()
    base_sig = set(signature_series(train, take=sig_peaks, progress=progress))
    ext_sig = signature_series(keep, take=sig_peaks, progress=progress)
    seen = set(base_sig)
    chosen = []
    by_key = {}
    for idx, sig in enumerate(ext_sig):
        key = keep.iloc[idx].canonical_key
        if not sig[-1] or sig in seen or by_key.get(key, 0) >= max_extra_per_key:
            continue
        seen.add(sig)
        by_key[key] = by_key.get(key, 0) + 1
        chosen.append(idx)
    out = keep.iloc[chosen].copy().reset_index(drop=True)
    return out, dict(external_raw=int(len(extra)), eligible_before_dedupe=int(before),
                     retained=int(len(out)), dropped_duplicate_or_per_key_cap=int(len(keep)-len(out)),
                     distinct_train_keys=int(out.canonical_key.nunique()),
                     extra_per_train_key_cap=int(max_extra_per_key),
                     blocked_identities=int(len(blocked)))


def paired_results(baseline: pd.DataFrame, augmented: pd.DataFrame, folds: pd.DataFrame,
                   np_keys: set, *, seed: int, draws: int):
    x = baseline[["canonical_key", "rr", "reachable"]].rename(columns={
        "rr": "rr_base", "reachable": "reachable_base"})
    y = augmented[["canonical_key", "rr", "reachable"]].rename(columns={
        "rr": "rr_extra", "reachable": "reachable_extra"})
    z = x.merge(y, on="canonical_key", how="inner", validate="one_to_one")
    if len(z) != len(x) or len(z) != len(y):
        raise ValueError("paired model predictions are missing molecules")
    if not (z.reachable_base == z.reachable_extra).all():
        raise ValueError("reach differs: models were not evaluated on same pool")
    z["delta"] = z.rr_extra - z.rr_base
    z["np"] = z.canonical_key.isin(np_keys)
    z["novelty"] = z.canonical_key.map(
        folds.drop_duplicates("canonical_key").set_index("canonical_key").novelty)
    rows = []
    for group, f in [("all", z), ("np", z[z.np]), ("reachable", z[z.reachable_base]),
                     *[(str(k), v) for k, v in z.groupby("novelty", sort=True)]]:
        if not len(f):
            continue
        ci = n72.interval(f.rr_extra.to_numpy(), f.rr_base.to_numpy(), seed, draws)
        rows.append(dict(group=group, n=int(len(f)),
                         base_mrr25=float(f.rr_base.mean()),
                         extra_mrr25=float(f.rr_extra.mean()),
                         gain=float(f.delta.mean()), ci95=ci.get("ci95"),
                         reachable_rate=float(f.reachable_base.mean())))
    return z, rows
