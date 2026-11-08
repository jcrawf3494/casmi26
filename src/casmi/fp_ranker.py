"""Experiment 015: in-window softmax spectrum->fingerprint raw-logit ranker."""
from __future__ import annotations
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from .metric import dedupe_candidates


def histogram(mzs, ints, cfg, mass):
    """Fixed fp32 fragment+neutral-loss histogram; deterministic top intensity peaks."""
    n = cfg['n_bins']; out = np.zeros(n * 2, dtype=np.float32)
    mz = np.asarray(mzs if mzs is not None else [], dtype=float).reshape(-1)
    z = np.asarray(ints if ints is not None else [], dtype=float).reshape(-1)
    size = min(len(mz), len(z)); mz, z = mz[:size], z[:size]
    ok = np.isfinite(mz) & np.isfinite(z) & (mz > 0) & (z > 0)
    mz, z = mz[ok], z[ok]
    if len(mz) > cfg['max_peaks']:
        idx = np.argsort(-z, kind='stable')[:cfg['max_peaks']]; mz, z = mz[idx], z[idx]
    for off, m in ((0, mz), (n, mass - mz)):
        valid = (m >= 0) & (m < n * cfg['bin_da'])
        np.add.at(out, off + (m[valid] / cfg['bin_da']).astype(np.int64), np.sqrt(z[valid]))
    out /= max(np.linalg.norm(out), 1e-12)
    return out


def merge_view(spectra, cfg, mass):
    if not spectra:
        return np.zeros(cfg['n_bins'] * 2, dtype=np.float32)
    h = sum((histogram(s.ms2_mzs, s.ms2_normalized_intensities, cfg, mass)
             for s in spectra), np.zeros(cfg['n_bins'] * 2, dtype=np.float32))
    return h / max(np.linalg.norm(h), 1e-12)


def make_fps(smiles, bits, radius, progress=lambda it: it):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    out = []
    for smi in progress(smiles):
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        out.append(gen.GetFingerprintAsNumPy(m).astype(np.float32) if m else None)
    return out


def mass_window(masses, center, ppm):
    if not np.isfinite(center) or center <= 0:
        return np.empty(0, dtype=int)
    return np.flatnonzero(np.isfinite(masses) & (abs(masses - center) <= ppm * 1e-6 * center))


def make_decoys(true_idx, window, n_decoys, rng):
    other = np.asarray([int(i) for i in window if int(i) != int(true_idx)], dtype=np.int64)
    if len(other) == 0:
        return None  # never train the fake 64-way problem with repeated positive labels
    picks = rng.choice(other, size=n_decoys, replace=len(other) < n_decoys)
    return np.concatenate(([int(true_idx)], picks))


def torch_model(n_in, n_out, hidden, dropout):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.LayerNorm(hidden), nn.Linear(hidden, n_out))


def centred_dot(z, fp):
    """Raw bit logits, no sigmoid/normalization; centre per example across candidate slate."""
    scores = (fp * z[:, None, :]).sum(dim=-1)
    return scores - scores.mean(dim=1, keepdim=True)


def centered_numpy(z, f):
    values = np.asarray(f, np.float32) @ np.asarray(z, np.float32)
    return values - values.mean() if len(values) else values


def rank_candidates(indices, scores, pool, filler_ids, n=25):
    pairs = sorted(zip(indices, scores), key=lambda x: (-float(x[1]), pool.iloc[int(x[0])].ckey))
    ids = [int(i) for i, _ in pairs]
    seen = set(ids)
    ids += [int(i) for i in filler_ids if int(i) not in seen]
    return dedupe_candidates(pool.iloc[ids].normalized_smiles.tolist(), max_n=n)


def two_view_scores(z_a, z_b, fps):
    a, b = centered_numpy(z_a, fps), centered_numpy(z_b, fps)
    return (a + b) / 2.0


def save_torch_atomic(payload, destination):
    import os, torch
    tmp = str(destination) + '.tmp'
    torch.save(payload, tmp); os.replace(tmp, destination)
    if hasattr(os, 'sync'):
        os.sync()


def mass_window_sorted(sorted_masses, order, center, ppm):
    """O(log N + candidates) mass window for millions of online decoy samples."""
    if not np.isfinite(center) or center <= 0:
        return np.empty(0, dtype=np.int64)
    delta = ppm * 1e-6 * center
    lo = np.searchsorted(sorted_masses, center - delta, side='left')
    hi = np.searchsorted(sorted_masses, center + delta, side='right')
    return np.asarray(order[lo:hi], dtype=np.int64)
