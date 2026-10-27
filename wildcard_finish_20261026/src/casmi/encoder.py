"""Contrastive spectrum-structure encoder (idea_015 / idea_009, run by exp_013).

Two towers trained with a symmetric InfoNCE loss:

* the **spectrum tower** reads a peak set — (m/z, intensity) pairs plus the precursor m/z — and
  returns a unit-norm embedding;
* the **structure tower** reads a Morgan fingerprint of the molecule and returns an embedding in
  the same space.

At inference the spectrum embedding is matched against the embeddings of candidate structures, so
the tower is a *ranker over structures we can enumerate* — it cannot invent a structure. That is
why it addresses C2 (a structure in a candidate DB but not in the spectral library) and only
partly C3, and why Layer A's library matching stays in the pipeline.

Positives come from exp_012's census: one canonical key with spectra on both sides of the
instrument split (`instrument_type == 'timsTOF'` vs not — idea_039, NOT library membership).
Pairing cross-instrument is the whole point: a tower trained on same-instrument pairs learns the
instrument, not the chemistry, and the competition's test spectra are timsTOF while most of the
library is not.

torch is imported lazily inside `torch_modules()` so that the tokenizer, the fingerprinter, the
pair sampler and the metrics here are importable — and testable — on a machine with no torch, and
so that `python -m casmi.stamp` never needs it.
"""
from __future__ import annotations

import numpy as np

PAD_MZ = 0.0          # a padded peak slot carries m/z 0 and intensity 0 and is masked out
PAD_INT = 0.0


# ---- spectrum tokenizing (pure numpy) --------------------------------------------------------

def peak_tokens(mzs, ints, *, max_peaks: int = 128, sqrt_intensity: bool = True
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A peak list -> fixed-length (mz, intensity, mask) arrays, most intense peaks kept.

    Peaks are returned in ascending m/z, which keeps a positional encoding meaningful; the mask is
    True for real peaks. `sqrt_intensity` compresses the dynamic range so a base peak does not
    swamp the structurally informative weak peaks (the same transform exp_010 sweeps over).
    """
    m = np.asarray(mzs, dtype="float32").ravel()
    x = np.asarray(ints, dtype="float32").ravel()
    if len(m) > max_peaks:
        keep = np.argsort(x)[::-1][:max_peaks]
        m, x = m[keep], x[keep]
    o = np.argsort(m, kind="stable")
    m, x = m[o], x[o]
    if sqrt_intensity:
        x = np.sqrt(np.clip(x, 0.0, None))
    n = len(m)
    out_m = np.full(max_peaks, PAD_MZ, dtype="float32")
    out_x = np.full(max_peaks, PAD_INT, dtype="float32")
    out_m[:n], out_x[:n] = m, x
    mask = np.zeros(max_peaks, dtype=bool)
    mask[:n] = True
    return out_m, out_x, mask


def mz_features(mz: np.ndarray, *, n_freq: int = 32, min_wavelength: float = 0.02,
                max_wavelength: float = 2000.0) -> np.ndarray:
    """Sinusoidal encoding of absolute m/z over a log-spaced band of wavelengths.

    A learned embedding over binned m/z cannot resolve the sub-0.01 Da differences that separate
    two formulas, and a raw float gives the network no scale to work with. Sinusoids at many
    wavelengths give both: the shortest wavelength here resolves 0.02 Da, the fragment tolerance
    used everywhere else in this project.
    """
    mz = np.asarray(mz, dtype="float32")
    wl = np.geomspace(min_wavelength, max_wavelength, n_freq).astype("float32")
    ang = 2.0 * np.pi * mz[..., None] / wl
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype("float32")


# ---- structure fingerprints -------------------------------------------------------------------

def morgan_fp(smiles: str, *, n_bits: int = 2048, radius: int = 2) -> np.ndarray | None:
    """Binary Morgan fingerprint, or None when RDKit cannot parse the SMILES."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.frombuffer(bytes(gen.GetFingerprintAsNumPy(mol)), dtype="uint8").astype("float32")


def fingerprint_matrix(smiles_by_key: dict, *, n_bits: int = 2048, radius: int = 2,
                       progress=lambda x, **k: x) -> tuple[list, np.ndarray]:
    """{canonical_key: smiles} -> (keys in order, fingerprint matrix). Unparseable keys are dropped."""
    keys, rows = [], []
    for k in progress(list(smiles_by_key)):
        fp = morgan_fp(smiles_by_key[k], n_bits=n_bits, radius=radius)
        if fp is not None:
            keys.append(k)
            rows.append(fp)
    return keys, (np.stack(rows) if rows else np.zeros((0, n_bits), dtype="float32"))


# ---- positive-pair sampling -------------------------------------------------------------------

def cross_instrument_pairs(keys: np.ndarray, side: np.ndarray, *, rng, per_key: int = 1
                           ) -> np.ndarray:
    """Sample (timsTOF row, other row) index pairs within each key — the contrastive positives.

    `keys` and `side` are per-spectrum arrays over the same rows. Only keys with spectra on both
    sides can contribute, which is exactly the count exp_012 gates the run on. Sampling instead of
    enumerating keeps a key with many spectra from dominating an epoch: exp_008 measured 4.5M
    cross pairs over ~9k keys, so enumeration would train mostly on a handful of structures.
    """
    keys = np.asarray(keys)
    side = np.asarray(side, dtype=bool)
    order = np.argsort(keys, kind="stable")
    out = []
    for k_rows in np.split(order, np.unique(keys[order], return_index=True)[1][1:]):
        a, b = k_rows[side[k_rows]], k_rows[~side[k_rows]]
        if len(a) == 0 or len(b) == 0:
            continue
        n = min(per_key, len(a) * len(b))
        out.extend(zip(rng.choice(a, n, replace=len(a) < n),
                       rng.choice(b, n, replace=len(b) < n)))
    return np.asarray(out, dtype="int64").reshape(-1, 2)


def split_keys_by_fold(keys, folds, *, holdout_fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Train/validation masks over per-spectrum rows, split BY KEY so no structure straddles both.

    Splitting by spectrum would put two spectra of one molecule on both sides and the validation
    retrieval number would then measure memorisation, not generalisation.
    """
    f = np.asarray(folds)
    val = f == holdout_fold
    return ~val, val


# ---- retrieval metrics (pure numpy; the real metric stays casmi.metric) ----------------------

def retrieval_at_k(sim: np.ndarray, truth_idx: np.ndarray, k: int = 25) -> float:
    """Share of queries whose true structure is in the top-k columns of a similarity matrix."""
    sim, truth_idx = np.asarray(sim), np.asarray(truth_idx)
    if sim.size == 0:
        return 0.0
    kk = min(k, sim.shape[1])
    top = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
    return float((top == truth_idx[:, None]).any(axis=1).mean())


def mrr_from_similarity(sim: np.ndarray, truth_idx: np.ndarray, k: int = 25) -> float:
    """MRR@k over a similarity matrix — the in-training proxy for the competition metric.

    It is a PROXY, not the metric: it ranks a fixed candidate set by embedding similarity, while
    the leaderboard ranks 25 SMILES per molecule after tautomer canonicalization. Anything
    reported as an MRR for a submission must go through `casmi.metric`.
    """
    sim, truth_idx = np.asarray(sim), np.asarray(truth_idx)
    if sim.size == 0:
        return 0.0
    order = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    hit = order == truth_idx[:, None]
    rank = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    return float(np.where(rank > 0, 1.0 / np.maximum(rank, 1), 0.0).mean())


# ---- the torch towers (imported lazily) -------------------------------------------------------

def torch_modules():
    """Return (SpectrumEncoder, StructureEncoder, info_nce). torch is imported only here."""
    import torch
    from torch import nn

    class SpectrumEncoder(nn.Module):
        """Transformer over peak tokens: [sin/cos m/z features ++ intensity] -> mean pool -> project."""

        def __init__(self, *, d_model=256, n_freq=32, n_layers=4, n_heads=8, d_out=256, dropout=0.1):
            super().__init__()
            self.n_freq = n_freq
            self.inp = nn.Linear(2 * n_freq + 1, d_model)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                               batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_out))

        def forward(self, mz_feat, ints, mask):
            """mz_feat (B,P,2F) · ints (B,P) · mask (B,P) True on real peaks -> (B,d_out) unit norm."""
            h = self.inp(torch.cat([mz_feat, ints.unsqueeze(-1)], dim=-1))
            h = self.body(h, src_key_padding_mask=~mask)
            w = mask.float().unsqueeze(-1)
            pooled = (h * w).sum(1) / w.sum(1).clamp(min=1.0)   # masked mean, never /0
            return nn.functional.normalize(self.head(pooled), dim=-1)

    class StructureEncoder(nn.Module):
        """MLP over a binary fingerprint -> the same unit sphere as the spectrum tower."""

        def __init__(self, *, n_bits=2048, d_hidden=1024, d_out=256, dropout=0.1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_bits, d_hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(dropout),
                nn.LayerNorm(d_hidden), nn.Linear(d_hidden, d_out))

        def forward(self, fp):
            return nn.functional.normalize(self.net(fp), dim=-1)

    def info_nce(z_a, z_b, *, temperature=0.07, duplicate_mask=None):
        """Symmetric InfoNCE over an in-batch similarity matrix.

        `duplicate_mask[i, j] = True` marks an off-diagonal entry that is really a positive — two
        rows of the batch from the SAME canonical key. Without masking those out they are trained
        as negatives, which teaches the tower to separate a molecule from itself. The census says
        this is common: many keys carry dozens of spectra.
        """
        logits = z_a @ z_b.t() / temperature
        if duplicate_mask is not None:
            logits = logits.masked_fill(duplicate_mask, float("-inf"))
        target = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (nn.functional.cross_entropy(logits, target)
                      + nn.functional.cross_entropy(logits.t(), target))

    return SpectrumEncoder, StructureEncoder, info_nce


def duplicate_mask(keys) -> np.ndarray:
    """(B,B) True where two batch rows share a canonical key but are not the same row."""
    k = np.asarray(keys)
    same = k[:, None] == k[None, :]
    np.fill_diagonal(same, False)
    return same
