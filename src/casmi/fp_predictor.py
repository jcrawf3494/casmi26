"""exp_046: supervised fingerprint prediction from a peak set (idea_113).

The production ranker (`ranker_prod`, trained by exp_027) scores a candidate with a 1024-unit
MLP over a binned intensity histogram. exp_029 measured what that buys: ranking given reach
0.4156 on the honest train u COCONUT pool. Two facts say the scorer, not the pool, is what
separates us from the board:

* `pubchem_slice` records that two teams added PubChem whole and gained +0.001 to +0.002 --
  thousands of candidates per mass window and the ranker drowns. More pool does not help a
  scorer that cannot discriminate.
* exp_043 v2 found our ranker beats a random order among SAME-FORMULA isomers by +0.233, so it
  does read the spectrum; it simply reads a histogram, which cannot resolve the sub-0.01 Da
  differences that separate two formulas.

This module trains the other kind of scorer: a transformer over peak tokens that predicts the
molecule's Morgan fingerprint directly (a BCE objective per bit), then ranks candidates by how
well their fingerprints explain the predicted bit probabilities. It is the supervised framing of
`encoder.py`'s towers, and it escapes the gate that blocked exp_013: contrastive training needs
matched cross-instrument pairs, which exp_012 counted at 1,812 against a 5,000 bar, while
supervised prediction needs only a spectrum and its structure -- every labelled train spectrum
qualifies.

Three choices worth naming, because they are where this differs from exp_027's ranker:

1. **Tokens, not bins.** Each peak becomes a token carrying sinusoidal features of its m/z AND of
   its neutral loss (precursor - m/z), at wavelengths down to 0.02 Da. The precursor itself is
   token 0, flagged. A histogram cannot represent either.
2. **The target is the structure, not the slate.** exp_027 learns to pick the answer out of a
   sampled slate, so what it learns depends on the decoys it was shown. Predicting fingerprint
   bits is slate-free: the same trained model ranks a 5-candidate window and a 5,000-candidate
   window, which is the property a bigger pool needs.
3. **Scoring is a likelihood, not a dot product.** `candidate_scores` sums log p over a
   candidate's on-bits and log(1-p) over its off-bits, so a candidate is penalised for bits the
   spectrum says should be absent. Cosine is kept as the comparator because it is what exp_015
   and exp_027 use.

Nothing here is hashed, digested or content-fingerprinted (rules.md section 0.9). "Fingerprint"
throughout means a Morgan structural fingerprint, which is a model feature and a named carve-out.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import encoder as enc, fp_ranker as fr, next72 as n72, pool_cv as pc
from .fusion_gate import reciprocal_rank   # key-based: pool keys ARE metric keys

MIN_PROB = 1e-6          # keeps log p finite when a bit probability saturates


# ---- tokenizing (pure numpy, no torch) -------------------------------------------------------

def tokenize(mzs, ints, precursor_mz, cfg):
    """One spectrum -> (features, intensities, mask) with the precursor as token 0.

    Features per token are [sin/cos of m/z, sin/cos of neutral loss, is_precursor]; the neutral
    loss of the precursor token is 0 by construction. `mask` is True on real tokens.
    """
    max_peaks = cfg['max_peaks']
    mz, inten, mask = enc.peak_tokens(mzs, ints, max_peaks=max_peaks,
                                      sqrt_intensity=cfg['sqrt_intensity'])
    precursor = float(precursor_mz) if np.isfinite(precursor_mz or np.nan) else 0.0
    mz = np.concatenate([[precursor], mz]).astype('float32')
    inten = np.concatenate([[1.0], inten]).astype('float32')
    mask = np.concatenate([[precursor > 0.0], mask])
    loss = np.where(mask, precursor - mz, 0.0).astype('float32')
    loss[0] = 0.0
    flag = np.zeros(len(mz), 'float32')
    flag[0] = 1.0
    feats = np.concatenate([enc.mz_features(mz, n_freq=cfg['n_freq']),
                            enc.mz_features(np.clip(loss, 0.0, None), n_freq=cfg['n_freq']),
                            flag[:, None]], axis=-1).astype('float32')
    return feats, inten, mask


def token_dim(cfg):
    """Input width the model expects: 4*n_freq m/z and loss channels, the flag, the intensity."""
    return 4 * cfg['n_freq'] + 2


def stack(rows, cfg):
    """Several spectra rows -> batched (features, intensities, mask) arrays."""
    out = [tokenize(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, cfg) for r in rows]
    return (np.stack([o[0] for o in out]), np.stack([o[1] for o in out]),
            np.stack([o[2] for o in out]))


# ---- training data ---------------------------------------------------------------------------

def structure_fingerprints(frame, keys, cfg, progress=lambda x, **k: x):
    """{canonical_key -> Morgan fingerprint} over `keys`, from each key's first SMILES.

    Any key RDKit cannot parse is dropped, so the caller must intersect its key list with the
    returned index rather than assume every key survived.
    """
    wanted = set(keys)
    first = (frame.loc[frame.canonical_key.isin(wanted), ['canonical_key', 'normalized_smiles']]
             .dropna().drop_duplicates('canonical_key'))
    smiles = dict(zip(first.canonical_key, first.normalized_smiles))
    present, matrix = enc.fingerprint_matrix(smiles, n_bits=cfg['fp_bits'],
                                             radius=cfg['fp_radius'], progress=progress)
    return {k: matrix[i] for i, k in enumerate(present)}


def batch(frame, indices, keys, fp_index, cfg, rng):
    """A training batch: one random spectrum per sampled key, with that key's fingerprint."""
    chosen = rng.choice(keys, size=cfg['batch_size'], replace=True)
    rows = [frame.iloc[int(rng.choice(indices[k]))] for k in chosen]
    feats, inten, mask = stack(rows, cfg)
    target = np.stack([fp_index[k] for k in chosen]).astype('float32')
    return feats, inten, mask, target


def index_groups(frame):
    return frame.groupby('canonical_key', sort=True).indices


# ---- scoring (pure numpy) --------------------------------------------------------------------

def candidate_scores(probs, candidate_fps, mode='loglik'):
    """Score each candidate fingerprint against predicted bit probabilities.

    `loglik` sums log p over the candidate's on-bits and log(1-p) over its off-bits, so a
    candidate carrying a bit the spectrum says is absent is penalised. `cosine` is exp_015's and
    exp_027's comparator, kept so the two can be reported side by side.
    """
    probs = np.clip(np.asarray(probs, dtype='float64').ravel(), MIN_PROB, 1.0 - MIN_PROB)
    fps = np.asarray(candidate_fps, dtype='float64')
    if fps.ndim == 1:
        fps = fps[None, :]
    if mode == 'cosine':
        num = fps @ probs
        den = np.linalg.norm(fps, axis=1) * np.linalg.norm(probs)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    if mode != 'loglik':
        raise ValueError(f"mode must be 'loglik' or 'cosine', not {mode!r}")
    return fps @ np.log(probs) + (1.0 - fps) @ np.log1p(-probs)


def rank_window(probs, pool, mass, rcfg, cfg):
    """Pool row indices inside the precursor window, best first under `cfg['score_mode']`.

    The pool stores Morgan bits packed 8 per byte, so candidates come back through `pool.fps`,
    never from `pool.packed` directly.
    """
    window = pool.window(mass, rcfg['candidate_ppm'])
    if len(window) == 0:
        return np.asarray([], dtype='int64'), 0
    scores = candidate_scores(probs, pool.fps(window), cfg['score_mode'])
    return window[np.argsort(-scores, kind='stable')], len(window)


def assert_same_fingerprint_space(pool, rcfg, cfg):
    """The predictor's bits must be the pool's bits, or the two fingerprints are different spaces.

    `candidate_scores` compares a predicted bit vector with a pool fingerprint elementwise, so a
    2048-bit prediction scored against 4096-bit pool rows is meaningless rather than merely worse.
    """
    if int(cfg['fp_bits']) != int(rcfg['fp_bits']) or int(pool.bits) != int(cfg['fp_bits']):
        raise ValueError(f"fp_bits mismatch: predictor {cfg['fp_bits']}, ranker config "
                         f"{rcfg['fp_bits']}, pool {pool.bits}")
    if 'fp_radius' in rcfg and int(cfg['fp_radius']) != int(rcfg['fp_radius']):
        raise ValueError(f"fp_radius mismatch: predictor {cfg['fp_radius']}, pool "
                         f"{rcfg['fp_radius']}")


# ---- the torch model (imported lazily, like encoder.torch_modules) ---------------------------

def torch_modules():
    """Return (FingerprintPredictor, bce). torch is imported only inside this function."""
    import torch
    from torch import nn

    class FingerprintPredictor(nn.Module):
        """Transformer over peak tokens -> one logit per fingerprint bit."""

        def __init__(self, *, n_in, n_bits, d_model=256, n_layers=4, n_heads=8, dropout=0.1):
            super().__init__()
            self.inp = nn.Linear(n_in, d_model)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                               batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
                                      nn.GELU(), nn.Linear(d_model, n_bits))

        def forward(self, feats, ints, mask):
            """feats (B,T,n_in-1) · ints (B,T) · mask (B,T) True on real tokens -> (B,n_bits)."""
            h = self.inp(torch.cat([feats, ints.unsqueeze(-1)], dim=-1))
            h = self.body(h, src_key_padding_mask=~mask)
            w = mask.float().unsqueeze(-1)
            pooled = (h * w).sum(1) / w.sum(1).clamp(min=1.0)     # masked mean, never /0
            return self.head(pooled)

    def bce(logits, target):
        return nn.functional.binary_cross_entropy_with_logits(logits, target)

    return FingerprintPredictor, bce


def build_model(cfg, device='cpu'):
    predictor, _ = torch_modules()
    model = predictor(n_in=token_dim(cfg), n_bits=cfg['fp_bits'], d_model=cfg['d_model'],
                      n_layers=cfg['n_layers'], n_heads=cfg['n_heads'], dropout=cfg['dropout'])
    return model.to(device)


def molecule_probs(model, rows, cfg, device='cpu'):
    """Mean predicted bit probabilities over one molecule's spectra (predictions are per molecule)."""
    import torch
    feats, inten, mask = stack(rows, cfg)
    with torch.no_grad():
        logits = model(torch.from_numpy(feats).to(device), torch.from_numpy(inten).to(device),
                       torch.from_numpy(mask).to(device))
        return torch.sigmoid(logits).mean(0).detach().cpu().numpy().astype('float64')


# ---- training --------------------------------------------------------------------------------

def fit(frame, indices, train_keys, cal_keys, fp_index, pool, rcfg, cfg, out, device,
        progress=lambda x, **k: x):
    """Train one model, selecting the checkpoint on calibration MRR only.

    Checkpoints every `validate_every` steps carry the optimiser and both RNG states, so a
    pre-empted Colab runtime resumes at the last validation rather than from scratch. The report
    population is never scored here.
    """
    import torch
    rng = np.random.default_rng(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    model = build_model(cfg, device)
    _, bce = torch_modules()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                  weight_decay=cfg['weight_decay'])
    out = Path(out)
    checkpoint, best_file = out / 'predictor_resume.pt', out / 'predictor_best.pt'
    start, best, losses = 0, -np.inf, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
        if device == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start, best = state['step'], state['best']
        print(f'  resumed at step {start} (best calibration MRR {best:.4f})')
    tic = time.perf_counter()
    for step in progress(range(start, cfg['steps']), desc='cell 04 train predictor',
                         miniters=cfg['tqdm_miniters']):
        model.train()
        feats, inten, mask, target = batch(frame, indices, train_keys, fp_index, cfg, rng)
        logits = model(torch.from_numpy(feats).to(device), torch.from_numpy(inten).to(device),
                       torch.from_numpy(mask).to(device))
        loss = bce(logits, torch.from_numpy(target).to(device))
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step + 1 == start + cfg['timing_steps']:
            per = (time.perf_counter() - tic) / cfg['timing_steps']
            print(f'\n  {per:.3f}s/step; projection {per * cfg["steps"] / 3600:.2f}h for '
                  f'{cfg["steps"]:,} steps')
        if (step + 1) % cfg['validate_every'] == 0 or step + 1 == cfg['steps']:
            model.eval()
            value = float(evaluate(model, frame, indices, cal_keys, pool, rcfg, cfg,
                                   device).rr.mean())
            if value > best:
                best = value
                fr.save_torch_atomic({k: v.detach().cpu() for k, v in model.state_dict().items()},
                                     best_file)
            fr.save_torch_atomic(
                dict(step=step + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     best=best, numpy_rng=rng.bit_generator.state,
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None),
                checkpoint)
            n72.atomic_json(dict(step=step + 1, best=best, calibration=value,
                                 mean_recent_loss=float(np.mean(losses[-cfg['validate_every']:]))),
                            out / 'progress.json')
            print(f'\n  step {step + 1}: calibration MRR {value:.4f}, best {best:.4f}')
    return dict(steps=cfg['steps'], best_calibration=best, token_dim=token_dim(cfg),
                train_keys=len(train_keys), calibration_keys=len(cal_keys),
                note='Checkpoint selected on calibration molecules only; report never read.')


# ---- evaluation ------------------------------------------------------------------------------

def evaluate(model, frame, indices, keys, pool, rcfg, cfg, device, progress=lambda x, **k: x):
    """Per-molecule reciprocal rank over the pool window, plus the window size it faced."""
    rows = []
    for key in progress(list(keys)):
        group = [frame.iloc[int(i)] for i in indices[key][:rcfg['spectra_eval']]]
        mass = rp_query_mass(group, rcfg)
        if not np.isfinite(mass):
            rows.append(dict(canonical_key=key, rr=0.0, window=0, reachable=False))
            continue
        probs = molecule_probs(model, group, cfg, device)
        order, size = rank_window(probs, pool, mass, rcfg, cfg)
        ranked = [pool.keys[i] for i in order[:cfg['n_slots']]]
        rows.append(dict(canonical_key=key, rr=reciprocal_rank(ranked, key), window=size,
                         reachable=bool(key in pool.at)))
    return pd.DataFrame(rows)


def rp_query_mass(rows, rcfg):
    """Median neutral mass over a molecule's spectra, via the ranker's own adduct table."""
    from . import ranker_prod as rp
    masses = [rp.query_mass(r, rcfg) for r in rows]
    finite = [m for m in masses if np.isfinite(m)]
    return float(np.median(finite)) if finite else float('nan')


def report(result, cfg, baseline_ranking=0.4156):
    """Coverage, ranking given reach, their product, and the gate against exp_027's ranker.

    The comparison that matters is `ranking_given_reach`, because coverage is a property of the
    pool and is identical for both scorers on the same pool. exp_029 measured 0.4156 for the
    exp_027 ranker on this harness; the bar is that plus `cfg['gain_bar']`.
    """
    reachable = result[result.reachable]
    coverage = float(result.reachable.mean()) if len(result) else 0.0
    ranking = float(reachable.rr.mean()) if len(reachable) else 0.0
    interval = n72.interval(reachable.rr, np.zeros(len(reachable)), cfg['seed'],
                            cfg['bootstrap_draws']) if len(reachable) else dict(n=0, ci95=None)
    bar = baseline_ranking + cfg['gain_bar']
    enough = len(reachable) >= cfg['decision_min_queries'] and cfg['tier'] != 'Good'
    lower = interval['ci95'][0] if interval.get('ci95') else None
    verdict = ('INCONCLUSIVE' if not enough else
               'SUPPORTED' if lower is not None and lower > bar else
               'REJECTED' if lower is not None and interval['ci95'][1] < baseline_ranking else
               'INCONCLUSIVE')
    return dict(verdict=verdict, n=len(result), reachable=len(reachable), coverage=coverage,
                ranking_given_reach=ranking, honest_c2=coverage * ranking,
                ranking_interval=interval, baseline_ranking_given_reach=baseline_ranking,
                bar=bar, median_window=float(result.window.median()) if len(result) else 0.0,
                score_mode=cfg['score_mode'],
                scope='Ranking given reach on one honest pool and one query mix. Coverage here is '
                      'the pool\'s property, not a hidden-test estimate. One training seed. No '
                      'production export and no leaderboard forecast.')


def honest_queries(frame, pool_keys, external_keys, holdout_keys):
    """Refuse an evaluation whose pool contains the held-out structures (pool_cv's invariant)."""
    pc.assert_honest(pool_keys, holdout_keys, external_keys)
    return sorted(set(holdout_keys))
