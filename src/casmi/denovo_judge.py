"""exp_202/exp_203: a spectrum-to-SMILES model used as a JUDGE of proposed structures (Author: J).

Why a judge and not a generator. exp_123 wrote the exact absent structure for 14.64% of its
cohort but ranked it first among its own proposals for 1.79%. The missing piece is not guessing,
it is picking, and picking is the easier problem: scoring a structure that is handed to you is one
forward pass, while writing one from scratch is a search. This module trains a small encoder
(peaks + precursor) / decoder (SMILES) model on competition train spectra only, and then uses its
teacher-forced log-likelihood ``log p(SMILES | spectrum)`` as an opinion on candidates somebody
else proposed. The Qwen generator conditions on a formula and a predicted fingerprint and never
reads a peak; this model reads nothing but the peaks, so its opinion is close to independent.

Two entry points:

``train`` (exp_202, Kaggle GPU) builds the SMILES vocabulary, trains on ``train.parquet`` with
``ingest_lib != 'enveda-180'`` held out at ingest and a structure-disjoint validation split held
out on top of that, and writes ``exp202_denovo_judge.pt`` plus ``exp202_training_metrics.json``.
Training is bounded by a wall-clock budget and checkpoints every validation, so a Kaggle session
that runs out of time still leaves a usable checkpoint. The validation number that matters is not
generation accuracy but **pick accuracy**: the true structure against 24 mass-matched decoys,
which is the shape of the job the judge actually does.

``rescore`` (exp_203, inside the Qwen rescue notebook) reads the two tables exp_201's ``generate``
wrote, scores every proposal AND every candidate already on the list with this model, blends the
two opinions per molecule in standardized units, and writes the tables back so exp_201's own
``admit`` runs unchanged. Nothing is replaced until every candidate has been scored; on any
failure the tables -- and therefore ``submission.csv`` -- stay exactly as exp_201 left them.

No other competitor's weights or predictions are involved: the model here is randomly initialized
and trained on competition train spectra (rules.md §0.7).
"""
from __future__ import annotations
from pathlib import Path
import json
import math
import re
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
CHECKPOINT = 'exp202_denovo_judge.pt'
METRICS = 'exp202_training_metrics.json'
TRAIN_LOG = 'exp202_training_log.parquet'
HELD_OUT_LIB = 'enveda-180'                       # never trained on, at ingest (filters=)

# exp_203 side: what the rescoring step reads and writes inside the rescue notebook.
PROPOSALS = 'exp201_qwen_proposals.parquet'       # written by qwen_rescue.generate, read by .admit
BASE_SCORES = 'exp201_base_scores.parquet'
PROPOSALS_BEFORE = 'exp203_proposals_prejudge.parquet'
BASE_SCORES_BEFORE = 'exp203_base_scores_prejudge.parquet'
DENOVO_SCORES = 'exp203_denovo_scores.parquet'
REPORT = 'exp203_denovo_judge.json'

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ['<pad>', '<bos>', '<eos>', '<unk>']
PRECURSOR_INTENSITY = 2.0                         # marks the precursor peak apart from fragments

TOKEN_RE = re.compile(
    r'(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|%\d{2}|[BCNOPSFIbcnops]|[0-9]|\(|\)|=|#|-|\+|\\|/|:|~|@|\*|\$|\.)')

DEFAULTS = dict(
    max_peaks=128,            # the collator pads to the batch's longest spectrum; see exp_202 header
    max_smiles_tokens=160,
    d_model=256,
    encoder_layers=4,
    decoder_layers=4,
    heads=8,
    feedforward=1024,
    dropout=0.1,
    batch_size=96,
    score_batch=64,
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_steps=500,
    grad_clip=1.0,
    amp='fp16',               # T4/P100 have no bfloat16; 'off' trains in float32
    epochs=1,
    val_structures=600,
    val_decoys=24,
    val_decoy_window_da=50.0,
    val_every_steps=2000,
    val_batches=24,
    vocab_min_count=20,
    seed=42,
)


# --------------------------------------------------------------------------- SMILES tokenizer

def tokenize(smiles):
    """Atom-level SMILES tokens. Anything the regex does not recognise becomes ``<unk>``."""
    return [t for t in TOKEN_RE.findall(str(smiles)) if t]


def build_vocab(structures, min_count=20):
    counts = {}
    for smiles in structures:
        for token in tokenize(smiles):
            counts[token] = counts.get(token, 0) + 1
    kept = sorted((t for t, c in counts.items() if c >= int(min_count)),
                  key=lambda t: (-counts[t], t))
    vocab = {token: index for index, token in enumerate(SPECIALS)}
    for token in kept:
        vocab.setdefault(token, len(vocab))
    return vocab


def encode_smiles(smiles, vocab, max_tokens):
    """Token ids for one SMILES, truncated. ``None`` when nothing tokenizes."""
    ids = [vocab.get(t, UNK) for t in tokenize(smiles)][:int(max_tokens)]
    return ids or None


def coverage(structures, vocab):
    """Share of tokens the vocabulary knows -- a low number means the regex missed a motif."""
    seen = unknown = 0
    for smiles in structures:
        for token in tokenize(smiles):
            seen += 1
            unknown += int(token not in vocab)
    return 1.0 - (unknown / seen if seen else 0.0)


# --------------------------------------------------------------------------- spectra

def spectrum_arrays(mzs, intensities, precursor_mz, max_peaks):
    """The most intense ``max_peaks - 1`` fragments, precursor first, intensities rescaled to 1."""
    mzs = np.asarray(mzs, dtype=np.float64).ravel()
    intensities = np.asarray(intensities, dtype=np.float64).ravel()
    size = min(len(mzs), len(intensities))
    mzs, intensities = mzs[:size], intensities[:size]
    keep = np.isfinite(mzs) & np.isfinite(intensities) & (intensities > 0)
    mzs, intensities = mzs[keep], intensities[keep]
    if len(mzs):
        order = np.argsort(-intensities, kind='stable')[:max(int(max_peaks) - 1, 0)]
        mzs, intensities = mzs[order], intensities[order]
        top = float(intensities.max())
        intensities = intensities / top if top > 0 else intensities
    precursor = float(precursor_mz) if np.isfinite(float(precursor_mz or 0.0)) else 0.0
    return (np.concatenate([[precursor], mzs]).astype(np.float32),
            np.concatenate([[PRECURSOR_INTENSITY], intensities]).astype(np.float32))


def _pad_spectra(batch, device):
    import torch
    width = max(len(m) for m, _ in batch)
    mzs = np.zeros((len(batch), width), dtype=np.float32)
    intensities = np.zeros((len(batch), width), dtype=np.float32)
    mask = np.zeros((len(batch), width), dtype=np.float32)
    for row, (m, i) in enumerate(batch):
        mzs[row, :len(m)] = m
        intensities[row, :len(i)] = i
        mask[row, :len(m)] = 1.0
    return (torch.as_tensor(mzs, device=device), torch.as_tensor(intensities, device=device),
            torch.as_tensor(mask, device=device))


def _pad_tokens(sequences, device):
    import torch
    width = max(len(s) for s in sequences) + 1                 # room for <bos> / <eos>
    inputs = np.full((len(sequences), width), PAD, dtype=np.int64)
    targets = np.full((len(sequences), width), PAD, dtype=np.int64)
    for row, ids in enumerate(sequences):
        inputs[row, 0] = BOS
        inputs[row, 1:len(ids) + 1] = ids
        targets[row, :len(ids)] = ids
        targets[row, len(ids)] = EOS
    return torch.as_tensor(inputs, device=device), torch.as_tensor(targets, device=device)


# --------------------------------------------------------------------------- model

def build_model(cfg, vocab_size):
    """The judge: sinusoidal peak embedding -> transformer encoder -> SMILES transformer decoder.

    Built here rather than imported so the checkpoint is a plain state dict with no class pickled
    into it; ``load`` rebuilds the same shape from the config it carries.
    """
    import torch
    from torch import nn

    class PeakEmbedder(nn.Module):
        """Sinusoidal m/z features (log-spaced wavelengths) joined with the peak's intensity."""

        def __init__(self, d_model, dropout, mz_log_lims=(-2.0, 3.0)):
            super().__init__()
            wavelength = torch.pow(10.0, (mz_log_lims[1] - mz_log_lims[0])
                                   * torch.linspace(0, 1, d_model // 2) + mz_log_lims[0])
            self.register_buffer('frequency', 2 * math.pi / wavelength)
            self.mz_block = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(d_model, d_model))
            self.peak_block = nn.Sequential(nn.Linear(d_model + 1, d_model), nn.ReLU(),
                                            nn.Dropout(dropout), nn.Linear(d_model, d_model))

        def forward(self, mzs, intensities):
            angle = mzs.unsqueeze(-1) * self.frequency.view(1, 1, -1)
            features = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
            embedded = self.mz_block(features)
            return self.peak_block(torch.cat([embedded, intensities.unsqueeze(-1)], dim=-1))

    class Judge(nn.Module):
        def __init__(self, cfg, vocab_size):
            super().__init__()
            d_model = int(cfg['d_model'])
            self.peaks = PeakEmbedder(d_model, float(cfg['dropout']))
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, int(cfg['heads']),
                                           dim_feedforward=int(cfg['feedforward']),
                                           dropout=float(cfg['dropout']), activation='gelu',
                                           batch_first=True, norm_first=True),
                int(cfg['encoder_layers']), norm=nn.LayerNorm(d_model))
            self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
            self.position = nn.Embedding(int(cfg['max_smiles_tokens']) + 2, d_model)
            self.decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(d_model, int(cfg['heads']),
                                           dim_feedforward=int(cfg['feedforward']),
                                           dropout=float(cfg['dropout']), activation='gelu',
                                           batch_first=True, norm_first=True),
                int(cfg['decoder_layers']), norm=nn.LayerNorm(d_model))
            self.head = nn.Linear(d_model, vocab_size, bias=False)
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)
            nn.init.normal_(self.token_embedding.weight, std=0.02)
            nn.init.normal_(self.position.weight, std=0.02)
            nn.init.zeros_(self.head.weight)

        def encode(self, mzs, intensities, mask):
            return self.encoder(self.peaks(mzs, intensities), src_key_padding_mask=(mask == 0))

        def logits(self, tokens, memory, mask):
            length = tokens.shape[1]
            positions = torch.arange(length, device=tokens.device).unsqueeze(0)
            target = self.token_embedding(tokens) + self.position(positions)
            causal = torch.triu(torch.ones(length, length, device=tokens.device, dtype=torch.bool),
                                diagonal=1)
            hidden = self.decoder(tgt=target, memory=memory, tgt_mask=causal,
                                  tgt_key_padding_mask=(tokens == PAD),
                                  memory_key_padding_mask=(mask == 0))
            return 15.0 * torch.tanh(self.head(hidden).float() / 15.0)        # soft-capped logits

    return Judge(cfg, vocab_size)


def save(path, model, vocab, cfg, metrics=None):
    import torch
    payload = dict(revision=REVISION, config=dict(cfg), vocab=dict(vocab),
                   state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   metrics=metrics or {})
    temporary = str(path) + '.tmp'
    torch.save(payload, temporary)
    Path(temporary).replace(path)
    return path


def load(path, device='cpu'):
    """Rebuild the judge from a checkpoint. Weights only -- nothing in the file is executed."""
    import torch
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    cfg = dict(DEFAULTS, **dict(payload['config']))
    vocab = {str(k): int(v) for k, v in payload['vocab'].items()}
    model = build_model(cfg, len(vocab))
    model.load_state_dict(payload['state_dict'])
    model.to(device).eval()
    return model, vocab, cfg, dict(payload.get('metrics') or {})


def locate_checkpoint(roots, name=CHECKPOINT):
    """Find ``exp202_denovo_judge.pt`` anywhere under the attached inputs; ``None`` if absent."""
    for root in roots:
        found = sorted(Path(root).glob(f'**/{name}'))
        if found:
            return found[0]
    return None


# --------------------------------------------------------------------------- scoring

def score_pairs(model, vocab, cfg, spectra, smiles_list, device, batch_size=None):
    """Mean per-token ``log p(SMILES | spectrum)`` for every (spectrum, SMILES) pair.

    ``spectra`` is a list of ``(mzs, intensities)`` arrays from :func:`spectrum_arrays`. Returns an
    array of shape ``(len(spectra), len(smiles_list))``; a SMILES this vocabulary cannot tokenize
    scores ``nan`` so the caller can drop it rather than rank it.
    """
    import torch
    out = np.full((len(spectra), len(smiles_list)), np.nan, dtype=np.float64)
    if not spectra or not smiles_list:
        return out
    encoded = [encode_smiles(s, vocab, cfg['max_smiles_tokens']) for s in smiles_list]
    jobs = [(i, j) for i in range(len(spectra)) for j in range(len(smiles_list)) if encoded[j]]
    size = int(batch_size or cfg.get('score_batch') or 64)
    with torch.inference_mode():
        for start in range(0, len(jobs), size):
            chunk = jobs[start:start + size]
            mzs, intensities, mask = _pad_spectra([spectra[i] for i, _ in chunk], device)
            memory = model.encode(mzs, intensities, mask)
            tokens, targets = _pad_tokens([encoded[j] for _, j in chunk], device)
            logits = model.logits(tokens, memory, mask)
            logprobs = torch.log_softmax(logits, dim=-1)
            picked = logprobs.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            keep = (targets != PAD).float()       # counts every token and the <eos> after it
            totals = (picked * keep).sum(dim=-1) / keep.sum(dim=-1).clamp_min(1.0)
            for (i, j), value in zip(chunk, totals.detach().cpu().numpy()):
                out[i, j] = float(value)
    return out


def score_molecule(model, vocab, cfg, spectra, smiles_list, device, batch_size=None):
    """One score per candidate for a molecule: the mean over that molecule's spectra."""
    table = score_pairs(model, vocab, cfg, spectra, smiles_list, device, batch_size)
    if table.shape[0] == 0 or table.shape[1] == 0:
        return np.full(len(smiles_list), np.nan)
    with np.errstate(invalid='ignore'):
        scored = np.nanmean(np.where(np.isfinite(table), table, np.nan), axis=0)
    return np.asarray(scored, dtype=float)


# --------------------------------------------------------------------------- training

def prepare(frame, cfg, column='normalized_smiles'):
    """Token ids per structure and spectrum arrays per row, computed once for the whole frame."""
    tokens = {}
    for smiles in frame[column].astype(str).unique():
        ids = encode_smiles(smiles, cfg['vocab'], cfg['max_smiles_tokens'])
        if ids:
            tokens[smiles] = ids
    return tokens


def _batch_from(frame, rows, tokens, cfg, device):
    spectra, sequences = [], []
    for row in rows:
        record = frame.iloc[row]
        ids = tokens.get(str(record['normalized_smiles']))
        if not ids:
            continue
        spectra.append(spectrum_arrays(record['ms2_mzs'], record['ms2_normalized_intensities'],
                                       record['precursor_mz'], cfg['max_peaks']))
        sequences.append(ids)
    if not spectra:
        return None
    mzs, intensities, mask = _pad_spectra(spectra, device)
    inputs, targets = _pad_tokens(sequences, device)
    return mzs, intensities, mask, inputs, targets


def decoy_sets(val, cfg, rng):
    """One ranking job per validation molecule: the truth plus mass-matched decoys.

    This is the judge's actual job -- pick the right structure out of a list somebody else built --
    so it is the number exp_202 reports. Decoys come from other validation structures within
    ``val_decoy_window_da`` of the truth's precursor, which makes them harder than random draws.
    """
    masses = val['precursor_mz'].astype(float).to_numpy()
    structures = val['normalized_smiles'].astype(str).to_numpy()
    jobs = []
    window = float(cfg['val_decoy_window_da'])
    wanted = int(cfg['val_decoys'])
    for index in range(len(val)):
        near = np.where((np.abs(masses - masses[index]) <= window)
                        & (structures != structures[index]))[0]
        pool = near if len(near) >= wanted else np.where(structures != structures[index])[0]
        if len(pool) < 1:
            continue
        picked = rng.choice(pool, size=min(wanted, len(pool)), replace=False)
        candidates = [structures[index]] + [structures[p] for p in picked]
        jobs.append((index, candidates))
    return jobs


def evaluate(model, vocab, cfg, val, jobs, device, limit=None):
    """Pick accuracy and MRR of the truth against its decoys, plus teacher-forced validation loss."""
    model.eval()
    chosen = jobs if limit is None else jobs[:int(limit)]
    hits, reciprocal, losses, sizes = [], [], [], []
    for index, candidates in chosen:
        record = val.iloc[index]
        spectrum = spectrum_arrays(record['ms2_mzs'], record['ms2_normalized_intensities'],
                                   record['precursor_mz'], cfg['max_peaks'])
        scores = score_pairs(model, vocab, cfg, [spectrum], candidates, device)[0]
        if not np.isfinite(scores[0]):
            continue
        losses.append(-float(scores[0]))
        finite = np.where(np.isfinite(scores))[0]
        order = finite[np.argsort(-scores[finite], kind='stable')]
        rank = int(np.where(order == 0)[0][0]) + 1
        hits.append(int(rank == 1))
        reciprocal.append(1.0 / rank)
        sizes.append(len(finite))
    return dict(pick_top1=float(np.mean(hits)) if hits else float('nan'),
                pick_mrr=float(np.mean(reciprocal)) if reciprocal else float('nan'),
                val_token_loss=float(np.mean(losses)) if losses else float('nan'),
                molecules=len(hits), decoys=int(cfg['val_decoys']),
                candidates_per_list=float(np.mean(sizes)) if sizes else float('nan'))


def train(cfg, train_frame, val_frame, out, device='cuda', budget_seconds=None, log=print):
    """Train the judge on competition spectra and write the checkpoint and its metrics.

    ``train_frame`` must already exclude ``enveda-180`` and every structure in ``val_frame``.
    Returns the metrics dict. The checkpoint is rewritten at every validation, so a session that
    hits ``budget_seconds`` or is interrupted still leaves the best model so far on disk.
    """
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULTS, **dict(cfg))
    started = time.monotonic()
    deadline = started + float(budget_seconds) if budget_seconds else math.inf
    rng = np.random.default_rng(int(cfg['seed']))
    torch.manual_seed(int(cfg['seed']))

    cfg['vocab'] = cfg.get('vocab') or build_vocab(
        np.concatenate([train_frame.normalized_smiles.astype(str).unique(),
                        val_frame.normalized_smiles.astype(str).unique()]),
        cfg['vocab_min_count'])
    vocab = cfg.pop('vocab')
    cfg['vocab_size'] = len(vocab)
    cfg['token_coverage'] = round(coverage(train_frame.normalized_smiles.astype(str).unique(), vocab), 6)
    log(f'[denovo_judge] vocabulary {len(vocab)} tokens · coverage {cfg["token_coverage"]:.4f}')

    tokens = prepare(train_frame, dict(cfg, vocab=vocab))
    val_tokens = prepare(val_frame, dict(cfg, vocab=vocab))
    log(f'[denovo_judge] tokenized {len(tokens)} train structures · {len(val_tokens)} val structures')
    model = build_model(cfg, len(vocab)).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    cfg['parameters'] = int(parameters)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg['learning_rate']),
                                  weight_decay=float(cfg['weight_decay']))
    on_cuda = str(device).startswith('cuda')
    amp = str(cfg.get('amp', 'fp16')).lower() if on_cuda else 'off'
    amp_dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(amp)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=(amp == 'fp16'))
    except TypeError:                                            # older torch signature
        scaler = torch.cuda.amp.GradScaler(enabled=(amp == 'fp16'))
    jobs = decoy_sets(val_frame, cfg, rng)
    log(f'[denovo_judge] {parameters/1e6:.1f}M parameters · {len(jobs)} validation ranking jobs')

    batch_size = int(cfg['batch_size'])
    order = rng.permutation(len(train_frame))
    steps_per_epoch = max(len(order) // batch_size, 1)
    total_steps = steps_per_epoch * int(cfg['epochs'])
    history, best, step, stopped, running = [], None, 0, 'finished', []
    try:
        from tqdm.auto import tqdm
        bar = tqdm(total=total_steps, desc='train', miniters=10)
    except Exception:                                            # a bar is never worth a crash
        bar = None
    for epoch in range(int(cfg['epochs'])):
        order = rng.permutation(len(train_frame))
        model.train()
        for start in range(0, steps_per_epoch * batch_size, batch_size):
            if time.monotonic() > deadline:
                stopped = 'budget_stopped'
                break
            batch = _batch_from(train_frame, order[start:start + batch_size], tokens, cfg, device)
            if batch is None:
                continue
            mzs, intensities, mask, inputs, targets = batch
            with torch.autocast('cuda', dtype=amp_dtype or torch.float32,
                                enabled=amp_dtype is not None):
                memory = model.encode(mzs, intensities, mask)
                logits = model.logits(inputs, memory, mask)
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1),
                    ignore_index=PAD)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg['grad_clip']))
            for group in optimizer.param_groups:                 # linear warmup, then flat
                group['lr'] = float(cfg['learning_rate']) * min(1.0, (step + 1) / max(int(cfg['warmup_steps']), 1))
            scaler.step(optimizer)
            scaler.update()
            step += 1
            running.append(float(loss.detach().cpu()))
            if bar is not None:
                bar.update(1)
                if step % 10 == 0:
                    bar.set_postfix(loss=f'{np.mean(running[-100:]):.3f}')
            if step % int(cfg['val_every_steps']) == 0:
                metrics = evaluate(model, vocab, cfg, val_frame, jobs, device, cfg['val_batches'])
                metrics.update(step=step, epoch=epoch, train_loss=float(np.mean(running[-500:])),
                               minutes=(time.monotonic() - started) / 60.0)
                history.append(metrics)
                log(f'[denovo_judge] step {step} · train {metrics["train_loss"]:.3f} · '
                    f'val {metrics["val_token_loss"]:.3f} · pick@1 {metrics["pick_top1"]:.3f} · '
                    f'pickMRR {metrics["pick_mrr"]:.3f}')
                if best is None or metrics['pick_mrr'] >= best['pick_mrr']:
                    best = metrics
                    save(out / CHECKPOINT, model, vocab, cfg, metrics)
                model.train()
        if stopped != 'finished':
            break
    if bar is not None:
        bar.close()

    final = evaluate(model, vocab, cfg, val_frame, jobs, device)
    final.update(step=step, epoch=int(cfg['epochs']), stopped=stopped,
                 train_loss=float(np.mean(running[-500:])) if running else float('nan'),
                 minutes=(time.monotonic() - started) / 60.0, scope='full_validation')
    history.append(final)
    if best is None or final['pick_mrr'] >= best['pick_mrr']:
        best = final
        save(out / CHECKPOINT, model, vocab, cfg, final)
    metrics = dict(revision=REVISION, config=cfg, best=best, final=final, history=history,
                   train_spectra=int(len(train_frame)), val_spectra=int(len(val_frame)),
                   train_structures=int(train_frame.inchikey14.nunique()),
                   val_structures=int(val_frame.inchikey14.nunique()),
                   held_out_lib=HELD_OUT_LIB, steps=step, stopped=stopped,
                   minutes=(time.monotonic() - started) / 60.0,
                   checkpoint=str(out / CHECKPOINT))
    io.write_json(out / METRICS, _plain(metrics))
    if history:
        io.write_frame(out / TRAIN_LOG, pd.DataFrame(history))
    log(f'[denovo_judge] done · {step} steps · pick@1 {final["pick_top1"]:.3f} · '
        f'pickMRR {final["pick_mrr"]:.3f} · {metrics["minutes"]:.1f} min · {out / CHECKPOINT}')
    return metrics


def split(frame, cfg, seed=None):
    """Structure-disjoint validation split: no ``inchikey14`` appears on both sides."""
    rng = np.random.default_rng(int(seed if seed is not None else cfg['seed']))
    structures = np.sort(frame.inchikey14.astype(str).unique())
    wanted = min(int(cfg['val_structures']), max(len(structures) // 10, 1))
    held = set(rng.choice(structures, size=wanted, replace=False).tolist())
    mask = frame.inchikey14.astype(str).isin(held)
    val = frame[mask].drop_duplicates(subset=['inchikey14'], keep='first').reset_index(drop=True)
    return frame[~mask].reset_index(drop=True), val


# --------------------------------------------------------------------------- exp_203 rescoring

def _plain(value):
    """JSON-safe: ``sprint_io.write_json`` refuses NaN, which an empty metric legitimately is."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def _standardize(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return np.where(finite, 0.0, np.nan)
    centre = values[finite].mean()
    spread = values[finite].std()
    if not np.isfinite(spread) or spread <= 0:
        return np.where(finite, 0.0, np.nan)
    return np.where(finite, (values - centre) / spread, np.nan)


def rescore(work, cfg, checkpoint, test_parquet, molecule_ids=None, source=None, device=None,
            log=print):
    """Blend the judge's opinion into the tables exp_201's ``admit`` reads.

    Both tables are rescored together and in the same units: per molecule, the existing score and
    the judge's score are each standardized over the union of that molecule's list candidates and
    its proposals, then combined as ``(1 - w) * existing + w * denovo``. Standardizing per molecule
    keeps exp_201's comparison intact -- ``admit`` only ever compares inside one list -- and makes
    ``denovo_weight = 0`` reduce exactly to exp_201's own ordering.

    A molecule is left alone (and recorded) when its list keys are not the ones ``generate``
    scored, when a SMILES will not tokenize, or when the judge cannot score the list. Nothing is
    written until every molecule has been handled; on any exception the caller's files stand.
    """
    import torch
    from .metric import smiles_to_inchikey14
    work = Path(work); source = Path(source or work)
    out = Path(cfg.get('out', work))
    weight = float(cfg.get('denovo_weight', 0.5))
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f'denovo_weight {weight} is outside [0, 1]')
    max_spectra = int(cfg.get('max_spectra', 4))
    if not (source / PROPOSALS).exists() or not (source / BASE_SCORES).exists():
        report = dict(status='no_proposals_tables_kept', revision=REVISION, molecules=0)
        io.write_json(out / REPORT, _plain(report))
        return report

    proposals = pd.read_parquet(source / PROPOSALS)
    base = pd.read_parquet(source / BASE_SCORES)
    submission = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {str(m): [s for s in str(cell).split(';') if s]
             for m, cell in zip(submission.molecule_id, submission.smiles)}
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, vocab, model_cfg, model_metrics = load(checkpoint, device)
    model_cfg = dict(model_cfg, score_batch=int(cfg.get('score_batch', model_cfg.get('score_batch', 64))))
    log(f'[exp_203] judge loaded from {checkpoint} · pick@1 '
        f'{model_metrics.get("pick_top1")} · pickMRR {model_metrics.get("pick_mrr")}')

    test = pd.read_parquet(test_parquet, columns=['molecule_id', 'precursor_mz', 'ms2_mzs',
                                                  'ms2_normalized_intensities'])
    test['molecule_id'] = test.molecule_id.astype(str)
    wanted = set(str(m) for m in molecule_ids) if molecule_ids is not None \
        else set(proposals.molecule_id.astype(str))
    eligible = sorted(wanted & set(proposals.molecule_id.astype(str)) & set(base.molecule_id.astype(str)))
    spectra_by_molecule = {mid: rows for mid, rows in test[test.molecule_id.isin(set(eligible))].groupby('molecule_id')}

    proposals = proposals.copy()
    base = base.copy()
    for frame in (proposals, base):
        frame['molecule_id'] = frame.molecule_id.astype(str)
        frame['candidate_key'] = frame.candidate_key.astype(str)
    proposals['denovo_score'] = np.nan
    base['denovo_score'] = np.nan
    proposals['adjusted_prejudge'] = proposals.adjusted.astype(float)
    base['score_prejudge'] = base.score.astype(float)
    proposals['adjusted_judged'] = proposals.adjusted.astype(float)
    base['score_judged'] = base.score.astype(float)

    rows, records, changed = [], [], 0
    for mid in eligible:
        record = dict(molecule_id=mid, status='SKIPPED', list_candidates=0, proposals=0,
                      spectra=0, scored=0)
        try:
            if mid not in spectra_by_molecule:
                record['status'] = 'NO_TEST_SPECTRUM'
                continue
            cell = lists.get(mid) or []
            keys = [smiles_to_inchikey14(s) for s in cell]
            table = set(base.loc[base.molecule_id.eq(mid), 'candidate_key'])
            if len(cell) < 2 or any(k is None for k in keys):
                record['status'] = 'SKIP_UNPARSEABLE_LIST'
                continue
            if any(str(k) not in table for k in keys):
                record['status'] = 'SKIP_LIST_NOT_SCORED'
                continue
            spectra_rows = spectra_by_molecule[mid]
            richest = np.argsort([-len(np.asarray(m).ravel()) for m in spectra_rows.ms2_mzs],
                                 kind='stable')                  # the fullest spectra first
            spectra_rows = spectra_rows.iloc[richest].head(max_spectra)
            spectra = [spectrum_arrays(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                                       model_cfg['max_peaks']) for r in spectra_rows.itertuples()]
            record['spectra'] = len(spectra)
            proposed = proposals[proposals.molecule_id.eq(mid)]
            candidates = list(cell) + proposed.smiles.astype(str).tolist()
            scores = score_molecule(model, vocab, model_cfg, spectra, candidates, device)
            record.update(list_candidates=len(cell), proposals=len(proposed),
                          scored=int(np.isfinite(scores).sum()))
            if not np.isfinite(scores[:len(cell)]).any():
                record['status'] = 'JUDGE_SCORED_NO_LIST_CANDIDATE'
                continue
            existing = np.concatenate([
                [float(base.loc[base.molecule_id.eq(mid) & base.candidate_key.eq(str(k)), 'score']
                       .astype(float).iloc[0]) for k in keys],
                proposed.adjusted.astype(float).to_numpy()])
            blended = (1.0 - weight) * _standardize(existing) + weight * _standardize(scores)
            # A candidate the judge cannot read keeps its place by its existing score alone.
            fallback = _standardize(existing)
            blended = np.where(np.isfinite(blended), blended, fallback)
            for position, key in enumerate(keys):
                selector = base.molecule_id.eq(mid) & base.candidate_key.eq(str(key))
                base.loc[selector, 'denovo_score'] = scores[position]
                base.loc[selector, 'score_judged'] = blended[position]
            offset = len(cell)
            proposals.loc[proposed.index, 'denovo_score'] = scores[offset:]
            proposals.loc[proposed.index, 'adjusted_judged'] = blended[offset:]
            audit_keys = [str(k) for k in keys] + proposed.candidate_key.astype(str).tolist()
            audit_smiles = list(cell) + proposed.smiles.astype(str).tolist()
            audit_source = ['list'] * len(cell) + ['proposal'] * len(proposed)
            for key, smiles, where, denovo, before, after in zip(
                    audit_keys, audit_smiles, audit_source, scores, existing, blended):
                rows.append(dict(molecule_id=mid, candidate_key=key, smiles=str(smiles),
                                 source=where,
                                 denovo_score=float(denovo) if np.isfinite(denovo) else np.nan,
                                 score_prejudge=float(before), score_judged=float(after)))
            record['status'] = 'RESCORED'
            changed += 1
        except Exception as error:                               # one molecule, not the run
            record['status'] = 'MOLECULE_ERROR'
            record['detail'] = f'{type(error).__name__}: {error}'[:300]
        finally:
            records.append(record)

    if not changed:
        report = dict(status='nothing_rescored_tables_kept', revision=REVISION,
                      molecules_considered=len(records),
                      statuses=pd.DataFrame(records).status.value_counts().to_dict() if records else {})
        io.write_json(out / REPORT, _plain(report))
        return report

    # Only now are the tables exp_201 reads replaced; the pre-judge values are kept beside them.
    io.write_frame(out / PROPOSALS_BEFORE, proposals.drop(columns=['adjusted_judged']))
    io.write_frame(out / BASE_SCORES_BEFORE, base.drop(columns=['score_judged']))
    io.write_frame(out / DENOVO_SCORES, pd.DataFrame(rows))
    judged_proposals = proposals.assign(adjusted=proposals.adjusted_judged.astype(float))
    judged_base = base.assign(score=base.score_judged.astype(float))
    io.write_frame(out / PROPOSALS, judged_proposals)
    io.write_frame(out / BASE_SCORES, judged_base)
    audit = pd.DataFrame(records)
    report = dict(status='rescored', revision=REVISION, denovo_weight=weight,
                  molecules_rescored=changed, molecules_considered=len(records),
                  candidates_scored=int(np.isfinite(pd.DataFrame(rows).denovo_score).sum()) if rows else 0,
                  statuses=audit.status.value_counts().to_dict() if len(audit) else {},
                  max_spectra=max_spectra, checkpoint=str(checkpoint),
                  judge_metrics={k: model_metrics.get(k) for k in ('pick_top1', 'pick_mrr',
                                                                   'val_token_loss', 'step')},
                  proposals_before=PROPOSALS_BEFORE, base_scores_before=BASE_SCORES_BEFORE)
    io.write_json(out / REPORT, _plain(report))
    log(f'[exp_203] rescored {changed} of {len(records)} molecules at weight {weight}')
    return report
