"""exp_026 (idea_064): masked-peak self-supervised pretraining on competition spectra only.

The competition gave us 2,505,977 spectra and about 274,186 distinct structures. Supervised
training keys on the structure, so it throws away most of what we were handed: the labels
are the scarce resource, the spectra are not. Self-supervision is the mechanism that uses
all of them, and it needs no external data, no licence question and no cross-instrument
pair census (so exp_012's rejection of exp_013 does not reach it).

The pretext task. Peaks are tokenized exactly as the supervised model tokenizes them
(`ownweights.peak_features`). A fraction of the real peaks in each spectrum is replaced by
a learned mask vector, and the encoder must recover, for each masked position, the peak's
m/z bin (classification) and its sqrt intensity (regression) from the peaks around it. The
targets are read back out of the feature matrix itself - column 0 is m/z scaled by 1,500
and column 2 is sqrt intensity - so the pretext labels cannot drift away from what the
supervised model sees.

What is deliberately NOT borrowed from DreaMS: its retention-order objective. The
competition schema has no retention-time field (docs/DATA.md), so only the masked-peak
half of that recipe transfers, and a result here is evidence about masked-peak pretraining,
not about DreaMS.

Split hygiene. Pretraining has no labels, but it must still not see a held-out molecule's
spectra: the corpus is drawn from TRAIN-ROLE canonical keys only, and the constructor
asserts it. An encoder that had read the report molecules' spectra would make the
comparison meaningless even though no structure label was involved.

The comparison. Two arms at matched finetuning compute and paired seeds - `ssl_scratch`
(random init) against `ssl_pretrained` (the SSL encoder) - finetuned by the identical
`training_runtime.fit_arm` loop. Pretraining cost is reported separately rather than being
netted out, because it is a real cost that a scratch run does not pay.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ownweights as ow, training_runtime as tr, experiment_validation as ev

MZ_SCALE = 1500.0          # ownweights.peak_features column 0 is m/z / 1500
FEATURE_MZ = 0
FEATURE_SQRT_INTENSITY = 2


def pretrain_corpus(data, cfg, out):
    """Every TRAIN-ROLE spectrum, capped and sampled deterministically.

    One row per SPECTRUM, not per molecule: using all of them is the entire point. Report
    and calibration identities are excluded by role before anything is sampled, and the
    assertion below is what makes the later comparison meaningful.
    """
    frame = data['frame']
    corpus = frame[frame.role == 'train']
    held_out = {r['key'] for r in data['report']} | {r['key'] for r in data['cal']}
    leaked = held_out & set(corpus.canonical_key.unique())
    if leaked:
        raise ValueError(f'{len(leaked)} held-out identities reached the pretraining corpus')
    rows = corpus[['canonical_key', 'ms2_mzs', 'ms2_normalized_intensities',
                   'precursor_mz']].reset_index(drop=True)
    cap = cfg.get('ssl_max_spectra')
    if cap and len(rows) > cap:
        rng = np.random.default_rng(cfg['data_seed'])
        pick = np.sort(rng.choice(len(rows), size=int(cap), replace=False))
        rows = rows.iloc[pick].reset_index(drop=True)
    split = int(len(rows) * (1 - cfg['ssl_holdout_fraction']))
    scope = dict(train_role_spectra=int(len(corpus)),
                 train_role_molecules=int(corpus.canonical_key.nunique()),
                 corpus_spectra=int(len(rows)), pretrain_spectra=int(split),
                 holdout_spectra=int(len(rows) - split), cap=cap,
                 note='self-supervised corpus; no structure label and no held-out identity')
    ev.atomic_json(scope, Path(out) / 'pretrain_scope.json')
    print(json.dumps(scope, indent=2), flush=True)
    return rows.iloc[:split].reset_index(drop=True), rows.iloc[split:].reset_index(drop=True), scope


def featurize_batch(rows, cfg):
    """(B, P, 17) peak tokens plus the validity mask, built the supervised way."""
    feats = np.zeros((len(rows), cfg['max_peaks'], 17), dtype=np.float32)
    masks = np.zeros((len(rows), cfg['max_peaks']), dtype=bool)
    for i, row in enumerate(rows.itertuples()):
        feats[i], masks[i] = ow.peak_features(row.ms2_mzs, row.ms2_normalized_intensities,
                                              row.precursor_mz, cfg['max_peaks'])
    return feats, masks


def mask_positions(valid, cfg, rng):
    """Choose which real peaks to hide; always at least one where the spectrum allows it."""
    chosen = np.zeros_like(valid)
    for i in range(len(valid)):
        ids = np.flatnonzero(valid[i])
        if not len(ids):
            continue
        n = max(1, int(round(cfg['ssl_mask_fraction'] * len(ids))))
        chosen[i, rng.choice(ids, size=min(n, len(ids)), replace=False)] = True
    return chosen


def masked_targets(feats, cfg):
    """Bin index and sqrt intensity, recovered from the feature matrix itself."""
    mz = feats[:, :, FEATURE_MZ] * MZ_SCALE
    bins = np.clip((mz / cfg['ssl_bin_da']).astype(np.int64), 0, cfg['ssl_n_bins'] - 1)
    return bins, feats[:, :, FEATURE_SQRT_INTENSITY].astype(np.float32)


def reconstruction_head(encoder, cfg):
    """Mask embedding plus the two prediction heads, bolted onto a real PeakEncoder.

    The encoder passed in IS the model that will later be finetuned, so pretraining writes
    its `inp` and `body` weights in place and the transfer is exact by construction rather
    than by a key-renaming convention.
    """
    import torch
    from torch import nn

    class MaskedPeakModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.mask_token = nn.Parameter(torch.zeros(17))
            self.bin_head = nn.Linear(cfg['hidden'], cfg['ssl_n_bins'])
            self.intensity_head = nn.Linear(cfg['hidden'], 1)

        def forward(self, feats, valid, hidden):
            x = torch.where(hidden[:, :, None], self.mask_token.expand_as(feats), feats)
            safe = valid.clone()
            safe[:, 0] |= ~safe.any(1)
            enc = self.encoder.body(self.encoder.inp(x), src_key_padding_mask=~safe)
            return self.bin_head(enc), self.intensity_head(enc).squeeze(-1)

    return MaskedPeakModel()


def _ssl_loss(model, batch, cfg, rng, device, torch):
    feats, valid = featurize_batch(batch, cfg)
    hidden = mask_positions(valid, cfg, rng)
    if not hidden.any():
        return None            # a batch of empty spectra: nothing to predict, no forward pass
    bins, intensity = masked_targets(feats, cfg)
    f = torch.from_numpy(feats).to(device)
    v = torch.from_numpy(valid).to(device)
    h = torch.from_numpy(hidden).to(device)
    bin_logits, predicted = model(f, v, h)
    target_bin = torch.from_numpy(bins).to(device)
    target_int = torch.from_numpy(intensity).to(device)
    import torch.nn.functional as F
    bin_loss = F.cross_entropy(bin_logits[h], target_bin[h])
    int_loss = F.mse_loss(predicted[h], target_int[h])
    correct = float((bin_logits[h].argmax(-1) == target_bin[h]).float().mean().item())
    error = float((predicted[h] - target_int[h]).abs().mean().item())
    return dict(loss=cfg['ssl_bin_weight'] * bin_loss + cfg['ssl_intensity_weight'] * int_loss,
                bin_loss=float(bin_loss.item()), intensity_loss=float(int_loss.item()),
                bin_accuracy=correct, intensity_mae=error, n_masked=int(h.sum().item()))


def pretrain(rows, holdout, cfg, out, device, progress=lambda x: x):
    """Resumable masked-peak pretraining; returns the encoder state dict to transfer.

    Checkpointed every epoch into a file whose config must match, so a resumed session
    cannot silently blend two configurations.
    """
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'ssl_encoder.ckpt'
    encoder = ow.fingerprint_model('ssl_pretrained', cfg).to(device)
    model = reconstruction_head(encoder, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['ssl_lr'],
                                  weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(cfg['seed'])
    start_epoch, log = 0, []
    last = out / 'ssl_last.ckpt'
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state['ssl_config'] != _ssl_config(cfg):
            raise ValueError('pretraining checkpoint config mismatch; start a new run identity')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        ow.restore_rng(torch, rng, state['rng'])
        start_epoch, log = state['epoch'] + 1, state['log']
        print(f'  resuming pretraining at epoch {start_epoch}', flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, cfg['ssl_epochs']):
        model.train()
        order = rng.permutation(len(rows))
        losses = []
        for offset in progress(range(0, len(order), cfg['ssl_batch_size'])):
            batch = rows.iloc[order[offset:offset + cfg['ssl_batch_size']]]
            step = _ssl_loss(model, batch, cfg, rng, device, torch)
            if step is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            step['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip_grad'])
            optimizer.step()
            losses.append(float(step['loss'].item()))
        evaluated = evaluate_pretraining(model, holdout, cfg, device, progress)
        log.append(dict(epoch=epoch, train_loss=float(np.mean(losses)) if losses else np.nan,
                        **evaluated))
        ow.atomic_torch(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             rng=ow.rng_state(torch, rng), epoch=epoch, log=log,
                             ssl_config=_ssl_config(cfg)), last)
        ow.atomic_torch(dict(encoder=encoder.state_dict(), epoch=epoch,
                             ssl_config=_ssl_config(cfg), diagnostics=log), destination)
        pd.DataFrame(log).to_csv(out / 'ssl_epoch_log.csv', index=False)
        print(f'  ssl epoch {epoch+1}/{cfg["ssl_epochs"]}: train {log[-1]["train_loss"]:.4f} '
              f'holdout bin acc {evaluated["bin_accuracy"]:.4f} '
              f'intensity MAE {evaluated["intensity_mae"]:.4f} '
              f'elapsed {(time.perf_counter()-started)/60:.1f} min', flush=True)
    return destination, log


def _ssl_config(cfg):
    keys = ('max_peaks', 'hidden', 'heads', 'layers', 'dropout', 'ssl_n_bins', 'ssl_bin_da',
            'ssl_mask_fraction', 'ssl_lr', 'ssl_epochs', 'ssl_batch_size', 'ssl_bin_weight',
            'ssl_intensity_weight', 'ssl_max_spectra', 'ssl_holdout_fraction', 'seed',
            'data_seed', 'source_stamp')
    return {k: cfg[k] for k in keys if k in cfg}


def evaluate_pretraining(model, holdout, cfg, device, progress=lambda x: x):
    """Masked-peak accuracy on spectra the pretraining loop never stepped on."""
    import torch
    model.eval()
    rng = np.random.default_rng(cfg['seed'] + 1)
    totals = {'bin_accuracy': 0., 'intensity_mae': 0., 'bin_loss': 0., 'intensity_loss': 0.}
    masked = 0
    with torch.no_grad():
        for offset in progress(range(0, len(holdout), cfg['ssl_batch_size'])):
            batch = holdout.iloc[offset:offset + cfg['ssl_batch_size']]
            step = _ssl_loss(model, batch, cfg, rng, device, torch)
            if step is None:
                continue
            for key in totals:
                totals[key] += step[key] * step['n_masked']
            masked += step['n_masked']
    model.train()
    if not masked:
        return {k: float('nan') for k in totals} | {'n_masked': 0}
    return {k: v / masked for k, v in totals.items()} | {'n_masked': int(masked)}


def train_arms(data, cfg, out, device, encoder_checkpoint, progress=lambda x: x):
    """Both arms at matched steps and paired seeds; only the initialization differs."""
    import torch
    full = torch.load(encoder_checkpoint, map_location=device, weights_only=False)['encoder']
    # The pretext trained `inp`/`body` (and left `meta`/`attn` as the task shaped them). The
    # bit and rank heads were never stepped on, so they stay out of the transfer and both arms
    # start their heads from their own seed.
    state = {k: v for k, v in full.items() if not k.startswith(('bit.', 'rank.'))}
    best = {}
    for seed in cfg['training_seeds']:
        for arm in cfg['arms']:
            local = {**cfg, 'seed': seed}
            init = state if arm == 'ssl_pretrained' else None
            best[(seed, arm)] = tr.fit_arm(arm, data['train'], data['pool'], data['cal'],
                                           local, Path(out) / f'seed_{seed}', device,
                                           progress, init_state=init)
    return best


def pretraining_cost(log, out):
    """Report the pretext cost rather than netting it out of the comparison."""
    summary = dict(epochs=len(log), final=log[-1] if log else None,
                   note=('pretraining compute is additional to the matched finetuning '
                         'budget; the scratch arm does not pay it'))
    ev.atomic_json(ev.json_safe(summary), Path(out) / 'pretraining_cost.json')
    return summary
