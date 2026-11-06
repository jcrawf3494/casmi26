"""exp_071 v3: random-initialized Qwen3 MS/MS-to-candidate ranking.

No downloaded pretrained Qwen assets. Spectra are held at measured m/z precision;
candidate positives come only from permitted training identities, with mass-window
and same-formula hard negatives. Reports are honest exp_004 fold-4 identities.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import os
import math
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from . import encoder, ranker_prod as rp


def _scalar_energy(raw):
    if isinstance(raw, (list, tuple, np.ndarray)):
        vals = []
        for v in raw:
            try:
                f = float(v)
                if np.isfinite(f):
                    vals.append(f)
            except (ValueError, TypeError):
                pass
        return float(np.mean(vals)) if vals else 0.0
    try:
        return float(raw) if np.isfinite(float(raw)) else 0.0
    except (ValueError, TypeError):
        return 0.0


def numeric_features(row, cfg):
    """One spectrum with continuous 0.02-Da-scale Fourier peak/loss features."""
    peak_max = int(cfg['max_peaks'])
    mz, intensity, mask = encoder.peak_tokens(row.ms2_mzs, row.ms2_normalized_intensities,
        max_peaks=peak_max, sqrt_intensity=True)
    precursor = float(row.precursor_mz)
    if not np.isfinite(precursor) or precursor <= 0 or not mask.any():
        return None
    full_mz = np.concatenate([[precursor], mz]).astype(np.float32)
    full_i = np.concatenate([[1.], intensity]).astype(np.float32)
    full_mask = np.concatenate([[True], mask])
    loss = np.where(full_mask, np.clip(precursor - full_mz, 0., None), 0.).astype(np.float32)
    n_freq = int(cfg['n_freq'])
    phi = encoder.mz_features(full_mz, n_freq=n_freq, min_wavelength=0.02)
    psi = encoder.mz_features(loss, n_freq=n_freq, min_wavelength=0.02)
    adduct = str(getattr(row, 'adduct', ''))
    polarity = -1.0 if adduct.endswith('-') else 1.0 if adduct.endswith('+') else 0.0
    instrument = str(getattr(row, 'instrument_type', '')).lower()
    energy = _scalar_energy(getattr(row, 'collision_energy_ev', None))
    # No rounded mass-token ids: the Fourier bands see the original float32 m/z.
    extra = np.stack([
        full_i, full_mz / cfg['max_mz'], loss / cfg['max_mz'],
        np.full_like(full_i, np.clip(energy / 100., 0., 3.)),
        np.full_like(full_i, polarity),
        np.full_like(full_i, float('tims' in instrument or 'bruker' in instrument)),
        np.full_like(full_i, float('qtof' in instrument or 'tof' in instrument)),
        np.concatenate([[1.], np.zeros(peak_max, dtype=np.float32)])
    ], axis=-1)
    features = np.concatenate([phi, psi, extra], axis=-1)
    features[~full_mask] = 0.
    return features.astype('float32'), full_mask


def build_model(cfg):
    """Real Qwen3 backbone, continuous spectral inputs, learnable structure scorer."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import Qwen3Config, Qwen3Model

    class SpectralCandidateRanker(nn.Module):
        def __init__(self):
            super().__init__()
            d = int(cfg['hidden_size'])
            self.peak_input = nn.Sequential(nn.Linear(4*cfg['n_freq'] + 8, d), nn.LayerNorm(d))
            self.qwen = Qwen3Model(Qwen3Config(
                vocab_size=16, hidden_size=d, intermediate_size=cfg['intermediate_size'],
                num_hidden_layers=cfg['layers'], num_attention_heads=cfg['heads'],
                num_key_value_heads=cfg['kv_heads'], head_dim=cfg['head_dim'],
                max_position_embeddings=cfg['max_peaks'] + 1,
                pad_token_id=0, use_cache=False,
                attention_dropout=cfg['attention_dropout']))
            self.structure = nn.Sequential(nn.Linear(cfg['fp_bits'], d), nn.GELU(),
                                            nn.Linear(d, d))
            self.aux_fingerprint = nn.Linear(d, cfg['fp_bits'])

        def spectrum(self, x, mask):
            z = self.qwen(inputs_embeds=self.peak_input(x),
                          attention_mask=mask.long()).last_hidden_state
            m = mask.float().unsqueeze(-1)
            pooled = (z * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.)
            return pooled

        def score(self, representation, candidates):
            e = F.normalize(representation, dim=-1)
            f = F.normalize(self.structure(candidates), dim=-1)
            return cfg['logit_scale'] * torch.einsum('bd,bkd->bk', e, f)

        def forward(self, x, mask, candidates):
            h = self.spectrum(x, mask)
            return self.score(h, candidates), self.aux_fingerprint(h)

    return SpectralCandidateRanker()


@lru_cache(maxsize=300_000)
def _candidate_formula(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


@lru_cache(maxsize=30_000)
def _morgan_fp(smiles, bits, radius):
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    mol = Chem.MolFromSmiles(str(smiles))
    return gen.GetFingerprintAsNumPy(mol).astype('float32') if mol else None


class PermutedSourceSampler:
    """Shuffle and exhaust actual eligible spectra before repeating any source epoch."""
    def __init__(self, sources, pool, rcfg, cfg, blocked):
        self.sources = sources
        self.pool = pool
        self.rcfg = rcfg
        self.cfg = cfg
        self.blocked = set(blocked)
        self.rng = np.random.default_rng(cfg['seed'])
        self.orders = {}
        self.offsets = {}
        self.count = Counter()
        self.epochs = Counter()
        for name, frame in sources.items():
            eligible = frame.index[~frame.canonical_key.isin(blocked)].to_numpy('int64')
            if len(eligible) == 0:
                raise ValueError(f'no eligible rows from {name}')
            self.orders[name] = self.rng.permutation(eligible)
            self.offsets[name] = 0

    def _row(self, source):
        order = self.orders[source]
        at = self.offsets[source]
        if at >= len(order):
            self.rng.shuffle(order)
            self.offsets[source] = at = 0
            self.epochs[source] += 1
        self.offsets[source] = at + 1
        self.count[source] += 1
        return self.sources[source].iloc[int(order[at])]

    def _candidates(self, row, mass):
        key = row.canonical_key
        positive = self.pool.at.get(key)
        if positive is not None:
            fp = self.pool.fps([positive])[0]
        else:
            fp = _morgan_fp(row.normalized_smiles, self.cfg['fp_bits'], self.cfg['fp_radius'])
        if fp is None:
            return None
        window = self.pool.window(mass, self.rcfg['candidate_ppm'])
        ids = [int(i) for i in window if self.pool.keys[int(i)] != key
               and self.pool.keys[int(i)] not in self.blocked]
        # The ranking question: prefer chemically confusable negatives, not random molecules.
        formula = _candidate_formula(row.normalized_smiles)
        same = [i for i in ids if _candidate_formula(self.pool.smiles[i]) == formula]
        self.rng.shuffle(same)
        target = self.cfg['negatives']
        chosen = same[:self.cfg['same_formula_negatives']]
        used = set(chosen)
        rest = [i for i in ids if i not in used]
        if rest:
            chosen.extend(self.rng.choice(rest, size=min(target-len(chosen),len(rest)),
                                          replace=False).tolist())
        if len(chosen) < target:
            near = self.pool.nearest(mass, max(4*target, 64))
            taken = set(chosen)
            for i in near:
                ii = int(i)
                if (ii not in taken and self.pool.keys[ii] != key
                        and self.pool.keys[ii] not in self.blocked):
                    chosen.append(ii);taken.add(ii)
                if len(chosen) == target:
                    break
        if len(chosen) < target:
            return None
        fps = self.pool.fps(chosen[:target])
        return np.concatenate([fp[None], fps], axis=0).astype(np.float32)

    def batch(self):
        names = sorted(self.cfg['source_mix'])
        weights = np.array([self.cfg['source_mix'][n] for n in names], dtype=float)
        weights /= weights.sum()
        feature_rows, masks, candidate_rows = [], [], []
        attempts = 0
        while len(feature_rows) < self.cfg['batch_size']:
            attempts += 1
            if attempts > self.cfg['batch_size']*self.cfg['sample_retries']:
                raise RuntimeError('too few trainable spectra or mass-window negatives')
            name = names[int(self.rng.choice(len(names), p=weights))]
            row = self._row(name)
            mass = rp.query_mass(row, self.rcfg)
            if not np.isfinite(mass):
                continue
            encoded = numeric_features(row, self.cfg)
            if encoded is None:
                continue
            candidates = self._candidates(row, mass)
            if candidates is None:
                continue
            feature_rows.append(encoded[0]);masks.append(encoded[1]);candidate_rows.append(candidates)
        return (np.stack(feature_rows), np.stack(masks), np.stack(candidate_rows))

    def coverage(self):
        return {k: dict(sampled=int(self.count[k]), rows=int(len(self.orders[k])),
                        completed_passes=int(self.epochs[k])) for k in self.orders}


def validate(model, base, groups, keys, pool, rcfg, cfg, device, progress=lambda x, **kw: x):
    """Real Kaggle-like MRR@25: ranking candidate structure ids in each mass window."""
    import torch
    data = []
    model.eval()
    for key in progress(list(keys), desc='Qwen candidate-ranking validation'):
        rows = [base.iloc[int(i)] for i in groups.get(key, [])[:int(rcfg['spectra_eval'])]]
        massvals = [rp.query_mass(row, rcfg) for row in rows]
        massvals = [v for v in massvals if np.isfinite(v)]
        mass = float(np.median(massvals)) if massvals else float('nan')
        window = pool.window(mass, rcfg['candidate_ppm']) if np.isfinite(mass) else np.array([],dtype=int)
        reachable = bool(key in pool.at and int(pool.at[key]) in set(window.tolist()))
        valid = [numeric_features(row,cfg) for row in rows]
        valid = [z for z in valid if z is not None]
        if not len(window) or not valid:
            data.append(dict(canonical_key=key,rr=0.,reachable=reachable,
                             window=int(len(window)),top1=False,top3=False))
            continue
        feats = torch.from_numpy(np.stack([v[0] for v in valid])).to(device)
        masks = torch.from_numpy(np.stack([v[1] for v in valid])).to(device)
        with torch.inference_mode():
            representation = model.spectrum(feats,masks).mean(0,keepdim=True)
            ordered = []
            for offset in range(0,len(window),cfg['eval_candidate_batch']):
                part = window[offset:offset+cfg['eval_candidate_batch']]
                candidates = torch.from_numpy(pool.fps(part)[None]).to(device)
                scores = model.score(representation,candidates).float().cpu().numpy()[0]
                ordered.extend(zip(part.tolist(),scores.tolist()))
        ordered.sort(key=lambda it: (-it[1],pool.keys[int(it[0])]))
        candidates = [pool.keys[int(i)] for i,_ in ordered[:cfg['n_slots']]]
        rank = next((ix for ix, candidate in enumerate(candidates, 1) if candidate == key),None)
        data.append(dict(canonical_key=key,rr=1./rank if rank else 0.,
                         reachable=reachable,window=int(len(window)),
                         top1=rank==1,top3=rank is not None and rank<=3))
    return pd.DataFrame(data)


def train(sources, base, groups, calibration, pool, rcfg, cfg, folder,
          blocked, device='cuda', progress=lambda x, **kw: x):
    """Listwise cross entropy + auxiliary Morgan supervision, checkpointed and resumable."""
    import torch
    from torch.nn import functional as F
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    sampler = PermutedSourceSampler(sources,pool,rcfg,cfg,blocked)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    resume = folder/'resume.pt'; best_path=folder/'best.pt'
    first,best=0,-float('inf')
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer'])
        sampler.rng.bit_generator.state=s['sampler_rng']
        sampler.orders=s['sampler_orders'];sampler.offsets=s['sampler_offsets']
        sampler.count=Counter(s['source_count']);sampler.epochs=Counter(s['source_epochs'])
        torch.set_rng_state(s['torch_rng'])
        if device=='cuda' and s['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(s['cuda_rng'])
        first,best=int(s['step']),float(s['best'])
        print('resumed at step',first,'best calibration',best,flush=True)
    autocast_dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    t0=time.perf_counter();recent=[]
    for step in progress(range(first,int(cfg['steps'])),desc='Qwen3 hard-negative structure ranking',
                         miniters=cfg['tqdm_miniters']):
        features,mask,candidates=sampler.batch()
        x=torch.from_numpy(features).to(device)
        m=torch.from_numpy(mask).to(device)
        c=torch.from_numpy(candidates).to(device)
        model.train()
        with torch.autocast(device_type=device,dtype=autocast_dtype,enabled=autocast_dtype==torch.bfloat16):
            logits,aux=model(x,m,c)
            loss=F.cross_entropy(logits,torch.zeros(len(logits),dtype=torch.long,device=device))
            if cfg['aux_weight']>0:
                loss=loss+cfg['aux_weight']*F.binary_cross_entropy_with_logits(aux,c[:,0])
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite Qwen candidate loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip']);optimizer.step()
        recent.append(float(loss.detach().cpu()))
        if step+1==first+cfg['timing_steps']:
            print('seconds per step',round((time.perf_counter()-t0)/cfg['timing_steps'],4),
                  'estimated training hours',round((time.perf_counter()-t0)/cfg['timing_steps']*cfg['steps']/3600,2),flush=True)
        if (step+1)%cfg['validate_every']==0 or step+1==cfg['steps']:
            report=validate(model,base,groups,calibration,pool,rcfg,cfg,device)
            score=float(report.rr.mean())
            if score>best:
                best=score
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},
                           best_path.with_suffix('.tmp'))
                os.replace(best_path.with_suffix('.tmp'),best_path)
            state=dict(step=step+1,best=best,model=model.state_dict(),optimizer=optimizer.state_dict(),
                sampler_rng=sampler.rng.bit_generator.state,sampler_orders=sampler.orders,
                sampler_offsets=sampler.offsets,source_count=dict(sampler.count),
                source_epochs=dict(sampler.epochs),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None)
            torch.save(state,resume.with_suffix('.tmp'));os.replace(resume.with_suffix('.tmp'),resume)
            print('step',step+1,'calibration MRR',round(score,5),'best',round(best,5),
                  'sampled',sampler.coverage(),'recent loss',round(float(np.mean(recent[-cfg['validate_every']:])),4),flush=True)
    return dict(steps=cfg['steps'],best_calibration=best,source_coverage=sampler.coverage(),
                parameters=sum(p.numel() for p in model.parameters()),
                initialized='random_only',objective='listwise_cross_entropy_same_formula_mass_window_decoys')