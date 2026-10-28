"""Frozen-weight CUDA inference and optional scalar-metadata cuDF acceleration.

The neural computation is the exp_046 architecture. No training, new weights,
sklearn estimators, or replacement molecular representation is introduced.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import gc
import hashlib
import importlib.util
import time
import numpy as np
import pandas as pd
from . import wildcard_model as wm


def key_mapping(smiles, keys, cfg):
    """Benchmark transfers AND join; accelerate scalar columns only, never peak arrays."""
    lookup = keys.drop_duplicates('normalized_smiles').set_index('normalized_smiles').canonical_key
    sample = smiles.iloc[:cfg['cudf_probe_rows']].reset_index(drop=True)
    tic = time.perf_counter()
    expected = sample.map(lookup)
    cpu_seconds = time.perf_counter() - tic
    report = dict(selected='pandas', cpu_probe_seconds=cpu_seconds,
                  rows=len(smiles), cudf_available=False)
    if cfg['metadata_backend'] == 'pandas' or importlib.util.find_spec('cudf') is None:
        report['reason'] = 'pandas requested or cuDF not installed; no install/restart required'
        return smiles.map(lookup).to_numpy(), report
    try:
        import cudf
        report.update(cudf_available=True, cudf_version=cudf.__version__)
        def gpu_join(values):
            left = cudf.DataFrame({'normalized_smiles': values.to_numpy(),
                                   '_row': np.arange(len(values), dtype=np.int64)})
            right = cudf.from_pandas(lookup.reset_index())
            result = left.merge(right, on='normalized_smiles', how='left')
            result = result.sort_values('_row').canonical_key.to_pandas().reset_index(drop=True)
            del left, right
            return result
        tic = time.perf_counter()
        actual = gpu_join(sample)
        gpu_seconds = time.perf_counter() - tic
        parity = actual.fillna('').astype(str).equals(expected.fillna('').astype(str))
        report.update(gpu_probe_seconds=gpu_seconds, parity=bool(parity))
        if not parity:
            raise ValueError('cuDF scalar join differs from pandas')
        if cfg['metadata_backend'] == 'cudf' or gpu_seconds < cpu_seconds * cfg['cudf_speed_ratio']:
            result = gpu_join(smiles.reset_index(drop=True)).to_numpy()
            report['selected'] = 'cudf'
            return result, report
        report['reason'] = 'end-to-end GPU join was slower on the probe'
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError, MemoryError) as exc:
        if cfg['metadata_backend'] == 'cudf':
            raise
        report['reason'] = f'optional cuDF fallback: {type(exc).__name__}: {exc}'
    finally:
        gc.collect()
    return smiles.map(lookup).to_numpy(), report


class FrozenScorer:
    """Encode a query once per seed, then reuse it across candidate batches/search."""
    def __init__(self, models, model_cfg, cfg, device='cuda'):
        self.models, self.model_cfg, self.cfg, self.device = models, model_cfg, cfg, device
        self.precision = 'fp32'
        self.query_cache = OrderedDict()
        self.batch = cfg['candidate_batch']
        self.oom_reductions = 0

    def amp(self):
        import torch
        return (torch.autocast('cuda', dtype=torch.bfloat16)
                if self.device == 'cuda' and self.precision == 'bf16' else nullcontext())

    def encode(self, key, tokens):
        import torch
        cache_key = (key, self.precision, hashlib.sha256(tokens.tobytes()).hexdigest())
        if cache_key in self.query_cache:
            self.query_cache.move_to_end(cache_key)
            return self.query_cache[cache_key]
        encoded = []
        with torch.inference_mode(), self.amp():
            x, mask = wm.collate_spectra([tokens], self.device)
            for model in self.models:
                values, query = model.encode_spectra(x, mask)
                encoded.append((values, query, mask))
        self.query_cache[cache_key] = encoded
        while len(self.query_cache) > self.cfg['query_cache_size']:
            self.query_cache.popitem(last=False)
        return encoded

    def score(self, key, tokens, values):
        import torch
        encoded = self.encode(key, tokens)
        output = np.empty((len(values), len(self.models)), dtype=np.float32)
        start = 0
        while start < len(values):
            stop = min(start + self.batch, len(values))
            try:
                with torch.inference_mode(), self.amp():
                    batch = wm.collate_graphs(values[start:stop], self.device)
                    for j, (model, (peaks, query, peak_mask)) in enumerate(zip(self.models, encoded)):
                        g, atoms, atom_mask = model.encode_graphs(batch)
                        count = stop - start
                        aligned, _ = model.cross(atoms, peaks.expand(count, -1, -1),
                            peaks.expand(count, -1, -1),
                            key_padding_mask=peak_mask.expand(count, -1), need_weights=False)
                        weight = (~atom_mask).to(aligned.dtype)
                        aligned = (aligned * weight[:, :, None]).sum(1) / weight.sum(1, keepdim=True).clamp_min(1.)
                        q = query.expand(count, -1)
                        cross = model.readout(torch.cat([q, g, aligned, q*g, abs(q-g)], dim=-1)).flatten()
                        dual = (q*g).sum(-1) / self.model_cfg['contrastive_temperature']
                        score = cross + self.model_cfg['dual_score_weight'] * dual
                        output[start:stop, j] = score.float().cpu().numpy()
                start = stop
            except torch.cuda.OutOfMemoryError:
                if self.batch <= self.cfg['minimum_candidate_batch']:
                    raise
                # Drop any partially completed batch before retrying at a smaller size.
                batch = g = atoms = atom_mask = aligned = weight = q = cross = dual = score = None
                self.batch = max(self.cfg['minimum_candidate_batch'], self.batch // 2)
                self.oom_reductions += 1
                torch.cuda.empty_cache()
                print('CUDA batch reduced to', self.batch, '(candidate set unchanged)', flush=True)
        if not np.isfinite(output).all():
            raise ValueError('Nonfinite frozen model scores')
        return output

    def screen_queries(self, key, tokens):
        # The numerical BF16 probe covers reranking, not shortlist membership.
        # Keep screening queries FP32 regardless of the reranking precision.
        original = self.precision
        try:
            self.precision = 'fp32'
            return [query[0].float() for _, query, _ in self.encode(key, tokens)]
        finally:
            self.precision = original


def precision_probe(scorer, probes, cfg):
    """Unlabelled calibration inputs only; fall back to FP32 if rankings drift."""
    import torch
    sync = torch.cuda.synchronize if scorer.device == 'cuda' else lambda: None
    report = dict(requested=cfg['precision'], selected='fp32', queries=len(probes))
    if not probes:
        raise ValueError('No valid calibration candidates for the scorer parity probe')
    references, fast = [], []
    sync(); tic = time.perf_counter()
    for key, tokens, values in probes:
        columns = [wm.score_candidates([model], tokens, values, scorer.model_cfg, scorer.device)
                   for model in scorer.models]
        references.append(np.stack(columns, axis=1))
    sync(); report['original_seconds'] = time.perf_counter() - tic
    sync(); tic = time.perf_counter()
    for key, tokens, values in probes:
        fast.append(scorer.score(key, tokens, values))
    sync(); report['cached_fp32_seconds'] = time.perf_counter() - tic
    error = max(float(np.max(abs(a-b))) for a,b in zip(references, fast))
    report['cached_fp32_max_error'] = error
    if error > cfg['fp32_parity_atol']:
        raise ValueError(f'Cached scorer changes FP32 scores by {error}; stop before evaluation')
    if (cfg['precision'] == 'fp32' or scorer.device != 'cuda'
            or not torch.cuda.is_bf16_supported()):
        return report
    scorer.precision = 'bf16'; scorer.query_cache.clear()
    sync(); tic = time.perf_counter()
    try:
        reduced = [scorer.score(key, tokens, values) for key, tokens, values in probes]
    except RuntimeError as exc:
        # FP32 already passed above; optional mixed precision must not block recovery.
        scorer.precision = 'fp32'; scorer.query_cache.clear()
        torch.cuda.empty_cache()
        report['bf16_fallback'] = f'{type(exc).__name__}: {exc}'
        return report
    sync(); report['bf16_seconds'] = time.perf_counter() - tic
    agree, overlap = [], []
    for a,b in zip(references, reduced):
        for j in list(range(a.shape[1])) + [None]:
            left = a.mean(1) if j is None else a[:,j]
            right = b.mean(1) if j is None else b[:,j]
            ia, ib = np.argsort(-left, kind='stable'), np.argsort(-right, kind='stable')
            k = min(cfg['slots'], len(ia))
            agree.append(ia[0] == ib[0])
            overlap.append(len(set(ia[:k]) & set(ib[:k])) / k)
    report.update(bf16_max_error=max(float(np.max(abs(a-b))) for a,b in zip(references,reduced)),
                  top1_agreement=float(np.mean(agree)), top25_overlap=float(np.mean(overlap)))
    passed = (report['top1_agreement'] >= cfg['bf16_top1_agreement']
              and report['top25_overlap'] >= cfg['bf16_top25_overlap']
              and report['bf16_max_error'] <= cfg['bf16_score_atol'])
    scorer.precision = 'bf16' if passed else 'fp32'
    scorer.query_cache.clear()
    report['selected'] = scorer.precision
    report['scope'] = 'Small numerical/ranking check; not a full-data equality proof or accuracy tuning.'
    return report


class DeviceIndex:
    """Keep embeddings on the GPU; select exact masked dot-product top-k with stable ties."""
    def __init__(self, pool, vectors, valid, device, cfg):
        import torch
        self.pool, self.valid, self.device, self.cfg = pool, valid, device, cfg
        self.exclusions = {}
        self.vectors = []
        for vector in vectors:
            self.vectors.append(torch.as_tensor(np.asarray(vector, dtype=np.float32).copy(), device=device))
        self.bytes = sum(v.numel()*v.element_size() for v in self.vectors)

    def eligible(self, low, high, excluded):
        token = frozenset(excluded)
        if token not in self.exclusions:
            mask = self.valid.copy()
            for key in token:
                index = self.pool.at.get(key)
                if index is not None:
                    mask[index] = False
            self.exclusions[token] = mask
        lo, hi = np.searchsorted(self.pool.mass, [low, high], side='left')
        hi = int(np.searchsorted(self.pool.mass, high, side='right'))
        return np.flatnonzero(self.exclusions[token][lo:hi]) + lo

    def rank(self, ids, queries, count, union=False):
        import torch
        if not len(ids) or count<=0:
            return []
        idx = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            scores = [v[idx] @ q.float() for v,q in zip(self.vectors,queries)]
            average = torch.stack(scores).mean(0)
            variants = scores+[average] if union else [average]
            output = []
            for values in variants:
                k = min(count, len(ids))
                cutoff = torch.topk(values, k).values[-1]
                positions = torch.nonzero(values >= cutoff, as_tuple=False).flatten()
                positions_cpu = positions.cpu().numpy()
                vals = values[positions].float().cpu().numpy()
                chosen = sorted(zip(ids[positions_cpu], vals),
                                key=lambda x: (-float(x[1]), self.pool.keys[int(x[0])]))[:k]
                output.extend(int(i) for i,_ in chosen)
        return list(dict.fromkeys(output))
