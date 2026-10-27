"""exp_045: paired from-scratch CE/adduct conditioning pilot on eligible data.

Both arms have identical input dimensions, initial states and sampled slates;
control metadata are zero. All NP-example identities are excluded from every
supervised training/calibration spectrum, including their other-library spectra.
"""
from __future__ import annotations
import copy
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from . import fp_ranker as fr, ranker_prod as rp, next72 as n72, pool_cv as pc
from .metric import reciprocal_rank


def metadata(rows, cfg):
    energies = []
    values = np.zeros(len(cfg['adducts']) + 1 + 4, np.float32)
    for row in rows:
        energy = getattr(row, 'collision_energy_ev', None)
        if energy is not None:
            array = np.asarray(energy, dtype=float).reshape(-1)
            energies.extend(array[np.isfinite(array)].tolist())
        adduct = str(row.adduct)
        idx = cfg['adducts'].index(adduct) if adduct in cfg['adducts'] else len(cfg['adducts'])
        values[idx] += 1. / max(len(rows), 1)
    if energies:
        values[-4:-1] = np.clip([np.mean(energies), min(energies), max(energies)],
                                  0., cfg['ce_clip_ev']) / cfg['ce_scale_ev']
    else:
        values[-1] = 1.
    return values


def features(rows, mass, rcfg, cfg, conditioned):
    meta = metadata(rows, cfg)
    if not conditioned:
        meta[:] = 0.
    return np.concatenate([fr.merge_view(rows, rcfg, mass), meta]).astype(np.float32)


def split(frame, cfg):
    np_keys = set(frame.loc[frame.ingest_lib == cfg['np_library'], 'canonical_key'])
    training = sorted(set(frame.loc[frame.fold.isin(cfg['train_folds']), 'canonical_key']) - np_keys)
    calibration = sorted(set(frame.loc[frame.fold == cfg['calibration_fold'], 'canonical_key']) - np_keys)
    rng = np.random.default_rng(cfg['seed'])
    libraries = frame.groupby('canonical_key', sort=True).ingest_lib.agg(lambda s: set(s))
    chosen = set()
    for lib in cfg['calibration_libraries']:
        eligible = sorted(k for k in calibration if lib in libraries[k] and k not in chosen)
        if eligible:
            chosen.update(rng.choice(eligible, min(len(eligible), cfg['calibration_per_library']),
                                     replace=False).tolist())
    if not training or not chosen or not np_keys:
        raise ValueError('empty training/calibration/NP report population')
    assert not (set(training) & (set(chosen) | np_keys))
    assert not (set(chosen) & np_keys)
    # Non-NP molecules from the calibration fold stay out of training even if not selected.
    return training, sorted(chosen), sorted(np_keys)


def index_groups(frame):
    return frame.groupby('canonical_key', sort=True).indices


def batch(frame, indices, keys, pool, rcfg, cfg, rng, view, conditioned):
    xs, slates = [], []
    for key in rng.choice(keys, size=cfg['batch_size'], replace=True):
        pos = indices[key]
        chosen = frame.iloc[int(rng.choice(pos))]
        mass = rp.query_mass(chosen, rcfg)
        ids = pool.window(mass, rcfg['candidate_ppm'])
        true = pool.at.get(key)
        if true is None or true not in ids:
            continue
        slate = fr.make_decoys(true, ids, cfg['n_decoys'], rng)
        if slate is None:
            continue
        selected = ([chosen] if view == 'single' else
                    [frame.iloc[int(i)] for i in rng.choice(pos, min(len(pos), rcfg['merged_spectra']),
                                                          replace=False)])
        xs.append(features(selected, mass, rcfg, cfg, conditioned))
        slates.append(slate)
    if not xs:
        return None, None
    slates = np.stack(slates)
    fps = pool.fps(slates.ravel()).reshape(len(slates), slates.shape[1], -1)
    return np.stack(xs), fps


def embed(models, rows, mass, rcfg, cfg, conditioned, device):
    import torch
    with torch.no_grad():
        singles = np.stack([features([r], mass, rcfg, cfg, conditioned) for r in rows])
        merged = features(rows, mass, rcfg, cfg, conditioned)
        a = models['single'](torch.from_numpy(singles).to(device)).mean(0).cpu().numpy()
        b = models['merged'](torch.from_numpy(merged[None]).to(device))[0].cpu().numpy()
    return a, b


def evaluate(models, frame, indices, keys, pool, rcfg, cfg, conditioned, device):
    out = []
    for key in keys:
        group = frame.iloc[indices[key]]
        np_rows = group[group.ingest_lib == cfg['np_library']]
        if len(np_rows):
            group = np_rows
        rows = list(rp.eval_spectra(group, rcfg).itertuples(index=False))
        masses = [m for m in (rp.query_mass(r, rcfg) for r in rows) if np.isfinite(m)]
        if not masses:
            out.append(dict(canonical_key=key, rr=0., in_pool=key in pool.at, window=0))
            continue
        mass = float(np.median(masses))
        z = embed(models, rows, mass, rcfg, cfg, conditioned, device)
        values, window = rp.rank_molecule(models, rows, pool, rcfg, device, embedding=z)
        out.append(dict(canonical_key=key, rr=reciprocal_rank(values, str(min(group.normalized_smiles))),
                        in_pool=key in pool.at, window=window))
    return pd.DataFrame(out)


def save_torch(value, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def fit_pair(frame, pool, rcfg, cfg, out, device, progress=lambda x, **kw: x):
    """Four models (2 arms x 2 views), resume including RNG and optimiser state.

    Validation uses only calibration molecules; no NP report numbers are read
    before all model states are selected. Checkpoints are written to Drive at
    every validation interval; resume restarts from the last completed checkpoint.
    """
    import torch
    train_keys, cal_keys, report_keys = split(frame, cfg)
    train_keys = sorted(set(train_keys) & set(pool.at))
    indices = index_groups(frame)
    # Calibration structure pool must reflect the same external-only access as report.
    from . import external_pool as xp
    external = set(pd.read_parquet(cfg['external_pool_file'], columns=['canonical_key']).canonical_key)
    held = set(cal_keys) | set(report_keys)
    honest_frame, packed = pc.restrict_pool(pool.frame, pool.packed, held, external)
    honest = rp.Pool(honest_frame, packed, pool.bits)
    pc.assert_honest(honest.keys, held, external)
    if cfg['tier'] == 'Good':
        train_keys = train_keys[:cfg['smoke_train_keys']]
        cal_keys = cal_keys[:cfg['smoke_calibration_keys']]
    if not train_keys:
        raise ValueError('no eligible positive training structures in pool')
    n_in = rcfg['n_bins'] * 2 + len(cfg['adducts']) + 5
    manifest = dict(training_keys=train_keys, calibration_keys=cal_keys, report_keys=report_keys,
                    withheld_np=len(report_keys), input_features=n_in, steps=cfg['steps'],
                    note='Training never includes ANY spectrum of ANY NP-example metric identity.')
    n72.atomic_json(manifest, out / 'split_manifest.json')
    for view_no, view in enumerate(('single', 'merged')):
        initial_seed = cfg['seed'] + view_no
        torch.manual_seed(initial_seed)
        initial = fr.torch_model(n_in, rcfg['fp_bits'], cfg['hidden'], cfg['dropout']).state_dict()
        for arm, conditioned in [('control', False), ('metadata', True)]:
            torch.manual_seed(initial_seed)
            torch.cuda.manual_seed_all(initial_seed)
            model = fr.torch_model(n_in, rcfg['fp_bits'], cfg['hidden'], cfg['dropout']).to(device)
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
            rng = np.random.default_rng(initial_seed)
            checkpoint = out / f'{arm}_{view}_resume.pt'
            best_file = out / f'{arm}_{view}_best.pt'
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
            tic = time.perf_counter()
            for step in progress(range(start, cfg['steps']), desc=f'{arm}/{view}',
                                 miniters=cfg['tqdm_miniters']):
                model.train()
                x, fps = batch(frame, indices, train_keys, pool, rcfg, cfg, rng, view, conditioned)
                if x is None:
                    raise RuntimeError('empty slate batch; inspect mass/adduct/positive coverage')
                logits = model(torch.from_numpy(x).to(device))
                score = fr.centred_dot(logits, torch.from_numpy(fps).to(device))
                loss = torch.nn.functional.cross_entropy(score, torch.zeros(len(x), dtype=torch.long, device=device))
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite training loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if step + 1 == start + cfg['timing_steps']:
                    elapsed = time.perf_counter()-tic
                    print(f'\n{arm}/{view}: {elapsed/cfg["timing_steps"]:.3f}s/step; '
                          f'four-model projection {4*cfg["steps"]*elapsed/cfg["timing_steps"]/3600:.2f}h')
                if (step+1) % cfg['validate_every'] == 0 or step+1 == cfg['steps']:
                    model.eval()
                    # Single-view selection: duplicate this view in the two-view wrapper.
                    # Both arms follow the exact same selection rule.
                    results = evaluate({v: model for v in ('single', 'merged')}, frame, indices,
                                       cal_keys, honest, rcfg, cfg, conditioned, device)
                    value = float(results.rr.mean())
                    if value > best:
                        best = value
                        save_torch({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_file)
                    state = dict(step=step+1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 best=best, numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None)
                    save_torch(state, checkpoint)
                    n72.atomic_json(dict(step=step+1, best=best, calibration=value,
                                          mean_recent_loss=float(np.mean(losses[-cfg['validate_every']:]))),
                                     out / f'{arm}_{view}_progress.json')
                    print(f'\n{arm}/{view} step {step+1}: cal MRR {value:.4f}, best {best:.4f}; checkpoint {checkpoint}')
    return manifest, honest


def report(frame, pool, rcfg, cfg, out, device, progress=lambda x: x):
    import torch
    manifest = __import__('json').loads((out / 'split_manifest.json').read_text())
    indices = index_groups(frame)
    rows = []
    for arm, conditioned in [('control', False), ('metadata', True)]:
        models = {}
        for view in ('single', 'merged'):
            model = fr.torch_model(manifest['input_features'], rcfg['fp_bits'], cfg['hidden'], cfg['dropout'])
            model.load_state_dict(torch.load(out / f'{arm}_{view}_best.pt', map_location='cpu', weights_only=True))
            models[view] = model.to(device).eval()
        result = evaluate(models, frame, indices, progress(manifest['report_keys']),
                          pool, rcfg, cfg, conditioned, device)
        result['arm'] = arm
        rows.append(result)
    result = pd.concat(rows, ignore_index=True)
    n72.save_frame(result, out / 'np_report.parquet')
    wide = result.pivot(index='canonical_key', columns='arm', values='rr')
    paired = n72.interval(wide.metadata, wide.control, cfg['seed'], cfg['bootstrap_draws'])
    supported = (cfg['tier'] != 'Good' and paired['n'] >= cfg['decision_min_np'] and
                 paired['ci95'][0] > cfg['gain_bar'])
    return dict(verdict='SUPPORTED_FOR_EXPANSION' if supported else 'INCONCLUSIVE',
                np_n=len(wide), C1=None, C2_external_only={a: float(wide[a].mean()) for a in wide},
                C3=None, all='not blended: this is a retrieval pilot', paired=paired,
                scope='No NP supervised training/calibration identities. One training seed, cross-library checkpoint '
                      'selection. Fresh control is NOT the production ranker. No precision-peak encoder, '
                      'peak-graph model, generation claim, publication or deployment in this notebook.')
