"""Offline production loading, independent GPU workers and metric-key reconciliation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
import os
import shutil
import stat
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd

from . import sprint_io as sio, sprint_train as st
from .metric import smiles_to_inchikey14

REVISION = 1


def validate_package(folder):
    """Check the actual publication payload before starting the expensive baseline."""
    import pyarrow.parquet as pq
    folder = Path(folder)
    manifest = sio.read_json(folder / 'package.json')
    selection = sio.read_json(folder / 'selection.json')
    names = selection['selected_models']
    if not names or len(set(names)) != len(names):
        raise ValueError('Empty or duplicate selected models')
    if set(names) != set(manifest['models']) or manifest['rdkit'] != '2026.03.3':
        raise ValueError('Package selection or RDKit contract differs')
    weights = selection['weights']
    if any(not np.isfinite(weights[n]) or weights[n] <= 0 for n in names):
        raise ValueError('Selected models require positive finite weights')
    if not np.isclose(sum(weights[n] for n in names), 1.):
        raise ValueError('Selected weights must sum to one')
    kinds = sio.read_json(folder / 'model_types.json')
    for name in names:
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError('Invalid model directory name')
        if kinds.get(name) != 'neural':
            raise ValueError('079 v2 expects the selected neural production package')
        model = folder / name
        config = sio.read_json(model / 'config.json')
        result = sio.read_json(model / 'result.json')
        scope = sio.read_json(model / 'training_scope.json')
        if not scope.get('production_refit') or not result.get('production_refit'):
            raise ValueError(f'{name} is not a production refit')
        if result['completed_steps'] != config['refit_steps'] or config['refit_steps'] < 1:
            raise ValueError(f'{name} has an incomplete refit')
        if not (model / 'production.pt').is_file():
            raise FileNotFoundError(model / 'production.pt')
    rows = pq.ParquetFile(folder / 'pool' / 'pool.parquet').metadata.num_rows
    packed = np.load(folder / 'pool' / 'fingerprints.npy', mmap_mode='r')
    if packed.shape != (rows, 256) or packed.dtype != np.uint8:
        raise ValueError('Published pool and fingerprints do not align')
    return dict(models=names, weights={n: weights[n] for n in names}, pool_rows=rows)


def prepare_package(input_root, work, dataset='casmi26-transformer-winner'):
    """Accept extracted Kaggle folders or dataset_create_new(dir_mode='zip') archives."""
    roots = sorted(p for p in Path(input_root).rglob(dataset) if p.is_dir())
    if len(roots) != 1:
        raise ValueError(f'Attach exactly one {dataset} dataset; found {roots}')
    source = roots[0]
    manifests = list(source.rglob('package.json'))
    if len(manifests) == 1:
        try:
            validate_package(manifests[0].parent)
            return manifests[0].parent
        except FileNotFoundError:
            pass  # Kaggle may retain model/pool directories as individual ZIPs.
    elif len(manifests) > 1:
        raise ValueError('Multiple production packages attached')
    archives = sorted(source.rglob('*.zip'))
    if not archives:
        raise FileNotFoundError('Incomplete production package; no archived folders found')
    Path(work).mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix='exp079_package_', dir=work))
    needed = sum(p.stat().st_size for p in source.rglob('*') if p.is_file() and p.suffix != '.zip')
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            needed += sum(i.file_size for i in z.infolist())
    if needed > shutil.disk_usage(target).free:
        raise OSError('Insufficient disk space to unpack production package')
    for p in source.rglob('*'):
        if p.is_file() and p.suffix != '.zip':
            dest = target / p.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            members = z.infolist()
            parts = [PurePosixPath(i.filename) for i in members]
            if any(p.is_absolute() or '..' in p.parts or '\\' in str(p) or ':' in str(p)
                   for p in parts):
                raise ValueError('Unsafe path in published ZIP')
            if any(stat.S_ISLNK(i.external_attr >> 16) for i in members):
                raise ValueError('Symlinks are not supported in published ZIPs')
            parent = target / archive.parent.relative_to(source)
            rooted = any(p.parts and p.parts[0] == archive.stem for p in parts)
            whole_package = any(p.name == 'package.json' for p in parts)
            dest = parent if rooted or whole_package else parent / archive.stem
            for info, relative in zip(members, parts):
                output = dest.joinpath(*relative.parts)
                if info.is_dir():
                    output.mkdir(parents=True, exist_ok=True)
                    continue
                output.parent.mkdir(parents=True, exist_ok=True)
                temp = output.with_name(output.name + '.tmp')
                with z.open(info) as src, temp.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(temp, output)
    manifests = list(target.rglob('package.json'))
    if len(manifests) != 1:
        raise ValueError('Unpacked dataset must contain exactly one package.json')
    validate_package(manifests[0].parent)
    return manifests[0].parent


def devices(cfg):
    import torch
    requested = cfg.get('gpu_devices')
    if requested is None:
        return ['cuda:0'] if torch.cuda.is_available() else ['cpu']
    if not requested or len(set(requested)) != len(requested):
        raise ValueError('Choose distinct GPU indices')
    if any(not isinstance(i, int) or i < 0 or i >= torch.cuda.device_count() for i in requested):
        raise RuntimeError(f'Requested GPUs {requested}; available count {torch.cuda.device_count()}')
    return [f'cuda:{i}' for i in requested]


def dispatch(names, workers, run):
    """One serial model queue per device, stable final ordering regardless of completion order."""
    shards = [names[i::len(workers)] for i in range(len(workers))]

    def execute(device, assigned):
        return {name: run(name, device) for name in assigned}

    if len(workers) == 1:
        return execute(workers[0], names)
    result = {}
    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        futures = [executor.submit(execute, device, shard)
                   for device, shard in zip(workers, shards) if shard]
        for future in futures:
            result.update(future.result())
    return {name: result[name] for name in names}


def score_neural(package, names, pool, test, cfg, cache_type, out):
    """Keep model math and batch shapes; share CPU query features, parallelize independent models."""
    import torch
    torch.set_float32_matmul_precision('highest')
    package = Path(package)
    workers = devices(cfg)
    configurations = {n: sio.read_json(package / n / 'config.json') for n in names}
    caches = {}
    for c in configurations.values():
        key = (c['max_peaks'], c['min_peaks'])
        if key not in caches:
            cache = cache_type(test, c)
            rows = []
            for mid, ids in cache.groups.items():
                masses = cache.spec.loc[ids, 'neutral_mass'].dropna()
                rows.append(dict(molecule_id=mid, neutral_mass=float(masses.median())
                                 if len(masses) else float('nan'), role='hidden'))
            caches[key] = (cache, pd.DataFrame(rows, columns=['molecule_id', 'neutral_mass', 'role']))

    def run(name, device):
        started = time.monotonic()
        context = torch.cuda.device(device) if device.startswith('cuda:') else nullcontext()
        with context:
            print(f'Production scorer {name} starting on {device}', flush=True)
            model, c = st.load_model(package / name, device=device, production=True)
            cache, queries = caches[(c['max_peaks'], c['min_peaks'])]
            c = dict(c, evaluation_cache_gib=cfg.get('evaluation_cache_gib', .5))
            scores = st.score_model(model, cache, pool, queries, c, device=device)
            del model
            if device.startswith('cuda:'):
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
        record = dict(model=name, device=device, seconds=time.monotonic()-started,
                      candidate_rows=len(scores), molecules=scores.molecule_id.nunique())
        sio.write_json(Path(out) / 'model_runtime' / f'{name}.json', record)
        print('Production scorer complete:', record, flush=True)
        return scores

    return dispatch(names, workers, run) if names else {}


def reconcile(tables, out):
    """Official keys of emitted SMILES; preserve model features and never rewrite hidden labels."""
    from tqdm.auto import tqdm
    if not tables:
        return tables
    unique = pd.concat([f.smiles for f in tables.values()], ignore_index=True).drop_duplicates()
    mapping = {s: smiles_to_inchikey14(s) for s in tqdm(unique, desc='Official prediction identities')}
    if any(k is None for k in mapping.values()):
        raise ValueError('An emitted candidate SMILES is invalid under the official metric')
    result = {}; records = {}
    for name, frame in tables.items():
        frame = frame.copy()
        keys = frame.smiles.map(mapping)
        changed = int(keys.ne(frame.candidate_key).sum())
        frame['candidate_key'] = keys
        before = len(frame)
        frame = frame.sort_values(['molecule_id', 'score', 'candidate_key'],
                                  ascending=[True, False, True], kind='stable')
        frame = frame.drop_duplicates(['molecule_id', 'candidate_key']).reset_index(drop=True)
        from .sprint_fusion import check_scores
        check_scores(frame)
        result[name] = frame
        records[name] = dict(changed_key_rows=changed, collapsed_rows=before-len(frame))
    sio.write_json(Path(out) / 'metric_reconciliation.json', records)
    return result
