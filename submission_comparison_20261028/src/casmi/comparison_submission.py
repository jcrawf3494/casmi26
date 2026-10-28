"""Offline deployment of the frozen 046-final / 050 research arm; no training."""
from pathlib import Path
import datetime as dt
import json
import time
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from . import inverse_model as im, forward_model as fm, forward_finish as ff, layer_a
from . import submission
from .deployment_fragments import DeploymentBank
from .metric import smiles_to_inchikey14


def unique_file(root, name):
    found = sorted(Path(root).rglob(name))
    if len(found) != 1:
        raise ValueError(f'Attach exactly one {name}; found {len(found)}: {found[:5]}')
    return found[0]


def attached_roots(root):
    """Handle both legacy Kaggle mounts and datasets/owner/slug mounts."""
    result = []
    for child in Path(root).iterdir():
        if child.name in ('datasets', 'competitions'):
            if child.name == 'datasets':
                result.extend(p for owner in child.iterdir() if owner.is_dir() for p in owner.iterdir() if p.is_dir())
            else:
                result.extend(p for p in child.iterdir() if p.is_dir())
        elif child.is_dir():
            result.append(child)
    return result


def check_inputs(cfg, input_root):
    allowed = set(cfg['own_datasets'])
    mounts = attached_roots(input_root)
    foreign = [p.name for p in mounts if p.name not in allowed and not p.name.lower().startswith('enveda')]
    if foreign:
        raise ValueError('Detach inputs outside this own-assets comparison: ' + ', '.join(foreign))
    if cfg['write_submission']:
        missing = [name for name in cfg['own_datasets'] if not isinstance(cfg['dataset_versions'].get(name), int)
                   or isinstance(cfg['dataset_versions'].get(name), bool) or cfg['dataset_versions'][name] < 1]
        if missing:
            raise ValueError('Record attached version numbers in CONFIG[dataset_versions] before producing submission.csv: ' + ', '.join(missing))
    return [p.name for p in mounts]


def load_context(paths, cfg, stamp, progress):
    import torch
    input_root = Path(cfg['input_root'])
    attached = check_inputs(cfg, input_root)
    package = unique_file(input_root, 'comparison_meta.json').parent
    meta = ff.read_json(package / 'comparison_meta.json')
    if meta['format'] != 'casmi-own-forward-comparison-v1' or meta['rdkit'] != '2026.03.3':
        raise ValueError('Wrong submission package or metric version')
    if meta['external_assets'] != cfg['external_assets'] or meta['policy'] != {'mode': 'independent', 'lead': 1}:
        raise ValueError('Package policy differs from the reviewed comparison')
    if meta['learned_weight'] != .5 or meta['uniform_weight'] != .25 or not meta['export_parity']['passed']:
        raise ValueError('Package must carry the frozen calibration selection and a successful export score check')
    for name, size in meta['files'].items():
        p = package / name
        if not p.resolve().is_relative_to(package.resolve()) or not p.is_file() or p.stat().st_size != size:
            raise ValueError('Incomplete package file: ' + name)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_gpu'] and device != 'cuda':
        raise RuntimeError('Enable a Kaggle GPU for the full inference run')
    model_cfg, forward_cfg = meta['model_config'], meta['forward_config']
    if cfg['library_ppm'] != meta['replay_config']['library_ppm']:
        raise ValueError('Do not silently change the calibrated library window')
    for key in ('fusion_tau', 'fusion_lead_ranker', 'score_std_floor', 'uniform_background_probability'):
        if cfg[key] != meta['replay_config'][key]:
            raise ValueError('Calibrated inference setting mismatch: ' + key)
    pool = pd.read_parquet(package / 'wildcard_pool.parquet')
    if not pool.mass.is_monotonic_increasing or not pool.canonical_key.is_unique or len(pool) != meta['pool_rows']:
        raise ValueError('Pool order/identity contract mismatch')
    valid = np.load(package / 'valid.npy', allow_pickle=False)
    if valid.shape != (len(pool),) or valid.dtype != bool:
        raise ValueError('Pool validity mask mismatch')
    screen, finals, vectors = [], [], []
    for seed in progress(meta['seeds'], desc='Load screening and final models'):
        for stem, destination in [('screen', screen), ('final', finals)]:
            model = im.make_model(model_cfg)
            model.load_state_dict(torch.load(package / f'{stem}_{seed}.pt', map_location='cpu', weights_only=True), strict=True)
            destination.append(model.requires_grad_(False).to(device).eval())
        v = np.load(package / f'vectors_{seed}.npy', mmap_mode='r', allow_pickle=False)
        if v.shape != (len(pool), model_cfg['width']):
            raise ValueError('Screening vectors are not aligned to the exported pool')
        vectors.append(v)
    forward = fm.make_model(forward_cfg)
    forward.load_state_dict(torch.load(package / 'forward.pt', map_location='cpu', weights_only=True), strict=True)
    forward = forward.requires_grad_(False).to(device).eval()
    name = dt.datetime.now(ZoneInfo(cfg['timezone'])).strftime('%Y%m%d-%H%M%S')
    out = Path(paths.CKPTS) / cfg['exp_id'] / cfg['revision'] / name
    out.mkdir(parents=True, exist_ok=False)
    train, test = unique_file(input_root, 'train.parquet'), unique_file(input_root, 'test.parquet')
    keys = unique_file(package, 'canonical_keys.parquet')
    sample = unique_file(input_root, 'sample_submission.csv')
    ff.atomic_json(dict(config=cfg, code_version=stamp, package=str(package), attached=attached,
                        files=[ff.file_record(p) for p in (train, test, sample, keys)]), out / 'run_identity.json')
    return dict(cfg=cfg, model_cfg=model_cfg, forward_cfg=forward_cfg, meta=meta, pool=pool,
                mass=pool.mass.to_numpy(float), valid=valid, at={k: i for i, k in enumerate(pool.canonical_key)},
                screen=screen, finals=finals, vectors=vectors, forward=forward, device=device, out=out,
                train=train, test=test, sample=sample, keys=keys, started=time.perf_counter(),
                bank=DeploymentBank(package / 'saved_fragments.zip', out / 'new_fragments', forward_cfg, cfg['seed']))


def read_queries(ctx):
    import pyarrow.parquet as pq
    required = ['molecule_id', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode']
    names = pq.ParquetFile(ctx['test']).schema_arrow.names
    optional = [k for k in ('collision_energy_ev',) if k in names]
    # Explicit features only: test labels/formulas are never read.
    frame = pd.read_parquet(ctx['test'], columns=required + optional)
    if frame.molecule_id.isna().any():
        raise ValueError('Missing test molecule id')
    sample = pd.read_csv(ctx['sample'])
    if not sample.molecule_id.is_unique or set(frame.molecule_id) != set(sample.molecule_id):
        raise ValueError('Test/sample molecule-id sets disagree')
    queries = {k: list(g.itertuples(index=False)) for k, g in frame.groupby('molecule_id', sort=True)}
    if not queries:
        raise ValueError('Empty test')
    ctx['sample_ids'] = sample.molecule_id.tolist()
    ctx['queries'] = queries
    return queries


def build_library(ctx, progress):
    import pyarrow.parquet as pq
    targets = np.sort(np.asarray([float(r.precursor_mz) for rows in ctx['queries'].values() for r in rows
                                 if np.isfinite(float(r.precursor_mz)) and float(r.precursor_mz) > 0]))
    if not len(targets):
        ctx['library'] = None
        return
    columns = ['normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode', 'ingest_lib',
               'ms2_mzs', 'ms2_normalized_intensities', 'precursor_error_ppm', 'num_peaks']
    pf = pq.ParquetFile(ctx['train'])
    parts = []
    for batch in progress(pf.iter_batches(batch_size=ctx['cfg']['read_batch_rows'], columns=columns),
                          desc='Stream independent 20-ppm library windows'):
        frame = batch.to_pandas()
        mask = ff.near_any(frame.precursor_mz, targets, ctx['cfg']['library_ppm'])
        frame = frame.loc[mask & (pd.to_numeric(frame.num_peaks, errors='coerce').fillna(0) > 0)]
        quality = ctx['model_cfg']['library_quality_ppm']
        if quality is not None:
            ppm = pd.to_numeric(frame.precursor_error_ppm, errors='coerce')
            frame = frame[ppm.isna() | (ppm.abs() <= quality)]
        if len(frame):
            parts.append(frame)
    if not parts:
        ctx['library'] = None
        return
    frame = pd.concat(parts, ignore_index=True)
    keyframe = pd.read_parquet(ctx['keys'], columns=['normalized_smiles', 'canonical_key'])
    keymap = keyframe.drop_duplicates('normalized_smiles').set_index('normalized_smiles').canonical_key.to_dict()
    keymap = layer_a.build_key_map(frame.normalized_smiles, keymap, smiles_to_inchikey14,
                                  progress=lambda xs: progress(xs, desc='Library missing metric keys'))
    ctx['library'] = layer_a.LibraryIndex(frame, keymap, ppm_window=ctx['cfg']['library_ppm'],
        similarity='entropy', curate_top_n=ctx['model_cfg']['library_peaks'],
        frag_tol_da=ctx['model_cfg']['fragment_tolerance'], cand_cap=None, vec_cache_size=ctx['cfg']['library_cache_size'])
    print('Independent library spectra:', len(frame), 'structures:', ctx['library'].n_structures, flush=True)


def library_hits(ctx, rows):
    lib = ctx['library']
    if lib is None:
        return []
    scores = layer_a.fuse_max([lib.match(r.ms2_mzs, r.ms2_normalized_intensities,
        r.ionization_mode, r.adduct, r.precursor_mz, same_adduct=True) for r in rows])
    return [dict(key=k, score=float(scores[k]), smiles=lib.best_smiles[k])
            for k in layer_a.rank_keys(scores, ctx['cfg']['library_candidates'])]


def screen_candidates(ctx, rows, hits):
    import torch
    cfg, mc = ctx['cfg'], ctx['model_cfg']
    tokens = im.spectrum(rows, mc)
    masses = [m for m in (im.query_mass(r, {}) for r in rows) if np.isfinite(m)]
    mass = float(np.median(masses)) if masses else np.nan
    if np.isfinite(mass):
        ppm = ctx['forward_cfg']['candidate_ppm']
        lo = np.searchsorted(ctx['mass'], mass * (1 - ppm * 1e-6), side='left')
        hi = np.searchsorted(ctx['mass'], mass * (1 + ppm * 1e-6), side='right')
        ids = np.arange(lo, hi)
    else:
        ids = np.empty(0, dtype=int)
    ids = ids[ctx['valid'][ids]]
    window = len(ids)
    if len(ids):
        scores = []
        with torch.inference_mode():
            x, mask = im.collate_spectra([tokens], ctx['device'])
            for model, vectors in zip(ctx['screen'], ctx['vectors']):
                _, q = model.encode_spectra(x, mask)
                view = torch.as_tensor(np.asarray(vectors[ids], np.float32), device=ctx['device'])
                scores.append((view @ q[0].float()).cpu().numpy())
        selected = []
        for values in scores + [np.mean(scores, axis=0)]:
            order = sorted(range(len(ids)), key=lambda j: (-float(values[j]), ctx['pool'].iloc[ids[j]].canonical_key))
            selected.extend(ids[order[:ctx['forward_cfg']['screen_per_view']]].tolist())
        allowed = set(ids.tolist())
        ids = list(dict.fromkeys(selected))
    else:
        allowed = set()
        ids = []
    # Match 050: top16 from the 20ppm library, restricted ONLY for neural admission.
    # The independent library list itself is never clipped to this mass window.
    ids += [ctx['at'][h['key']] for h in hits[:ctx['forward_cfg']['library_candidates']]
            if h['key'] in ctx['at'] and ctx['at'][h['key']] in allowed]
    ids = list(dict.fromkeys(ids))
    anchor = mass if np.isfinite(mass) else float(np.median(ctx['mass']))
    position = int(np.searchsorted(ctx['mass'], anchor))
    n = ctx['forward_cfg']['fallback_scan']
    span = np.arange(max(0, position - n), min(len(ctx['pool']), position + n))
    nearest = span[np.argsort(abs(ctx['mass'][span] - anchor), kind='stable')][:n]
    tail = [int(i) for i in nearest if ctx['valid'][i]][:cfg['slots']]
    candidates, graphs = [], []
    for i in ids:
        row = ctx['pool'].iloc[i]
        g = im.graph(row.smiles)
        if g is None or len(g['atoms']) > mc['max_atoms']:
            raise ValueError('Export-valid candidate cannot be reconstructed: ' + row.canonical_key)
        candidates.append(dict(key=row.canonical_key, smiles=row.smiles))
        graphs.append(g)
    if len(tail) < 25:
        raise ValueError('Pool cannot supply 25 valid fallback candidates')
    return tokens, candidates, graphs, tail, dict(window=window, scored=len(candidates), invalid_mass=not bool(masses))


def ordered_smiles(ctx, candidates, scores, hits, tail, weight, channel):
    raw = ff.standardize(scores[:, :len(ctx['finals'])].mean(1), ctx['cfg']['score_std_floor'])
    if weight:
        raw = (1 - weight) * raw + weight * ff.standardize(scores[:, channel], ctx['cfg']['score_std_floor'])
    ranker = [r['key'] for r, s in sorted(zip(candidates, raw), key=lambda p: (-float(p[1]), p[0]['key']))]
    order = ff.fuse_order(ranker, hits, ctx['meta']['policy'], ctx['cfg'])
    mapping = {r['key']: r['smiles'] for r in candidates + hits}
    for i in tail:
        row = ctx['pool'].iloc[i]
        order.append(row.canonical_key)
        mapping.setdefault(row.canonical_key, row.smiles)
    keys = list(dict.fromkeys(order))[:25]
    if len(keys) != 25:
        raise ValueError('A result has fewer than 25 unique metric identities')
    return [mapping[k] for k in keys]


def predict(ctx, progress):
    arms = {'learned': {}, 'inverse_only': {}, 'uniform': {}}
    nseeds = len(ctx['finals'])
    for index, (mid, rows) in enumerate(progress(list(ctx['queries'].items()), desc='Full molecule inference')):
        if time.perf_counter() - ctx['started'] > ctx['cfg']['stop_after_hours'] * 3600:
            raise RuntimeError('Runtime budget reached; partial diagnostics saved, no scored submission written')
        # Match the original 050 first-N spectrum recipe for neural scores, all spectra for library.
        hits = library_hits(ctx, rows)
        tokens, candidates, graphs, tail, diagnostic = screen_candidates(ctx, rows, hits)
        inverse = ff.inverse_scores(ctx, tokens, graphs)
        forward, used = ff.forward_scores(ctx, rows[:ctx['model_cfg']['spectra_eval']], candidates, graphs)
        scores = np.column_stack([inverse, forward])
        if not np.isfinite(scores).all() or scores.shape != (len(candidates), nseeds + 4):
            raise ValueError('Nonfinite/misaligned inference scores')
        for name, weight, channel in [('learned', ctx['meta']['learned_weight'], nseeds),
                                      ('inverse_only', 0., nseeds), ('uniform', ctx['meta']['uniform_weight'], nseeds + 1)]:
            arms[name][mid] = ordered_smiles(ctx, candidates, scores, hits, tail, weight, channel)
        ff.atomic_json(dict(molecule_id=str(mid), **diagnostic, library=hits, candidates=candidates,
                            scores=scores.tolist(), forward_spectra=used,
                            predictions={k: v[mid] for k, v in arms.items()}), ctx['out'] / 'molecules' / f'{index:05d}.json')
        if (index + 1) % ctx['cfg']['timing_every'] == 0:
            hours = (time.perf_counter() - ctx['started']) / 3600
            print(f'{index + 1}/{len(ctx["queries"])} molecules; {hours:.2f}h elapsed; '
                  f'{hours * len(ctx["queries"]) / (index + 1):.2f}h linear total projection', flush=True)
    ctx['predictions'] = arms
    return arms


def finish(ctx, paths):
    files = {}
    for name, predictions in ctx['predictions'].items():
        path = ctx['out'] / f'{name}.csv'
        ordered = {mid: predictions[mid] for mid in ctx['sample_ids']}
        submission.build(ordered, str(path))
        submission.validate(str(path), set(ctx['sample_ids']))
        frame = pd.read_csv(path)
        if not (frame.smiles.str.count(';') == 24).all():
            raise ValueError('All molecules must have exactly 25 predictions')
        files[name] = path
    elapsed = (time.perf_counter() - ctx['started']) / 3600
    if elapsed >= ctx['cfg']['stop_after_hours']:
        raise RuntimeError('Validation exceeded budget; no scored filename emitted')
    output = Path(paths.WORK) / ('submission.csv' if ctx['cfg']['write_submission'] else 'comparison_draft.csv')
    output.write_bytes(files['learned'].read_bytes())
    diagnostics = dict(hours=elapsed, molecule_count=len(ctx['queries']),
        selected='learned', output=str(output), score=None, predicted_lb=ctx['cfg']['predicted_lb'],
        saved_fragment_keys=len(ctx['bank'].saved_keys), new_fragment_keys=len(ctx['bank'].new_keys),
        deployment_extension='Uncached fragments use fixed-seed ring pair ordering; cached 050 vocabularies unchanged.',
        dataset_versions=ctx['cfg']['dataset_versions'], verification_scope='Full visible test offline run; hidden runtime unmeasured.')
    ff.atomic_json(diagnostics, ctx['out'] / 'submission_manifest.json')
    ctx['bank'].archive.close()
    (ctx['out'] / 'results.md').write_text('# exp_053 comparison inference\n\nAuthor: J\n\n' +
        json.dumps(diagnostics, indent=2) + '\n\nNo hidden score is available. Attach this executed notebook to the review.\n', encoding='utf8')
    print('Validated output:', output, '\nControls/diagnostics:', ctx['out'], '\nElapsed hours:', round(elapsed, 3))
    print('Save a Kaggle version with outputs to preserve the executed notebook; submit only the learned output for this comparison.')
    return diagnostics
