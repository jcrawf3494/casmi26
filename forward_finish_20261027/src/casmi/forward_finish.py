"""Read-only 050/046 weights; matched replay, plain-path caches, no training."""
from __future__ import annotations
from bisect import bisect_left
import datetime as dt
import json
import os
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from . import inverse_model as im, forward_model as fm, layer_a
from .metric import smiles_to_inchikey14


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def inside(root, relative):
    target = (Path(root) / relative).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError('Path must remain inside the checkpoint directory')
    return target


def file_record(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def open_context(paths, cfg, stamp, device, progress):
    import torch
    source = inside(paths.CKPTS, cfg['source_relative'])
    parent = inside(paths.CKPTS, cfg['parent_relative'])
    source_identity = read_json(source / 'run_identity.json')
    if source_identity['config']['exp_id'] != 'exp_050' or source_identity['code_stamp'] != cfg['expected_source_version']:
        raise ValueError('This replay expects the reviewed original 050 architecture')
    forward_cfg = source_identity['config']
    model_cfg = read_json(parent / 'casmi26-wildcard-sudoku/wildcard_meta.json')['config']
    if forward_cfg['parent_relative'] != cfg['parent_relative'] or cfg['final_seeds'] != model_cfg['training_seeds']:
        raise ValueError('Use the recorded original 046 parent and its complete final-seed ensemble')
    if forward_cfg.get('external_assets') != cfg['external_assets'] or not forward_cfg.get('external_data'):
        raise ValueError('Source external-asset policy differs from the declared replay inputs')
    if not 0. <= cfg['uniform_background_probability'] <= 1. or 0. not in cfg['mixture_grid']:
        raise ValueError('Uniform background must be a probability and zero evidence must remain selectable')
    manifest = read_json(source / 'split_manifest.json')
    if manifest != read_json(parent / 'split_manifest.json'):
        raise ValueError('050 and original 046 split manifests disagree')
    populations = [set(manifest[k]) for k in ('train_keys', 'calibration_keys', 'report_keys')]
    if any(populations[i] & populations[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Training/calibration/report identities overlap')
    inputs = [paths.TRAIN_PARQUET, Path(paths.CKPTS) / 'exp_004/canonical_keys.parquet',
              source / 'run_identity.json', source / 'split_manifest.json', source / 'forward_metrics.json',
              source / 'forward_training/best.pt', source / 'forward_training/resume.pt',
              source / 'forward_training/training_summary.json',
              parent / 'casmi26-wildcard-sudoku/wildcard_meta.json']
    inputs += [parent / f'seed_{seed}/resume.pt' for seed in cfg['final_seeds']]
    missing = [str(p) for p in inputs if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError('Keep the existing completed run folders; missing:\n' + '\n'.join(missing))
    if not (source / 'forward_fragments').is_dir():
        raise FileNotFoundError('Keep the completed 050 forward_fragments directory')
    summary = read_json(source / 'forward_training/training_summary.json')
    if not summary.get('excludes_all_np_report_identities') or not summary.get('history'):
        raise ValueError('Need the completed own-model training summary')
    if summary['history'][-1]['step'] != forward_cfg['forward_steps']:
        raise ValueError('The source forward training was not completed')
    identity = dict(config=cfg, code_version=stamp, inputs=[file_record(p) for p in inputs])
    revision = Path(paths.CKPTS) / cfg['exp_id'] / cfg['revision']
    revision.mkdir(parents=True, exist_ok=True)
    out = None
    for candidate in sorted(revision.iterdir(), reverse=True):
        marker = candidate / 'run_identity.json'
        if candidate.is_dir() and marker.is_file() and read_json(marker) == identity:
            out = candidate
            break
    if out is None:
        name = dt.datetime.now(ZoneInfo(cfg['timezone'])).strftime('%Y%m%d-%H%M')
        out = revision / name
        if out.exists():
            raise ValueError('A different replay started in this minute; rerun setup after the minute changes')
        out.mkdir()
        atomic_json(identity, out / 'run_identity.json')
    backup = out / 'preserved_forward_training'
    backup.mkdir(exist_ok=True)
    for name in progress(['best.pt', 'resume.pt', 'training_summary.json'], desc='Preserve completed forward checkpoints'):
        original = source / 'forward_training' / name
        target = backup / name
        if not target.exists():
            temporary = target.with_name(name + '.partial')
            shutil.copy2(original, temporary)
            os.replace(temporary, target)
        if target.stat().st_size != original.stat().st_size:
            raise ValueError('Incomplete preservation copy: ' + str(target))
    forward = fm.make_model(forward_cfg)
    forward.load_state_dict(torch.load(backup / 'best.pt', map_location='cpu', weights_only=True), strict=True)
    forward = forward.requires_grad_(False).to(device).eval()
    finals = []
    for seed in progress(cfg['final_seeds'], desc='Load existing final inverse weights'):
        checkpoint = torch.load(parent / f'seed_{seed}/resume.pt', map_location='cpu', weights_only=False)
        if checkpoint['step'] != model_cfg['steps']:
            raise ValueError('Original final inverse checkpoint is incomplete')
        model = im.make_model(model_cfg)
        model.load_state_dict(checkpoint['model'], strict=True)
        finals.append(model.requires_grad_(False).to(device).eval())
        del checkpoint
    atomic_json(dict(paths=identity['inputs'], preserved_forward=str(backup), original_files_modified=False), out / 'input_paths.json')
    print('Forward checkpoints preserved at:', backup, flush=True)
    print('Replay output:', out, flush=True)
    return dict(paths=paths, cfg=cfg, stamp=stamp, device=device, source=source, parent=parent,
                forward_cfg=forward_cfg, model_cfg=model_cfg, manifest=manifest, out=out,
                forward=forward, finals=finals, bank=fm.FragmentBank(source / 'forward_fragments', forward_cfg))


def iter_frame(ctx, progress, description):
    import pyarrow.parquet as pq
    columns = ['normalized_smiles', 'precursor_mz', 'adduct', 'ingest_lib', 'ms2_mzs',
               'ms2_normalized_intensities', 'num_peaks', 'collision_energy_ev', 'ionization_mode', 'precursor_error_ppm']
    parquet = pq.ParquetFile(ctx['paths'].TRAIN_PARQUET)
    offset = 0
    batches = parquet.iter_batches(batch_size=ctx['cfg']['read_batch_rows'], columns=columns)
    for batch in progress(batches, desc=description):
        frame = batch.to_pandas()
        frame['row_id'] = np.arange(offset, offset + len(frame), dtype=np.int64)
        offset += len(frame)
        frame['canonical_key'] = frame.normalized_smiles.map(ctx['key_map'])
        frame = frame[frame.canonical_key.notna() & (pd.to_numeric(frame.num_peaks, errors='coerce').fillna(0) > 0)]
        yield frame


def peak_arrays(row):
    """Direct exact-array duplicate comparison, with no stored content identifier."""
    mz = np.asarray(row.ms2_mzs, '<f8')
    intensity = np.asarray(row.ms2_normalized_intensities, '<f8')
    if mz.shape != intensity.shape:
        raise ValueError('Unaligned peak arrays')
    order = np.lexsort((intensity, mz))
    return mz[order].tobytes() + intensity[order].tobytes()


def clean_c1_split(group, model_cfg):
    unique, seen = [], []
    for row in group.sort_values('row_id').itertuples(index=False):
        arrays = peak_arrays(row)
        if arrays not in seen:
            unique.append(row)
            seen.append(arrays)
    if len(unique) < 2:
        return [], []
    def good(row):
        ppm = pd.to_numeric(getattr(row, 'precursor_error_ppm', None), errors='coerce')
        return model_cfg['library_quality_ppm'] is None or pd.isna(ppm) or abs(ppm) <= model_cfg['library_quality_ppm']
    reference = next((row for row in unique if good(row)), None)
    if reference is None:
        return [], []
    others = [row for row in unique if row.row_id != reference.row_id]
    return others[::2][:model_cfg['spectra_eval']], [reference] + others[1::2]


def load_cases(ctx, progress):
    keys = pd.read_parquet(Path(ctx['paths'].CKPTS) / 'exp_004/canonical_keys.parquet',
                           columns=['normalized_smiles', 'canonical_key']).drop_duplicates('normalized_smiles')
    ctx['key_map'] = keys.set_index('normalized_smiles').canonical_key
    wanted = set(ctx['manifest']['calibration_keys']) | set(ctx['manifest']['report_keys'])
    pieces = []
    for frame in iter_frame(ctx, progress, 'Read held-out query spectra'):
        part = frame[frame.canonical_key.isin(wanted)]
        if len(part):
            pieces.append(part)
    frame = pd.concat(pieces, ignore_index=True)
    groups = {k: g for k, g in frame.groupby('canonical_key', sort=True)}
    if set(groups) != wanted:
        raise ValueError('Recorded query identities are missing from the input parquet')
    result, references = {}, {}
    for label, field in [('calibration', 'calibration_keys'), ('np_report', 'report_keys')]:
        result[label], references[label] = {}, []
        for proxy in ('C1', 'C2', 'C3'):
            base = ctx['source'] / label / proxy
            files = sorted((base / 'unary').glob('*.json'))
            summary = read_json(base / 'summary.json')
            if len(files) != summary['queries'] or (proxy != 'C1' and {p.stem for p in files} != set(ctx['manifest'][field])):
                raise ValueError('Incomplete original candidate cohort: ' + label + '/' + proxy)
            case = result[label][proxy] = {}
            for path in progress(files, desc=label + '/' + proxy + ' original candidates'):
                key = path.stem
                group = groups[key]
                preferred = group[group.ingest_lib == ctx['model_cfg']['np_library']]
                if len(preferred):
                    group = preferred
                if proxy == 'C1':
                    query, refs = clean_c1_split(group, ctx['model_cfg'])
                    if not query:
                        continue
                    references[label].extend(refs)
                else:
                    query = list(group.head(ctx['model_cfg']['spectra_eval']).itertuples(index=False))
                node = read_json(path)
                if any(r.get('generated') for r in node['states']) or len({r['key'] for r in node['states']}) != len(node['states']):
                    raise ValueError('Expected unique database-only candidates')
                generated = base / 'generation' / path.name
                if generated.exists() and read_json(generated)['rows']:
                    raise ValueError('This replay must not add generated candidates')
                if smiles_to_inchikey14(query[0].normalized_smiles) != key:
                    raise ValueError('Pinned metric identity disagrees with the saved split')
                case[key] = dict(node=node, queries=query, source=file_record(path),
                                 query_rows=[int(r.row_id) for r in query], library=[])
        for proxy, case in result[label].items():
            if len(case) < ctx['cfg']['minimum_queries']:
                raise ValueError('Too few retained query identities: ' + label + '/' + proxy)
        atomic_json(dict(counts={p: len(c) for p, c in result[label].items()},
                         c1_split='Row-order exact-array unique spectra; quality-valid reference first, alternate remaining rows. New matched cost control, not legacy digest-order replication.'),
                    ctx['out'] / label / 'query_contract.json')
    ctx['c1_references'] = references
    return result


def near_any(values, targets, ppm):
    values, targets = np.asarray(values, float), np.asarray(targets, float)
    at = np.searchsorted(targets, values)
    mask = np.zeros(len(values), bool)
    for positions in (at, at - 1):
        safe = np.clip(positions, 0, len(targets) - 1)
        mask |= (positions >= 0) & (positions < len(targets)) & (np.abs(values - targets[safe]) <= targets[safe] * ppm * 1e-6)
    return mask & np.isfinite(values)


def enrich_libraries(ctx, cohorts, progress):
    targets = sorted({float(r.precursor_mz) for cases in cohorts.values() for case in cases.values()
                      for value in case.values() for r in value['queries'] if np.isfinite(r.precursor_mz) and r.precursor_mz > 0})
    if not targets:
        raise ValueError('No valid query precursor masses')
    pieces = []
    for frame in iter_frame(ctx, progress, 'Read relevant 20-ppm library windows'):
        part = frame.loc[near_any(frame.precursor_mz, targets, ctx['cfg']['library_ppm'])]
        if len(part):
            pieces.append(part)
    references = pd.concat(pieces, ignore_index=True)
    for label, cases in cohorts.items():
        field = 'calibration_keys' if label == 'calibration' else 'report_keys'
        heldout = set(ctx['manifest'][field])
        for proxy in ('C2', 'C1'):
            case = cases[proxy]
            pending = []
            for key, value in case.items():
                path = ctx['out'] / 'independent_library' / label / proxy / (key + '.json')
                if path.exists():
                    saved = read_json(path)
                    if saved['query_rows'] != value['query_rows']:
                        raise ValueError('Library cache belongs to different query rows')
                    value['library'] = saved['hits']
                else:
                    pending.append(key)
            if pending:
                base = references[~references.canonical_key.isin(heldout)].copy()
                if proxy == 'C1':
                    refs = pd.DataFrame([r._asdict() for r in ctx['c1_references'][label]])
                    base = pd.concat([base, refs], ignore_index=True)
                exact_queries = sorted(peak_arrays(r) for value in case.values() for r in value['queries'])
                keep = []
                for row in progress(base.itertuples(index=False), desc=label + '/' + proxy + ' direct duplicate guard'):
                    value = peak_arrays(row)
                    at = bisect_left(exact_queries, value)
                    keep.append(at == len(exact_queries) or exact_queries[at] != value)
                base = base.loc[keep]
                if ctx['model_cfg']['library_quality_ppm'] is not None:
                    ppm = pd.to_numeric(base.precursor_error_ppm, errors='coerce')
                    base = base[ppm.isna() | (abs(ppm) <= ctx['model_cfg']['library_quality_ppm'])]
                mapping = base.drop_duplicates('normalized_smiles').set_index('normalized_smiles').canonical_key.to_dict()
                index = layer_a.LibraryIndex(base, mapping, ppm_window=ctx['cfg']['library_ppm'],
                    similarity='entropy', curate_top_n=ctx['model_cfg']['library_peaks'],
                    frag_tol_da=ctx['model_cfg']['fragment_tolerance'], cand_cap=None)
                for key in progress(pending, desc=label + '/' + proxy + ' independent library'):
                    value = case[key]
                    if proxy == 'C1' and key not in index.best_smiles:
                        value['missing_reference'] = True
                        continue
                    scores = layer_a.fuse_max([index.match(r.ms2_mzs, r.ms2_normalized_intensities,
                        r.ionization_mode, r.adduct, r.precursor_mz, same_adduct=True) for r in value['queries']])
                    hits = [dict(key=k, score=float(scores[k]), smiles=index.best_smiles[k])
                            for k in layer_a.rank_keys(scores, ctx['cfg']['library_candidates'])]
                    value['library'] = hits
                    atomic_json(dict(query_rows=value['query_rows'], hits=hits),
                        ctx['out'] / 'independent_library' / label / proxy / (key + '.json'))
                del index
            if proxy == 'C1':
                removed = [k for k, v in case.items() if v.get('missing_reference')]
                for k in removed:
                    del case[k]
                atomic_json(dict(retained=len(case), removed=removed), ctx['out'] / label / 'c1_reference_audit.json')
            else:
                for key, value in case.items():
                    if any(r['key'] in heldout for r in value['library']):
                        raise ValueError('Held-out identity leaked into C2 spectral references')
                    cohorts[label]['C3'][key]['library'] = value['library']
        audit_c3(cases)
        if any(len(case) < ctx['cfg']['minimum_queries'] for case in cases.values()):
            raise ValueError('Too few queries remain after independent-library reference curation')
        print(label, 'corrected library ready; query counts:', {p: len(c) for p, c in cases.items()}, flush=True)
    return cohorts


def audit_c3(cases):
    for key, value in cases['C3'].items():
        allowed = [r['key'] for r in value['node']['states'] + value['node']['tail'] + value['library']]
        if key in allowed:
            raise ValueError('Deleted-C3 unexpectedly has answer access')


def inverse_scores(ctx, tokens, graphs):
    import torch
    if not graphs:
        return np.empty((0, len(ctx['finals'])), np.float32)
    output = np.empty((len(graphs), len(ctx['finals'])), np.float32)
    with torch.inference_mode():
        peaks, mask = im.collate_spectra([tokens], ctx['device'])
        encoded = [m.encode_spectra(peaks, mask) for m in ctx['finals']]
        for start in range(0, len(graphs), ctx['cfg']['inverse_batch']):
            stop = min(start + ctx['cfg']['inverse_batch'], len(graphs))
            batch = im.collate_graphs(graphs[start:stop], ctx['device'])
            for j, (model, (peaks, query)) in enumerate(zip(ctx['finals'], encoded)):
                graph, atoms, atom_mask = model.encode_graphs(batch)
                n = stop - start
                aligned, _ = model.cross(atoms, peaks.expand(n, -1, -1), peaks.expand(n, -1, -1),
                                         key_padding_mask=mask.expand(n, -1), need_weights=False)
                weights = (~atom_mask).to(aligned.dtype)
                aligned = (aligned * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1.)
                q = query.expand(n, -1)
                cross = model.readout(torch.cat([q, graph, aligned, q * graph, abs(q - graph)], dim=-1)).flatten()
                dual = (q * graph).sum(-1) / ctx['model_cfg']['contrastive_temperature']
                output[start:stop, j] = (cross + ctx['model_cfg']['dual_score_weight'] * dual).cpu().numpy()
    return output


def probability_controls(learned, batch, cfg):
    import torch
    bg_index = batch['background_index'][:, None]
    is_bg = torch.arange(learned.shape[1], device=learned.device)[None] == bg_index
    foreground = (~batch['mask']) & (~is_bg)
    count = foreground.sum(1, keepdim=True).clamp_min(1)
    fixed_bg = torch.full((len(learned), 1), cfg['uniform_background_probability'], device=learned.device)
    learned_bg = learned.gather(1, bg_index)
    variants = []
    for bg in (fixed_bg, learned_bg):
        value = foreground.to(learned.dtype) * (1. - bg) / count
        value.scatter_(1, bg_index, bg)
        variants.append(value)
    return variants


def forward_scores(ctx, queries, rows, graphs):
    import torch
    totals = np.zeros((len(rows), 4), np.float64)
    used = 0
    for query in queries:
        if str(query.adduct) not in im.ADDUCT_SHIFTS or fm.observations(query, ctx['forward_cfg']) is None:
            continue
        values = []
        for start in range(0, len(rows), ctx['cfg']['forward_batch']):
            stop = min(start + ctx['cfg']['forward_batch'], len(rows))
            examples = [(graphs[i], rows[i]['smiles'], query) for i in range(start, stop)]
            batch = fm.collate(examples, ctx['bank'], ctx['forward_cfg'], ctx['device'])
            with torch.inference_mode():
                learned = ctx['forward'](batch['graphs'], batch['features'], batch['metadata'], batch['mask'])
                plain, matched = probability_controls(learned, batch, ctx['cfg'])
                learned_score, coverage, _ = fm.likelihood(learned, batch, ctx['forward_cfg'])
                plain_score, _, _ = fm.likelihood(plain, batch, ctx['forward_cfg'])
                matched_score, _, _ = fm.likelihood(matched, batch, ctx['forward_cfg'])
                values.append(torch.stack([learned_score, plain_score, matched_score, coverage], 1).cpu().numpy())
        if rows:
            totals += np.concatenate(values)
        used += 1
    if used:
        totals /= used
    return totals.astype(np.float32), used


def score_cohort(ctx, cases, label, progress):
    columns = [f'final_{s}' for s in ctx['cfg']['final_seeds']] + ['learned', 'uniform', 'uniform_bgmatched', 'coverage']
    for proxy, case in cases.items():
        for key in progress(sorted(case), desc=label + '/' + proxy + ' scoring only'):
            value = case[key]
            rows = value['node']['states']
            keys = [r['key'] for r in rows]
            path = ctx['out'] / 'scores' / label / proxy / (key + '.json')
            if path.exists():
                saved = read_json(path)
                if (saved['keys'] != keys or saved['query_rows'] != value['query_rows']
                        or saved['source'] != value['source'] or saved['columns'] != columns):
                    raise ValueError('Saved score cache belongs to different candidates/query rows')
                matrix = np.asarray(saved['scores'], np.float32).reshape(len(rows), len(columns))
            else:
                graphs = [im.graph(r['smiles']) for r in rows]
                if any(g is None for g in graphs):
                    raise ValueError('Invalid graph survived the original candidate list')
                inverse = inverse_scores(ctx, im.spectrum(value['queries'], ctx['model_cfg']), graphs)
                forward, used = forward_scores(ctx, value['queries'], rows, graphs)
                matrix = np.column_stack([inverse, forward])
                atomic_json(dict(keys=keys, query_rows=value['query_rows'], source=value['source'],
                    columns=columns, scores=matrix.tolist(), forward_spectra_used=used), path)
            if matrix.shape != (len(rows), len(columns)) or not np.isfinite(matrix).all():
                raise ValueError('Scoring output has invalid shape/nonfinite values')
            value['scores'] = matrix
    return cases


def standardize(values, floor):
    values = np.asarray(values, float)
    return (values - values.mean()) / max(float(values.std()), floor) if len(values) else values


def fuse_order(ranker, hits, policy, cfg):
    hits = sorted(hits, key=lambda r: (-r['score'], r['key']))
    library = list(dict.fromkeys(r['key'] for r in hits if r['score'] > 0.))
    confidence = max((r['score'] for r in hits if r['key'] in library), default=0.)
    if policy['mode'] == 'ranker':
        return ranker
    if confidence >= cfg['fusion_tau']:
        head, first, second = library[:policy['lead']], ranker, library
    else:
        head, first, second = ranker[:cfg['fusion_lead_ranker']], library, ranker
    tail = [x for pair in zip(first, second) for x in pair]
    longer = first if len(first) > len(second) else second
    return head + tail + longer[min(len(first), len(second)):]


def evaluate(ctx, cases, family, weight, policy):
    nseeds = len(ctx['cfg']['final_seeds'])
    channels = {'learned': nseeds, 'uniform': nseeds + 1, 'uniform_bgmatched': nseeds + 2, 'coverage': nseeds + 3}
    records, predictions = [], {}
    for proxy, case in cases.items():
        predictions[proxy] = {}
        for key, value in case.items():
            rows, matrix = value['node']['states'], value['scores']
            raw = matrix[:, :nseeds].mean(1) if rows else np.empty(0)
            score = standardize(raw, ctx['cfg']['score_std_floor'])
            if weight:
                score = (1. - weight) * score + weight * standardize(matrix[:, channels[family]], ctx['cfg']['score_std_floor'])
            ranker = [r['key'] for r, s in sorted(zip(rows, score), key=lambda p: (-float(p[1]), p[0]['key']))]
            fused = fuse_order(ranker, value['library'], policy, ctx['cfg'])
            final = list(dict.fromkeys(fused + [r['key'] for r in value['node']['tail']]))[:ctx['cfg']['slots']]
            if len(final) != 25:
                raise ValueError('Expected 25 unique metric identities')
            rank = final.index(key) + 1 if key in final else None
            predictions[proxy][key] = final
            records.append(dict(proxy=proxy, canonical_key=key, rr=1. / rank if rank else 0.,
                top1=rank == 1, top3=bool(rank and rank <= 3), top25=rank is not None,
                neural_reach=key in {r['key'] for r in rows}, library_reach=key in {r['key'] for r in value['library']}))
    table = pd.DataFrame(records)
    metrics = {p: dict(n=len(part), mrr=float(part.rr.mean()), top1=float(part.top1.mean()),
        top3=float(part.top3.mean()), top25=float(part.top25.mean()), neural_recall=float(part.neural_reach.mean()),
        library_recall=float(part.library_reach.mean())) for p, part in table.groupby('proxy')}
    metrics['macro_proxy_mrr'] = float(np.mean([metrics[p]['mrr'] for p in ('C1', 'C2', 'C3')]))
    return metrics, table, predictions


def select(ctx, calibration, progress):
    cfg = ctx['cfg']
    anchor = dict(mode='independent', lead=cfg['anchor_library_lead'])
    reference, _, _ = evaluate(ctx, calibration, 'learned', 0., anchor)
    policies = [dict(mode='ranker', lead=0)] + [dict(mode='independent', lead=n) for n in cfg['library_leads']]
    fusion_grid = []
    for policy in policies:
        metrics, _, _ = evaluate(ctx, calibration, 'learned', 0., policy)
        fusion_grid.append(dict(policy=policy, metrics=metrics,
            eligible=metrics['C1']['mrr'] >= reference['C1']['mrr'] - cfg['max_c1_regret']))
    selected = max((r for r in fusion_grid if r['eligible']), key=lambda r: (r['metrics']['C2']['mrr'], r['metrics']['C1']['mrr']))
    policy, baseline = selected['policy'], selected['metrics']
    choices, grid = {}, []
    tasks = [(f, w) for f in ('learned', 'uniform', 'coverage') for w in cfg['mixture_grid']]
    for family, weight in progress(tasks, desc='Calibration-only evidence mixtures'):
        metrics, _, _ = evaluate(ctx, calibration, family, weight, policy)
        eligible = metrics['C1']['mrr'] >= baseline['C1']['mrr'] - cfg['max_c1_regret']
        grid.append(dict(family=family, weight=weight, metrics=metrics, eligible=bool(eligible)))
    for family in ('learned', 'uniform', 'coverage'):
        choices[family] = max((r for r in grid if r['family'] == family and r['eligible']),
                              key=lambda r: (r['metrics']['C2']['mrr'], -r['weight']))
    result = dict(common_fusion=policy, choices=choices, fusion_grid=fusion_grid, mixture_grid=grid,
        scope='Original 96 calibration identities only; previously used to select the frozen source model, not a new confirmation set. No NP reselection.')
    atomic_json(result, ctx['out'] / 'selected_policy.json')
    print('Frozen common fusion:', policy, 'selected weights:', {k: r['weight'] for k, r in choices.items()}, flush=True)
    return result


def paired(table, baseline, cfg):
    joined = table.merge(baseline[['proxy', 'canonical_key', 'rr']], on=['proxy', 'canonical_key'],
                         suffixes=('', '_base'), validate='one_to_one')
    if len(joined) != len(table) or len(joined) != len(baseline):
        raise ValueError('Paired populations disagree')
    result = {}
    for proxy, part in joined.groupby('proxy'):
        delta = (part.rr - part.rr_base).to_numpy()
        rng = np.random.default_rng(cfg['seed'])
        samples = rng.choice(delta, size=(cfg['bootstrap_draws'], len(delta)), replace=True).mean(1)
        result[proxy] = dict(n=len(delta), estimate=float(delta.mean()), ci95=np.quantile(samples, [.025, .975]).tolist())
    return result


def original_c2_replay(ctx, cases):
    """C2 query recipe is unchanged; new C1 split is deliberately not a legacy replay."""
    source_metrics = read_json(ctx['source'] / 'forward_metrics.json')
    policy = source_metrics['selected_policy']
    cfg = ctx['forward_cfg']
    rr = []
    for key, value in cases['C2'].items():
        rows = value['node']['states']
        inverse = [np.mean(r['scores']) for r in rows]
        learned = value['scores'][:, len(ctx['cfg']['final_seeds'])]
        weight = policy['forward_weight']
        score = (1. - weight) * standardize(inverse, cfg['score_std_floor']) + weight * standardize(learned, cfg['score_std_floor'])
        ranker = [r['key'] for r, s in sorted(zip(rows, score), key=lambda p: (-float(p[1]), p[0]['key']))]
        library = [dict(key=r['key'], score=r.get('library_score', 0.)) for r in rows]
        # Preserve the historical unfiltered confidence for this diagnostic only.
        actual = dict(mode='ranker' if policy['fusion'] == 'ranker' else 'independent', lead=cfg['fusion_lead_a'])
        if actual['mode'] == 'ranker':
            order = ranker
        else:
            hits = sorted([r for r in library if r['score'] > 0], key=lambda r: (-r['score'], r['key']))
            keys = [r['key'] for r in hits]
            if value['node']['library_top'] >= cfg['fusion_tau']:
                head, a, b = keys[:cfg['fusion_lead_a']], ranker, keys
            else:
                head, a, b = ranker[:cfg['fusion_lead_ranker']], keys, ranker
            longer = a if len(a) > len(b) else b
            order = head + [x for pair in zip(a, b) for x in pair] + longer[min(len(a), len(b)):]
        final = list(dict.fromkeys(order + [r['key'] for r in value['node']['tail']]))[:25]
        rr.append(1. / (final.index(key) + 1) if key in final else 0.)
    expected = source_metrics['selected']['C2']['mrr']
    actual_mrr = float(np.mean(rr))
    record = dict(recorded_mrr=expected, replay_mrr=actual_mrr, absolute_difference=abs(expected - actual_mrr),
                  passed=abs(expected - actual_mrr) <= ctx['cfg']['legacy_replay_mrr_tolerance'],
                  scope='Historical C2 recipe only. Does not select an NP policy or claim the new C1 split is identical.')
    atomic_json(record, ctx['out'] / 'original_c2_replay.json')
    return record


def report(ctx, cases, selection):
    common = selection['common_fusion']
    w = selection['choices']['learned']['weight']
    specs = dict(frozen=('learned', 0.), learned_selected=('learned', w),
        learned_fixed_quarter=('learned', ctx['cfg']['fixed_forward_weight']),
        uniform_same_weight=('uniform', w), background_matched_uniform=('uniform_bgmatched', w),
        mass_coverage_same_weight=('coverage', w),
        uniform_selected=('uniform', selection['choices']['uniform']['weight']),
        mass_coverage_selected=('coverage', selection['choices']['coverage']['weight']))
    metrics, tables, raw = {}, {}, {}
    for name, (family, weight) in specs.items():
        metrics[name], tables[name], predictions = evaluate(ctx, cases, family, weight, common)
        raw[name], _, _ = evaluate(ctx, cases, family, weight, dict(mode='ranker', lead=0))
        tables[name].to_csv(ctx['out'] / (name + '_report.csv'), index=False)
        atomic_json(predictions, ctx['out'] / (name + '_predictions.json'))
    intervals = {name: paired(table, tables['frozen'], ctx['cfg']) for name, table in tables.items()}
    learned_vs_controls = {name: paired(tables['learned_selected'], tables[name], ctx['cfg']) for name in
                          ('uniform_same_weight', 'background_matched_uniform', 'mass_coverage_same_weight', 'uniform_selected')}
    replay = original_c2_replay(ctx, cases)
    effect = intervals['learned_selected']['C2']
    if not replay['passed']:
        verdict = 'REPLAY_MISMATCH_REVIEW'
    elif w == 0.:
        verdict = 'CALIBRATION_SELECTED_ZERO_FORWARD'
    elif effect['ci95'][0] > 0.:
        verdict = 'SUPPORTED_DEVELOPMENT_GAIN'
    else:
        verdict = 'NO_CONFIRMED_INCREMENTAL_GAIN'
    result = dict(verdict=verdict, selection=selection, arms=metrics, ranker_only=raw,
        paired_vs_frozen=intervals, learned_vs_controls=learned_vs_controls, original_c2_replay=replay,
        learned_intensity_advantage=('SUPPORTED_ON_DEVELOPMENT' if
            learned_vs_controls['uniform_selected']['C2']['ci95'][0] > 0. and
            learned_vs_controls['background_matched_uniform']['C2']['ci95'][0] > 0.
            else 'NOT_ESTABLISHED'),
        hidden_score=None, trained=False, preserved_forward=str(ctx['out'] / 'preserved_forward_training'),
        scope='Matched fixed candidates and corrected library. C1 is a clean new spectrum split; C2 query recipe is unchanged. Calibration/NP were used previously, so this is iterative development, not a fresh hidden-score estimate.',
        c3_note='No generated identities; deletion-C3 is a structural zero. No new 0.7 feasibility claim.')
    atomic_json(result, ctx['out'] / 'metrics.json')
    print(pd.DataFrame({k: {p: v[p]['mrr'] for p in ('C1', 'C2', 'C3')} for k, v in metrics.items()}).T, flush=True)
    print('Learned selected vs frozen:', intervals['learned_selected'], flush=True)
    print('Learned vs uniform controls:', learned_vs_controls, flush=True)
    print('Original C2 replay:', replay, flush=True)
    return result


def finish(ctx, metrics, started, hardware):
    import time
    payload = dict(author='J', config=ctx['cfg'], code_version=ctx['stamp'], metrics=metrics,
                   hardware=hardware, elapsed_minutes=(time.time() - started) / 60,
                   eligibility='Existing own competition-derived checkpoints and registered COCONUT candidates; no new external learned asset or NIST.',
                   paths=str(ctx['out']))
    atomic_json(payload, ctx['out'] / 'session_record.json')
    text = '# exp_050 scoring-only finishing pass\n\n' + json.dumps(payload, indent=2)
    (ctx['out'] / 'results.md').write_text(text, encoding='utf-8')
    archive = Path(ctx['paths'].WORK) / 'executed_experiments' / ctx['cfg']['exp_id'] / ctx['cfg']['revision'] / ctx['out'].name
    archive.mkdir(parents=True, exist_ok=True)
    (archive / 'results.md').write_text(text, encoding='utf-8')
    try:
        from google.colab import _message
        snapshot = _message.blocking_request('get_ipynb', timeout_sec=ctx['cfg']['archive_timeout_s'])
        document = snapshot.get('ipynb', snapshot) if isinstance(snapshot, dict) else None
        if not isinstance(document, dict) or 'cells' not in document:
            raise ValueError('Colab returned no notebook document')
        target = archive / (ctx['cfg']['exp_id'] + '_forward-evidence-replay__' + ctx['out'].name + '.ipynb')
        target.write_text(json.dumps(document), encoding='utf-8')
        print('Executed notebook archived:', target, flush=True)
    except Exception as exc:
        print('Notebook-copy unavailable:', type(exc).__name__, str(exc), flush=True)
        print('Download this notebook WITH OUTPUTS and keep it beside:', archive, flush=True)
    print('Forward best/resume preserved:', ctx['out'] / 'preserved_forward_training', flush=True)
    print('Results:', ctx['out'], 'minutes:', round(payload['elapsed_minutes'], 1), 'verdict:', metrics['verdict'], flush=True)
