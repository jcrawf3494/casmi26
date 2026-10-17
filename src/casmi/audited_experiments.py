"""Thin notebook stages for exp_017 v3, exp_020 v2 and exp_021 v3.

These runs never promote historical failures into successes. Model selection,
report sampling, baselines and effect thresholds are fixed in CONFIG first.
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from . import ownweights as ow, training_runtime as tr, parallel_train as pt
from . import parallel_avenues as pa, experiment_validation as ev
from .metric import reciprocal_rank, smiles_to_inchikey14


def load_groups(train_path, upstream, cfg, out):
    upstream, out = Path(upstream), Path(out)
    frame, manifest = ow.load_competition(train_path, upstream/'canonical_keys.parquet',
                                         upstream/'fold_assignments.parquet', cfg)
    metadata = json.loads((upstream/'canonical_keys.meta.json').read_text())
    if metadata['rdkit'] != '2026.03.3':
        raise ValueError('wrong canonical-key RDKit version')
    ow.ensure_manifest(manifest, out/'split_manifest.parquet', metadata['key_fingerprint'])
    training = ow.pick_molecules(frame, 'train', cfg['max_train_keys'], cfg['data_seed'])
    report, population = ev.sample_report(ow.pick_molecules(frame, 'report', None, 0), cfg)
    calibration = ow.pick_molecules(frame, 'calibration', cfg.get('max_cal_keys'), cfg['data_seed'])
    sets = [set(k for k, _ in rows) for rows in (training, calibration, report)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('canonical identities cross data roles')
    counts = {c: sum(str(g.iloc[0].novelty) == c for _, g in report) for c in population}
    scope = dict(spectra=len(frame), training_molecules=len(training),
                 calibration_molecules=len(calibration), report_counts=counts,
                 report_population=population, proxy_note=ev.PROXY_NOTE,
                 report_mass=ev.mass_diagnostics(report))
    ev.atomic_json(scope, out/'data_scope.json')
    print(json.dumps(scope, indent=2), flush=True)
    return dict(frame=frame, manifest=manifest, train_groups=training,
                cal_groups=calibration, report_groups=report, scope=scope)


def prepare_models(data, cfg, out, progress=lambda x: x):
    out = Path(out)
    for role, group_key in [('train','train_groups'), ('cal','cal_groups'), ('report','report_groups')]:
        groups = data[group_key]
        data[role] = tr.cached_examples(groups, cfg, out/f'{role}.pkl', 'multi', progress)
        if len(data[role]) != len(groups):
            raise ValueError(f'{role}: invalid structure silently removed from feature cache')
    frame = data['frame']
    base = frame[frame.novelty.isin(['C1','C2'])]
    pool = []
    for key, group in progress(base.groupby('canonical_key', sort=True)):
        smi = str(min(group.normalized_smiles))
        fp = ow.fingerprint(smi, cfg['fp_bits'], cfg['radius'])
        mass = ow.structure_mass(smi)
        if fp is not None and np.isfinite(mass):
            pool.append(dict(key=key, smiles=smi, mass=mass, fp=fp))
    index = {r['key']: i for i, r in enumerate(pool)}
    for row in data['train']:
        row['pool_id'] = index.get(row['key'])
    data['pool'] = pool
    # Fallback is strictly training-only, with structure-derived masses.
    data['fallback'] = [dict(key=r['key'], smiles=r['smiles'], mass=ow.structure_mass(r['smiles']))
                        for r in data['train']]
    data['prior'] = ev.prevalence(data['train'], cfg['prior_smoothing'])
    counts = dict(selected=len(data['train']), rankable=sum(r['pool_id'] is not None for r in data['train']),
                  pool_excluded=sum(r['pool_id'] is None for r in data['train']), pool=len(pool))
    ev.atomic_json(counts, out/'training_counts.json')
    print('Training/candidate counts:', counts, flush=True)
    return data


def arm_config(arm, cfg, seed):
    local = {**cfg, 'seed': seed}
    if arm.startswith('control'):
        local['bit_weight'] = 0.
    if arm == 'bit_only_mlp':
        local['rank_weight'] = 0.
    return local


def benchmark_models(data, cfg, device, progress=lambda x: x):
    import torch
    # Benchmark the arm this experiment actually trains. The historical default is the
    # histogram MLP; a peak-transformer experiment (exp_026) names its own, or the estimate
    # is measured on a model several times cheaper than the one about to run for hours.
    benchmark_arm = cfg.get('benchmark_arm', 'calibrated_mlp')
    local = arm_config(benchmark_arm, cfg, cfg['training_seeds'][0])
    torch.manual_seed(local['seed'])
    model = ow.fingerprint_model(benchmark_arm, local).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    eligible = [r for r in data['train'] if r['pool_id'] is not None]
    fps, masses, order = pt._pool_arrays(data['pool'], torch, device)
    rng = np.random.default_rng(local['seed'])
    if device == 'cuda': torch.cuda.synchronize()
    start = time.monotonic()
    if cfg['exp_id'] == 'exp_021':
        excluded = [r for r in data['train'] if r['pool_id'] is None]
        measured = pt.run_aux_epoch(model, optimizer, eligible, excluded, fps, masses, order,
                                    local, rng, device, progress, limit_steps=cfg['bench_steps'])
    else:
        measured = tr.run_epoch(model, optimizer, eligible, fps, masses, order, local, rng,
                                device, 'multi', progress, limit_steps=cfg['bench_steps'])
    if device == 'cuda': torch.cuda.synchronize()
    sec = (time.monotonic()-start)/max(measured['steps'], 1)
    epoch_minutes = sec*np.ceil(len(eligible)/cfg['batch_size'])/60
    if cfg['exp_id'] == 'exp_021' and epoch_minutes > 30:
        raise RuntimeError('Auxiliary epoch checkpoints exceed 30 minutes: use a faster GPU or larger batch')
    arms = len(cfg['arms'])*len(cfg['training_seeds'])
    scope = ('histogram-only' if benchmark_arm == 'calibrated_mlp' else benchmark_arm)
    print(f'Measured {sec:.3f}s/step on {benchmark_arm}; {scope} training estimate '
          f'{epoch_minutes*cfg["epochs"]*arms/60:.2f}h; excludes scoring, I/O'
          f'{"" if benchmark_arm != "calibrated_mlp" else " and peak-model overhead"}.', flush=True)
    return dict(seconds_per_step=sec, estimated_epoch_minutes=epoch_minutes,
                benchmark_arm=benchmark_arm)


def train_models(data, cfg, out, device, progress=lambda x: x):
    best = {}
    for seed in cfg['training_seeds']:
        for arm in progress(cfg['arms']):
            local = arm_config(arm, cfg, seed)
            directory = Path(out)/f'seed_{seed}'
            fit = pt.fit_aux_arm if cfg['exp_id'] == 'exp_021' else tr.fit_arm
            best[(seed, arm)] = fit(arm, data['train'], data['pool'], data['cal'],
                                    local, directory, device, progress)
    return best


def evaluate_models(data, cfg, out, best, device, progress=lambda x: x):
    import torch
    report, cal = data['report'], data['cal']
    labels = np.stack([r['fp'] for r in report])
    cal_labels = np.stack([r['fp'] for r in cal])
    class_indices = {c: np.array([i for i, r in enumerate(report) if c == 'all' or r['novelty'] == c])
                     for c in ('C1','C2','C3','all')}
    prior_summary, prior_rows = ev.probability_scores(labels, data['prior'], cfg['bit_top_k'])
    summaries, measurements = {}, {}
    for (seed, arm), checkpoint in progress(list(best.items())):
        local = arm_config(arm, cfg, seed)
        factory_name = 'calibrated_mlp' if cfg['exp_id'] == 'exp_021' else arm
        model = ow.fingerprint_model(factory_name, local).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)['model'])
        view = 'single' if arm.endswith('single') else 'multi'
        cz, cr = tr.forward_model(model, cal, local, device, view, cfg['eval_batch'], progress)
        rz, rr = tr.forward_model(model, report, local, device, view, cfg['eval_batch'], progress)
        if arm.startswith('control'):
            cz, rz = cr, rr  # Trained rank logits, never the unused bit head.
        calibration = ow.calibrate_temperature(cz, cal_labels)
        probability = 1/(1+np.exp(-np.clip(rz/calibration['temperature'], -40, 40)))
        rank = rz if arm == 'bit_only_mlp' else rr
        pred, answers, classes, recall = tr.rank_report(report, data['pool'], rz, rank, cfg)
        pred = ev.fill_predictions(pred, report, data['fallback'])
        metrics = ow.report_metric(pred, answers, classes)
        _, per_query = ev.probability_scores(labels, probability, cfg['bit_top_k'])
        per_query['rr'] = np.array([reciprocal_rank(pred[r['key']], r['smiles']) for r in report])
        per_class = {c: ev.probability_scores(labels[ix], probability[ix], cfg['bit_top_k'])[0]
                     for c, ix in class_indices.items()}
        entry = dict(metrics=metrics, probabilities=per_class, calibration_fit=calibration,
                     raw_probability_quality=ev.probability_scores(labels, 1/(1+np.exp(-np.clip(rz,-40,40))), cfg['bit_top_k'])[0],
                     candidate_recall={c: float(np.mean([recall[report[i]['key']] for i in ix]))
                                       for c, ix in class_indices.items()})
        tag = f'seed_{seed}/{arm}'
        summaries[tag], measurements[(seed,arm)] = entry, per_query
        destination = Path(out)/f'seed_{seed}'
        ow.save_frame_atomic(pd.DataFrame([dict(key=r['key'], novelty=r['novelty'],
            predictions=pred[r['key']], bit_logits=rz[i].tolist(), rank_logits=rr[i].tolist(),
            **{k: float(v[i]) for k,v in per_query.items()}) for i,r in enumerate(report)]),
            destination/f'{arm}_report.parquet')
        ev.atomic_json(entry, destination/f'{arm}_metrics.json')
        print(tag, json.dumps(entry), flush=True)
        del model
    return dict(arms=summaries, prior_summary=prior_summary,
                prior_rows=prior_rows, measurements=measurements, class_indices=class_indices)


def decide_models(evaluation, data, cfg, out):
    seeds = cfg['training_seeds']
    paired = cfg['exp_id'] == 'exp_021'
    # CONFIG may name the arms outright (exp_026); the historical defaults are unchanged.
    primary = cfg.get('primary_arm') or ('pool_excluded' if paired else 'calibrated_mlp')
    control = cfg.get('control_arm') or ('repeat_eligible' if paired else 'control_merged')
    probability_class = cfg.get('probability_class') or ('C3' if paired else 'all')
    paired_baseline = bool(cfg.get('paired_probability_baseline', paired))
    measurements, ix = evaluation['measurements'], evaluation['class_indices']
    def values(arm, metric, cls):
        return np.stack([measurements[(seed,arm)][metric][ix[cls]] for seed in seeds])
    c2 = ev.paired_interval(values(primary,'rr','C2'), values(control,'rr','C2'),
                            cfg['bootstrap_seed'], cfg['bootstrap_draws'])
    # Noninferiority experiments state a tolerated loss; a superiority one (exp_026) states
    # the gain it requires. Both land on the same gate.
    c2_threshold = cfg['min_c2_gain'] if 'min_c2_gain' in cfg else -cfg['max_c2_loss']
    intervals, criteria = {'c2_delta': c2}, [(c2, c2_threshold)]
    for metric in ('bce', 'brier'):
        treatment = values(primary, metric, probability_class)
        if paired_baseline:
            baseline = values(control, metric, probability_class)
        else:
            baseline = np.tile(evaluation['prior_rows'][metric][ix[probability_class]], (len(seeds),1))
        interval = ev.paired_interval(treatment, baseline, cfg['bootstrap_seed'], cfg['bootstrap_draws'], True)
        intervals[f'{probability_class}_{metric}_relative_gain'] = interval
        criteria.append((interval, cfg['min_relative_loss_gain']))
    grade = (cfg['tier'] != 'Good' and len(seeds) >= cfg['min_training_seeds']
             and len(ix['C2']) >= cfg['decision_min_per_class']
             and len(ix[probability_class]) >= cfg['decision_min_per_class']
             and data['scope']['report_mass']['missing_mass_molecules']/len(data['report'])
                 <= cfg['max_missing_mass_fraction'])
    verdict = ev.gate_intervals(criteria, grade)
    result = dict(verdict=verdict, decision_scope='single outer fold; repeated paired training seeds',
                  primary_arm=primary, intervals=intervals, data_scope=data['scope'],
                  prior_summary=evaluation['prior_summary'], arms=evaluation['arms'],
                  criterion=(f'Probability BCE/Brier relative reduction >= '
                             f'{cfg["min_relative_loss_gain"]} and C2 delta >= {c2_threshold}; '
                             'ECE descriptive only'),
                  exploratory_arms=[a for a in cfg['arms'] if a not in (primary,control)])
    ev.atomic_json(result, Path(out)/'metrics.json')
    print('FROZEN DECISION', verdict, json.dumps(intervals, indent=2), flush=True)
    return result


def export_oof(data, cfg, out, device, progress=lambda x:x):
    if not cfg.get('export_oof', False):
        print('OOF export disabled in CONFIG; no downstream artifact claimed.')
        return 0
    local = arm_config('calibrated_mlp', cfg, cfg['training_seeds'][0])
    local.update(oof_epochs=cfg['epochs'], oof_train_limit=len(data['train']))
    lookup = dict(zip(data['manifest'].canonical_key, data['manifest'].fold))
    for row in data['train']: row['fold'] = int(lookup[row['key']])
    return tr.crossfit_error_profile(data['train'], data['pool'], local, out, device, progress)


def analog_signatures(data, cfg, out, progress=lambda x:x):
    out = Path(out)
    groups = data['train_groups']
    meta_path, sig_path = out/'analog_meta.parquet', out/'analog_signatures.npy'
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        if list(meta.key) != [k for k,_ in groups] or not meta.source_stamp.eq(cfg['source_stamp']).all():
            raise ValueError('analog metadata identity mismatch')
    else:
        meta = pd.DataFrame([dict(key=k, smiles=str(min(g.normalized_smiles)),
            mass=ow.structure_mass(str(min(g.normalized_smiles))), source_stamp=cfg['source_stamp'])
            for k,g in progress(groups)])
        ow.save_frame_atomic(meta, meta_path)
    shape = (len(groups), 2*cfg['n_bins'])
    if not sig_path.exists():
        partial, marker = out/'analog_signatures.partial.npy', out/'signature_progress.json'
        state = json.loads(marker.read_text()) if marker.exists() else dict(next=0, stamp=cfg['source_stamp'])
        if state['stamp'] != cfg['source_stamp'] or (state['next'] and not partial.exists()):
            raise ValueError('invalid partial signature cache')
        array = np.lib.format.open_memmap(partial, mode='r+' if partial.exists() else 'w+',
                                          dtype='float16', shape=shape)
        for j in progress(range(state['next'], len(groups))):
            array[j] = pa.compact_signature(groups[j][1], cfg).astype('float16')
            if (j+1)%cfg['signature_flush'] == 0 or j+1 == len(groups):
                array.flush()
                ev.atomic_json(dict(next=j+1, stamp=cfg['source_stamp']), marker)
        del array
        os.replace(partial, sig_path)
    signatures = np.load(sig_path, mmap_mode='r')
    if signatures.shape != shape: raise ValueError('signature shape mismatch')
    print('Analog signatures:', len(meta), 'training identities', flush=True)
    return meta, signatures


def generate_edits(data, meta, signatures, cfg, out, progress=lambda x:x):
    path = Path(out)/'proposals.parquet'
    rows = pd.read_parquet(path).to_dict('records') if path.exists() else []
    expected = [k for k,_ in data['report_groups']]
    ev.validate_cached_rows(rows, expected)
    if any(row['source_stamp'] != cfg['source_stamp'] for row in rows):
        raise ValueError('proposal source identity mismatch')
    done = {row['key'] for row in rows}
    print(f'Resuming {len(done)}/{len(expected)} identity-validated query proposals', flush=True)
    start, added = time.monotonic(), 0
    masses = meta.mass.to_numpy()
    for key, group in progress(data['report_groups']):
        if key in done: continue
        mass = ow.group_neutral_mass(group)
        matches = pa.top_analogs(pa.compact_signature(group,cfg), signatures, masses, mass,
                                 cfg['mass_gap'], cfg['max_analogs'])
        proposals, diagnostics = pa.mass_filtered_edits([meta.iloc[i].smiles for _,i in matches],
            mass, cfg['proposal_ppm'], cfg['proposal_limit'], atom_choices=cfg['atom_choices'],
            return_diagnostics=True)
        rows.append(dict(key=key, proposed_keys=json.dumps([k for k,_ in proposals]),
                         proposed_smiles=json.dumps([s for _,s in proposals]),
                         diagnostics=json.dumps(diagnostics), n_analogs=len(matches),
                         n_proposals=len(proposals), source_stamp=cfg['source_stamp']))
        done.add(key); added += 1
        if added == cfg['bench_queries']:
            sec = (time.monotonic()-start)/added
            print(f'Measured {sec:.2f}s/query; generation estimate {sec*len(expected)/3600:.2f}h', flush=True)
        if added%cfg['query_flush'] == 0:
            ow.save_frame_atomic(pd.DataFrame(rows), path)
    ow.save_frame_atomic(pd.DataFrame(rows), path)
    ev.validate_cached_rows(rows, expected, complete=True)
    if any(row['source_stamp'] != cfg['source_stamp'] for row in rows):
        raise ValueError('proposal source identity mismatch')
    return rows


def evaluate_edits(data, rows, meta, cfg, out):
    groups = dict(data['report_groups'])
    answers = {k: str(min(g.normalized_smiles)) for k,g in groups.items()}
    classes = {k: str(g.iloc[0].novelty) for k,g in groups.items()}
    raw_pred, diagnostics = {}, []
    for row in rows:
        key = row['key']; true = smiles_to_inchikey14(answers[key])
        keys = json.loads(row['proposed_keys']); diag = json.loads(row['diagnostics'])
        raw_pred[key] = json.loads(row['proposed_smiles'])[:25]
        mass = ow.group_neutral_mass(groups[key]); exact = ow.structure_mass(answers[key])
        diagnostics.append(dict(key=key, novelty=classes[key], n_analogs=row['n_analogs'],
            n_proposals=row['n_proposals'], raw_edits=diag['raw_edits'],
            mass_survivors=diag['mass_survivors'], unique_before_cap=diag['unique_before_cap'],
            bond_edits=diag['operations']['bond_order'], missing_mass=diag['invalid_mass'],
            answer_mass_in_window=bool(np.isfinite(mass) and abs(exact-mass)<=mass*cfg['proposal_ppm']*1e-6),
            reachable_before_cap=int(true in diag['reachable_keys']),
            **{f'hit_{k}':int(true in keys[:k]) for k in cfg['recall_ks']}))
    table = pd.DataFrame(diagnostics)
    records = [dict(key=k,mass=ow.group_neutral_mass(g)) for k,g in groups.items()]
    pred = ev.fill_predictions(raw_pred, records, meta.to_dict('records'))
    metrics = ow.report_metric(pred, answers, classes)
    recall = {str(k):{c: ev.recall_interval(table.loc[
        table.novelty.isin(['C2','C3']) if c=='C2+C3' else
        np.ones(len(table),bool) if c=='all' else table.novelty.eq(c), f'hit_{k}'])
        for c in ('C1','C2','C3','C2+C3','all')} for k in cfg['recall_ks']}
    primary = recall[str(cfg['proposal_limit'])]['C2+C3']
    interval = dict(ci95=primary['ci95'])
    verdict = ev.gate_intervals([(interval,cfg['min_proposal_recall'])],
        cfg['tier']!='Good' and primary['n']>=2*cfg['decision_min_per_class']
        and float(table.missing_mass.mean())<=cfg['max_missing_mass_fraction'])
    stages = {c:{field:float(part[field].mean()) for field in (
        'answer_mass_in_window','reachable_before_cap','missing_mass','n_analogs','raw_edits',
        'mass_survivors','unique_before_cap','n_proposals','bond_edits')}
        for c,part in table.groupby('novelty')}
    result = dict(verdict=verdict, metrics=metrics, proposal_recall=recall,
        median_proposals=float(table.n_proposals.median()), stages=stages, data_scope=data['scope'],
        oracle_note='Answer mass/reachability checks occur only AFTER generation; never proposer inputs.')
    ow.save_frame_atomic(table, Path(out)/'query_diagnostics.parquet')
    ow.save_frame_atomic(pd.DataFrame([dict(key=k,predictions=v) for k,v in pred.items()]), Path(out)/'predictions.parquet')
    ev.atomic_json(result, Path(out)/'metrics.json')
    print('FROZEN DECISION', json.dumps(result, indent=2), flush=True)
    return result
