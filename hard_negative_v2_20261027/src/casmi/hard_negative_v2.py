"""Revised local exp_049: genuine subset mining, matched final starts, fixed fusion.

Only this revision's output directory is written. Original 046/049/050 assets are
read-only. C3 is a deliberately unreachable ranking-only deletion control.
"""
from __future__ import annotations
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import hard_negative as hn, large_gain_common as lg, library_fusion as lf
from . import wildcard_model as wm, wildcard_training as wt, wildcard_search as ws
from . import wildcard_recovery as wr, wildcard_accel as wa, wildcard_finishing as wf
from . import next72 as n72, experiment_validation as ev


def subset_size(n, cfg):
    if n < 2:
        return 0
    return min(cfg['hn_negatives'], n - 1, max(1, int(n * cfg['hn_negative_fraction'])))


def choose_subsets(eligible, ranked, same_formula, cfg, rng):
    """Uniform random control is never forced disjoint from hard selection."""
    eligible = list(map(int, eligible))
    k = subset_size(len(eligible), cfg)
    if not k:
        raise ValueError('Need at least two eligible negative identities')
    quota = min(cfg['hn_same_formula_quota'], k // 2)
    hard = list(dict.fromkeys(list(same_formula)[:quota] + list(ranked)))[:k]
    if len(hard) != k or not set(hard) <= set(eligible):
        raise ValueError('Teacher shortlist cannot fill the hard subset')
    random = rng.choice(eligible, k, replace=False).tolist()
    wide_n = min(len(eligible), cfg['hn_wide_negatives'])
    wide = rng.choice(eligible, wide_n, replace=False).tolist()
    overlap = len(set(hard) & set(random))
    return dict(hard=hard, random=random, wide=wide,
                subset_size=k, identical_sets=set(hard) == set(random),
                overlap_fraction=overlap / k,
                jaccard=overlap / len(set(hard) | set(random)),
                expected_random_overlap_fraction=k / len(eligible))


def open_context(paths, cfg, stamp, device, progress):
    """Hash completed own final checkpoints before defining the revision identity."""
    import torch
    if cfg['hn_training_arms'] != ['random', 'hard', 'wide']:
        raise ValueError('Keep all three predeclared training controls')
    if not cfg['hn_warm_seeds'] or not 0 < cfg['hn_negative_fraction'] < 1:
        raise ValueError('Need warm seeds and a proper negative subset fraction')
    if not 1 <= cfg['hn_negatives'] <= cfg['hn_teacher_screen']:
        raise ValueError('Teacher shortlist must fill the requested subset')
    parent = wr.parent_run(paths, cfg)
    if not set(cfg['hn_warm_seeds']) <= set(cfg['expected_seeds']):
        raise ValueError('Warm-start seeds must belong to the original parent')
    inventory = {}
    for seed in progress(cfg['hn_warm_seeds'], desc='Authenticate final warm starts'):
        relative = f'seed_{seed}/resume.pt'
        path = parent['parent'] / relative
        if not path.is_file():
            raise FileNotFoundError(f'Keep the completed original checkpoint: {path}; do not retrain 046.')
        inventory[str(seed)] = dict(relative=relative, sha256=ev.file_digest(path))
    cfg['hn_final_inputs'] = copy.deepcopy(inventory)
    ctx = lg.open_context(paths, cfg, stamp, device, progress)
    finals = {}
    for seed in progress(cfg['hn_warm_seeds'], desc='Load completed final checkpoints'):
        path = ctx['parent']['parent'] / inventory[str(seed)]['relative']
        # Own local optimizer/RNG checkpoint; its byte hash is in the run identity.
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['step'] != ctx['model_cfg']['steps']:
            raise ValueError(f'Seed {seed} final checkpoint is incomplete: step {state["step"]}')
        model = wm.make_model(ctx['model_cfg'])
        model.load_state_dict(state['model'], strict=True)
        finals[seed] = model.requires_grad_(False).to(device).eval()
        inventory[str(seed)]['step'] = int(state['step'])
        del state
    ctx['final_models'] = finals
    ctx['final_teacher'] = wa.FrozenScorer(list(finals.values()), ctx['model_cfg'], cfg, device)
    n72.atomic_json(inventory, ctx['out'] / 'final_warm_start_inventory.json')
    return ctx


def split_calibration(ctx, cases):
    keys = sorted(ctx['manifest']['calibration_keys'])
    rng = np.random.default_rng(ctx['cfg']['hn_split_seed'])
    permutation = rng.permutation(keys).tolist()
    n = ctx['cfg']['hn_confirmation_keys']
    if not 0 < n < len(keys):
        raise ValueError('Confirmation size must leave tuning identities')
    confirmation, tuning = set(permutation[:n]), set(permutation[n:])
    result = []
    for selected in (tuning, confirmation):
        part = {}
        for proxy, case in cases.items():
            keep = sorted(set(case['nodes']) & selected)
            if len(keep) < ctx['cfg']['hn_min_split_queries']:
                raise ValueError('Too few identities in a calibration split: ' + proxy)
            part[proxy] = dict(case)
            for field in ('nodes', 'generation', 'answers', 'queries'):
                part[proxy][field] = {k: case[field][k] for k in keep}
            part[proxy]['edges'] = []  # This ranking experiment does not fit networking.
        result.append(part)
    n72.atomic_json(dict(tuning_keys=sorted(tuning), confirmation_keys=sorted(confirmation),
        note='Reserved within this revision only. Original calibration identities were previously inspected; not a fresh external holdout.'),
        ctx['out'] / 'revision_calibration_split.json')
    print('Revision tuning/confirmation:', len(tuning), len(confirmation), flush=True)
    return tuple(result)


def prepare_cases(ctx, cohort, progress):
    cases = lg.cases(ctx, cohort, progress)
    cases = lf.enrich(ctx, cases, cohort, progress)
    label = 'calibration' if cohort == 'calibration' else 'np_report'
    audit = audit_c3(cases, ctx['cfg'])
    n72.atomic_json(audit, ctx['out'] / f'{label}_c3_reach_audit.json')
    print(label, 'C3 audit:', audit, flush=True)
    return cases


def audit_c3(cases, cfg):
    """Labels diagnose absence; they never construct or repair predictions."""
    case = cases['C3']
    counts = dict(queries=len(case['nodes']), answer_in_neural=0,
                  answer_in_library=0, answer_in_padding=0, generated_rows=0)
    for key, node in case['nodes'].items():
        answer = case['answers'][key]
        counts['answer_in_neural'] += int(any(r['key'] == answer for r in node['states']))
        counts['answer_in_library'] += int(any(r['key'] == answer for r in node['independent_library']))
        counts['answer_in_padding'] += int(any(r['key'] == answer for r in node['tail']))
        counts['generated_rows'] += len(case['generation'][key]['rows'])
    if any(counts[k] for k in counts if k != 'queries'):
        raise ValueError('Ranking-only C3 control unexpectedly has answer access or generated rows')
    if any(cfg[k] for k in ('own_seeds', 'neighbor_seeds', 'wide_seeds')):
        raise ValueError('This experiment must not silently enable generation')
    return dict(counts, interpretation='STRUCTURAL_ZERO_RANKING_ONLY',
        explanation='All held-out answer identities are removed from the C3 database and reference library; generation is off. No ranker can recover an absent identity. Test generation in exp_051.')


def mine(ctx, cfg, progress):
    folder = ctx['out'] / 'mined_training'
    folder.mkdir(parents=True, exist_ok=True)
    chosen = hn.training_keys(ctx, cfg)
    forbidden = set(ctx['frame'].canonical_key) - set(ctx['train_keys'])
    n72.atomic_json(dict(keys=chosen, forbidden_identities=len(forbidden)), folder / 'manifest.json')
    pool, store = ctx['pool'], ctx['store']
    records = []
    started = time.perf_counter()
    for key in progress(chosen, desc='Mine real subset contrasts'):
        path = folder / (key + '.json')
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get('usable'):
                records.append(saved)
            continue
        rng = np.random.default_rng(hn.molecule_seed(key, cfg['seed']))
        query = lg.rows(ctx, key, rng)
        mass = ws.neutral(query)
        true = pool.at[key]
        ids = pool.window(mass, cfg['candidate_ppm']) if np.isfinite(mass) else []
        eligible = np.asarray([int(i) for i in ids if int(i) != true and store.valid[int(i)]
                               and pool.keys[int(i)] not in forbidden], dtype=np.int64)
        if true not in ids or len(eligible) < 2:
            n72.atomic_json(dict(key=key, usable=False, reason='No mass-valid positive or fewer than two distinct negatives'), path)
            continue
        tokens = wm.spectrum(query, ctx['model_cfg'])
        if len(eligible) <= cfg['hn_mine_all_limit']:
            shortlist = eligible.tolist()
        else:
            # Original queries match original graph vectors. Finals only rerank.
            queries = ctx['scorer'].screen_queries('subset:' + key, tokens)
            queries = [q.detach().float().cpu().numpy() for q in queries]
            dual = np.stack([np.asarray(v[eligible], np.float32) @ q
                             for v, q in zip(ctx['vectors'], queries)])
            shortlist = []
            for values in list(dual) + [dual.mean(0)]:
                shortlist.extend(eligible[np.argsort(-values, kind='stable')[:cfg['hn_teacher_screen']]].tolist())
            shortlist = list(dict.fromkeys(shortlist))
        values = ctx['final_teacher'].score('subset:' + key, tokens, [store[i] for i in shortlist]).mean(1)
        by_score = dict(zip(shortlist, map(float, values)))
        ranked = sorted(shortlist, key=lambda i: (-by_score[i], pool.keys[i]))
        target_formula = hn.formula(pool.smiles[true])
        same = [i for i in ranked if hn.formula(pool.smiles[i]) == target_formula]
        selection = choose_subsets(eligible, ranked, same, cfg, rng)
        missing = sorted(set(selection['random'] + selection['wide']) - set(shortlist))
        if missing:
            extra = ctx['final_teacher'].score('subset:' + key, tokens, [store[i] for i in missing]).mean(1)
            by_score.update(zip(missing, map(float, extra)))
        record = dict(key=key, usable=True, true=int(true), virtual=[],
                      natural_window=len(ids), eligible_negatives=len(eligible),
                      teacher_scored=len(by_score), **selection)
        for arm in cfg['hn_training_arms']:
            record[arm + '_mean_teacher_score'] = float(np.mean([by_score[i] for i in record[arm]]))
            record[arm + '_same_formula'] = sum(hn.formula(pool.smiles[i]) == target_formula for i in record[arm])
        record['hard_minus_random_teacher_score'] = record['hard_mean_teacher_score'] - record['random_mean_teacher_score']
        n72.atomic_json(record, path)
        records.append(record)
    if len(records) < cfg['hn_min_mined_records']:
        raise ValueError('Too few usable contrasts; inspect mined manifest before training')
    summary = dict(requested=len(chosen), usable=len(records), seconds=time.perf_counter() - started,
        median_subset_size=float(np.median([r['subset_size'] for r in records])),
        identical_set_fraction=float(np.mean([r['identical_sets'] for r in records])),
        mean_overlap_fraction=float(np.mean([r['overlap_fraction'] for r in records])),
        mean_jaccard=float(np.mean([r['jaccard'] for r in records])),
        mean_hard_minus_random_teacher_score=float(np.mean([r['hard_minus_random_teacher_score'] for r in records])),
        note='Random sampling remains uniform; accidental identity overlap is measured, never forcibly removed. Wide arm has up to 63 negatives and is a slate-width control, not a matched-cardinality mining comparison.')
    n72.atomic_json(summary, folder / 'summary.json')
    print('Mining contrast:', summary, flush=True)
    if summary['identical_set_fraction'] > cfg['hn_max_identical_fraction']:
        raise ValueError('Mining still lacks enough subset contrast; stop before expensive training')
    return records


def train(ctx, records, tuning, cfg, progress):
    import torch
    models = {f'frozen_{seed}': model for seed, model in ctx['final_models'].items()}
    selection_history = {}
    for seed in cfg['hn_warm_seeds']:
        for arm in cfg['hn_training_arms']:
            torch.manual_seed(seed)
            if ctx['device'] == 'cuda':
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            model = wm.make_model(ctx['model_cfg']).to(ctx['device'])
            model.load_state_dict(ctx['final_models'][seed].state_dict(), strict=True)
            model.requires_grad_(True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['hn_lr'], weight_decay=cfg['hn_weight_decay'])
            folder = ctx['out'] / f'seed_{seed}' / ('finetune_' + arm)
            folder.mkdir(parents=True, exist_ok=True)
            resume, best_file = folder / 'resume.pt', folder / 'best.pt'
            start, best, history = 0, -float('inf'), []
            if resume.exists():
                state = torch.load(resume, map_location='cpu', weights_only=False)
                model.load_state_dict(state['model'])
                optimizer.load_state_dict(state['optimizer'])
                rng.bit_generator.state = state['numpy_rng']
                torch.set_rng_state(state['torch_rng'])
                if ctx['device'] == 'cuda' and state['cuda_rng'] is not None:
                    torch.cuda.set_rng_state_all(state['cuda_rng'])
                start, best, history = state['step'], state['best'], state['history']
            if not history:
                initial = hn.Scorer(ctx, model)
                metrics, _, _ = lg.evaluate(ctx, tuning, initial, dict(fusion='ranker', generation='off'))
                best = metrics['C2']['mrr']
                history = [dict(step=0, calibration_mrr=best, c1=metrics['C1']['mrr'], loss=None, eligible=True)]
                wt.save_torch({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_file)
            if not best_file.is_file():
                raise FileNotFoundError('Resume requires its selected best.pt: ' + str(best_file))
            baseline_c1 = history[0]['c1']
            amp_enabled = bool(cfg['hn_bf16'] and ctx['device'] == 'cuda' and torch.cuda.is_bf16_supported())
            losses = []
            started = saved_at = time.perf_counter()
            print(f'Seed {seed}, {arm}: resume step {start}; precision BF16={amp_enabled}', flush=True)
            for step in progress(range(start, cfg['hn_steps']), desc=f'Seed {seed} / {arm}'):
                model.train()
                tokens, values, owners, lengths = hn.batch(ctx, records, arm, cfg, rng)
                peaks, mask = wm.collate_spectra(tokens, ctx['device'])
                graphs = wm.collate_graphs(values, ctx['device'])
                owner = torch.from_numpy(owners).to(ctx['device'])
                amp = torch.autocast('cuda', dtype=torch.bfloat16) if amp_enabled else nullcontext()
                try:
                    with amp:
                        scores, dual = model(peaks, mask, graphs, owner)
                        loss = hn.segmented_loss(scores.float(), lengths) + cfg['hn_dual_weight'] * hn.segmented_loss(dual.float(), lengths)
                except RuntimeError:
                    if not amp_enabled:
                        raise
                    amp_enabled = False
                    scores, dual = model(peaks, mask, graphs, owner)
                    loss = hn.segmented_loss(scores.float(), lengths) + cfg['hn_dual_weight'] * hn.segmented_loss(dual.float(), lengths)
                    print('Optional BF16 path failed; continuing in FP32.', flush=True)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss; retain existing checkpoints')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['hn_grad_clip'])
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if step + 1 == start + cfg['hn_timing_steps']:
                    seconds = (time.perf_counter() - started) / cfg['hn_timing_steps']
                    print(f'{seconds:.3f}s/update; all-arm updates approximately {seconds * cfg["hn_steps"] * len(cfg["hn_warm_seeds"]) * len(cfg["hn_training_arms"]) / 3600:.2f}h, excluding mining/validation/Drive.', flush=True)
                due = (step + 1) % cfg['hn_validate_every'] == 0 or step + 1 == cfg['hn_steps']
                if due:
                    scorer = hn.Scorer(ctx, model.eval())  # New cache after every update interval.
                    metrics, _, _ = lg.evaluate(ctx, tuning, scorer, dict(fusion='ranker', generation='off'))
                    value = metrics['C2']['mrr']
                    safe = metrics['C1']['mrr'] >= baseline_c1 - cfg['hn_max_c1_regret']
                    history.append(dict(step=step + 1, calibration_mrr=value, c1=metrics['C1']['mrr'],
                        eligible=bool(safe), loss=float(np.mean(losses[-cfg['hn_validate_every']:]))))
                    if safe and value > best:
                        best = value
                        wt.save_torch({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_file)
                    n72.atomic_json(history, folder / 'history.json')
                    print(f'Seed {seed} {arm} step {step+1}: tuning C2 {value:.6f}; best {best:.6f}; C1 guard {safe}', flush=True)
                if due or time.perf_counter() - saved_at >= cfg['hn_checkpoint_minutes'] * 60:
                    wt.save_torch(hn._state(model, optimizer, rng, step + 1, best, history, ctx['device']), resume)
                    saved_at = time.perf_counter()
            model.load_state_dict(torch.load(best_file, map_location='cpu', weights_only=True))
            model.eval().requires_grad_(False)
            tag = f'{arm}_{seed}'
            models[tag] = model
            selection_history[tag] = dict(best=best, history=history, bf16=amp_enabled)
            n72.atomic_json(selection_history[tag], folder / 'summary.json')
            del optimizer
    return models, selection_history


def model_inventory(ctx, models):
    inventory = {}
    for tag in models:
        arm, seed = tag.rsplit('_', 1)
        if arm == 'frozen':
            path = ctx['parent']['parent'] / ctx['cfg']['hn_final_inputs'][seed]['relative']
        else:
            path = ctx['out'] / f'seed_{seed}' / ('finetune_' + arm) / 'best.pt'
        inventory[tag] = dict(path=str(path), sha256=ev.file_digest(path))
    n72.atomic_json(inventory, ctx['out'] / 'selected_model_inventory.json')
    return inventory


def checkpoint_views(names, cfg):
    views = {}
    for arm in ['frozen'] + cfg['hn_training_arms']:
        chosen = [f'{arm}_{seed}' for seed in cfg['hn_warm_seeds']]
        views[arm] = [1. / len(chosen) if name in chosen else 0. for name in names]
    for i, name in enumerate(names):
        views[name] = [float(i == j) for j in range(len(names))]
    return views


def cache_scores(ctx, cases, models, inventory, label, progress):
    names = list(models)
    token = wr.fingerprint(inventory)[:20]
    scorers = {name: hn.Scorer(ctx, model) for name, model in models.items()}
    for proxy, case in cases.items():
        for key in progress(sorted(case['nodes']), desc=label + '/' + proxy + ' selected scores'):
            rows = case['nodes'][key]['states']
            keys = [r['key'] for r in rows]
            path = ctx['out'] / 'checkpoint_scores' / token / label / proxy / (key + '.json')
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['keys'] != keys or saved['columns'] != names:
                    raise ValueError('Cached selected-score identity/column mismatch')
                scores = np.asarray(saved['scores'], np.float32).reshape(len(rows), len(names))
            else:
                scores = (np.column_stack([s(key, case['queries'][key], rows) for s in scorers.values()])
                          if rows else np.empty((0, len(names)), np.float32))
                n72.atomic_json(dict(keys=keys, columns=names, scores=scores.tolist()), path)
            if scores.shape != (len(rows), len(names)) or not np.isfinite(scores).all():
                raise ValueError('Invalid selected checkpoint score matrix')
            for row, values in zip(rows, scores):
                row['checkpoint_scores'] = values.tolist()
    return checkpoint_views(names, ctx['cfg'])


def evaluate(ctx, cases, views, view, policy):
    child = dict(ctx, cfg=dict(ctx['cfg'], checkpoint_views=views))
    actual = dict(view=view, mode=policy['mode'], lead=policy['lead'], generation='off', offset=0.)
    return wf.evaluate(child, cases, actual)


def select_policy(ctx, tuning, views, progress):
    anchor = dict(mode='independent', lead=ctx['cfg']['hn_anchor_library_lead'])
    baseline, _, _ = evaluate(ctx, tuning, views, 'frozen', anchor)
    policies = [dict(mode='ranker', lead=0)] + [dict(mode='independent', lead=n) for n in ctx['cfg']['hn_library_leads']]
    grid = []
    for policy in progress(policies, desc='Frozen-only common fusion selection'):
        metrics, _, _ = evaluate(ctx, tuning, views, 'frozen', policy)
        eligible = metrics['C1']['mrr'] >= baseline['C1']['mrr'] - ctx['cfg']['hn_max_c1_regret']
        grid.append(dict(policy=policy, metrics=metrics, eligible=bool(eligible)))
    good = [r for r in grid if r['eligible']]
    if not good:
        raise ValueError('Frozen anchor policy must be eligible')
    selected = max(good, key=lambda r: (r['metrics']['C2']['mrr'], r['metrics']['C1']['mrr']))
    policy = selected['policy']
    arms = {}
    for arm in ['frozen'] + ctx['cfg']['hn_training_arms']:
        metrics, _, _ = evaluate(ctx, tuning, views, arm, policy)
        safe = metrics['C1']['mrr'] >= selected['metrics']['C1']['mrr'] - ctx['cfg']['hn_max_c1_regret']
        arms[arm] = dict(metrics=metrics, eligible=bool(safe))
    chosen = max((arm for arm in arms if arms[arm]['eligible']),
                 key=lambda arm: (arms[arm]['metrics']['C2']['mrr'], arm == 'frozen'))
    result = dict(common_policy=policy, selected_arm=chosen, frozen_fusion_grid=grid, arms=arms,
                  scope='Tuning identities only. Common fusion is selected on frozen weights and then held identical across all training arms.')
    n72.atomic_json(result, ctx['out'] / 'revision_selected_policy.json')
    print('Frozen common fusion and tuning-selected arm:', policy, chosen, flush=True)
    return result


def paired_tables(current, reference, cfg):
    joined = current.merge(reference[['proxy', 'canonical_key', 'rr']],
                           on=['proxy', 'canonical_key'], suffixes=('', '_reference'), validate='one_to_one')
    if len(joined) != len(current) or len(joined) != len(reference):
        raise ValueError('Paired evaluation query identities differ')
    return {p: n72.interval(v.rr, v.rr_reference, cfg['seed'], cfg['bootstrap_draws']) for p, v in joined.groupby('proxy')}


def same_formula(ctx, cases, views):
    records = []
    cfg = ctx['cfg']
    for key, node in cases['C2']['nodes'].items():
        rows = node['states']
        answer = cases['C2']['answers'][key]
        truth = next((r for r in rows if r['key'] == answer), None)
        if truth is None:
            continue
        formula = hn.formula(truth['smiles'])
        subset = [r for r in rows if hn.formula(r['smiles']) == formula]
        if len(subset) < 2:
            continue
        matrix = np.asarray([r['checkpoint_scores'] for r in subset], float)
        record = dict(canonical_key=key, n=len(subset), random_order=n72.random_mrr(len(subset), cfg['slots']))
        for arm in ['frozen'] + cfg['hn_training_arms']:
            score = matrix @ np.asarray(views[arm])
            order = [r['key'] for r, s in sorted(zip(subset, score), key=lambda pair: (-float(pair[1]), pair[0]['key']))]
            record[arm] = n72.key_rr(order, answer, cfg['slots'])
        records.append(record)
    if not records:
        return dict(n=0, scope='No reached non-singleton formula groups')
    table = pd.DataFrame(records)
    n72.save_frame(table, ctx['out'] / 'np_same_formula_diagnostic.parquet')
    return dict(n=len(table), mrr={arm: float(table[arm].mean()) for arm in ['frozen', 'random_order'] + cfg['hn_training_arms']},
        hard_minus_random=n72.interval(table.hard, table.random, cfg['seed'], cfg['bootstrap_draws']),
        hard_minus_frozen=n72.interval(table.hard, table.frozen, cfg['seed'], cfg['bootstrap_draws']),
        scope='Oracle formula, reached answers, non-singletons only. No truth insertion or inference routing; not a deployed score or a spectrum-blind control.')


def report_cohort(ctx, cases, views, selection, label):
    arms, tables, controls = {}, {}, {}
    policy = selection['common_policy']
    for arm in ['frozen'] + ctx['cfg']['hn_training_arms']:
        arms[arm], tables[arm], predictions = evaluate(ctx, cases, views, arm, policy)
        controls[arm], _, _ = evaluate(ctx, cases, views, arm, dict(mode='ranker', lead=0))
        n72.save_frame(tables[arm], ctx['out'] / f'{label}_{arm}.parquet')
        n72.atomic_json(predictions, ctx['out'] / f'{label}_{arm}_prediction_keys.json')
    per_seed = {}
    for seed in ctx['cfg']['hn_warm_seeds']:
        per_seed[str(seed)] = {arm: evaluate(ctx, cases, views, f'{arm}_{seed}', policy)[0]
                              for arm in ['frozen'] + ctx['cfg']['hn_training_arms']}
    paired = {arm: paired_tables(table, tables['frozen'], ctx['cfg']) for arm, table in tables.items()}
    hard_random = paired_tables(tables['hard'], tables['random'], ctx['cfg'])
    hard_wide = paired_tables(tables['hard'], tables['wide'], ctx['cfg'])
    result = dict(arms=arms, ranker_only=controls, paired_vs_frozen=paired,
                  hard_minus_random=hard_random, hard_minus_wide=hard_wide, per_seed=per_seed)
    n72.atomic_json(result, ctx['out'] / f'{label}_matched_metrics.json')
    print(label, 'MRR, identical fusion:', flush=True)
    print(pd.DataFrame({arm: {p: m[p]['mrr'] for p in ('C1', 'C2', 'C3')} for arm, m in arms.items()}).T, flush=True)
    print(label, 'hard minus random:', hard_random, flush=True)
    return result


def confirmation_gate(ctx, result, selection):
    arm = selection['selected_arm']
    if arm == 'frozen':
        return dict(status='NO_TUNING_GAIN', accepted=False, selected_arm=arm)
    delta = result['paired_vs_frozen'][arm]
    c1 = delta['C1']['estimate'] >= -ctx['cfg']['hn_max_c1_regret']
    c2 = delta['C2']['ci95'][0] > 0.
    return dict(status='CONFIRMATION_GAIN' if c1 and c2 else 'NOT_CONFIRMED',
        accepted=bool(c1 and c2), selected_arm=arm, paired_vs_frozen=delta,
        limitation='C1 point guard is not a noninferiority confidence claim. Original calibration population was used in prior development. No alternative arm is chosen on confirmation.')


def final_report(ctx, report_cases, views, selection, confirmation, history):
    result = report_cohort(ctx, report_cases, views, selection, 'np_report')
    controls = [result['hard_minus_random']['C2'], result['paired_vs_frozen']['hard']['C2']]
    target = ctx['cfg']['hn_minimum_gain']
    if all(r['ci95'][0] >= target for r in controls):
        verdict = ('SUPPORTED_LARGE_HARD_NEGATIVE_GAIN' if confirmation['accepted'] and selection['selected_arm'] == 'hard'
                   else 'DEVELOPMENT_GAIN_NOT_CONFIRMED')
    elif any(r['ci95'][1] < target for r in controls):
        verdict = 'NO_LARGE_HARD_NEGATIVE_GAIN'
    else:
        verdict = 'INCONCLUSIVE_HARD_NEGATIVE_GAIN'
    result.update(verdict=verdict, selection=selection, confirmation=confirmation, training_history=history,
        same_formula_diagnostic=same_formula(ctx, report_cases, views),
        mining=json.loads((ctx['out'] / 'mined_training/summary.json').read_text()),
        c3_audit=json.loads((ctx['out'] / 'np_report_c3_reach_audit.json').read_text()),
        target=ctx['cfg']['target_mrr'], hidden_score=None,
        scope='Fixed original screening, both completed final warm starts, generation off, identical corrected fusion. NP is iterative development. Query-bootstrap intervals do not capture training-seed or policy-selection uncertainty.',
        next_step='Scale only a confirmed paired ranking gain. C3 needs legal candidate generation such as exp_051; this ranker alone cannot establish 0.7.')
    n72.atomic_json(result, ctx['out'] / 'hard_negative_v2_metrics.json')
    return result
