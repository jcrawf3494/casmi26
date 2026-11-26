"""exp_123: the exp_105 Qwen generator trained at scale, with a kill check (Author: J).

exp_105 reached only 6.4% of absent answers even with the TRUE formula and fingerprint (L1), after
20,000 steps x 16 on 418k structures (under one pass), with validation loss still falling. This
stage keeps exp_105's model and conditioning (Qwen3-0.6B + LoRA, fingerprint prefix, formula and
one relative in the prompt) and changes the budget and the data:

* stage 1 trains on EVERY allowed pool structure (train role + COCONUT, all benchmark molecules
  removed) plus the exp_121 virtual structures (one/two mined edits of allowed pool seeds), with a
  wider LoRA, a larger batch and a time budget (``stage1_hours``) instead of a step count;
* it checkpoints every ``checkpoint_minutes`` so a Colab disconnect resumes (set
  CONFIG['resume_run'] to the same run folder and Run All);
* after ``kill_check_hours`` it measures L1 recall on calibration-role absent molecules; below
  ``kill_min_recall`` it stops (verdict KILLED_AT_CHECK) and writes no proposals;
* stage 2 adapts on the judge's real predictions with validation-based early stopping;
* the ladder (L1/L2 label-using diagnostics, L3 deployable) saves batches of molecules so that
  a disconnect does not discard completed work. Gate 1 (exp_107 v2) reads the shared stage output.

Virtual structures are built from allowed database seeds without labels, as they would be at test
time. exp_121 drops every product already in the pool, blocked absent answers included, so on the
benchmark none equals an answer (conservative: at test time a virtual structure could). The count is
printed as a check and should be 0.
"""
from __future__ import annotations
from pathlib import Path
import math
import os
import time
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io
from .class3_bench import Bench, tanimoto, popcount

REVISION = 2


class Data:
    """Stage-1 structures with cached fingerprints and a fast in-band relative."""

    def __init__(self, bench, table, cfg):
        self.keys_train = table.key.to_numpy()
        self.smiles_train = table.smiles.to_numpy()
        self.formulas_train = table.formula.to_numpy()
        self.masses_train = table.mass.to_numpy()
        self.cfg, self.pool = cfg, bench.pool
        self.packed = np.asarray(bench.pool.packed); self.pop = popcount(self.packed)
        self.allowed = ~bench.blocked; self.keys = np.asarray(bench.pool.keys, dtype=object)
        self.smiles = bench.pool.frame.smiles.to_numpy(); self.fp_cache = {}

    def packed_fp(self, key, smiles):
        row = self.pool.at.get(key)
        if row is not None:
            return np.asarray(self.packed[row])
        fp = self.fp_cache.get(key)
        if fp is None:
            fp = sd.chemistry(smiles)[-1]
            if len(self.fp_cache) < self.cfg['fingerprint_cache']:
                self.fp_cache[key] = fp
        return fp

    def relative(self, key, packed, mass, rng):
        lo, hi = np.searchsorted(self.pool.mass, mass - self.cfg['relative_band_da']), np.searchsorted(self.pool.mass, mass + self.cfg['relative_band_da'])
        if hi <= lo:
            return None
        ids = rng.integers(lo, hi, size=min(self.cfg['relative_candidates'], hi - lo))
        ids = ids[self.allowed[ids] & (self.keys[ids] != key)]
        if not len(ids):
            return None
        sim = tanimoto(packed, self.packed[ids], self.pop[ids])
        return self.smiles[int(ids[int(np.argmax(sim))])]

    def __len__(self):
        return len(self.keys_train)

    def item(self, i, profile, rng):
        from .structure_decoder import sample_soft_fingerprint
        key, smiles = self.keys_train[i], self.smiles_train[i]
        packed = self.packed_fp(key, smiles)
        rel = None
        if rng.random() >= self.cfg['no_relative_rate']:
            rel = self.relative(key, packed, float(self.masses_train[i]), rng)
        return (sample_soft_fingerprint(np.unpackbits(packed), profile, rng), self.formulas_train[i], rel, smiles)


def training_table(bench, cfg, paths):
    """Real allowed structures (benchmark keys removed) plus exp_121 virtual structures."""
    from .class3_bench import upstream
    columns = ['key', 'smiles', 'formula', 'mass']
    real = pd.concat([bench.cache.mol[bench.cache.mol.role.eq('train')][columns], bench.pool.frame[columns]]).drop_duplicates('key')
    real = real[~real.key.isin(list(bench.benchmark_keys)) & real.smiles.str.len().le(cfg['max_smiles_chars'])]
    bench.assert_disjoint(real.key, 'Qwen scaled stage-1 real structures')
    info = dict(real=len(real), virtual=0, virtual_matching_absent_answers=None)
    parts = [real.assign(origin='real')]
    if cfg['virtual_structures']:
        folder = upstream(cfg, paths, 'mined_edits')
        record = io.read_json(folder / 'complete.json')['metrics']
        virtual = pd.read_parquet(folder / record['virtual_file'])
        virtual = virtual[~virtual.key.isin(real.key) & virtual.smiles.str.len().le(cfg['max_smiles_chars'])]
        virtual = virtual.sample(n=min(len(virtual), cfg['virtual_structures']), random_state=cfg['seed'])
        # Evaluation-only count: virtual structures that happen to equal an absent-cohort answer.
        info.update(virtual=len(virtual), virtual_matching_absent_answers=int(virtual.key.isin(list(bench.blocked_keys)).sum()))
        parts.append(virtual[columns].assign(origin='virtual'))
    table = pd.concat(parts, ignore_index=True)
    table = table.sample(frac=1., random_state=cfg['seed']).reset_index(drop=True)
    return table, info


def lr_at(step, planned, cfg):
    warm = min(1., step / max(cfg['warmup_steps'], 1))
    if not planned:
        return cfg['lr'] * warm
    progress = min(1., step / planned)
    return cfg['lr'] * warm * (cfg['min_lr_fraction'] + (1 - cfg['min_lr_fraction']) * .5 * (1 + math.cos(math.pi * progress)))


def save_torch(torch, record, path):
    tmp = path.with_name(path.name + '.tmp')
    torch.save(record, tmp)
    os.replace(tmp, path)


def fit_paths(cfg, out, stage):
    prefix = cfg['exp_id'].replace('_', '') + '_' + stage
    return out / f'{prefix}_checkpoint.pt', out / f'{prefix}_best.pt'


def fit(gen, draw, valid, cfg, out, stage, probe=None):
    """Train from a recoverable checkpoint, or restore the finished stage directly."""
    from tqdm.auto import tqdm

    torch = gen.torch
    checkpoint, best_path = fit_paths(cfg, out, stage)
    if best_path.exists():
        done = torch.load(best_path, map_location='cpu', weights_only=False)
        gen.load(done['model'])
        print(f"{stage}: restored finished weights at step {done['state']['best_step']:,}", flush=True)
        return done['state']

    timed = stage == 'stage1'
    lr = cfg['lr'] if timed else cfg['stage2_lr']
    validate_every = cfg['validate_every'] if timed else cfg['stage2_validate_every']
    checkpoint_every = cfg['checkpoint_minutes'] if timed else cfg['stage2_checkpoint_minutes']
    budget = cfg['stage1_hours'] * 3600 if timed else None
    max_steps = None if timed else cfg['stage2_steps']
    parameters = gen.parameters()
    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(cfg['seed'] if timed else cfg['seed'] + 2)
    state = dict(step=0, elapsed=0., batch_seconds=0., gpu_seconds=0., validation_seconds=0.,
                 planned=None, best=None, best_step=None, stale_checks=0, log=[], probe=None,
                 stop_reason=None, sessions=0, peak_gib=0.)
    best_model = None
    on_cuda = gen.device == 'cuda'
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        gen.load(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        state, best_model = ck['state'], ck['best_model']
        rng.bit_generator.state = ck['rng']
        torch.set_rng_state(ck['torch_rng'])
        if on_cuda:
            torch.cuda.set_rng_state(ck['cuda_rng'])
        del ck
        print(f"{stage}: resumed at step {state['step']:,} ({state['elapsed'] / 3600:.2f} training hours)", flush=True)

    def save_progress():
        save_torch(torch, dict(model=gen.state(), optimizer=opt.state_dict(), state=state,
                               best_model=best_model, rng=rng.bit_generator.state,
                               torch_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state() if on_cuda else None), checkpoint)

    def validate(loss):
        nonlocal best_model
        tick = time.monotonic()
        gen.base.eval()
        gen.prefix.eval()
        with torch.inference_mode():
            losses = [gen.loss(valid[i:i + cfg['batch']]).item() for i in range(0, len(valid), cfg['batch'])]
        value = float(np.average(losses, weights=[min(cfg['batch'], len(valid) - i)
                                                  for i in range(0, len(valid), cfg['batch'])]))
        if not math.isfinite(value):
            raise RuntimeError(f'{stage} validation loss is non-finite at step {state["step"]:,}.')
        state['log'].append(dict(step=state['step'], hours=state['elapsed'] / 3600,
                                 train_loss=float(loss.item()), validation_loss=value))
        print(f"{stage} step {state['step']:,}: validation loss {value:.4f}", flush=True)
        if state['best'] is None or value < state['best']:
            best_model = {section: {key: tensor.detach().to('cpu', copy=True) for key, tensor in weights.items()}
                          for section, weights in gen.state().items()}
            state.update(best=value, best_step=state['step'], stale_checks=0)
        else:
            state['stale_checks'] += 1
        state['validation_seconds'] += time.monotonic() - tick

    def run_probe_if_due():
        if not timed or state['probe'] is not None or state['elapsed'] < cfg['kill_check_hours'] * 3600:
            return
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if on_cuda else []):
            state['probe'] = probe(gen)
        print(f"Kill check at {state['elapsed'] / 3600:.2f} training hours: {state['probe']}", flush=True)
        if state['probe']['recall_any'] < cfg['kill_min_recall']:
            state['stop_reason'] = 'recall_gate'
        elif state['elapsed'] >= budget:
            state['stop_reason'] = 'budget'
        save_progress()

    state['sessions'] += 1
    if state['stop_reason'] is None:
        run_probe_if_due()
    last_save = time.monotonic()
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    with tqdm(total=budget if timed else max_steps,
              initial=state['elapsed'] if timed else state['step'],
              desc=f'Qwen {stage}', unit='s' if timed else 'step', miniters=5, maxinterval=20) as bar:
        while state['stop_reason'] is None:
            tick = time.monotonic()
            gen.base.train()
            gen.prefix.train()
            if timed:
                for group in opt.param_groups:
                    group['lr'] = lr_at(state['step'], state['planned'], cfg)
            batch = [draw(rng) for _ in range(cfg['batch'])]
            model_batch = gen.batch(batch)
            prepared = time.monotonic()
            loss = gen.loss_from_batch(model_batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            opt.step()
            if on_cuda:
                torch.cuda.synchronize()
                state['peak_gib'] = max(state['peak_gib'], torch.cuda.max_memory_allocated() / 2**30)
            finished = time.monotonic()
            duration = finished - tick
            state['step'] += 1
            state['elapsed'] += duration
            state['batch_seconds'] += prepared - tick
            state['gpu_seconds'] += finished - prepared
            bar.update(duration if timed else 1)
            if timed and state['planned'] is None and state['step'] >= cfg['timing_steps']:
                state['planned'] = max(state['step'], int(budget * state['step'] / state['elapsed']))
                batch_pct = 100 * state['batch_seconds'] / state['elapsed']
                throughput = cfg['batch'] * state['step'] / state['elapsed']
                print(f"Stage 1: {throughput:.1f} structures/s, {batch_pct:.0f}% preparing batches, "
                      f"{state['peak_gib']:.1f} GiB peak CUDA allocation, "
                      f"~{state['planned']:,} steps projected for the LR schedule.", flush=True)
            reached_limit = state['elapsed'] >= budget if timed else state['step'] >= max_steps
            probe_due = timed and state['probe'] is None and state['elapsed'] >= cfg['kill_check_hours'] * 3600
            if state['step'] % validate_every == 0 or reached_limit or (probe_due and best_model is None):
                validate(loss)
            if probe_due:
                save_progress()
                run_probe_if_due()
                last_save = time.monotonic()
            if state['stop_reason'] is None:
                if reached_limit:
                    state['stop_reason'] = 'budget'
                elif not timed and state['stale_checks'] >= cfg['stage2_patience']:
                    state['stop_reason'] = 'validation_plateau'
            if (state['stop_reason'] and not probe_due) or time.monotonic() - last_save >= checkpoint_every * 60:
                save_progress()
                last_save = time.monotonic()
    save_torch(torch, dict(model=best_model, state=state), best_path)
    gen.load(best_model)
    print(f"{stage}: {state['stop_reason']} after {state['step']:,} steps; "
          f"selected step {state['best_step']:,}", flush=True)
    return state


def sample_ladder(gen, bench, judge, ids, levels, cfg, answers, progress=None):
    """Sample per molecule, committing independent groups that can be reused on resume."""
    from functools import lru_cache
    from tqdm.auto import tqdm
    from .formula_model import parse_formula
    from .metric import smiles_to_inchikey14
    from .structure_decoder import formula_matches

    @lru_cache(maxsize=cfg['generation_cache'])
    def checked_key(smiles, target):
        if cfg['require_formula_match']:
            if target is None or not formula_matches(smiles, target):
                return None
        return smiles_to_inchikey14(smiles)

    rows, seconds = [], dict.fromkeys(levels, 0.)
    gen.base.eval()
    gen.prefix.eval()
    chunk = cfg['ladder_checkpoint_molecules']
    with tqdm(total=len(ids), desc='Qwen scaled ladder', miniters=5, maxinterval=20) as bar:
        for start in range(0, len(ids), chunk):
            batch = ids[start:start + chunk]
            path = progress / f'exp123_ladder_{start:06d}.json' if progress is not None else None
            if path is not None and path.exists():
                record = io.read_json(path)
                if record['ids'] != batch:
                    raise ValueError(f'Molecule order changed since saving {path}')
            else:
                record = dict(ids=batch, rows=[], seconds=dict.fromkeys(map(str, levels), 0.))
                for index, mid in enumerate(batch, start=start):
                    rel = (judge.relatives(mid, limit=1).smiles.tolist() or [None])[0]
                    fp = judge.fingerprint(mid) if 2 in levels or 3 in levels else None
                    plans = {}
                    if 1 in levels:
                        truth = answers.loc[mid]
                        true_fp = np.unpackbits(sd.chemistry(truth.smiles)[-1]).astype(np.float32)
                        plans[1] = [(true_fp, truth.formula, 1.)]
                    if 2 in levels:
                        plans[2] = [(fp, answers.at[mid, 'formula'], 1.)]
                    if 3 in levels:
                        hyp = bench.formulas(mid)[:cfg['hypotheses']]
                        weights = np.exp([h[1] for h in hyp])
                        if len(weights):
                            weights /= weights.sum()
                        plans[3] = [(fp, f, float(w)) for (f, _), w in zip(hyp, weights)]
                    for level in levels:
                        gen.torch.manual_seed(cfg['seed'] + 3 * index + level)
                        started = time.monotonic()
                        counts = {}
                        for condition, formula, weight in plans[level]:
                            target = parse_formula(formula)
                            target = tuple(int(n) for n in target) if target is not None else None
                            if target is None and cfg['require_formula_match']:
                                continue
                            n = max(cfg['min_samples'], int(round(cfg['samples'] * weight)))
                            for i in range(0, n, cfg['sample_batch']):
                                draws = gen.sample(condition, formula, rel, min(cfg['sample_batch'], n - i))
                                for smiles in draws:
                                    key = checked_key(smiles, target)
                                    if key:
                                        candidate = counts.setdefault(key, [0, smiles, weight])
                                        candidate[0] += 1
                        ordered = sorted(counts.values(), key=lambda c: (-c[0] - np.log(max(c[2], 1e-6)) * 1e-3, c[1]))
                        record['rows'].extend(dict(molecule_id=mid, smiles=smiles, proposer=f'qwen_scaled_L{level}',
                                                   proposer_rank=i, proposer_score=float(count))
                                              for i, (count, smiles, _) in enumerate(ordered, start=1))
                        record['seconds'][str(level)] += time.monotonic() - started
                if path is not None:
                    io.write_json(path, record)
            rows.extend(record['rows'])
            for level in levels:
                seconds[level] += record['seconds'][str(level)]
            bar.update(len(batch))
    return rows, seconds


def pinned_inputs(cfg, paths, out):
    from .class3_bench import require_stages, BENCH_FILES, JUDGE_FILES

    record = out / 'exp123_inputs.json'
    if record.exists():
        cfg = {**cfg, **io.read_json(record)}
    stages = {'benchmark': BENCH_FILES,
              'judge': JUDGE_FILES + ('adaptation.parquet', 'relatives.parquet')}
    if cfg['virtual_structures']:
        stages['mined_edits'] = ('complete.json',)
    if cfg['use_formula_v2']:
        stages['formula_v2'] = ('complete.json',)
    runs = require_stages(cfg, paths, stages)
    pins = {name + '_run': str(path.resolve()) for name, path in runs.items()}
    if not record.exists():
        io.write_json(record, pins)
    return {**cfg, **pins}, runs


def validate_config(cfg):
    positive = ('batch', 'timing_steps', 'validate_every', 'stage1_hours', 'stage1_validation',
                'kill_check_hours', 'probe_molecules', 'probe_samples', 'checkpoint_minutes',
                'stage2_steps', 'stage2_validate_every', 'stage2_patience', 'stage2_checkpoint_minutes', 'samples',
                'sample_batch', 'ladder_checkpoint_molecules')
    for name in positive:
        if cfg[name] <= 0:
            raise ValueError(f'CONFIG[{name!r}] must be positive.')
    if cfg['kill_check_hours'] > cfg['stage1_hours']:
        raise ValueError('The recall check must fall within the stage 1 training budget.')


def run(cfg, paths, out):
    import torch
    from .class3_bench import finite
    from .class3_judge import Judge
    from .class3_eval import stage_report
    from .qwen_generator import base_model, Generator
    from .structure_decoder import soft_error_profile
    from .formula_v2 import override

    started = time.monotonic()
    out = Path(out)
    validate_config(cfg)
    if (out / 'complete.json').exists():
        print('Using the completed ladder evaluation in this run folder.', flush=True)
        print_ladder(out, cfg)
        return io.read_json(out / 'complete.json')['metrics']
    torch.manual_seed(cfg['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_gpu'] and (device != 'cuda' or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError('exp_123 needs a CUDA runtime with native BF16. Use a Colab G4 or A100.')
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)",
              flush=True)
    cfg, runs = pinned_inputs(cfg, paths, out)
    bench = Bench(runs['benchmark'])
    judge = Judge(runs['judge'], device)
    report_hypotheses = bench.hypotheses
    bench, formula_source = override(bench, cfg, paths)
    print(f'Formula hypotheses for L3: {formula_source}', flush=True)

    done1 = fit_paths(cfg, out, 'stage1')[1]
    done2 = fit_paths(cfg, out, 'stage2')[1]
    answers = bench.answers().set_index('molecule_id')
    probe_ids = sorted(answers.index[answers.role.eq('calibration') & answers.cohort.eq('absent')])[:cfg['probe_molecules']]
    if not done1.exists() and not probe_ids:
        raise ValueError('The recall check needs calibration-role absent molecules.')
    base, tok, asset = base_model(cfg, paths, device)
    gen = Generator(base, tok, cfg, device)
    adapt, data, draw1, valid = None, None, None, []
    if not done1.exists() or not done2.exists():
        adapt = pd.read_parquet(runs['judge'] / 'adaptation.parquet')
        bench.assert_disjoint(adapt.key, 'adaptation molecules')
        cut = max(1, int(len(adapt) * cfg['stage2_validation_fraction']))
        if len(adapt) <= cut:
            raise ValueError('Stage 2 needs both training and validation adaptation molecules.')
    if not done1.exists():
        truth = np.stack([np.unpackbits(sd.chemistry(s)[-1]) for s in adapt.smiles]).astype(np.uint8)
        profile = soft_error_profile(truth, np.stack([judge.fingerprint(m) for m in adapt.molecule_id]))
        table, data_info = training_table(bench, cfg, paths)
        print(f'Stage-1 structures: {data_info}', flush=True)
        data = Data(bench, table.iloc[cfg['stage1_validation'] :], cfg)
        hold = Data(bench, table.iloc[:cfg['stage1_validation']], cfg)
        if not len(data) or not len(hold):
            raise ValueError('Stage 1 needs both training and validation structures.')
        valid = [hold.item(i, profile, np.random.default_rng(i)) for i in range(len(hold))]
        del hold, table
        io.write_json(out / 'exp123_training_data.json', data_info)

        def draw1(rng):
            return data.item(rng.integers(len(data)), profile, rng)

    def probe(g):
        probe_cfg = dict(cfg, samples=cfg['probe_samples'], min_samples=cfg['probe_samples'])
        rows, _ = sample_ladder(g, bench, judge, probe_ids, [1], probe_cfg, answers,
                                progress=out / 'exp123_probe')
        from .metric import smiles_to_inchikey14
        hits = {row['molecule_id'] for row in rows
                if smiles_to_inchikey14(row['smiles']) == answers.at[row['molecule_id'], 'answer_key']}
        return dict(level='L1 (true formula + true fingerprint), calibration absent', molecules=len(probe_ids),
                    samples=cfg['probe_samples'], recall_any=len(hits) / max(len(probe_ids), 1), exp105_L1_reference=0.064)

    if done2.exists():
        fit1 = torch.load(done1, map_location='cpu', weights_only=False)['state']
    else:
        fit1 = fit(gen, draw1, valid, cfg, out, 'stage1', probe)
    del data, draw1, valid
    data_info = io.read_json(out / 'exp123_training_data.json')
    report = dict(data=data_info, asset=asset, formula_source=formula_source,
                  stage1={k: v for k, v in fit1.items() if k != 'log'}, stage1_log=fit1['log'])
    if fit1['stop_reason'] == 'recall_gate':
        print(f"KILLED_AT_CHECK: L1 recall {fit1['probe']['recall_any']:.3f} < {cfg['kill_min_recall']:.2f}", flush=True)
        return finite(dict(verdict='KILLED_AT_CHECK', seconds_session=time.monotonic() - started, **report))

    draw2, valid2 = None, []
    if not done2.exists():
        items2 = []
        for row in adapt.itertuples(index=False):
            relatives = judge.relatives(row.molecule_id, exclude_key=row.key, limit=1)
            relative = (relatives.smiles.tolist() or [None])[0]
            items2.append((judge.fingerprint(row.molecule_id), row.formula, relative, row.smiles))
        valid2, train2 = items2[:cut], items2[cut:]

        def draw2(rng):
            return train2[rng.integers(len(train2))]

    fit2 = fit(gen, draw2, valid2, cfg, out, 'stage2')
    ids = list(bench.queries.molecule_id)[:cfg['molecules_limit'] or None]
    rows, seconds = sample_ladder(gen, bench, judge, ids, cfg['levels'], cfg, answers, progress=out)
    del gen, base, tok
    proposals = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score'])
    info = {f'qwen_scaled_L{lv}': dict(kind='generator', deployable=lv == 3, uses_labels=lv < 3, seconds=seconds[lv],
                                      molecules=len(ids), imported_exposure='unknown (pretraining corpus undisclosed)')
            for lv in cfg['levels']}
    bench.hypotheses = report_hypotheses
    metrics = stage_report(cfg, paths, out, 'qwen_scaled', proposals, info,
                           dict(report, stage2=fit2, seconds_session=time.monotonic() - started),
                           bench=bench, judge=judge)
    print_ladder(out, cfg)
    return metrics


def print_ladder(out, cfg):
    evaluation = io.read_json(Path(out) / 'evaluation.json'); rows = []
    for name, r in evaluation.items():
        rec = r['recall'].get(name, {})
        rows.append(dict(proposer=name, absent_any=rec.get('absent', {}).get('any'), absent_at1=rec.get('absent', {}).get('at1'),
                         present_any=rec.get('present', {}).get('any'), report_delta=r['paired_vs_baseline'].get('delta'),
                         ci95=r['paired_vs_baseline'].get('ci95'),
                         c3_mrr=r['report_merged'].get('novelty_proxy', {}).get('C3', {}).get('mrr25'),
                         c2_mrr=r['report_merged'].get('novelty_proxy', {}).get('C2', {}).get('mrr25'),
                         rank1_lost=r['damage']['baseline_rank1_lost'], s_per_molecule=r['runtime'].get('seconds_per_molecule')))
    print('Ladder (exp_105 for reference: absent recall L1 0.064, L2 0.054, L3 0.032; report delta L3 +0.0057):', flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
