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
* stage 2 adapts on the judge's real predictions with early stopping (exp_105 overfit after 500);
* the ladder (L1/L2 label-using diagnostics, L3 deployable) is scored by the shared judge exactly as
  exp_105, so Gate 1 (exp_107 v2) compares it with every other proposer.

Virtual structures are built from allowed database seeds without labels, as they would be at test
time. exp_121 drops every product already in the pool, blocked absent answers included, so on the
benchmark none equals an answer (conservative: at test time a virtual structure could). The count is
printed as a check and should be 0.
"""
from __future__ import annotations
from pathlib import Path
import math
import time
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io
from .class3_bench import Bench, tanimoto, popcount

REVISION = 1


class Data:
    """Stage-1 structures with cached fingerprints and a fast in-band relative."""

    def __init__(self, bench, table, cfg):
        self.table = table.reset_index(drop=True); self.cfg = cfg; self.pool = bench.pool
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

    def item(self, i, profile, rng):
        from .structure_decoder import sample_soft_fingerprint
        r = self.table.iloc[int(i)]
        packed = self.packed_fp(r.key, r.smiles)
        rel = self.relative(r.key, packed, float(r.mass), rng) if rng.random() >= self.cfg['no_relative_rate'] else None
        return (sample_soft_fingerprint(np.unpackbits(packed), profile, rng), r.formula, rel, r.smiles)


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


def stage1(gen, data, profile, valid, cfg, out, probe):
    """Time-budgeted, resumable training with a recall kill check."""
    from tqdm.auto import tqdm
    torch = gen.torch; t = cfg['exp_id'].replace('_', '')
    checkpoint, best_path = Path(out) / f'{t}_stage1_checkpoint.pt', Path(out) / f'{t}_stage1_best.pt'
    opt = torch.optim.AdamW(gen.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(cfg['seed'])
    state = dict(step=0, elapsed=0., planned=None, best=float('inf'), log=[], probe=None, killed=False, sessions=0)
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location=gen.device, weights_only=False)
        gen.load(ck['model']); opt.load_state_dict(ck['optimizer']); state = ck['state']; rng.bit_generator.state = ck['rng']
        print(f"Resumed stage 1 at step {state['step']:,} after {state['elapsed'] / 3600:.2f} h", flush=True)
    state['sessions'] += 1
    budget = cfg['stage1_hours'] * 3600

    def save():
        torch.save(dict(model=gen.state(), optimizer=opt.state_dict(), state=state, rng=rng.bit_generator.state), checkpoint)
    last_save = time.monotonic(); bar = tqdm(total=state['planned'], initial=state['step'], desc='Qwen scaled stage 1', miniters=20, maxinterval=20)
    while not state['killed'] and state['elapsed'] < budget and not (state['planned'] and state['step'] >= state['planned']):
        tick = time.monotonic(); gen.base.train(); gen.prefix.train()
        for group in opt.param_groups:
            group['lr'] = lr_at(state['step'], state['planned'], cfg)
        batch = [data.item(rng.integers(len(data.table)), profile, rng) for _ in range(cfg['batch'])]
        loss = gen.loss(batch)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
        state['step'] += 1; state['elapsed'] += time.monotonic() - tick; bar.update(1)
        if state['planned'] is None and state['step'] >= cfg['timing_steps']:
            per = state['elapsed'] / state['step']; state['planned'] = int(budget / per)
            bar.total = state['planned']; bar.refresh()
            print(f"\n{per:.3f} s/step over the first {state['step']} steps -> {state['planned']:,} planned steps in "
                  f"{cfg['stage1_hours']} h ({state['planned'] * cfg['batch'] / max(len(data.table), 1):.1f} passes over "
                  f"{len(data.table):,} structures)", flush=True)
        if state['step'] % cfg['validate_every'] == 0:
            gen.base.eval(); gen.prefix.eval()
            with torch.no_grad():
                v = float(np.mean([gen.loss(valid[i:i + cfg['batch']]).item() for i in range(0, len(valid), cfg['batch'])]))
            state['log'].append(dict(step=state['step'], hours=state['elapsed'] / 3600, train_loss=float(loss.item()), validation_loss=v))
            print(f"\nstep {state['step']:,} ({state['elapsed'] / 3600:.2f} h): train {loss.item():.4f} validation {v:.4f}", flush=True)
            if v < state['best']:
                state['best'] = v; torch.save(gen.state(), best_path)
        if state['probe'] is None and state['elapsed'] >= cfg['kill_check_hours'] * 3600:
            state['probe'] = probe(gen)
            print(f"\nKill check at {state['elapsed'] / 3600:.2f} h: {state['probe']}", flush=True)
            state['killed'] = state['probe']['recall_any'] < cfg['kill_min_recall']
            save(); last_save = time.monotonic()
        if time.monotonic() - last_save >= cfg['checkpoint_minutes'] * 60:
            save(); last_save = time.monotonic()
    bar.close(); save()
    if best_path.exists():
        gen.load(torch.load(best_path, map_location=gen.device, weights_only=False))
    return {k: v for k, v in state.items()}


def sample_ladder(gen, bench, judge, ids, levels, cfg, answers):
    """exp_105's ladder: L1 true formula + true fingerprint, L2 true formula + judge fingerprint,
    L3 formula hypotheses + judge fingerprint (deployable). Formula-matched, ranked by count."""
    from tqdm.auto import tqdm
    from .formula_model import parse_formula
    from .structure_decoder import formula_matches
    rows, seconds = [], {lv: 0. for lv in levels}
    gen.base.eval(); gen.prefix.eval()
    for mid in tqdm(ids, desc='Qwen scaled ladder', miniters=5, maxinterval=20):
        rel = (judge.relatives(mid, limit=1).smiles.tolist() or [None])[0]
        hyp = bench.formulas(mid)[:cfg['hypotheses']]
        w = np.exp([h[1] for h in hyp]); w = w / w.sum() if len(hyp) else w
        plans = {}
        if 1 in levels or 2 in levels:
            truth = answers.loc[mid]
            plans[1] = [(np.unpackbits(sd.chemistry(truth.smiles)[-1]).astype(np.float32), truth.formula, 1.)]
            plans[2] = [(judge.fingerprint(mid), truth.formula, 1.)]
        plans[3] = [(judge.fingerprint(mid), f, float(x)) for (f, _), x in zip(hyp, w)]
        for level in levels:
            started = time.monotonic(); counts = {}
            for fp, formula, weight in plans[level]:
                n = max(cfg['min_samples'], int(round(cfg['samples'] * weight))); target = parse_formula(formula)
                for i in range(0, n, cfg['sample_batch']):
                    for s in gen.sample(fp, formula, rel, min(cfg['sample_batch'], n - i)):
                        if cfg['require_formula_match'] and (target is None or not formula_matches(s, target)):
                            continue
                        try:
                            key = sd.chemistry(s)[0]
                        except ValueError:
                            continue
                        c = counts.setdefault(key, [0, s, weight]); c[0] += 1
            seconds[level] += time.monotonic() - started
            ordered = sorted(counts.values(), key=lambda c: (-c[0] - np.log(max(c[2], 1e-6)) * 1e-3, c[1]))
            rows += [dict(molecule_id=mid, smiles=s, proposer=f'qwen_scaled_L{level}', proposer_rank=i + 1, proposer_score=float(c))
                     for i, (c, s, _) in enumerate(ordered)]
    return rows, seconds


def run(cfg, paths, out):
    import torch
    from .class3_bench import require_stages, BENCH_FILES, JUDGE_FILES, completed, finite
    from .class3_judge import Judge
    from .class3_eval import stage_report
    from .qwen_generator import base_model, Generator, train
    from .structure_decoder import soft_error_profile
    from .formula_v2 import override
    started = time.monotonic(); out = Path(out); torch.manual_seed(cfg['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_gpu'] and device != 'cuda':
        raise RuntimeError('exp_123 needs a GPU runtime (G4 recommended)')
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('adaptation.parquet', 'relatives.parquet')})
    bench = Bench(runs['benchmark']); judge = Judge(runs['judge'], device)
    bench, formula_source = override(bench, cfg, paths)
    adapt = pd.read_parquet(runs['judge'] / 'adaptation.parquet'); bench.assert_disjoint(adapt.key, 'adaptation molecules')
    truth = np.stack([np.unpackbits(sd.chemistry(s)[-1]) for s in adapt.smiles]).astype(np.uint8)
    profile = soft_error_profile(truth, np.stack([judge.fingerprint(m) for m in adapt.molecule_id]))
    table, data_info = training_table(bench, cfg, paths)
    print(f"Stage-1 structures: {data_info} | formula hypotheses for L3: {formula_source}", flush=True)
    base, tok, asset = base_model(cfg, paths, device); gen = Generator(base, tok, cfg, device)
    data = Data(bench, table.iloc[cfg['stage1_validation']:], cfg)
    hold = Data(bench, table.iloc[:cfg['stage1_validation']], cfg)
    valid = [hold.item(i, profile, np.random.default_rng(i)) for i in range(len(hold.table))]
    answers = bench.answers().set_index('molecule_id')
    probe_ids = sorted(answers.index[answers.role.eq('calibration') & answers.cohort.eq('absent')])[:cfg['probe_molecules']]

    def probe(g):
        probe_cfg = dict(cfg, samples=cfg['probe_samples'], min_samples=cfg['probe_samples'])
        rows, _ = sample_ladder(g, bench, judge, probe_ids, [1], probe_cfg, answers)
        found = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score'])
        hits = 0
        for mid, grp in found.groupby('molecule_id'):
            keys = {sd.chemistry(s)[0] for s in grp.smiles}
            hits += answers.at[mid, 'answer_key'] in keys
        return dict(level='L1 (true formula + true fingerprint), calibration absent', molecules=len(probe_ids),
                    samples=cfg['probe_samples'], recall_any=hits / max(len(probe_ids), 1), exp105_L1_reference=0.064)
    fit1 = stage1(gen, data, profile, valid, cfg, out, probe)
    if fit1['killed']:
        print(f"KILLED_AT_CHECK: L1 recall {fit1['probe']['recall_any']:.3f} < {cfg['kill_min_recall']}; no proposals written.", flush=True)
        return finite(dict(verdict='KILLED_AT_CHECK', stage1={k: v for k, v in fit1.items() if k != 'log'}, stage1_log=fit1['log'],
                           data=data_info, asset=asset, seconds=time.monotonic() - started))
    rel_of = {m: judge.relatives(m, exclude_key=k, limit=1).smiles.tolist() for m, k in zip(adapt.molecule_id, adapt.key)}
    items2 = [(judge.fingerprint(m), f, (rel_of[m] or [None])[0], s) for m, f, s in zip(adapt.molecule_id, adapt.formula, adapt.smiles)]
    cut = max(1, int(len(items2) * cfg['stage2_validation_fraction'])); valid2, train2 = items2[:cut], items2[cut:]
    rng2 = np.random.default_rng(cfg['seed'] + 2)
    fit2 = train(gen, lambda g: train2[int(g.integers(len(train2)))], cfg['stage2_steps'], cfg['stage2_lr'],
                 dict(cfg, validate_every=cfg['stage2_validate_every']), rng2, valid2, f"{cfg['exp_id'].replace('_', '')}_stage2", out)
    ids = list(bench.queries.molecule_id)[:cfg['molecules_limit'] or None]
    rows, seconds = sample_ladder(gen, bench, judge, ids, cfg['levels'], cfg, answers)
    proposals = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score'])
    info = {f'qwen_scaled_L{lv}': dict(kind='generator', deployable=lv == 3, uses_labels=lv < 3, seconds=seconds[lv], molecules=len(ids),
            imported_exposure='unknown (pretraining corpus undisclosed)') for lv in cfg['levels']}
    metrics = stage_report(cfg, paths, out, 'qwen_scaled', proposals, info, dict(
        asset=asset, data=data_info, formula_source=formula_source, stage1={k: v for k, v in fit1.items() if k != 'log'},
        stage1_log=fit1['log'], stage2=fit2, seconds_total=time.monotonic() - started))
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
