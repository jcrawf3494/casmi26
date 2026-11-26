"""exp_105: Qwen3-0.6B + LoRA structure generator conditioned on fingerprint, formula and a relative (Author: J).

The official pretrained Qwen/Qwen3-0.6B (Apache-2.0) is loaded only when CONFIG records J's
provenance working assumption, because its pretraining corpus is undisclosed and NIST gradient
provenance remains open. Conditioning:
  * a 2048-bit Morgan fingerprint, mapped by an MLP to ``prefix_tokens`` soft prefix embeddings;
  * prompt text with the formula and one relative's SMILES (or ``none``);
  * targets are metric-canonical, stereo-free SMILES (``sprint_data.chemistry``).

Stage 1 trains on 074 train-role molecules plus COCONUT pool structures, minus every benchmark
key, with fingerprints sampled from the empirical error profile of the judge's REAL out-of-sample
predictions on the adaptation molecules (``structure_decoder.soft_error_profile``).
Stage 2 adapts on those adaptation molecules with the judge's real predicted fingerprints and
real judge relatives (own key excluded). The three-level ladder is then measured on the benchmark.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io
from .class3_bench import Bench, upstream, locate, tanimoto, popcount


def prompt(formula, relative):
    return f'Formula: {formula}\nRelative: {relative or "none"}\nSMILES:'


def base_model(cfg, paths, device):
    if not cfg.get('provenance_working_assumption'):
        raise ValueError('Qwen3-0.6B NIST gradient provenance is unresolved. Set CONFIG["provenance_working_assumption"] '
                         'only on J\'s explicit decision (recorded in PROJECT_STATE).')
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    folder = locate(paths.WORK, cfg['model_dir'])
    snapshot = cfg.get('model_snapshot')
    if snapshot:
        folder = locate(paths.WORK, snapshot); commit = io.read_json(folder / 'snapshot.json')['commit'] if (folder / 'snapshot.json').exists() else 'recorded upstream'
    else:
        commit = HfApi().model_info(cfg['model_id'], revision=cfg['model_revision']).sha
        snapshot_download(cfg['model_id'], revision=commit, local_dir=folder)
        io.write_json(folder / 'snapshot.json', dict(model_id=cfg['model_id'], commit=commit))
    tok = AutoTokenizer.from_pretrained(folder)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=dtype).to(device)
    if cfg['gradient_checkpointing']:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=cfg['lora_rank'], lora_alpha=cfg['lora_alpha'], lora_dropout=cfg['lora_dropout'],
        target_modules=cfg['lora_targets'], task_type='CAUSAL_LM'))
    return model, tok, dict(model_id=cfg['model_id'], commit=commit, folder=str(folder))


class Generator:
    def __init__(self, base, tok, cfg, device):
        import torch
        from torch import nn
        self.base, self.tok, self.cfg, self.device = base, tok, cfg, device
        hidden = base.get_input_embeddings().weight.shape[1]; self.k = cfg['prefix_tokens']; self.hidden = hidden
        self.prefix = nn.Sequential(nn.Linear(2048, cfg['prefix_hidden']), nn.GELU(), nn.Linear(cfg['prefix_hidden'], self.k * hidden)).to(device)
        self.torch = torch

    def parameters(self):
        return [p for p in self.base.parameters() if p.requires_grad] + list(self.prefix.parameters())

    def _embed(self, fp, ids):
        tok = self.base.get_input_embeddings()(ids)
        pre = self.prefix(fp).view(len(fp), self.k, self.hidden).to(tok.dtype)
        return self.torch.cat([pre, tok], 1)

    def batch(self, items):
        """items: (fp, formula, relative, target). Loss only on target tokens."""
        torch = self.torch; ids, labels = [], []
        prompts = [prompt(formula, relative) for _, formula, relative, _ in items]
        targets = [' ' + target + '\n' for _, _, _, target in items]
        prompt_ids = self.tok(prompts, add_special_tokens=False).input_ids
        target_ids = self.tok(targets, add_special_tokens=False).input_ids
        for p, target in zip(prompt_ids, target_ids):
            t = target + [self.tok.eos_token_id]
            ids.append(p + t); labels.append([-100] * len(p) + t)
        n = max(map(len, ids)); pad = self.tok.pad_token_id
        mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids], device=self.device)
        ids_t = torch.tensor([x + [pad] * (n - len(x)) for x in ids], device=self.device)
        lab = torch.tensor([x + [-100] * (n - len(x)) for x in labels], device=self.device)
        fp = torch.as_tensor(np.stack([i[0] for i in items]), dtype=torch.float32, device=self.device)
        return fp, ids_t, mask, lab

    def loss(self, items):
        return self.loss_from_batch(self.batch(items))

    def loss_from_batch(self, batch):
        torch = self.torch; fp, ids, mask, lab = batch
        e = self._embed(fp, ids); b = len(fp)
        mask = torch.cat([torch.ones(b, self.k, dtype=mask.dtype, device=self.device), mask], 1)
        lab = torch.cat([torch.full((b, self.k), -100, dtype=lab.dtype, device=self.device), lab], 1)
        return self.base(inputs_embeds=e, attention_mask=mask, labels=lab, use_cache=False).loss

    def sample(self, fp, formula, relative, n):
        torch = self.torch
        ids = torch.tensor([self.tok(prompt(formula, relative), add_special_tokens=False).input_ids], device=self.device)
        with torch.inference_mode():
            e = self._embed(torch.as_tensor(fp[None], dtype=torch.float32, device=self.device), ids)
            out = self.base.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=self.device),
                do_sample=True, temperature=self.cfg['temperature'], top_p=self.cfg['top_p'], max_new_tokens=self.cfg['max_new_tokens'],
                num_return_sequences=n, pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        return [t.strip().split('\n')[0].strip() for t in self.tok.batch_decode(out, skip_special_tokens=True)]

    def state(self):
        from peft import get_peft_model_state_dict
        return dict(lora=get_peft_model_state_dict(self.base), prefix=self.prefix.state_dict())

    def load(self, state):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.base, state['lora']); self.prefix.load_state_dict(state['prefix'])


class Relatives:
    """Stage-1 relative: nearest of a random allowed sample in a mass band, never the molecule itself."""

    def __init__(self, bench, cfg):
        self.pool = bench.pool; self.packed = np.asarray(bench.pool.packed); self.pop = popcount(self.packed)
        self.allowed = ~bench.blocked; self.cfg = cfg; self.keys = np.asarray(bench.pool.keys, dtype=object)

    def __call__(self, key, smiles, mass, rng):
        lo, hi = np.searchsorted(self.pool.mass, mass - self.cfg['relative_band_da']), np.searchsorted(self.pool.mass, mass + self.cfg['relative_band_da'])
        if hi <= lo:
            return None
        ids = rng.integers(lo, hi, size=min(self.cfg['relative_candidates'], hi - lo))
        ids = ids[self.allowed[ids] & (self.keys[ids] != key)]
        if not len(ids):
            return None
        sim = tanimoto(sd.chemistry(smiles)[-1], self.packed[ids], self.pop[ids])
        return self.pool.frame.smiles.iat[int(ids[int(np.argmax(sim))])]


def stage1_records(bench, cfg, rng):
    mol = bench.cache.mol[bench.cache.mol.role.eq('train')][['key', 'smiles', 'formula', 'mass']]
    pool = bench.pool.frame; ext = pool[pool.source.eq('external')]
    ext = ext.iloc[rng.permutation(len(ext))[:cfg['coconut_structures']]][['key', 'smiles', 'formula', 'mass']]
    table = pd.concat([mol, ext]).drop_duplicates('key')
    table = table[~table.key.isin(list(bench.benchmark_keys))]
    table = table[table.smiles.str.len() <= cfg['max_smiles_chars']].reset_index(drop=True)
    bench.assert_disjoint(table.key, 'Qwen stage-1 structures')
    return table


def train(gen, sample_fn, steps, lr, cfg, rng, valid, tag, out):
    from tqdm.auto import tqdm
    torch = gen.torch; opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    log, best = [], float('inf'); path = Path(out) / f'{tag}.pt'
    for step in tqdm(range(1, steps + 1), desc=f'Qwen {tag}', miniters=20, maxinterval=20):
        gen.base.train(); gen.prefix.train()
        loss = gen.loss([sample_fn(rng) for _ in range(cfg['batch'])])
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
        if step % cfg['validate_every'] == 0 or step == steps:
            gen.base.eval(); gen.prefix.eval()
            with torch.no_grad():
                v = float(np.mean([gen.loss(valid[i:i + cfg['batch']]).item() for i in range(0, len(valid), cfg['batch'])]))
            log.append(dict(step=step, train_loss=float(loss.item()), validation_loss=v))
            if v < best:
                best = v; torch.save(gen.state(), path)
    gen.load(torch.load(path, map_location=gen.device, weights_only=False))
    return dict(log=log, best_validation_loss=best)


def ladder(cfg, paths, out):
    import torch
    from tqdm.auto import tqdm
    from .class3_judge import Judge
    from .class3_eval import stage_report
    from .structure_decoder import soft_error_profile, sample_soft_fingerprint
    out = Path(out); rng = np.random.default_rng(cfg['seed']); torch.manual_seed(cfg['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_gpu'] and device != 'cuda':
        raise RuntimeError('exp_105 needs a GPU runtime (A100 recommended)')
    from .class3_bench import BENCH_FILES, JUDGE_FILES, require_stages
    # Both upstream runs, and the judge tables the reporting tail reads, are checked here.
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES,
        'judge': JUDGE_FILES + ('adaptation.parquet', 'relatives.parquet')})
    bench = Bench(runs['benchmark']); folder = runs['judge']; judge = Judge(folder, device)
    adapt = pd.read_parquet(folder / 'adaptation.parquet'); bench.assert_disjoint(adapt.key, 'adaptation molecules')
    truth = np.stack([np.unpackbits(sd.chemistry(s)[-1]) for s in adapt.smiles]).astype(np.uint8)
    pred = np.stack([judge.fingerprint(m) for m in adapt.molecule_id])
    profile = soft_error_profile(truth, pred)
    base, tok, asset = base_model(cfg, paths, device); gen = Generator(base, tok, cfg, device)
    structures = stage1_records(bench, cfg, rng); relatives = Relatives(bench, cfg)
    hold = structures.iloc[:cfg['stage1_validation']]; structures = structures.iloc[cfg['stage1_validation']:]

    def s1_item(r, g):
        bits = np.unpackbits(sd.chemistry(r.smiles)[-1])
        rel = relatives(r.key, r.smiles, r.mass, g) if g.random() >= cfg['no_relative_rate'] else None
        return (sample_soft_fingerprint(bits, profile, g), r.formula, rel, r.smiles)
    valid1 = [s1_item(r, np.random.default_rng(i)) for i, r in enumerate(hold.itertuples(index=False))]
    fit1 = dict(skipped=True) if cfg['stage1_steps'] == 0 else train(gen, lambda g: s1_item(structures.iloc[int(g.integers(len(structures)))], g),
        cfg['stage1_steps'], cfg['lr'], cfg, rng, valid1, 'stage1', out)
    rel_of = {m: judge.relatives(m, exclude_key=k, limit=1).smiles.tolist() for m, k in zip(adapt.molecule_id, adapt.key)}
    items2 = [(judge.fingerprint(m), f, (rel_of[m] or [None])[0], s) for m, f, s in zip(adapt.molecule_id, adapt.formula, adapt.smiles)]
    cut = max(1, int(len(items2) * cfg['stage2_validation_fraction'])); valid2, train2 = items2[:cut], items2[cut:]
    fit2 = train(gen, lambda g: train2[int(g.integers(len(train2)))], cfg['stage2_steps'], cfg['stage2_lr'], cfg, rng, valid2, 'stage2', out)
    answers = bench.answers().set_index('molecule_id'); rows = []; seconds = {1: 0., 2: 0., 3: 0.}
    from .formula_model import parse_formula
    from .structure_decoder import formula_matches
    gen.base.eval(); gen.prefix.eval()
    ids = list(bench.queries.molecule_id)[:cfg['molecules_limit'] or None]
    for mid in tqdm(ids, desc='Qwen ladder on benchmark', miniters=5, maxinterval=20):
        rel = (judge.relatives(mid, limit=1).smiles.tolist() or [None])[0]
        true_fp = np.unpackbits(sd.chemistry(answers.at[mid, 'smiles'])[-1]).astype(np.float32)
        hyp = bench.formulas(mid)[:cfg['hypotheses']]
        w = np.exp([h[1] for h in hyp]); w = w / w.sum() if len(hyp) else w
        plans = {1: [(true_fp, answers.at[mid, 'formula'], 1.)], 2: [(judge.fingerprint(mid), answers.at[mid, 'formula'], 1.)],
                 3: [(judge.fingerprint(mid), f, float(x)) for (f, _), x in zip(hyp, w)]}
        for level in cfg['levels']:
            started = time.monotonic(); counts = {}
            for fp, formula, weight in plans[level]:
                n = max(cfg['min_samples'], int(round(cfg['samples'] * weight)))
                target = parse_formula(formula)
                for s in gen.sample(fp, formula, rel, n):
                    if cfg['require_formula_match'] and (target is None or not formula_matches(s, target)):
                        continue
                    try:
                        key = sd.chemistry(s)[0]
                    except ValueError:
                        continue
                    c = counts.setdefault(key, [0, s, weight]); c[0] += 1
            seconds[level] += time.monotonic() - started
            ordered = sorted(counts.values(), key=lambda c: (-c[0] - np.log(max(c[2], 1e-6)) * 1e-3, c[1]))
            rows += [dict(molecule_id=mid, smiles=s, proposer=f'qwen_L{level}', proposer_rank=i + 1, proposer_score=float(c))
                for i, (c, s, _) in enumerate(ordered)]
    proposals = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'proposer', 'proposer_rank', 'proposer_score'])
    info = {f'qwen_L{l}': dict(kind='generator', deployable=l == 3, uses_labels=l < 3, seconds=seconds[l], molecules=len(ids),
        imported_exposure='unknown (pretraining corpus undisclosed)') for l in cfg['levels']}
    return stage_report(cfg, paths, out, 'qwen', proposals, info, dict(asset=asset, stage1=fit1, stage2=fit2,
        stage1_structures=len(structures), adaptation_items=len(items2)))
