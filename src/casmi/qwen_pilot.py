"""exp_117/118: package the exp_105 Qwen generator and check it on the 0.481 baseline (Author: J).

exp_105 trained Qwen3-0.6B + LoRA to write class-3 structures from a predicted fingerprint, a
formula hypothesis and one judge relative. On its own benchmark the deployable level (L3) added
+0.0057 report MRR@25 with no damage, but nothing has measured it on the hidden test. This
module answers only that: does the generator, inserted into the reproduced public baseline
(0.481), move the leaderboard at all?

exp_117 (Colab) copies the trained generator into a private Kaggle Dataset, replays the
insertion rule on the saved exp_105 benchmark proposals and smoke-tests the packaged weights.
exp_118 (Kaggle) reproduces the baseline, then for each test molecule runs the exp_100 judge,
the exp_099 formula scorer and the generator, and inserts proposals with the exp_101 tail
rule (``edit_pilot.insert_edits``), optionally letting a proposal take slot one.

The judge, pool and formula scorer come from the exp_112 package (``casmi26-edit-pilot-v1``);
the exp_101 edits themselves are not applied, so the only difference from the baseline is Qwen.
"""
from pathlib import Path
import gc
import shutil
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
PROPOSER = 'qwen_L3'
MANIFEST = 'exp117_qwen_pilot.json'
STATE = 'exp117_qwen_state.pt'
OFFLINE = 'exp117_offline_target.json'
GENERATOR_KEYS = ('lora_rank', 'lora_alpha', 'lora_dropout', 'lora_targets', 'prefix_tokens', 'prefix_hidden',
                  'temperature', 'top_p', 'max_new_tokens', 'samples', 'min_samples', 'hypotheses',
                  'require_formula_match')
POLICY_KEYS = ('delta', 'lam', 'formula_floor', 'relative_band_da')
PROPOSAL_COLUMNS = ['smiles', 'chem_key', 'formula', 'weight', 'count', 'proposer_rank']


def tag(cfg):
    """rules.md §1c prefix: exp_118 -> exp118."""
    return cfg['exp_id'].replace('_', '')


def insert_proposals(base, proposals, delta, lam, floor=-10., protect_leader=True):
    """exp_101's tail rule, with the leader optionally open to a proposal.

    A proposal enters before baseline position i only if its judge score minus ``delta`` plus
    ``lam`` x formula log prior beats EVERY baseline judge score from i to the end. Surviving
    baseline candidates keep their order. With ``protect_leader`` this is exactly
    ``edit_pilot.insert_edits``; without it, a proposal that beats the whole list takes slot one.
    """
    if len(base) < 2 or base.candidate_key.duplicated().any():
        raise ValueError('Need a unique, ordered baseline with at least two entries')
    if not np.isfinite(base.score.to_numpy(float)).all():
        raise ValueError('Nonfinite baseline judge scores')
    p = proposals[~proposals.candidate_key.isin(set(base.candidate_key))].copy()
    p['adjusted'] = p.judge_score.to_numpy(float) - delta + lam * np.maximum(p.log_prior.to_numpy(float), floor)
    p = p[np.isfinite(p.adjusted)].sort_values(['adjusted', 'candidate_key'], ascending=[False, True], kind='stable')
    p = p.drop_duplicates('candidate_key')
    threshold = np.maximum.accumulate(base.score.to_numpy(float)[::-1])[::-1]
    start = 1 if protect_leader else 0
    rows = [dict(base.iloc[0], origin='baseline')] if protect_leader else []
    queue = iter(p.to_dict('records')); next_p = next(queue, None)
    for i in range(start, len(base)):
        while next_p is not None and next_p['adjusted'] > threshold[i]:
            rows.append(dict(next_p, origin='qwen')); next_p = next(queue, None)
        rows.append(dict(base.iloc[i], origin='baseline'))
    out = pd.DataFrame(rows[:25]); out['rank'] = np.arange(1, len(out) + 1)
    return out


def hypothesis_weights(log_priors):
    """exp_105's softmax over formula log priors (shifted; same values, no overflow)."""
    lp = np.asarray(log_priors, dtype=float)
    if not len(lp):
        return lp
    w = np.exp(lp - lp.max())
    return w / w.sum()


def propose(gen, fp, relative, hypotheses, gcfg):
    """exp_105 L3 for one molecule: samples per formula hypothesis, formula-matched, counted.

    ``hypotheses`` is [(formula, log_prior), ...] best first. Returns the ranked proposals and
    the sampling counts that prove the generator actually ran.
    """
    from . import sprint_data as sd
    from .formula_model import parse_formula
    from .structure_decoder import formula_matches
    hyp = list(hypotheses)[:gcfg['hypotheses']]
    stats = dict(hypotheses=len(hyp), samples=0, formula_matched=0, parsed=0)
    counts = {}
    for (formula, _), weight in zip(hyp, hypothesis_weights([h[1] for h in hyp])):
        n = max(gcfg['min_samples'], int(round(gcfg['samples'] * weight)))
        target = parse_formula(formula)
        for s in gen.sample(np.asarray(fp, dtype=np.float32), formula, relative, n):
            stats['samples'] += 1
            if gcfg['require_formula_match'] and (target is None or not formula_matches(s, target)):
                continue
            stats['formula_matched'] += 1
            try:
                key, smiles = sd.chemistry(s)[:2]
            except (ValueError, TypeError):
                continue
            stats['parsed'] += 1
            c = counts.setdefault(key, [0, s, float(weight), smiles, formula]); c[0] += 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1][0] - np.log(max(kv[1][2], 1e-6)) * 1e-3, kv[1][1]))
    frame = pd.DataFrame([dict(smiles=c[3], chem_key=k, formula=c[4], weight=c[2], count=c[0], proposer_rank=i + 1)
                          for i, (k, c) in enumerate(ordered)], columns=PROPOSAL_COLUMNS)
    stats['unique'] = len(frame)
    return frame, stats


def load_generator(folder, device, dtype='float32'):
    """The packaged Qwen3-0.6B snapshot + exp_105 stage-2 LoRA and fingerprint prefix."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from .qwen_generator import Generator
    folder = Path(folder); manifest = validate_package(folder); g = manifest['generator']
    tok = AutoTokenizer.from_pretrained(folder / 'model')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(folder / 'model', torch_dtype=getattr(torch, dtype)).to(device)
    base = get_peft_model(base, LoraConfig(r=g['lora_rank'], lora_alpha=g['lora_alpha'], lora_dropout=g['lora_dropout'],
                                           target_modules=g['lora_targets'], task_type='CAUSAL_LM'))
    gen = Generator(base, tok, g, device)
    state = torch.load(folder / STATE, map_location=device, weights_only=True)
    loaded = set_peft_model_state_dict(gen.base, state['lora'])
    unexpected = list(getattr(loaded, 'unexpected_keys', []) or [])
    if unexpected:
        raise ValueError(f'LoRA state does not fit this model: {unexpected[:5]}')
    gen.prefix.load_state_dict(state['prefix'])
    gen.base.eval(); gen.prefix.eval()
    return gen, manifest


def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION:
        raise ValueError(f'Incomplete Qwen package or another revision (need {REVISION})')
    if manifest.get('rdkit') != '2026.03.3' or manifest.get('proposer') != PROPOSER:
        raise ValueError('Unexpected RDKit or proposer')
    missing = [k for k in GENERATOR_KEYS if k not in manifest.get('generator', {})]
    missing += [k for k in POLICY_KEYS if k not in manifest.get('policy', {})]
    if missing:
        raise ValueError(f'Qwen package manifest lacks {missing}')
    for name in (STATE, OFFLINE, 'model/config.json', 'model/tokenizer_config.json'):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    if not list((folder / 'model').glob('*.safetensors')):
        raise FileNotFoundError(folder / 'model' / '*.safetensors')
    return manifest


def unpack(source, work):
    """Use an extracted Kaggle layout in place; extract dir_mode=zip archives otherwise."""
    from .edit_pilot import unpack_pilot
    source = Path(source); found = list(source.rglob(MANIFEST))
    if len(found) == 1 and not any(source.rglob('*.zip')):
        return found[0].parent
    return unpack_pilot(source, work, manifest=MANIFEST, folder='exp118_qwen_input')


# --------------------------------------------------------------------------- exp_117 (Colab)

def compare(a, b, answers, draws, seed):
    from .class3_eval import bootstrap, breakdown
    solved = a == 1.
    return dict(baseline=breakdown(a, answers), new=breakdown(b, answers), paired=bootstrap(b - a, seed, draws),
                rank1_lost=int((solved & (b < 1.)).sum()), worse=int((b < a).sum()), better=int((b > a).sum()), n=len(a))


def replay(bench, judge_folder, qwen_run, floor, draws=2000, seed=42):
    """exp_105's own merge first (must reproduce its recorded number), then the tail rule.

    Development benchmark only: the baseline here is the judge's list, not the public 0.481
    list, and the report role was already read in exp_105. This is a check, not a gate.
    """
    from .class3_eval import merged, reciprocal
    answers = bench.answers(); hyp = bench.hypotheses
    baseline = pd.read_parquet(Path(judge_folder) / 'baseline.parquet')
    props = pd.read_parquet(Path(qwen_run) / 'proposals.parquet')
    props = props[props.proposer.eq(PROPOSER)].copy()
    recorded = io.read_json(Path(qwen_run) / 'evaluation.json')[PROPOSER]
    selected = recorded['selected']
    if selected['delta'] is None:
        raise ValueError('exp_105 calibration chose to leave the baseline alone; nothing to package')
    rep = answers[answers.role.eq('report')]

    def native(delta, lam):
        b = baseline[baseline.molecule_id.isin(rep.molecule_id)]
        p = props[props.molecule_id.isin(rep.molecule_id)] if delta is not None else None
        return reciprocal(merged(b, p, hyp, delta, lam), rep)
    a, b = native(None, 0.), native(selected['delta'], selected['lam'])
    if not np.isclose(float((b - a).mean()), recorded['paired_vs_baseline']['delta'], atol=1e-10):
        raise ValueError('exp_105 replay differs from its evaluation.json; check the benchmark, judge and qwen run paths')
    arms = dict(exp105_merge=dict(report=compare(a, b, rep, draws, seed)))
    base = baseline[baseline['rank'] <= 25].sort_values(['molecule_id', 'rank'], kind='stable')
    prior = hyp.set_index(['molecule_id', 'formula']).log_prior
    props['log_prior'] = [prior.get((m, f), floor) for m, f in zip(props.molecule_id, props.formula)]
    groups = {m: g for m, g in props.groupby('molecule_id', sort=True)}
    for name, protect in (('leader_protected', True), ('leader_free', False)):
        parts = [insert_proposals(g, groups.get(m, props.iloc[:0]), selected['delta'], selected['lam'], floor, protect)
                 if len(g) >= 2 else g for m, g in base.groupby('molecule_id', sort=True)]
        table = pd.concat(parts, ignore_index=True)
        arms[name] = {role: compare(reciprocal(base, sub), reciprocal(table, sub), sub, draws, seed)
                      for role, sub in answers.groupby('role', sort=True)}
    return dict(selected=selected, arms=arms, proposals=len(props),
                caveat='Judge baseline, not the public 0.481 list; report role already read in exp_105.')


def print_replay(result):
    s = result['selected']
    print(f"Qwen L3 replay on the exp_099 benchmark, delta={s['delta']} lambda={s['lam']} (judge baseline top 25):", flush=True)
    print(f"  {'arm':<17}{'role':<12}{'n':>4}{'base':>8}{'new':>8}{'delta':>9}  {'95% CI':<18}{'C2 new-base':>12}{'C3 new-base':>12}"
          f"{'better':>7}{'worse':>6}{'rank1 lost':>11}")
    for arm, roles in result['arms'].items():
        for role, r in roles.items():
            groups = {k: r['new']['novelty_proxy'][k]['mrr25'] - r['baseline']['novelty_proxy'][k]['mrr25']
                      for k in ('C2', 'C3') if k in r['baseline'].get('novelty_proxy', {})}
            ci = r['paired']['ci95'] or [float('nan')] * 2
            print(f"  {arm:<17}{role:<12}{r['n']:>4}{r['baseline']['all']['mrr25']:>8.4f}{r['new']['all']['mrr25']:>8.4f}"
                  f"{r['paired']['delta']:>+9.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]  {groups.get('C2', float('nan')):>+11.4f}"
                  f"{groups.get('C3', float('nan')):>+12.4f}{r['better']:>7}{r['worse']:>6}{r['rank1_lost']:>11}", flush=True)


def smoke(folder, bench, judge_folder, qwen_run, cfg, device):
    """The PACKAGED weights, at the Kaggle dtype, on a few benchmark molecules."""
    import torch
    from tqdm.auto import tqdm
    from .class3_judge import Judge
    judge = Judge(judge_folder)
    gen, manifest = load_generator(folder, device, cfg['qwen_dtype'])
    old = pd.read_parquet(Path(qwen_run) / 'proposals.parquet'); old = old[old.proposer.eq(PROPOSER)]
    rows = []
    ids = sorted(bench.queries.molecule_id)[:cfg['smoke_molecules']]
    for i, mid in enumerate(tqdm(ids, desc='Smoke-test the packaged generator', miniters=1, maxinterval=20)):
        started = time.monotonic(); torch.manual_seed(cfg['seed'] + i)
        relative = (judge.relatives(mid, limit=1).smiles.tolist() or [None])[0]
        p, stats = propose(gen, judge.fingerprint(mid), relative, bench.formulas(mid), manifest['generator'])
        before, now = set(old[old.molecule_id.eq(mid)].candidate_key), set(p.chem_key)
        rows.append(dict(molecule_id=mid, **stats, exp105_unique=len(before), overlap=len(before & now),
                         seconds=time.monotonic() - started))
    frame = pd.DataFrame(rows)
    del gen; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not frame['samples'].sum() or not frame['unique'].sum():
        raise RuntimeError('The packaged generator produced no formula-matched structure on any smoke molecule')
    print(frame.to_string(index=False), flush=True)
    return dict(molecules=len(frame), samples=int(frame.samples.sum()), formula_matched=int(frame.formula_matched.sum()),
                unique=int(frame.unique.sum()), exp105_unique=int(frame.exp105_unique.sum()), overlap=int(frame.overlap.sum()),
                seconds_per_molecule=float(frame.seconds.mean()), dtype=cfg['qwen_dtype'], device=str(device),
                per_molecule=frame.to_dict('records'))


def pure_wheels(folder, requirements, python_version):
    """Pure-Python wheels only (--no-deps): Kaggle already has torch, numpy and friends."""
    import subprocess
    import sys
    from packaging.utils import parse_wheel_filename
    target = Path(folder) / 'wheels'; target.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:', '--python-version',
                    python_version, '--dest', str(target), *requirements], check=True)
    files = []
    for path in sorted(target.glob('*.whl')):
        name, version, _, tags = parse_wheel_filename(path.name)
        if not any(t.abi == 'none' and t.platform == 'any' for t in tags):
            raise ValueError(f'Not a pure-Python wheel: {path.name}')
        files.append(dict(name=path.name, package=str(name), version=str(version), bytes=path.stat().st_size))
    return dict(ready=True, target_python=python_version, requirements=list(requirements), files=files,
                note='Installed with --no-index next to the exp_112 wheels (transformers 4.57.3 closure).')


def package(cfg, paths, out, code):
    """Copy the exp_105 generator into a private Dataset. Never packages answers or spectra."""
    import torch
    from .class3_bench import Bench, upstream, locate, require_stages, BENCH_FILES, JUDGE_FILES
    out = Path(out); t = tag(cfg)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet', 'config.json'),
                                       'qwen': ('config.json', 'stage2.pt', 'proposals.parquet', 'evaluation.json', 'complete.json')})
    bench = Bench(runs['benchmark']); judge = runs['judge']; qwen = runs['qwen']
    trained = io.read_json(qwen / 'config.json'); asset = io.read_json(qwen / 'complete.json')['metrics']['asset']
    snapshot = locate(paths.WORK, trained['model_snapshot'] or trained['model_dir'])
    recorded = io.read_json(snapshot / 'snapshot.json') if (snapshot / 'snapshot.json').exists() else {}
    if recorded.get('commit') != asset['commit']:
        raise ValueError(f'{snapshot} holds commit {recorded.get("commit")}, but exp_105 trained on {asset["commit"]}')
    floor = float(cfg['formula_floor'])
    result = replay(bench, judge, qwen, floor, cfg['bootstrap_draws'], cfg['seed'])
    print_replay(result)
    folder = out / 'package'; (folder / 'model').mkdir(parents=True, exist_ok=True)
    io.write_json(folder / f'{t}_replay.json', result)
    copied = []
    for f in sorted(snapshot.iterdir()):
        # Hugging Face names are required by from_pretrained (rules.md §1c exception).
        if f.is_file() and not f.name.startswith('.') and f.name != 'snapshot.json':
            shutil.copy2(f, folder / 'model' / f.name); copied.append(f.name)
    shutil.copy2(qwen / 'stage2.pt', folder / STATE)
    policy = dict(delta=float(result['selected']['delta']), lam=float(result['selected']['lam']), formula_floor=floor,
                  relative_band_da=float(io.read_json(judge / 'config.json')['relative_band_da']))
    manifest = dict(complete=False, revision=REVISION, proposer=PROPOSER, rdkit='2026.03.3',
                    generator={k: trained[k] for k in GENERATOR_KEYS}, policy=policy,
                    model=dict(model_id=asset['model_id'], commit=asset['commit'], files=copied, licence='Apache-2.0'),
                    source_paths=dict(benchmark=str(runs['benchmark']), judge=str(judge), qwen=str(qwen), snapshot=str(snapshot)),
                    trained_on=dict(exp='exp_105', stage='stage2 best validation checkpoint', dtype='bfloat16'),
                    code=code, predicted_lb=cfg['predicted_lb'])
    io.write_json(folder / OFFLINE, pure_wheels(folder, cfg['wheel_requirements'], cfg['kaggle_python']))
    io.write_json(folder / MANIFEST, dict(manifest, complete=True))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checked = smoke(folder, bench, judge, qwen, cfg, device)
    io.write_json(folder / f'{t}_smoke.json', checked)
    io.write_json(folder / MANIFEST, dict(manifest, complete=True, replay_summary={
        arm: {role: dict(delta=r['paired']['delta'], ci95=r['paired']['ci95'], rank1_lost=r['rank1_lost'])
              for role, r in roles.items()} for arm, roles in result['arms'].items()},
        smoke_summary={k: v for k, v in checked.items() if k != 'per_molecule'}))
    validate_package(folder)
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp117 Qwen generator check', api=api)
        if (folder / 'publication.json').exists():
            shutil.move(folder / 'publication.json', out / f'{t}_publication.json')
    io.write_json(out / f'{t}_publication.json', publication)
    return dict(verdict='QWEN_PACKAGED' if cfg['publish'] else 'QWEN_PACKAGE_NOT_PUBLISHED', package=str(folder),
                policy=policy, replay=result, smoke={k: v for k, v in checked.items() if k != 'per_molecule'},
                publication=publication, model_files=copied,
                next='Wait for Kaggle to process the Dataset, then attach it to exp_118 with the exp_113 v3 inputs.')


# --------------------------------------------------------------------------- exp_118 (Kaggle)

def apply_to_baseline(edit_folder, qwen_folder, baseline, test, cfg, out, deadline=None, formula_folder=None):
    """Qwen proposals for every molecule; any failure keeps that molecule's baseline list.

    Status per molecule: COMPLETE (the generator sampled), or the reason it did not:
    BUDGET_STOPPED, BASELINE_TOO_SHORT, NO_ACCEPTED_SPECTRA, NO_NEUTRAL_MASS,
    NO_FORMULA_HYPOTHESIS or QWEN_ERROR.

    ``formula_folder`` (exp_118 v2): a processed exp_122 formula Dataset. Its scorer replaces the
    exp_099 one and the timsTOF precursor offset is removed from the neutral mass before
    enumeration, exactly as exp_122 measured it. None keeps exp_118 v1's behaviour.
    """
    import torch
    from tqdm.auto import tqdm
    from .class3_bench import formula_hypotheses
    from .class3_judge import encode
    from .edit_pilot import LiveJudge, metric_clean, validate_package as validate_edits
    from .formula_model import scorer_model, feature_width
    from .metric import smiles_to_inchikey14
    started = time.monotonic(); out = Path(out); t = tag(cfg)
    validate_edits(edit_folder); edit_folder = Path(edit_folder)
    judge = LiveJudge(edit_folder, test, cfg['device'], cfg['pool_batch'])
    fcfg = io.read_json(edit_folder / 'formula_config.json')
    model = scorer_model(fcfg['formula_hidden'], feature_width()).to(cfg['device'])
    model.load_state_dict(torch.load(edit_folder / 'formula_scorer.pt', map_location=cfg['device'], weights_only=True)); model.eval()
    formula_source = 'exp_099'
    if formula_folder is not None:
        from .formula_v2 import load_scorer
        model, fcfg, formula_source = load_scorer(formula_folder, cfg['device'])
    gen, manifest = load_generator(qwen_folder, cfg['qwen_device'], cfg['qwen_dtype'])
    g = manifest['generator']; policy = dict(manifest['policy'], protect_leader=bool(cfg['protect_leader']))
    loaded = time.monotonic() - started
    results, records, generated = [], [], []
    base = baseline.drop_duplicates('molecule_id').set_index('molecule_id')
    for index, mid in enumerate(tqdm(sorted(base.index), desc='exp118 Qwen per molecule', miniters=5, maxinterval=20)):
        before = time.monotonic(); original = [s for s in str(base.at[mid, 'smiles']).split(';') if s]
        control = metric_clean(original) or ['']
        final = control
        record = dict(molecule_id=mid, status='NO_ACCEPTED_SPECTRA', accepted_spectra=0, hypotheses=0, relative='',
                      samples=0, formula_matched=0, unique=0, proposals=0, inserted=0, top_proposal='',
                      top_adjusted=np.nan, baseline_best_score=np.nan, invalid_keys=0,
                      baseline_slots=len(original), control_slots=len(control), detail='')
        if deadline is not None and time.monotonic() > deadline:
            record['status'] = 'BUDGET_STOPPED'
        elif len(control) < 2:
            record['status'] = 'BASELINE_TOO_SHORT'
        elif mid in judge.view.groups:
            try:
                rows = judge.view.groups[mid]; record['accepted_spectra'] = len(rows)
                if formula_folder is not None:
                    from .formula_v2 import corrected_mass
                    mass = corrected_mass(judge.view, rows, fcfg)
                else:
                    masses = pd.to_numeric(judge.view.spec.loc[rows, 'neutral_mass'], errors='coerce').dropna()
                    mass = float(masses.median()) if len(masses) else np.nan
                if not np.isfinite(mass):
                    record['status'] = 'NO_NEUTRAL_MASS'
                else:
                    z, fp = encode(judge.models, judge.view, rows, judge.device)
                    h = formula_hypotheses(model, judge.view, {mid: rows}, {mid: mass}, fcfg, cfg['device'])
                    h = h.sort_values('rank').head(g['hypotheses'])
                    record['hypotheses'] = len(h)
                    if not len(h):
                        record['status'] = 'NO_FORMULA_HYPOTHESIS'
                    else:
                        found = judge.relatives(z, mass, dict(seeds=1, relative_band_da=policy['relative_band_da']))
                        relative = found[0] if found else None
                        record['relative'] = relative or ''
                        torch.manual_seed(cfg['seed'] + index)
                        p, stats = propose(gen, fp, relative, list(zip(h.formula, h.log_prior)), g)
                        record.update(samples=stats['samples'], formula_matched=stats['formula_matched'], unique=stats['unique'])
                        p['molecule_id'] = mid
                        p['candidate_key'] = [smiles_to_inchikey14(s) for s in p.smiles]
                        record['invalid_keys'] = int(p.candidate_key.isna().sum())
                        p = p[p.candidate_key.notna()].drop_duplicates('candidate_key')
                        prior = h.set_index('formula').log_prior
                        p['log_prior'] = [float(prior.get(f, policy['formula_floor'])) for f in p.formula]
                        p['judge_score'] = judge.score(z, p.smiles.tolist())
                        b = pd.DataFrame(dict(molecule_id=mid, smiles=control,
                            candidate_key=[smiles_to_inchikey14(s) for s in control], score=judge.score(z, control)))
                        ranked = insert_proposals(b, p, policy['delta'], policy['lam'], policy['formula_floor'], policy['protect_leader'])
                        final = ranked.smiles.tolist()
                        adjusted = p.judge_score - policy['delta'] + policy['lam'] * np.maximum(p.log_prior, policy['formula_floor'])
                        best = int(np.argmax(adjusted.to_numpy())) if len(p) else None
                        record.update(status='COMPLETE', proposals=len(p), inserted=int(ranked.origin.eq('qwen').sum()),
                                      baseline_best_score=float(b.score.max()),
                                      top_proposal=p.smiles.iloc[best] if best is not None else '',
                                      top_adjusted=float(adjusted.iloc[best]) if best is not None else np.nan)
                        generated.append(p.assign(adjusted=adjusted, inserted=p.candidate_key.isin(set(ranked.loc[ranked.origin.eq('qwen'), 'candidate_key']))))
            except Exception as error:
                # One molecule's unseen chemistry must not cost the whole scored rerun.
                final = control
                record.update(status='QWEN_ERROR', proposals=0, inserted=0, detail=f'{type(error).__name__}: {error}'[:300])
        if policy['protect_leader'] and final[0] != control[0]:
            raise AssertionError('Protected baseline leader changed')
        keys = [smiles_to_inchikey14(s) for s in final]
        parsed = [k for k in keys if k is not None]
        if len(final) > 25 or len(set(parsed)) != len(parsed):
            raise ValueError('Final list is not unique/within 25')
        record.update(list_changed=final != original, leader_changed=final[0] != control[0], slots=len(final),
                      seconds=time.monotonic() - before)
        records.append(record); results.append(dict(molecule_id=mid, smiles=';'.join(final)))
        # Kaggle working outputs, flushed after each molecule so a stopped run shows its progress.
        io.write_frame(out / f'{t}_qwen_execution.parquet', pd.DataFrame(records))
        io.write_frame(out / f'{t}_partial_predictions.parquet', pd.DataFrame(results))
    if generated:
        io.write_frame(out / f'{t}_qwen_proposals.parquet', pd.concat(generated, ignore_index=True))
    execution = pd.DataFrame(records)
    if len(execution) != len(base) or execution.molecule_id.duplicated().any():
        raise RuntimeError('Incomplete cohort')
    done = execution.status.eq('COMPLETE')
    result = dict(molecules=len(base), generated_molecules=int(done.sum()), generated_fraction=float(done.mean()) if len(base) else 0.,
                  samples=int(execution.samples.sum()), formula_matched=int(execution.formula_matched.sum()),
                  proposals=int(execution.proposals.sum()), molecules_with_proposals=int(execution.proposals.gt(0).sum()),
                  changed_lists=int(execution.list_changed.sum()), changed_leaders=int(execution.leader_changed.sum()),
                  inserted=int(execution.inserted.sum()), molecules_with_insertions=int(execution.inserted.gt(0).sum()),
                  fallback_counts=execution[~done].status.value_counts().to_dict(),
                  errors=execution[execution.status.eq('QWEN_ERROR')].detail.value_counts().head(10).to_dict(),
                  budget_stopped=int(execution.status.eq('BUDGET_STOPPED').sum()),
                  seconds_per_generated_molecule=float(execution.loc[done, 'seconds'].mean()) if done.any() else None,
                  load_seconds=loaded, seconds=time.monotonic() - started, policy=policy, generator=g,
                  qwen_device=cfg['qwen_device'], qwen_dtype=cfg['qwen_dtype'], formula_source=formula_source)
    io.write_json(out / f'{t}_qwen_participation.json', result)
    return pd.DataFrame(results), result


def infer(cfg, paths, out, edit_folder, qwen_folder, formula_folder=None):
    """Full baseline, then Qwen, in BOTH the visible run and Kaggle's hidden rerun.

    Canary: if the generator sampled for fewer than ``min_generated_fraction`` of the test
    molecules, the run raises instead of publishing what would be the baseline under another
    name. A returned score therefore means Qwen really ran on the scored data.
    """
    import sys
    import torch
    from . import sprint_baseline as baseline, edit_pilot
    from .submission import validate
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    edit_pilot.validate_package(edit_folder); validate_package(qwen_folder)
    python = f'{sys.version_info.major}.{sys.version_info.minor}'
    for record in (Path(edit_folder) / 'offline_target.json', Path(qwen_folder) / OFFLINE):
        if io.read_json(record)['target_python'] != python:
            raise RuntimeError(f'{record.name} targets another Kaggle Python than {python}; rebuild its package')
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1:
        raise ValueError('Attach the completed exp072 baseline source package')
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists():
        submission.unlink()
    budget = float(cfg['maximum_seconds'])
    try:
        bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce',
                  force_full_visible=bool(cfg.get('force_full_visible', True)))
        # The supplied pipeline keeps its own output names inside this stage directory.
        bresult = baseline.run(bc, out / f'{t}_baseline_stage', input_root, paths.WORK)
        if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
            raise RuntimeError('Baseline did not complete full inference')
        control = out / f'{t}_baseline_submission.csv'; shutil.move(submission, control)
        frame = pd.read_csv(control, dtype=str, keep_default_na=False)
        comp = baseline.resolve_competition(input_root)
        test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
        expected = set(test.molecule_id)
        baseline_audit = edit_pilot.submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        final, report = apply_to_baseline(edit_folder, qwen_folder, frame, test, cfg, out, started + budget, formula_folder)
        pending = out / f'{t}_submission.pending.csv'; final.to_csv(pending, index=False)
        submission_audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if submission_audit['unparseable'] == 0 and submission_audit['min_slots'] == 25:
            validate(str(pending), expected)
        print(f"QWEN: sampled for {report['generated_molecules']}/{report['molecules']} molecules, proposals for "
              f"{report['molecules_with_proposals']}, inserted into {report['molecules_with_insertions']} lists, "
              f"{report['changed_leaders']} leaders changed; fallbacks {report['fallback_counts']}", flush=True)
        if report['generated_fraction'] < float(cfg['min_generated_fraction']):
            raise RuntimeError(f"Canary: Qwen sampled for only {report['generated_molecules']} of {report['molecules']} "
                               f"molecules (minimum {cfg['min_generated_fraction']:.0%}); fallbacks {report['fallback_counts']}, "
                               f"errors {report['errors']}. Refusing to publish what would score as the baseline alone.")
        complete = report['generated_molecules'] == report['molecules']
        result = dict(verdict='QWEN_CHECK_FULL_INFERENCE' if complete else 'QWEN_CHECK_PARTIAL_INFERENCE',
                      hidden_rerun=bresult['hidden_rerun'], baseline=bresult, qwen=report,
                      baseline_audit=baseline_audit, submission_audit=submission_audit,
                      budget_seconds=budget, budget_exceeded=bool(time.monotonic() - started > budget),
                      seconds=time.monotonic() - started, predicted_lb=cfg['predicted_lb'],
                      validation='exp_105 development benchmark only; hidden labels unavailable.')
        io.write_json(out / f'{t}_submission_manifest.json', result)
        shutil.copy2(pending, submission)
        return result
    except BaseException:
        # A baseline CSV or half-run must never be selected as this check's submission.
        if submission.exists():
            submission.unlink()
        raise


def finish(out, cfg, metrics, code):
    """Prefixed records (rules.md §1c); Colab also archives, Kaggle copies the notebook."""
    out = Path(out); t = tag(cfg)
    if cfg['runs_on'] == 'colab':
        io.finish(out, cfg, metrics, code, prefix=t)
        return
    io.write_json(out / f'{t}_metrics.json', metrics); io.write_json(out / f'{t}_code_version.json', code)
    q = metrics.get('qwen') or {}
    (out / f'{t}_results.md').write_text(
        f'# {cfg["exp_id"]}\n\nAuthor: J\n\nHypothesis: exp_105 Qwen L3 proposals inserted into the reproduced 0.481 '
        f'baseline change its hidden MRR@25.\n\nVerdict: {metrics["verdict"]}\n\nQwen sampled for '
        f'{q.get("generated_molecules")}/{q.get("molecules")} molecules; {q.get("changed_lists")} lists and '
        f'{q.get("changed_leaders")} leaders changed (protect_leader={cfg["protect_leader"]}). Predicted LB '
        f'{cfg["predicted_lb"]} is the baseline control, not a forecast; actual LB pending. No hidden labels, so '
        'C1/C2/C3 and overall CV are unavailable here. See exp118_submission_manifest.json and '
        'exp118_qwen_execution.parquet.\n', encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
