"""exp_141: FRIGID used the way its authors use it, plus the fingerprint levers (Author: J).

The 2026-11-21 review of exp_103/104/130 against the pinned FRIGID repo (commit 5adba44) found our
decoding settings match FRIGID's own MassSpecGym config (max_peaks 10, threshold 0.187,
n_required 10, max_attempts 100, batch 16), but two parts of the method were never run:

1. FRIGID-base expects an NGBoost token-length model ("FRIGID-base requires an NGBoost model",
   README). Without one the decoder samples SAFE lengths regardless of formula, so many of the
   100 attempts are spent at lengths the formula filter then throws away. We fit our own on our
   structures (``frigid_driver.train_length``), not FRIGID's released token models.
2. FRIGID's headline numbers come from ICEBERG-guided refinement (``IcebergSampler``: generate B,
   keep the top K by fingerprint similarity, simulate their spectra with ICEBERG, mask the tokens
   behind hallucinated peaks, regenerate M masked versions, R rounds). We can also seed round 0
   with the judge's relatives and exp_121's mined edits, which start far closer than scratch.

And the fingerprint itself (exp_104 MIST L2 Tanimoto to truth is the bottleneck):
3. per-spectrum decoding or a bitwise max instead of averaging probabilities over spectra;
4. a blend with the Morgan bits of the judge's top relative (``fp_blend``), and
5. exp_142's own delta-fingerprint model (``fp_override``).
6. the canopus MIST encoder, only once its training data is cleared (``canopus_cleared``).

Every arm runs at L3 (our formula hypotheses, deployable) on the same gated molecules as exp_130,
is judged and promoted with exp_130's own machinery, and is compared with the ``base`` arm (exp_104
settings, one hypothesis) on the same molecules. Truth SMILES go into each job only so the driver
records fingerprint Tanimoto to truth; generation never reads them.
"""
from __future__ import annotations
from pathlib import Path
import json
import os
import sys
import tarfile
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
ARM_KEYS = {'token_model', 'fp_mode', 'fp_blend', 'fp_override', 'encoder', 'refine', 'seeds', 'n_required',
            'max_attempts', 'hypotheses', 'scaling'}
SEEDS = {'none', 'relatives', 'mined', 'relatives_mined'}
ENCODERS = {'adapted', 'msg', 'canopus'}
TOKEN_FEATURES = ['Br', 'C', 'Cl', 'F', 'H', 'I', 'N', 'O', 'P', 'S']


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def arm_config(cfg, name):
    spec = dict(cfg['arms'][name]); unknown = set(spec) - ARM_KEYS
    if unknown:
        raise KeyError(f'arm {name} sets unknown keys {sorted(unknown)}; allowed {sorted(ARM_KEYS)}')
    spec.setdefault('encoder', 'adapted'); spec.setdefault('seeds', 'none')
    if spec['encoder'] not in ENCODERS:
        raise ValueError(f'arm {name}: encoder must be one of {sorted(ENCODERS)}')
    if spec['seeds'] not in SEEDS:
        raise ValueError(f'arm {name}: seeds must be one of {sorted(SEEDS)}')
    if spec['seeds'] != 'none' and not spec.get('refine'):
        raise ValueError(f'arm {name}: seeds only enter through ICEBERG refinement; set refine true')
    return {**cfg, **{k: v for k, v in spec.items() if k != 'scaling'}, 'scaling': {**cfg['scaling'], **spec.get('scaling', {})},
            'levels': [3]}


def blocked(acfg):
    """Why an arm may not run under the current CONFIG, or None. Provenance gates are J's call."""
    if acfg['encoder'] == 'canopus' and not acfg.get('canopus_cleared'):
        return 'canopus MIST encoder: training-data provenance not cleared (set canopus_cleared after review)'
    if acfg.get('refine') and not acfg.get('iceberg_cleared'):
        return "ICEBERG weights: FRIGID's own MassSpecGym-trained checkpoints not cleared (set iceberg_cleared after review)"
    return None


def arms_for_tier(cfg):
    names = cfg['tier_arms'][cfg['tier']]
    missing = [n for n in names if n not in cfg['arms']]
    if missing:
        raise KeyError(f'tier {cfg["tier"]} lists undefined arms {missing}')
    if cfg['reference_arm'] not in names:
        raise ValueError(f"tier {cfg['tier']} must include the reference arm {cfg['reference_arm']}")
    return names


# --------------------------------------------------------------------------- environments

def ice_environment(cfg, paths, env):
    """FRIGID's merged frigid-ice environment (env/merge_env.sh) as a second uv venv, plus ms-pred
    at the pinned commit with FRIGID's instrument-profile patch and the ICEBERG checkpoints.

    merge_env.sh uses conda for rdkit/openbabel/compilers; here rdkit and openbabel-wheel come from
    pip, which FRIGID's own requirements already use. The probe imports ms_pred.common (dgl) and
    dlm.iceberg_sampler so a broken build stops here, before any GPU time."""
    import subprocess
    from . import frigid_bridge as fb
    from .class3_bench import locate
    root = Path(paths.SCRATCH) / 'frigid'; src = Path(env['src'])
    ms_pred = src / 'ms-pred'
    if not (ms_pred / 'src' / 'ms_pred').exists():
        archive = fb._download(cfg['ms_pred_archive_url'], root / 'ms_pred_source.tar.gz')
        with tarfile.open(archive) as t:
            top = t.getmembers()[0].name.split('/')[0]; t.extractall(root, filter='data')
        os.replace(root / top, ms_pred)
        fb._run(['patch', '-p1', '--forward', '-i', src / 'env' / 'patches' / cfg['ms_pred_patch']], cwd=ms_pred)
    py = root / 'venv_ice' / 'bin' / 'python'
    if not py.exists():
        uv = [sys.executable, '-m', 'uv', 'pip', 'install', '--python', py]
        fb._run([sys.executable, '-m', 'uv', 'venv', '--python', cfg['frigid_python'], root / 'venv_ice'])
        fb._run(uv + list(cfg['ice_torch']) + ['--index-url', cfg['ice_torch_index']])
        fb._run(uv + ['torchdata==0.8.0'])
        fb._run(uv + list(cfg['ice_pyg']) + ['-f', cfg['ice_pyg_index']])
        fb._run(uv + [cfg['ice_dgl'], '-f', cfg['ice_dgl_index']])
        fb._run(uv + list(cfg['ice_frigid_pins']))
        fb._run(uv + ['-r', ms_pred / 'requirements.txt'])
        fb._run(uv + ['--no-deps', '-e', ms_pred])
        fb._run(uv + ['--no-deps', '-e', src])
    fb._run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', py, '--no-deps', *fb.VENV_FIXES])
    probe = subprocess.run([str(py), '-c', 'import torch,dgl,ms_pred.common,dlm.iceberg_sampler;'
                            'print(torch.__version__,dgl.__version__,torch.cuda.is_available())'],
                           capture_output=True, text=True, cwd=str(src), env=fb._child_env(
                               PYTHONPATH=f"{src / 'src'}:{ms_pred / 'src'}", ICEBERG_INSTRUMENT_PROFILE=cfg['instrument_profile']))
    if probe.returncode:
        raise RuntimeError(f'frigid-ice environment check failed:\n{probe.stderr[-6000:]}')
    ckpt = locate(paths.WORK, cfg['checkpoint_dir']); bundle = ckpt / 'frigid_pretrained_checkpoints.tar.gz'
    ice = {}
    for role, name in (('gen', cfg['iceberg_gen_name']), ('inten', cfg['iceberg_inten_name'])):
        target = ckpt / name
        if not target.exists():
            bundle = fb._download(cfg['frigid_checkpoints_url'], bundle)
            with tarfile.open(bundle) as t:
                member = next(m for m in t.getmembers() if m.name.endswith('/' + name))
                member.name = name; t.extract(member, ckpt, filter='data')
        ice[role] = str(target)
    return dict(python=str(py), ms_pred=str(ms_pred), iceberg_gen=ice['gen'], iceberg_inten=ice['inten'],
                versions=probe.stdout.strip().splitlines()[-1])


def encoder_path(cfg, paths, env, which):
    from . import frigid_bridge as fb
    from .class3_bench import locate
    if which != 'canopus':
        return env['mist']
    return str(fb._download(cfg['canopus_checkpoint_url'], locate(paths.WORK, cfg['checkpoint_dir']) / 'mist_canopus_aug.ckpt'))


# --------------------------------------------------------------------------- jobs

def payload(frame, cfg):
    """frigid_bridge.spectra_payload plus precursor m/z and collision energy (ICEBERG needs both)."""
    from .frigid_bridge import ION
    frame = frame.assign(n=frame.ms2_mzs.map(len)).sort_values('n', ascending=False, kind='stable')
    out = []
    for r in frame.itertuples(index=False):
        if r.adduct in ION:
            ce = getattr(r, 'collision_energy', None)
            out.append(dict(mz=[float(x) for x in r.ms2_mzs], inten=[float(x) for x in r.ms2_normalized_intensities],
                            ion=ION[r.adduct], instrument=cfg['instrument_map'].get(r.instrument, 'Unknown (LCMS)'),
                            precursor_mz=float(r.precursor_mz), collision_energy=None if ce is None or not np.isfinite(ce) else float(ce)))
    return out[:cfg['max_spectra']]


def relative_bits(judge_folder):
    """Morgan-4096 on-bits of each molecule's top-ranked relative (allowed pool structures only)."""
    from .slot1_checks import morgan4096
    rel = pd.read_parquet(Path(judge_folder) / 'relatives.parquet')
    rel = rel[rel.relative_rank.eq(1)]
    out = {}
    for m, s in zip(rel.molecule_id, rel.smiles):
        fp = morgan4096(s)
        if fp is not None:
            out[m] = np.flatnonzero(fp).tolist()
    return out


def seed_lists(cfg, judge_folder, mined_folder):
    rel = pd.read_parquet(Path(judge_folder) / 'relatives.parquet').sort_values(['molecule_id', 'relative_rank'], kind='stable')
    rel_by = {m: g.smiles.head(cfg['seed_relatives']).tolist() for m, g in rel.groupby('molecule_id', sort=True)}
    mined_by = {}
    if mined_folder is not None:
        mined = pd.read_parquet(Path(mined_folder) / 'proposals.parquet')
        mined = mined[mined.proposer.eq('mined_edit')].sort_values(['molecule_id', 'proposer_rank'], kind='stable')
        mined_by = {m: g.smiles.head(cfg['seed_mined']).tolist() for m, g in mined.groupby('molecule_id', sort=True)}
    return rel_by, mined_by


def override_probs(folder):
    """exp_142's per-molecule fingerprints, binarized at the threshold exp_142 chose on calibration,
    so the driver's own fp_threshold keeps exactly those bits."""
    index = pd.read_parquet(Path(folder) / 'exp142_delta_fp_index.parquet')
    probs = np.load(Path(folder) / 'exp142_delta_fp.npy', mmap_mode='r')
    threshold = io.read_json(Path(folder) / 'exp142_delta_fp.json')['threshold']
    return {m: (np.asarray(probs[int(r)], np.float32) > threshold).astype(np.float32) for m, r in zip(index.molecule_id, index.row)}


def arm_jobs(bench, answers, acfg, gated, extras):
    """L3 jobs for gated molecules; per-arm extras (relative bits, seeds, override) added per job."""
    truth = answers.set_index('molecule_id'); jobs = []
    for mid in sorted(gated):
        spectra = payload(bench.frame(mid), acfg)
        if not spectra:
            continue
        hyp = bench.formulas(mid)[:acfg['hypotheses']]
        if not hyp:
            continue
        w = np.exp(np.array([h[1] for h in hyp])); w = w / w.sum()
        base = dict(molecule_id=mid, spectra=spectra, n_required=acfg['n_required'], max_attempts=acfg['max_attempts'],
                    level=3, precursor_mz=spectra[0]['precursor_mz'],
                    smiles=truth.at[mid, 'smiles'])  # diagnostic Tanimoto only; generation never reads it
        if acfg.get('fp_blend') and mid in extras['relative_bits']:
            base['relative_bits'] = extras['relative_bits'][mid]
        if acfg.get('fp_override'):
            if mid not in extras['override']:
                continue
            base['fp_override'] = [float(x) for x in extras['override'][mid]]
        if acfg['seeds'] != 'none':
            seeds = []
            if 'relatives' in acfg['seeds']:
                seeds += extras['relatives'].get(mid, [])
            if 'mined' in acfg['seeds']:
                seeds += extras['mined'].get(mid, [])
            base['seeds'] = list(dict.fromkeys(seeds))
        jobs += [dict(base, formula=f, weight=float(x)) for (f, _), x in zip(hyp, w)]
    return jobs


def token_structures(bench, cfg, out):
    """Structures for the token-length model: train-role labels plus a seeded pool sample.
    Benchmark molecules (every role) and blocked pool keys are excluded, so nothing evaluated is trained on."""
    mol = bench.cache.mol; train = mol[mol.role.eq('train') & ~mol.key.isin(bench.benchmark_keys)]
    rows = [dict(smiles=s, formula=f) for s, f in zip(train.smiles, train.formula)]
    n = len(bench.pool.keys)
    if cfg['token_pool_sample']:
        pick = np.random.default_rng(cfg['seed']).choice(n, min(cfg['token_pool_sample'], n), replace=False)
        frame = bench.pool.frame
        for i in np.sort(pick):
            if not bench.blocked[i] and bench.pool.keys[i] not in bench.benchmark_keys:
                rows.append(dict(smiles=frame.smiles.iat[i], formula=frame.formula.iat[i]))
    path = Path(out) / f'{tag(cfg)}_token_structures.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path, len(rows)


def train_token_model(cfg, paths, env, bench, out):
    from . import frigid_bridge as fb
    t = tag(cfg); model = Path(out) / f'{t}_token_model.joblib'
    if not model.exists():
        structures, n = token_structures(bench, cfg, out)
        print(f'token-length model on {n} structures', flush=True)
        fb.driver(env, 'train_length', fb.settings_for(env, cfg, Path(paths.SCRATCH) / f'{t}_token', structures=str(structures),
                  token_features=TOKEN_FEATURES, model_out=str(model), log_out=str(Path(out) / f'{t}_token_model_log.json'),
                  validation_fraction=cfg['token_validation_fraction'], tree_depth=cfg['token_tree_depth'],
                  n_estimators=cfg['token_estimators'], learning_rate=cfg['token_learning_rate'],
                  early_stopping=cfg['token_early_stopping']), out, prefix=f'{t}_')
    return str(model), io.read_json(Path(out) / f'{t}_token_model_log.json')


def generate_arm(name, acfg, jobs, env, ice, state, token, paths, out, cfg):
    from . import frigid_bridge as fb
    t = tag(acfg); folder = Path(out) / f'{t}_arm_{name}'; folder.mkdir(parents=True, exist_ok=True)
    job_path = folder / f'{t}_{name}_jobs.jsonl'; job_path.write_text(''.join(json.dumps(j) + '\n' for j in jobs))
    output = folder / f'{t}_{name}_generated.jsonl'
    settings = fb.settings_for(env, acfg, Path(paths.SCRATCH) / f'{t}_work_{name}', jobs=str(job_path), output=str(output),
                               encoder_state=state if acfg['encoder'] == 'adapted' else None,
                               fp_mode=acfg.get('fp_mode', 'mean'), fp_blend=acfg.get('fp_blend', 0.),
                               token_model=token if acfg.get('token_model') else None, sigma_lambda=cfg['sigma_lambda'])
    settings['mist_checkpoint'] = encoder_path(cfg, paths, env, acfg['encoder'])
    if acfg.get('refine'):
        settings.update(iceberg_gen=ice['iceberg_gen'], iceberg_inten=ice['iceberg_inten'], iceberg_python=ice['python'],
                        iceberg_batch=cfg['iceberg_batch'], iceberg_ppm=cfg['iceberg_ppm'], cpu_workers=cfg['cpu_workers'],
                        instrument_profile=cfg['instrument_profile'], scaling=acfg['scaling'], chunk=cfg['refine_chunk'])
        path = folder / f'{t}_{name}_refine_settings.json'; io.write_json(path, settings)
        script = Path(__file__).with_name('frigid_driver.py')
        fb._run([ice['python'], script, 'refine', path], cwd=env['src'], env=fb._child_env(
            PYTHONPATH=f"{Path(env['src']) / 'src'}:{Path(ice['ms_pred']) / 'src'}", ICEBERG_INSTRUMENT_PROFILE=cfg['instrument_profile']))
    else:
        fb.driver(env, 'generate', settings, folder, prefix=f'{t}_{name}_')
    rows = [json.loads(x) for x in output.read_text().splitlines() if x.strip()]
    if len(rows) < len(jobs):
        raise RuntimeError(f'arm {name}: driver finished {len(rows)} of {len(jobs)} jobs; rerun with resume_run')
    return rows


def paired_recall(hits_a, hits_b, molecules, seed, draws):
    from .class3_eval import bootstrap
    ids = sorted(molecules)
    d = np.array([float(m in hits_a) - float(m in hits_b) for m in ids])
    return bootstrap(d, seed, draws) if len(d) else None


def run(cfg, paths, out):
    from tqdm.auto import tqdm
    from . import frigid_bridge as fb, nothing_fits as nf, frigid_fast as ff
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages, finite
    from .class3_eval import canonical, score_with_judge, recall
    from .class3_judge import Judge
    started = time.monotonic(); out = Path(out); t = tag(cfg)
    arms = arms_for_tier(cfg)
    specs = {a: arm_config(cfg, a) for a in arms}
    skipped = {a: why for a, s in specs.items() if (why := blocked(s))}
    for a, why in skipped.items():
        print(f'arm {a} skipped: {why}', flush=True)
    live = [a for a in arms if a not in skipped]
    stages = {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',),
              'frigid_adapted': ('generated.jsonl', 'mist_adapted.pt')}
    if any('mined' in specs[a]['seeds'] for a in live):
        stages['mined_edits'] = ('proposals.parquet',)
    if any(specs[a].get('fp_override') for a in live):
        stages['delta_fp'] = ('exp142_delta_fp.npy', 'exp142_delta_fp_index.parquet', 'exp142_delta_fp.json')
    runs = require_stages(cfg, paths, stages)
    bench = Bench(runs['benchmark']); judge_folder = runs['judge']
    answers = bench.answers().set_index('molecule_id').loc[sorted(bench.queries.molecule_id)].reset_index()
    labels = answers[['molecule_id', 'role', 'novelty_proxy', 'cohort']]

    # 1. exp_130's gate, so every arm runs on the same molecules a submission would generate for.
    base_frame, _ = nf.features(bench, judge_folder, {})
    base_frame = base_frame.merge(labels, on='molecule_id', validate='one_to_one')
    base_frame['nothing_fits'] = base_frame.novelty_proxy.eq('C3').astype(float)
    p_gate, gate_record = ff.gate(base_frame, cfg)
    gated = set(p_gate.index[p_gate.to_numpy() >= gate_record['threshold']])
    if cfg['molecules_limit']:
        gated = set(sorted(gated)[:cfg['molecules_limit']])
    gate_record['gated'] = len(gated); io.write_json(out / f'{t}_gate.json', gate_record)
    print(f'Gate: {len(gated)} molecules (share {cfg["gate_share"]}); report C3 captured {gate_record["report_c3_captured"]:.2f}', flush=True)

    # 2. Environments, token model and per-job extras, each only if a live arm needs it.
    env = fb.environment(cfg, paths)
    ice = ice_environment(cfg, paths, env) if any(specs[a].get('refine') for a in live) else None
    token, token_log = (train_token_model(cfg, paths, env, bench, out) if any(specs[a].get('token_model') for a in live) else (None, None))
    rel_seeds, mined_seeds = seed_lists(cfg, judge_folder, runs.get('mined_edits'))
    extras = dict(relative_bits=relative_bits(judge_folder) if any(specs[a].get('fp_blend') for a in live) else {},
                  override=override_probs(runs['delta_fp']) if 'delta_fp' in runs else {},
                  relatives=rel_seeds, mined=mined_seeds)
    judge = Judge(judge_folder); baseline = pd.read_parquet(judge_folder / 'baseline.parquet')
    sources, info, rows_by = {}, {}, {}
    for name in live:
        acfg = specs[name]; jobs = arm_jobs(bench, answers, acfg, gated, extras)
        rows = generate_arm(name, acfg, jobs, env, ice, str(runs['frigid_adapted'] / 'mist_adapted.pt'), token, paths, out, cfg)
        props, stats = canonical(fb.to_proposals(rows, name)); props = score_with_judge(judge, props); props['proposer'] = name
        io.write_frame(out / f'{t}_arm_{name}' / f'{t}_{name}_proposals.parquet', props)
        sources[name] = props; rows_by[name] = rows
        tani = [r['fp_tanimoto_to_truth'] for r in rows if 'fp_tanimoto_to_truth' in r]
        info[name] = dict(settings={k: acfg.get(k) for k in sorted(ARM_KEYS)}, timing=ff.timing(rows), proposals=stats,
                          fp_tanimoto_to_truth=float(np.mean(tani)) if tani else None, jobs=len(jobs),
                          seed_survivors=float(np.mean([r.get('seed_survivors_in_top_k', 0) for r in rows])) if acfg.get('refine') else None)
        print(f"arm {name}: {info[name]['timing']['seconds_per_molecule']} s/mol, fp Tanimoto {info[name]['fp_tanimoto_to_truth']}, "
              f"{stats['valid_unique_rows']} unique structures", flush=True)

    # 3. exp_130's promotion and recall on the gated absent molecules, every arm vs the reference arm.
    frame, best = nf.features(bench, judge_folder, sources)
    frame = frame.merge(labels, on='molecule_id', validate='one_to_one'); frame['nothing_fits'] = frame.novelty_proxy.eq('C3').astype(float)
    base25 = baseline[baseline['rank'] <= 25]
    absent = answers[answers.cohort.eq('absent') & answers.molecule_id.isin(gated)]
    key = answers.set_index('molecule_id').answer_key
    hits = {n: set(p.molecule_id[p.candidate_key.eq(p.molecule_id.map(key))]) & set(absent.molecule_id) for n, p in sources.items()}
    ref = cfg['reference_arm']; results = {}
    for name in tqdm(live, desc='evaluate arms'):
        r = dict(info[name], recall=recall(sources[name], answers).get(name, {}),
                 recall_gated_absent=len(hits[name]) / max(len(absent), 1),
                 recall_vs_reference=paired_recall(hits[name], hits[ref], set(absent.molecule_id), cfg['seed'], cfg['bootstrap_draws']),
                 promotion=ff.promotion(frame, best, answers, base25, name, cfg))
        r['projected_hidden_seconds'] = ff.projected_seconds(r['timing'], cfg)
        r['promotion'].pop('policy_grid'); results[name] = r
    verdict, chosen = decide(results, cfg)
    io.write_json(out / f'{t}_arms.json', finite(results))
    print_table(results, ref, chosen, verdict, skipped)
    return finite(dict(verdict=verdict, chosen_arm=chosen, revision=REVISION, arms=arms, skipped=skipped,
                       token_model=token_log, ice_environment=ice, gate={k: v for k, v in gate_record.items()
                       if k not in ('names', 'fill', 'flag', 'mean', 'std', 'weights')},
                       summary={n: summary_row(r) for n, r in results.items()}, inputs={k: str(v) for k, v in runs.items()},
                       seconds=time.monotonic() - started,
                       caveat='Judge baseline, not the 0.481 list; report role already read by exp_101/104/105/119/130. '
                              'ms-pred keeps its own ICEBERG prediction cache (library-internal).'))


def decide(results, cfg):
    """Pre-registered: best calibration promotion MRR among arms within the time budget. IMPROVES_FRIGID
    needs that arm to differ from the reference and to beat it on report gated-absent recall (paired 95% CI
    above zero) without losing a rank-1 answer; otherwise NO_ARM_BEATS_REFERENCE."""
    ref = cfg['reference_arm']
    from .frigid_fast import choose
    chosen, _ = choose(results, cfg)
    if chosen is None:
        return 'NO_ARM_FITS_BUDGET', None
    r = results[chosen]; ci = (r['recall_vs_reference'] or {}).get('ci95')
    lost = ((r['promotion'].get('report') or {}).get('rank1_lost') or 0)
    if chosen != ref and ci and ci[0] > 0 and lost == 0:
        return 'IMPROVES_FRIGID', chosen
    return 'NO_ARM_BEATS_REFERENCE', chosen


def summary_row(r):
    p = r['promotion']; rep = p['report'] or {}; vs = r['recall_vs_reference'] or {}
    return dict(seconds_per_molecule=r['timing']['seconds_per_molecule'], projected_hidden_seconds=r['projected_hidden_seconds'],
                fp_tanimoto_to_truth=r['fp_tanimoto_to_truth'], recall_gated_absent=r['recall_gated_absent'],
                recall_delta_vs_reference=vs.get('delta'), recall_ci95_vs_reference=vs.get('ci95'),
                calibration_mrr25=p['rule']['calibration_mrr25'], rule=dict(tau=p['rule']['tau'], slot=p['rule']['slot']),
                promotion_delta=(rep.get('paired') or {}).get('delta'), promotion_ci95=(rep.get('paired') or {}).get('ci95'),
                rank1_lost=rep.get('rank1_lost'), seed_survivors=r.get('seed_survivors'))


def print_table(results, ref, chosen, verdict, skipped):
    f = lambda v, d=3: '-' if v is None else f'{v:.{d}f}'
    rows = []
    for n, r in results.items():
        s = summary_row(r); ci = s['recall_ci95_vs_reference'] or [None, None]; pc = s['promotion_ci95'] or [None, None]
        rows.append(dict(arm=n + (' (ref)' if n == ref else '') + (' *' if n == chosen else ''), s_per_mol=f(s['seconds_per_molecule'], 1),
                         hidden_h=f(s['projected_hidden_seconds'] and s['projected_hidden_seconds'] / 3600, 2),
                         fp_tani=f(s['fp_tanimoto_to_truth']), recall=f(s['recall_gated_absent']),
                         d_recall=f(s['recall_delta_vs_reference']), ci=f'[{f(ci[0])}, {f(ci[1])}]',
                         promote=f(s['promotion_delta'], 4), promote_ci=f'[{f(pc[0], 4)}, {f(pc[1], 4)}]', lost1=s['rank1_lost']))
    print(pd.DataFrame(rows).to_string(index=False))
    for n, why in skipped.items():
        print(f'  skipped {n}: {why}')
    print('Chosen arm (calibration, within budget):', chosen, '| VERDICT:', verdict, flush=True)
