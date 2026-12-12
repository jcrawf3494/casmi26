"""exp_201: our exp_123 Qwen generator writes rank-2 rescues into the scored 0.526 lists (Author: J).

The December 12 submission (V66AG + weak-group split + six-model isomer fusion, 0.526 public)
answers 400 molecules from databases and library matches alone. Its own weak group -- no library
match at 0.825, the external library left rank 1 alone, positive spectra only -- is where the
answer is at rank 1 or missing rather than mis-ranked (the board probes read about 0.001 for
ranks 2-25 there), so it is the only place a generator can pay and nearly the only place an
insert at rank 2 costs almost nothing.

Two steps, and they must stay apart in the notebook:

``generate`` runs while the notebook still has time. It shards the weak group across the available
GPUs and samples the packaged exp_123 v2 generator (``casmi26-exp123-qwen-v2``: Qwen3-0.6B +
LoRA, its own exp_122 formula scorer) in one isolated subprocess per GPU, the arrangement exp_192
Stage D already ran on Kaggle. A worker that runs out of memory, crashes or overruns its budget
takes nothing with it: the other shard's proposals are still merged, and the notebook's own
submission is only ever read. Conditioning is the exp_100 judge's predicted fingerprint, the
formula hypotheses from the corrected neutral mass and one judge relative. Every proposal is
scored by the judge, and so is every candidate on the list as it stands -- which for the weak
group is the pre-overlay snapshot the STRAT cell restores at the end.

``admit`` runs after the STRAT cell and is pure pandas: at most ``max_per_list`` proposals enter at
rank 2 if they beat every judged candidate from rank 2 down by the package's own margin and pass
the mass-ppm window. Rank 1 is never touched, the list stays within 25 unique official keys, and
``submission.csv`` is replaced atomically only after every check passes.

exp_123 measured the other half of the problem: it wrote the exact absent structure for 14.64% of
its cohort but ranked it first among its own proposals for 1.79%, so the order here is the
judge's, never the generator's.
"""
from __future__ import annotations
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
MANIFEST = 'exp192_qwen_manifest.json'          # the name the exp_123 v2 package carries
EDIT_MANIFEST = 'edit_pilot.json'
STATE = 'exp192_qwen_state.pt'
PROPOSALS = 'exp201_qwen_proposals.parquet'
BASE_SCORES = 'exp201_base_scores.parquet'
EXECUTION = 'exp201_qwen_execution.parquet'
PARTICIPATION = 'exp201_qwen_participation.json'
ADMISSION = 'exp201_admission.parquet'
REPORT = 'exp201_admission.json'
SNAPSHOT = 'submission_pre_qwen.csv'
BOOTSTRAP = ('import sys; sys.path.insert(0, {root!r}); '
             'from casmi.qwen_rescue import worker; worker(sys.argv[1])')


# --------------------------------------------------------------------------- shared helpers

def candidate_keys(smiles_list):
    """Official metric keys, ``None`` where RDKit cannot parse the entry."""
    from .metric import smiles_to_inchikey14
    return [smiles_to_inchikey14(s) for s in smiles_list]


def list_of(cell):
    return [s for s in str(cell).split(';') if s]


def formula_of(smiles):
    """Hill formula of one SMILES, or '' when RDKit cannot read it."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.MolFromSmiles(str(smiles))
    return rdMolDescriptors.CalcMolFormula(mol).replace('+', '').replace('-', '') if mol is not None else ''


def consensus_formula(smiles_list, depth, minimum):
    """The formula that at least ``minimum`` of the first ``depth`` list entries share, else ''."""
    from collections import Counter
    counts = Counter(f for f in (formula_of(s) for s in smiles_list[:depth]) if f)
    if not counts:
        return ''
    formula, n = counts.most_common(1)[0]
    return formula if n >= minimum else ''


def weak_group(work, comp, lib_tau=0.825):
    """The scored notebook's own weak group, computed from the files its stages wrote.

    A faithful port of the notebook's ``_weak_group`` helper so the generator can start before
    that helper is defined: no library match at or above ``lib_tau``, the external library left
    rank 1 alone, positive spectra only. Every file it reads is frozen by the time the pre-overlay
    snapshot is taken, so this set equals the helper's. The admission step is still gated on the
    notebook's own helper, which is the authority.
    """
    work = Path(work)
    sub = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
    test = pd.read_parquet(Path(comp) / 'test.parquet', columns=['molecule_id', 'ionization_mode'])
    evidence = pd.read_parquet(work / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    library = evidence.groupby('molecule_id').library_max.max().to_dict()
    read = (lambda p: dict(pd.read_csv(p, dtype=str, keep_default_na=False).iloc[:, :2].values)
            if os.path.exists(p) else {})
    pre = read(work / 'submission_pre_apex_extlib.csv')
    current = read(work / 'submission_pre_uniq.csv')
    reference = read(work / 'submission_before_vt.csv')
    positive = test.assign(p=test.ionization_mode.astype(str).str.lower().str.startswith('pos')) \
                   .groupby('molecule_id').p.all().to_dict()
    leader = lambda s: str(s).split(';')[0]
    weak = set()
    for mid, cell in zip(sub.molecule_id, sub.smiles):
        fallback = reference.get(mid, cell)
        if (not library.get(mid, 0.0) >= lib_tau
                and leader(pre.get(mid, fallback)) == leader(current.get(mid, fallback))
                and bool(positive.get(mid, False))):
            weak.add(str(mid))
    return weak


def locate_package(manifest_name, roots, work, folder):
    """An attached package, extracted in place or unpacked from its archive (exp_192 Stage D)."""
    import zipfile
    from .edit_pilot import unpack_pilot
    roots = [Path(r) for r in roots]
    direct = sorted((p for root in roots for p in root.rglob(manifest_name)), key=lambda p: len(str(p)))
    if direct and not any(direct[0].parent.rglob('*.zip')):
        return direct[0].parent
    for archive in sorted((p for root in roots for p in root.rglob('*.zip')), key=lambda p: len(str(p))):
        try:
            with zipfile.ZipFile(archive) as opened:
                names = [Path(n).name for n in opened.namelist()]
        except Exception:
            continue
        if manifest_name in names:
            return unpack_pilot(archive.parent, Path(work), manifest=manifest_name, folder=folder)
    if direct:
        return direct[0].parent
    raise FileNotFoundError(f'no {manifest_name} under {[str(r) for r in roots]}')


def prepare_site(packages, site):
    """Install the packaged wheels into their own directory, over nothing the notebook loaded.

    Skips every wheel of a package the running kernel already has at a version its own stages
    depend on (torch, numpy, pandas, pyarrow, rdkit and the CUDA libraries).
    """
    site = Path(site)
    marker = site / '.exp201_site_ok'
    if marker.is_file():
        return dict(reused=True, site=str(site))
    skip = ('torch-', 'torchvision-', 'torchaudio-', 'triton-', 'nvidia_', 'nvidia-',
            'numpy-', 'scipy-', 'pandas-', 'pyarrow-', 'rdkit-')
    chosen = {}
    for root in packages:
        for wheel in sorted(Path(root).rglob('*.whl')):
            if wheel.name.lower().startswith(skip):
                continue
            chosen.setdefault(wheel.name.lower().split('-')[0].replace('_', '-'), str(wheel))
    site.mkdir(parents=True, exist_ok=True)
    if chosen:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                        '--upgrade', '--target', str(site), *chosen.values()], check=True)
    marker.write_text(json.dumps(dict(wheels=len(chosen))), encoding='utf-8')
    return dict(reused=False, site=str(site), wheels=len(chosen))


# --------------------------------------------------------------------------- step 1, in a worker

def load_generator(package, device, dtype='float32'):
    """The packaged exp_123 v2 Qwen3-0.6B snapshot with its LoRA and fingerprint prefix."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from .qwen_generator import Generator
    package = Path(package)
    manifest = json.loads((package / MANIFEST).read_text(encoding='utf-8'))
    settings = dict(manifest['generator'])
    tokenizer = AutoTokenizer.from_pretrained(package / 'model')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(package / 'model', dtype=getattr(torch, dtype)).to(device)
    base = get_peft_model(base, LoraConfig(r=settings['lora_rank'], lora_alpha=settings['lora_alpha'],
                                           lora_dropout=settings['lora_dropout'],
                                           target_modules=settings['lora_targets'], task_type='CAUSAL_LM'))
    generator = Generator(base, tokenizer, settings, device)
    state = torch.load(package / manifest.get('state_file', STATE), map_location=device, weights_only=True)
    loaded = set_peft_model_state_dict(generator.base, state['lora'])
    unexpected = list(getattr(loaded, 'unexpected_keys', []) or [])
    if unexpected:
        raise ValueError(f'LoRA state does not fit this model: {unexpected[:5]}')
    generator.prefix.load_state_dict(state['prefix'])
    generator.base.eval(); generator.prefix.eval()
    return generator, manifest, settings


def judge_scores(models, z, smiles_list, device):
    """The judge's score for each SMILES; an unreadable one scores -1e9 instead of raising."""
    import torch
    from . import sprint_data as sd
    if not smiles_list:
        return np.zeros(0, dtype=float)
    packed, usable = [], []
    for smiles in smiles_list:
        try:
            packed.append(sd.chemistry(smiles)[-1]); usable.append(True)
        except Exception:
            packed.append(np.zeros(256, dtype=np.uint8)); usable.append(False)
    fingerprints = torch.as_tensor(np.unpackbits(np.stack(packed), axis=-1).astype(np.float32), device=device)
    with torch.inference_mode():
        values = np.mean([(model.candidates(fingerprints)
                           @ torch.as_tensor(z[j], dtype=torch.float32, device=device)).cpu().numpy() / c['temperature']
                          for j, (_, model, c) in enumerate(models)], axis=0)
    return np.where(usable, values, -1e9)


def worker(config_path):
    """One shard of the weak group, in its own process: generate, score, write JSON.

    Nothing here touches ``submission.csv``. The driver reads the JSON this writes.
    """
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    for path in (cfg['site'], cfg['casmi_root']):
        if path and path not in sys.path:
            sys.path.insert(0, path)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    started = time.monotonic()
    import math
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    from .class3_bench import formula_hypotheses
    from .class3_judge import encode
    from .edit_pilot import LiveJudge, metric_clean
    from .formula_model import parse_formula
    from .formula_v2 import corrected_mass, load_scorer
    from .metric import smiles_to_inchikey14
    from .qwen_pilot import hypothesis_weights
    from .structure_decoder import formula_matches
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    qwen_package, edit_package = Path(cfg['qwen_package']), Path(cfg['edit_package'])
    generator, manifest, settings = load_generator(qwen_package, device, cfg['dtype'])
    for key in ('samples', 'min_samples', 'sample_batch', 'hypotheses'):
        if cfg.get(key) is not None:
            settings[key] = int(cfg[key])
    policy = dict(manifest['policy'])
    test = pd.read_parquet(cfg['test_parquet'])
    test['molecule_id'] = test.molecule_id.astype(str)
    test = test[test.molecule_id.isin(set(cfg['molecule_ids']))].copy()
    judge = LiveJudge(edit_package, test, device, cfg['pool_batch'])
    scorer, fcfg, formula_source = load_scorer(qwen_package / 'formula_v2', device)
    load_seconds = time.monotonic() - started
    deadline = started + float(cfg['budget_seconds'])
    records, per_molecule = [], {}
    for index, mid in enumerate(cfg['molecule_ids']):
        molecule_started = time.monotonic()
        record = dict(molecule_id=mid, status='NO_ACCEPTED_SPECTRA', samples=0, formula_matched=0,
                      proposals=0, hypotheses=0, relative='', neutral_mass=np.nan, detail='', seconds=0.0)
        if molecule_started > deadline:
            record['status'] = 'BUDGET_STOPPED'
        elif mid not in judge.view.groups:
            pass
        else:
            try:
                rows = judge.view.groups[mid]
                record['accepted_spectra'] = len(rows)
                mass = float(corrected_mass(judge.view, rows, fcfg))
                record['neutral_mass'] = mass
                control = metric_clean(cfg['lists'].get(mid, [])) or []
                if not math.isfinite(mass) or mass <= 0:
                    record['status'] = 'NO_NEUTRAL_MASS'
                elif len(control) < 2:
                    record['status'] = 'LIST_TOO_SHORT'
                else:
                    z, fingerprint = encode(judge.models, judge.view, rows, device)
                    hypotheses = formula_hypotheses(scorer, judge.view, {mid: rows}, {mid: mass}, fcfg, device)
                    hypotheses = hypotheses.sort_values('rank').head(settings['hypotheses'])
                    record['hypotheses'] = len(hypotheses)
                    # The judge's opinion of the list as it stands, whatever the generator does.
                    control_keys = candidate_keys(control)
                    control_scores = judge_scores(judge.models, z, control, device)
                    base = {str(k): float(s) for k, s in zip(control_keys, control_scores)
                            if k is not None and math.isfinite(float(s)) and float(s) > -1e8}
                    if not len(hypotheses):
                        record['status'] = 'NO_FORMULA_HYPOTHESIS'
                        per_molecule[mid] = dict(corrected_mass=mass, relative='', base=base, proposals=[])
                    else:
                        found = judge.relatives(z, mass, dict(seeds=1, relative_band_da=float(
                            policy.get('relative_band_da', 100.0))))
                        relative = found[0] if found else None
                        record['relative'] = relative or ''
                        torch.manual_seed(int(cfg['seed']) + int(cfg['worker_id']) * 10007 + index)
                        pairs = list(zip(hypotheses.formula.tolist(), hypotheses.log_prior.astype(float).tolist()))
                        counts = {}
                        for (formula, log_prior), weight in zip(pairs, hypothesis_weights([p[1] for p in pairs])):
                            target = parse_formula(formula)
                            if settings.get('require_formula_match', True) and target is None:
                                continue
                            draws = max(settings['min_samples'], int(round(settings['samples'] * float(weight))))
                            for start in range(0, draws, settings['sample_batch']):
                                if time.monotonic() > deadline:
                                    break
                                batch = min(settings['sample_batch'], draws - start)
                                for smiles in generator.sample(np.asarray(fingerprint, dtype=np.float32),
                                                               formula, relative, batch):
                                    record['samples'] += 1
                                    if settings.get('require_formula_match', True) and not formula_matches(smiles, target):
                                        continue
                                    record['formula_matched'] += 1
                                    key = smiles_to_inchikey14(smiles)
                                    molecule = Chem.MolFromSmiles(smiles)
                                    if not key or molecule is None:
                                        continue
                                    Chem.RemoveStereochemistry(molecule)
                                    entry = counts.setdefault(key, [0, Chem.MolToSmiles(molecule), formula,
                                                                    float(log_prior), float(weight),
                                                                    float(rdMolDescriptors.CalcExactMolWt(molecule))])
                                    entry[0] += 1
                        ordered = sorted(((k, v) for k, v in counts.items() if k not in base),
                                         key=lambda kv: (-kv[1][0] - math.log(max(kv[1][4], 1e-6)) * 1e-3, kv[0]))
                        scores = judge_scores(judge.models, z, [v[1] for _, v in ordered], device) if ordered else []
                        proposals = []
                        for rank, ((key, entry), score) in enumerate(zip(ordered, scores), start=1):
                            if not math.isfinite(float(score)) or float(score) < -1e8:
                                continue
                            proposals.append(dict(candidate_key=key, smiles=entry[1], count=int(entry[0]),
                                                  formula=entry[2], log_prior=float(entry[3]), weight=float(entry[4]),
                                                  exact_mass=float(entry[5]), judge_score=float(score),
                                                  ppm_error=abs(entry[5] - mass) / mass * 1e6, proposer_rank=rank))
                        per_molecule[mid] = dict(corrected_mass=mass, relative=relative or '', base=base,
                                                 proposals=proposals)
                        record.update(status='COMPLETE', proposals=len(proposals))
            except Exception as error:                        # one molecule, not the shard
                record.update(status='QWEN_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
        record['seconds'] = time.monotonic() - molecule_started
        records.append(record)
        Path(cfg['out_json']).write_text(json.dumps(
            dict(worker_id=cfg['worker_id'], device=device, policy=policy, formula_source=formula_source,
                 generator=settings, load_seconds=load_seconds, total_seconds=time.monotonic() - started,
                 records=records, per_molecule=per_molecule), default=str), encoding='utf-8')
    return 0


# --------------------------------------------------------------------------- step 1, the driver

def generate(cfg, work, test_path, edit_package, qwen_package, molecule_ids, casmi_root, site,
             budget_seconds, devices=1):
    """Shard the weak group over the GPUs, run one isolated worker each, merge what came back.

    A worker that crashes, runs out of memory or overruns is recorded and skipped; the others'
    proposals are still written. Returns the participation summary and writes
    ``exp201_qwen_proposals.parquet``, ``exp201_base_scores.parquet``,
    ``exp201_qwen_execution.parquet`` and ``exp201_qwen_participation.json``.
    """
    import concurrent.futures
    started = time.monotonic()
    work = Path(work); out = Path(cfg.get('out', work))
    wanted = [str(m) for m in molecule_ids]
    sub = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {str(m): list_of(s)[:25] for m, s in zip(sub.molecule_id, sub.smiles)}
    unknown = sorted(set(wanted) - set(lists))
    if unknown:
        raise KeyError(f'{len(unknown)} requested molecules are not in submission.csv, e.g. {unknown[:3]}')
    shards = [wanted[i::devices] for i in range(max(1, devices))] if devices >= 2 else [wanted]
    shards = [s for s in shards if s]
    script = work / 'exp201_qwen_worker_bootstrap.py'
    script.write_text(BOOTSTRAP.format(root=str(casmi_root)) + '\n', encoding='utf-8')
    jobs = []
    for index, shard in enumerate(shards):
        payload = dict(worker_id=index, casmi_root=str(casmi_root), site=str(site),
                       qwen_package=str(qwen_package), edit_package=str(edit_package),
                       test_parquet=str(test_path), molecule_ids=shard,
                       lists={m: lists[m] for m in shard}, pool_batch=int(cfg['pool_batch']),
                       dtype=cfg['qwen_dtype'], seed=int(cfg['seed']), budget_seconds=float(budget_seconds),
                       samples=cfg.get('samples'), min_samples=cfg.get('min_samples'),
                       sample_batch=cfg.get('sample_batch'), hypotheses=cfg.get('hypotheses'),
                       out_json=str(out / f'exp201_qwen_worker_{index}.json'))
        path = out / f'exp201_qwen_worker_{index}_config.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        jobs.append((index, path, payload))

    def run(index, path, payload):
        environment = dict(os.environ)
        if devices:
            environment['CUDA_VISIBLE_DEVICES'] = str(index)
        done = subprocess.run([sys.executable, str(script), str(path)], env=environment,
                              capture_output=True, text=True, timeout=max(300.0, budget_seconds + 300.0))
        if done.returncode:
            raise RuntimeError(f'worker {index} exited {done.returncode}: {done.stderr[-600:]}')
        return json.loads(Path(payload['out_json']).read_text(encoding='utf-8'))

    outputs, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [(index, pool.submit(run, index, path, payload)) for index, path, payload in jobs]
        for index, future in futures:
            try:
                outputs.append(future.result())
            except Exception as error:
                failures.append(dict(worker_id=index, error=f'{type(error).__name__}: {error}'[:300]))
                # A finished-but-unmerged shard still has its own JSON; read what it wrote.
                partial = out / f'exp201_qwen_worker_{index}.json'
                if partial.is_file():
                    try:
                        outputs.append(json.loads(partial.read_text(encoding='utf-8')))
                        failures[-1]['partial_merged'] = True
                    except Exception:
                        pass
    records, proposals, scores, policy, settings, formula_source = [], [], [], {}, {}, ''
    for payload in outputs:
        records.extend(payload.get('records', []))
        policy = payload.get('policy') or policy
        settings = payload.get('generator') or settings
        formula_source = payload.get('formula_source') or formula_source
        for mid, molecule in payload.get('per_molecule', {}).items():
            for position, (key, score) in enumerate(molecule.get('base', {}).items(), start=1):
                scores.append(dict(molecule_id=mid, position=position, candidate_key=key, score=float(score)))
            for proposal in molecule.get('proposals', []):
                proposals.append(dict(proposal, molecule_id=mid))
    frame = pd.DataFrame(proposals)
    if len(frame):
        floor = float(policy.get('formula_floor', -10.0))
        frame['adjusted'] = (frame.judge_score.astype(float) - float(policy.get('delta', 0.0))
                             + float(policy.get('lam', 0.0)) * np.maximum(frame.log_prior.astype(float), floor))
        io.write_frame(out / PROPOSALS, frame)
    if scores:
        io.write_frame(out / BASE_SCORES, pd.DataFrame(scores))
    execution = pd.DataFrame(records)
    if len(execution):
        io.write_frame(out / EXECUTION, execution)
    done = execution.status.eq('COMPLETE') if len(execution) else pd.Series(dtype=bool)
    result = dict(revision=REVISION, requested=len(wanted), shards=[len(s) for s in shards],
                  answered=len(execution), generated_molecules=int(done.sum()),
                  molecules_with_proposals=int(frame.molecule_id.nunique()) if len(frame) else 0,
                  proposals=len(frame), samples=int(execution.samples.sum()) if len(execution) else 0,
                  formula_matched=int(execution.formula_matched.sum()) if len(execution) else 0,
                  status_counts=execution.status.value_counts().to_dict() if len(execution) else {},
                  errors=(execution.loc[execution.status.eq('QWEN_ERROR'), 'detail'].value_counts().head(5).to_dict()
                          if len(execution) else {}),
                  seconds_per_generated_molecule=(float(execution.loc[done, 'seconds'].mean())
                                                  if len(execution) and done.any() else None),
                  workers=len(jobs), workers_failed=len(failures), worker_failures=failures,
                  load_seconds=[payload.get('load_seconds') for payload in outputs],
                  seconds=time.monotonic() - started, budget_seconds=budget_seconds,
                  policy=policy, generator=settings, formula_source=formula_source)
    io.write_json(out / PARTICIPATION, result)
    return result


# --------------------------------------------------------------------------- step 2 (CPU, last)

def admit(work, rescue_cfg, molecule_ids=None, source=None):
    """Insert the admitted proposals at rank 2 and rewrite ``submission.csv`` atomically.

    Nothing is written until every check passes: the row set and order are the notebook's own,
    rank 1 is byte-identical for every molecule, each list holds 1-25 entries whose official keys
    are unique and parseable. A molecule is skipped (and recorded) when its final list is not the
    one ``generate`` scored, when a key cannot be parsed, or when no proposal clears the margin.
    """
    work = Path(work); source = Path(source or work)
    out = Path(rescue_cfg.get('out', work))
    sub_path = work / 'submission.csv'
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    if list(sub.columns[:2]) != ['molecule_id', 'smiles']:
        raise ValueError(f'unexpected submission columns: {list(sub.columns)}')
    if not (source / PROPOSALS).exists():
        report = dict(status='no_proposals_submission_kept', admitted=0, molecules_changed=0)
        io.write_json(out / REPORT, report)
        return report
    proposals = pd.read_parquet(source / PROPOSALS)
    scores = pd.read_parquet(source / BASE_SCORES)
    margin = float(rescue_cfg.get('margin', 0.0))
    per_list = int(rescue_cfg.get('max_per_list', 1))
    ppm_window = float(rescue_cfg.get('mass_ppm', 10.0))
    minimum_count = int(rescue_cfg.get('min_count', 1))
    depth = int(rescue_cfg.get('consensus_depth', 5))
    minimum = int(rescue_cfg.get('consensus_minimum', 3))
    mode = str(rescue_cfg.get('consensus_mode', 'prefer'))
    if mode not in ('off', 'prefer', 'require'):
        raise ValueError("consensus_mode is 'off', 'prefer' or 'require'")
    eligible = set(str(m) for m in molecule_ids) if molecule_ids is not None else set(proposals.molecule_id.astype(str))
    by_molecule = {str(m): f for m, f in proposals.groupby(proposals.molecule_id.astype(str))}
    scored = {str(m): f for m, f in scores.groupby(scores.molecule_id.astype(str))}
    rows, new_lists, admitted = [], [], 0
    for mid, cell in zip(sub.molecule_id.astype(str), sub.smiles):
        final = list_of(cell)
        new_lists.append(cell)
        if mid not in eligible or mid not in by_molecule or mid not in scored:
            continue
        record = dict(molecule_id=mid, status='SKIPPED', admitted=0, slots_before=len(final),
                      slots_after=len(final), threshold=np.nan, best_adjusted=np.nan,
                      consensus_formula='', admitted_smiles='', proposals=len(by_molecule[mid]))
        keys = candidate_keys(final)
        table = dict(zip(scored[mid].candidate_key.astype(str), scored[mid].score.astype(float)))
        if len(final) < 2 or any(k is None for k in keys):
            record['status'] = 'SKIP_UNPARSEABLE_LIST'
        elif len(set(keys)) != len(keys):
            record['status'] = 'SKIP_DUPLICATE_KEYS'
        elif any(str(k) not in table for k in keys):
            record['status'] = 'SKIP_LIST_NOT_SCORED'
        else:
            threshold = max(float(table[str(k)]) for k in keys[1:])
            record['threshold'] = threshold
            candidates = by_molecule[mid]
            candidates = candidates[~candidates.candidate_key.astype(str).isin({str(k) for k in keys})]
            if 'ppm_error' in candidates.columns:
                candidates = candidates[candidates.ppm_error.astype(float) <= ppm_window]
            if 'count' in candidates.columns:
                candidates = candidates[candidates['count'].astype(int) >= minimum_count]
            consensus = consensus_formula(final, depth, minimum) if mode != 'off' else ''
            record['consensus_formula'] = consensus
            if mode == 'require' and consensus:
                candidates = candidates[candidates.formula.astype(str) == consensus]
            candidates = candidates[candidates.adjusted.astype(float) > threshold + margin]
            if not len(candidates):
                record['status'] = 'NO_PROPOSAL_CLEARS'
            else:
                agrees = ((candidates.formula.astype(str) == consensus).astype(int)
                          if mode == 'prefer' and consensus else 0)
                candidates = candidates.assign(_agrees=agrees).sort_values(
                    ['_agrees', 'adjusted', 'candidate_key'], ascending=[False, False, True], kind='stable')
                take = candidates.head(per_list)
                merged = ([final[0]] + take.smiles.astype(str).tolist() + final[1:])[:25]
                new_lists[-1] = ';'.join(merged)
                admitted += len(take)
                record.update(status='ADMITTED', admitted=len(take), slots_after=len(merged),
                              best_adjusted=float(take.adjusted.iloc[0]),
                              admitted_smiles=';'.join(take.smiles.astype(str)))
        rows.append(record)
    result = sub.copy(); result['smiles'] = new_lists
    _validate(sub, result)
    audit = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['molecule_id', 'status'])
    io.write_frame(out / ADMISSION, audit)
    sub.to_csv(work / SNAPSHOT, index=False)
    temporary = str(sub_path) + '.qwen_tmp'
    result.to_csv(temporary, index=False)
    os.replace(temporary, sub_path)
    report = dict(status='admitted' if admitted else 'nothing_admitted_submission_kept', revision=REVISION,
                  admitted=admitted, molecules_changed=int((result.smiles != sub.smiles).sum()),
                  molecules_considered=len(rows),
                  statuses=audit.status.value_counts().to_dict() if len(audit) else {},
                  margin=margin, max_per_list=per_list, mass_ppm=ppm_window, min_count=minimum_count,
                  consensus_mode=mode, consensus_depth=depth, consensus_minimum=minimum, snapshot=SNAPSHOT)
    io.write_json(out / REPORT, report)
    return report


def _validate(before, after):
    """Every contract the competition and this design put on the rewritten file."""
    if len(after) != len(before) or not (after.molecule_id.values == before.molecule_id.values).all():
        raise ValueError('molecule rows changed')
    for mid, old, new in zip(before.molecule_id.astype(str), before.smiles, after.smiles):
        a, b = list_of(old), list_of(new)
        if not 1 <= len(b) <= 25:
            raise ValueError(f'{mid}: {len(b)} slots')
        if a and b[0] != a[0]:
            raise ValueError(f'{mid}: rank 1 changed')
        keys = candidate_keys(b)
        parsed = [k for k in keys if k is not None]
        if len(set(parsed)) != len(parsed):
            raise ValueError(f'{mid}: duplicate official keys')
