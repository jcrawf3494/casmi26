"""FRIGID/MIST driver that runs INSIDE the isolated Python 3.10 FRIGID environment (Author: J).

Standalone on purpose: it imports nothing from casmi, only the pinned FRIGID source (Apache-2.0,
coleygroup/FRIGID) and its own dependencies, which conflict with ours. exp_103/104 call it with
``<venv python> frigid_driver.py <mode> <settings.json>``. Our code decides the formula
hypotheses; this file only assigns subformulae for each given formula (FRIGID's own
``get_output_dict``), encodes spectra with MIST, averages a molecule's spectra, and decodes with
FRIGID's ``generate_with_formula_filter``. Output is JSON lines, resumable per job line.

exp_141 adds, all off unless the settings name them (exp_103/104/130 settings run unchanged):
  fp_mode      'mean' (default: average MIST probabilities over spectra, then threshold),
               'max' (bitwise max), or 'per_spectrum' (one decode per spectrum, rows merged).
  fp_blend     weight w: probs = (1 - w) * MIST + w * the job's ``relative_bits`` (Morgan bits of
               the judge's top relative), before thresholding.
  fp_override  a job's ``fp_override`` probabilities (exp_142 delta model) replace MIST's.
  token_model  path to an NGBoost token-length model fitted by ``train_length`` on our own
               structures; FRIGID-base without one samples lengths regardless of formula.
  refine       mode: FRIGID's ICEBERG-guided refinement (IcebergSampler), optionally seeded with
               the job's ``seeds`` (relatives, mined edits) before round 0. Needs the merged
               frigid-ice environment (ms-pred + dgl); ms-pred keeps its own prediction cache.
"""
import json
import shutil
import sys
import time
from pathlib import Path


def _setup(settings):
    sys.path.insert(0, str(Path(settings['frigid_src']) / 'src'))
    import numpy as np
    import torch
    torch.manual_seed(settings['seed']); np.random.seed(settings['seed'])
    import random
    random.seed(settings['seed'])
    return np, torch


def _features(np, spectra, formula, folder, settings):
    """MIST features of each supported spectrum for ONE formula hypothesis."""
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    from mist.utils.chem_utils import ION_LST
    from mist.utils.spectra_utils import get_output_dict
    shutil.rmtree(folder, ignore_errors=True); Path(folder).mkdir(parents=True)
    names = []
    for i, sp in enumerate(spectra):
        if sp['ion'] not in ION_LST or not sp['mz']:
            continue
        peaks = np.stack([np.asarray(sp['mz'], float), np.asarray(sp['inten'], float)], axis=1)
        tree = get_output_dict(f's{i}', peaks, formula, 'ppm', settings['mass_ppm'], sp['ion'])
        Path(folder, f's{i}.json').write_text(json.dumps(tree, default=float))
        names.append((f's{i}', sp['instrument']))
    if not names:
        return []
    feat = PeakFormula(subform_folder=str(folder), augment_data=False, cls_type='ms1', inten_transform='float',
        magma_modulo=settings['magma_modulo'], max_peaks=settings['max_peaks'])
    return [feat.featurize(Spectra(spectra_name=n, spectra_formula=formula, instrument=inst)) for n, inst in names]


def _encode(torch, encoder, features, device):
    from mist.data.featurizers import PeakFormula
    batch = PeakFormula.collate_fn(features)
    batch = {k: v.to(device) if hasattr(v, 'to') else v for k, v in batch.items()}
    probs, _ = encoder(batch)
    return probs


def _tanimoto(np, a, b):
    a = np.asarray(a) > .5; b = np.asarray(b) > .5
    return float((a & b).sum() / max((a | b).sum(), 1))


def generate(settings):
    np, torch = _setup(settings)
    from dlm.sampler import Sampler
    from dlm.utils.benchmark_utils import generate_with_formula_filter, normalize_formula, compute_morgan_fingerprint, binarize_fingerprint
    from mist.models.checkpoint import load_mist_checkpoint
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = load_mist_checkpoint(settings['mist_checkpoint'], device=device)
    if settings.get('encoder_state'):
        encoder.load_state_dict(torch.load(settings['encoder_state'], map_location=device, weights_only=True))
    encoder.eval(); sampler = Sampler(settings['dlm_checkpoint'])
    token = _token_model(settings)
    output = Path(settings['output']); done = set()
    if output.exists():
        done = {(r['molecule_id'], r['level'], r['formula']) for r in map(json.loads, output.read_text().splitlines()) if r}
    jobs = [json.loads(line) for line in Path(settings['jobs']).read_text().splitlines() if line.strip()]
    work = Path(settings['work']) / 'subformulae'
    with output.open('a') as sink:
        for n, job in enumerate(jobs):
            if (job['molecule_id'], job['level'], job['formula']) in done:
                continue
            started = time.time(); row = dict(molecule_id=job['molecule_id'], level=job['level'], formula=job['formula'], weight=job['weight'])
            formula = normalize_formula(job['formula'])
            truth = compute_morgan_fingerprint(job['smiles'], settings['fp_bits'], settings['fp_radius']) if job.get('smiles') else None
            if job['level'] == 1:
                fps = [np.asarray(truth, dtype=np.float32)]
            else:
                fps, used = _fingerprints(np, torch, encoder, job, formula, work, settings, device, binarize_fingerprint)
                if not fps:
                    row.update(error='no_supported_spectra', smiles=[], similarities=[], seconds=time.time() - started)
                    sink.write(json.dumps(row) + '\n'); sink.flush(); continue
                row['spectra_used'] = used
                if truth is not None:
                    row['fp_tanimoto_to_truth'] = float(np.mean([_tanimoto(np, f, truth) for f in fps]))
            smiles, sims, counts = [], [], [0, 0, 0]
            share = max(1, -(-job['n_required'] // len(fps)))
            for fp in fps:
                result = generate_with_formula_filter(sampler=sampler, fingerprint_array=fp, target_formula=formula, target_smiles=None,
                    n_required=share if len(fps) > 1 else job['n_required'], max_attempts=job['max_attempts'], batch_size=settings['batch_size'],
                    softmax_temp=settings['softmax_temp'], randomness=settings['randomness'], fp_radius=settings['fp_radius'],
                    fp_bits=settings['fp_bits'], **token)
                smiles += list(result[0]); sims += [float(x) for x in result[1]]
                counts = [c + int(x) for c, x in zip(counts, result[2:5])]
            row.update(smiles=smiles, similarities=sims, generated=counts[0], valid=counts[1], formula_matched=counts[2],
                seconds=time.time() - started)
            sink.write(json.dumps(row) + '\n'); sink.flush()
            print(f'[{n + 1}/{len(jobs)}] {job["molecule_id"]} L{job["level"]} {formula}: {len(row["smiles"])} structures', flush=True)


def finetune(settings):
    """Adapt the MIST encoder on our train-role spectra (true formula, Morgan-4096 targets)."""
    np, torch = _setup(settings)
    from dlm.utils.benchmark_utils import compute_morgan_fingerprint
    from mist.models.checkpoint import load_mist_checkpoint, configure_encoder_finetuning
    from mist.data.featurizers import PeakFormula
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = load_mist_checkpoint(settings['mist_checkpoint'], device=device)
    configure_encoder_finetuning(encoder, settings['strategy'])
    work = Path(settings['work'])

    def load(path, tag):
        items = []
        for k, line in enumerate(Path(path).read_text().splitlines()):
            job = json.loads(line); target = compute_morgan_fingerprint(job['smiles'], settings['fp_bits'], settings['fp_radius'])
            if target is None:
                continue
            for f in _features(np, job['spectra'], job['formula'], work / f'{tag}_{k}', settings):
                items.append((f, np.asarray(target, dtype=np.float32)))
            if k % 200 == 0:
                print(f'featurized {tag} {k}', flush=True)
        return items
    train, valid = load(settings['train'], 'train'), load(settings['valid'], 'valid')
    params = [p for p in encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=settings['lr'], weight_decay=settings['weight_decay'])
    rng = np.random.default_rng(settings['seed']); best = float('inf'); log = []

    def loss_of(items):
        probs = _encode(torch, encoder, [f for f, _ in items], device).clamp(1e-6, 1 - 1e-6)
        target = torch.as_tensor(np.stack([t for _, t in items]), device=device)
        return torch.nn.functional.binary_cross_entropy(probs, target)
    for step in range(1, settings['steps'] + 1):
        encoder.train(); batch = [train[i] for i in rng.choice(len(train), settings['batch'], replace=len(train) < settings['batch'])]
        loss = loss_of(batch); opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % settings['validate_every'] == 0 or step == settings['steps']:
            encoder.eval()
            with torch.no_grad():
                v = float(np.mean([loss_of(valid[i:i + 64]).item() for i in range(0, len(valid), 64)]))
            log.append(dict(step=step, train_loss=float(loss.item()), validation_bce=v)); print(log[-1], flush=True)
            if v < best:
                best = v; torch.save(encoder.state_dict(), settings['state_out'])
    Path(settings['log_out']).write_text(json.dumps(dict(log=log, best_validation_bce=best, train_items=len(train), valid_items=len(valid))))


def _token_model(settings):
    """FRIGID's token-length arguments from our own NGBoost model, or none (FRIGID-base default)."""
    if not settings.get('token_model'):
        return {}
    from dlm.utils.benchmark_utils import load_token_model
    model, features, is_ngboost = load_token_model(settings['token_model'])
    if model is None or not features:
        raise FileNotFoundError(f"token model or its _features.json missing: {settings['token_model']}")
    return dict(token_model=model, token_features=features, is_ngboost=is_ngboost, sigma_lambda=settings.get('sigma_lambda', 3.0))


def _bits(np, on, size):
    v = np.zeros(size, dtype=np.float32); v[np.asarray(on, dtype=int)] = 1.
    return v


def _fingerprints(np, torch, encoder, job, formula, work, settings, device, binarize):
    """Binary fingerprints to decode from for one job, and how many spectra fed them."""
    size = settings['fp_bits']
    if job.get('fp_override') is not None:
        probs = [np.asarray(job['fp_override'], dtype=np.float32)]; used = 0
    else:
        feats = _features(np, job['spectra'], formula, work, settings)
        if not feats:
            return [], 0
        with torch.no_grad():
            each = _encode(torch, encoder, feats, device).cpu().numpy()
        mode = settings.get('fp_mode', 'mean'); used = len(feats)
        probs = {'mean': lambda: [each.mean(0)], 'max': lambda: [each.max(0)], 'per_spectrum': lambda: list(each)}[mode]()
    w = float(settings.get('fp_blend') or 0.)
    if w and job.get('relative_bits') is not None:
        rel = _bits(np, job['relative_bits'], size); probs = [(1 - w) * p + w * rel for p in probs]
    return [binarize(p, settings['fp_threshold']) for p in probs], used


def train_length(settings):
    """NGBoost token-length model on OUR structures (train-role labels and pool SMILES), FRIGID's recipe:
    element counts -> SAFE token count with the DLM's own tokenizer, Normal distribution, LogScore."""
    np, torch = _setup(settings)
    import re
    import joblib
    import safe as sf
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from ngboost.scores import LogScore
    from sklearn.tree import DecisionTreeRegressor
    from dlm.sampler import Sampler
    tokenizer = Sampler(settings['dlm_checkpoint']).model.tokenizer
    converter = sf.SAFEConverter(ignore_stereo=True); features = settings['token_features']
    rows, lengths, failed = [], [], 0
    lines = [json.loads(x) for x in Path(settings['structures']).read_text().splitlines() if x.strip()]
    for k, item in enumerate(lines):
        try:
            text = converter.encoder(item['smiles'], allow_empty=True)
        except Exception:
            text = None
        if not text:
            failed += 1; continue
        atoms = {}
        for element, count in re.findall(r'([A-Z][a-z]?)(\d*)', item['formula']):
            atoms[element] = atoms.get(element, 0) + (int(count) if count else 1)
        rows.append([atoms.get(f, 0) for f in features]); lengths.append(len(tokenizer.encode(text)))
        if k % 20000 == 0:
            print(f'tokenized {k}/{len(lines)}', flush=True)
    x, y = np.asarray(rows, float), np.asarray(lengths, float)
    order = np.random.default_rng(settings['seed']).permutation(len(y)); cut = max(1, int(len(y) * settings['validation_fraction']))
    valid, train = order[:cut], order[cut:]
    model = NGBRegressor(Dist=Normal, Score=LogScore, Base=DecisionTreeRegressor(max_depth=settings['tree_depth']),
                         n_estimators=settings['n_estimators'], learning_rate=settings['learning_rate'],
                         random_state=settings['seed'], verbose=False)
    model.fit(x[train], y[train], X_val=x[valid], Y_val=y[valid], early_stopping_rounds=settings['early_stopping'])
    dist = model.pred_dist(x[valid]); mean = np.asarray(dist.loc); sd = np.asarray(dist.scale)
    nll = float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + (y[valid] - mean) ** 2 / (2 * sd ** 2)))
    # The length FRIGID-base samples without a model: the training length distribution, ignoring formula.
    marginal = float(np.mean(np.abs(y[valid] - np.median(y[train]))))
    joblib.dump(model, settings['model_out'])
    Path(settings['model_out'].replace('.joblib', '_features.json')).write_text(json.dumps(features))
    Path(settings['log_out']).write_text(json.dumps(dict(structures=len(lines), used=len(y), failed=failed, train=len(train),
        valid=len(valid), valid_mae=float(np.mean(np.abs(y[valid] - mean))), valid_mae_formula_blind=marginal,
        valid_nll=nll, mean_sigma=float(sd.mean()))))
    print(f'token model: valid MAE {np.mean(np.abs(y[valid] - mean)):.2f} tokens vs {marginal:.2f} formula-blind', flush=True)


def _ms_file(job, folder):
    """A SIRIUS .ms file for ICEBERG's spectrum comparison, from the job's positive spectra."""
    lines = [f">compound {job['molecule_id']}", f">formula {job['formula']}", f">parentmass {job['precursor_mz']}",
             f">ionization {job['spectra'][0]['ion']}", '']
    for i, sp in enumerate(job['spectra']):
        ce = sp.get('collision_energy')
        lines.append(f'>collision {ce if ce is not None else settings_default_ce(i)}')
        lines += [f'{m} {x}' for m, x in zip(sp['mz'], sp['inten'])]
        lines.append('')
    path = Path(folder) / f"{job['molecule_id']}.ms"; path.write_text('\n'.join(lines))
    return path


def settings_default_ce(i):
    """Spectra without a recorded energy get distinct placeholder energies so ICEBERG does not merge them."""
    return 20 + 10 * i


def refine(settings):
    """FRIGID's ICEBERG-guided refinement (scripts/spec2mol_scaling.py) on our jobs, one formula per job.

    Seeds (relatives, mined edits) are added to each sample before round 0 with the similarity
    their Morgan bits have to the target fingerprint, so the best of them compete for the K
    refinement slots like any generated structure; seed keys are removed from the output."""
    import os
    os.environ.setdefault('ICEBERG_INSTRUMENT_PROFILE', settings['instrument_profile'])
    np, torch = _setup(settings)
    from dlm.sampler import Sampler
    from dlm.iceberg_sampler import IcebergSampler, IcebergConfig, ScalingConfig, get_inchikey_no_stereo
    from dlm.utils.benchmark_utils import normalize_formula, binarize_fingerprint, compute_morgan_fingerprint
    from ms_pred.dag_pred.iceberg_elucidation import load_real_spec
    from mist.models.checkpoint import load_mist_checkpoint
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = load_mist_checkpoint(settings['mist_checkpoint'], device=device)
    if settings.get('encoder_state'):
        encoder.load_state_dict(torch.load(settings['encoder_state'], map_location=device, weights_only=True))
    encoder.eval(); sampler = Sampler(settings['dlm_checkpoint']); token = _token_model(settings)
    ice = IcebergConfig(gen_ckpt=settings['iceberg_gen'], inten_ckpt=settings['iceberg_inten'], python_path=settings['iceberg_python'],
                        cuda_devices=[0], batch_size=settings['iceberg_batch'], num_cpu_workers=settings['cpu_workers'], ppm=settings['iceberg_ppm'])
    sc = settings['scaling']
    scaling = ScalingConfig(batch_size=sc['B'], num_unique_to_refine=sc['K'], masks_per_molecule=sc['M'], num_rounds=sc['R'],
                            softmax_temp=settings['softmax_temp'], randomness=settings['randomness'],
                            collision_energies=sc['collision_energies'], nce=False)
    work = Path(settings['work']); spec_dir = work / 'ms'; spec_dir.mkdir(parents=True, exist_ok=True)
    runner = IcebergSampler(sampler, ice, scaling, results_dir=str(work / 'iceberg'), fp_bits=settings['fp_bits'],
                            fp_radius=settings['fp_radius'], **token)
    output = Path(settings['output']); done = set()
    if output.exists():
        done = {(r['molecule_id'], r['formula']) for r in map(json.loads, output.read_text().splitlines()) if r}
    jobs = [json.loads(x) for x in Path(settings['jobs']).read_text().splitlines() if x.strip()]
    jobs = [j for j in jobs if (j['molecule_id'], j['formula']) not in done]
    for start in range(0, len(jobs), settings['chunk']):
        chunk = jobs[start:start + settings['chunk']]; samples, seeds, began = [], {}, time.time()
        for job in chunk:
            formula = normalize_formula(job['formula'])
            fps, _ = _fingerprints(np, torch, encoder, job, formula, work / 'subformulae', settings, device, binarize_fingerprint)
            if not fps:
                continue
            spec = load_real_spec(str(_ms_file(job, spec_dir)), real_spec_type='ms', nce=False)
            name = f"{job['molecule_id']}|{formula}"
            samples.append(dict(name=name, real_specs=spec, target_fp=fps[0], target_formula=formula,
                                instrument=job['spectra'][0].get('instrument', 'Unknown'), ionization=job['spectra'][0]['ion']))
            seeds[name] = [s for s in job.get('seeds', []) if compute_morgan_fingerprint(s, settings['fp_bits'], settings['fp_radius']) is not None]
        if not samples:
            continue
        results = _refine_chunk(runner, samples, seeds, get_inchikey_no_stereo)
        seconds = (time.time() - began) / len(samples)
        with output.open('a') as sink:
            for job in chunk:
                name = f"{job['molecule_id']}|{normalize_formula(job['formula'])}"; r = results.get(name)
                row = dict(molecule_id=job['molecule_id'], level=job['level'], formula=job['formula'], weight=job['weight'],
                           seeded=len(seeds.get(name, [])), seconds=seconds)
                row.update(r if r else dict(error='no_supported_spectra', smiles=[], similarities=[]))
                sink.write(json.dumps(row) + '\n')
        print(f'refined {start + len(chunk)}/{len(jobs)} jobs ({seconds:.0f} s per job)', flush=True)


def _refine_chunk(runner, samples, seeds, ikey):
    """run_scaling_all_samples with seeds placed in each state before round 0."""
    from dlm.iceberg_sampler import SampleState
    states = [SampleState(name=s['name'], real_specs=s['real_specs'], target_fp=s['target_fp'], target_formula=s['target_formula'],
                          instrument=s['instrument'], ionization=s['ionization']) for s in samples]
    seed_keys = {}
    for st in states:
        st.add_smiles_batch(seeds.get(st.name, []), runner.fp_bits, runner.fp_radius)
        seed_keys[st.name] = set(st.all_unique_ikeys)
    cache = {}
    for round_idx in range(runner.scaling_config.num_rounds):
        cache = runner._run_single_round(states, round_idx, cache, False)
    out = {}
    for st in states:
        ranked = [(smi, st.smiles_to_similarity[smi]) for smi in st.get_ranked_smiles() if ikey(smi) not in seed_keys[st.name]]
        out[st.name] = dict(smiles=[s for s, _ in ranked], similarities=[float(v) for _, v in ranked],
                            seed_survivors_in_top_k=len(set(st.get_top_k_smiles(runner.scaling_config.num_unique_to_refine))
                                                        & {s for s in st.all_unique_smiles if ikey(s) in seed_keys[st.name]}))
    return out


if __name__ == '__main__':
    mode, path = sys.argv[1], sys.argv[2]
    {'generate': generate, 'finetune': finetune, 'train_length': train_length, 'refine': refine}[mode](json.loads(Path(path).read_text()))
