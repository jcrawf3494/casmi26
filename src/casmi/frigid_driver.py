"""FRIGID/MIST driver that runs INSIDE the isolated Python 3.10 FRIGID environment (Author: J).

Standalone on purpose: it imports nothing from casmi, only the pinned FRIGID source (Apache-2.0,
coleygroup/FRIGID) and its own dependencies, which conflict with ours. exp_103/104 call it with
``<venv python> frigid_driver.py <mode> <settings.json>``. Our code decides the formula
hypotheses; this file only assigns subformulae for each given formula (FRIGID's own
``get_output_dict``), encodes spectra with MIST, averages a molecule's spectra, and decodes with
FRIGID's ``generate_with_formula_filter``. Output is JSON lines, resumable per job line.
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
                fp = np.asarray(truth, dtype=np.float32)
            else:
                feats = _features(np, job['spectra'], formula, work, settings)
                if not feats:
                    row.update(error='no_supported_spectra', smiles=[], similarities=[], seconds=time.time() - started)
                    sink.write(json.dumps(row) + '\n'); sink.flush(); continue
                with torch.no_grad():
                    probs = _encode(torch, encoder, feats, device).mean(0).cpu().numpy()
                fp = binarize_fingerprint(probs, settings['fp_threshold'])
                row['spectra_used'] = len(feats)
                if truth is not None:
                    row['fp_tanimoto_to_truth'] = _tanimoto(np, fp, truth)
            result = generate_with_formula_filter(sampler=sampler, fingerprint_array=fp, target_formula=formula, target_smiles=None,
                n_required=job['n_required'], max_attempts=job['max_attempts'], batch_size=settings['batch_size'],
                softmax_temp=settings['softmax_temp'], randomness=settings['randomness'], fp_radius=settings['fp_radius'], fp_bits=settings['fp_bits'])
            row.update(smiles=list(result[0]), similarities=[float(x) for x in result[1]], generated=int(result[2]),
                valid=int(result[3]), formula_matched=int(result[4]), seconds=time.time() - started)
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


if __name__ == '__main__':
    mode, path = sys.argv[1], sys.argv[2]
    {'generate': generate, 'finetune': finetune}[mode](json.loads(Path(path).read_text()))
