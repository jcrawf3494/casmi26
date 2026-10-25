"""Shared, auditable inputs and outputs for the 72-hour ranking/repair programme.

No downloads, pretrained imports, target insertion or leaderboard forecasts. Local
helpers deliberately avoid os.sync(), which can hang an entire Drive mount.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from . import experiment_validation as ev, fp_ranker as fr, ranker_prod as rp
from . import source_prior as sp
from .metric import dedupe_candidates, smiles_to_inchikey14


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(ev.json_safe(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def save_frame(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def make_run(cfg, stamp, paths, inputs):
    """A timestamped run directory plus a plain record of config, code stamp and input paths.

    No file is hashed, digested or checksummed, and the directory is never named after a
    content digest (rules.md §0.9). Every run gets its own minute-stamped directory, so two
    runs cannot collide; `run_identity.json` names the inputs by path for the record.
    """
    missing = sorted(label for label, path in inputs.items() if not Path(path).exists())
    if missing:
        raise FileNotFoundError(f'missing inputs: {missing}')
    identity = dict(config=ev.json_safe(cfg), code_stamp=stamp,
                    inputs={label: str(path) for label, path in sorted(inputs.items())},
                    started=time.strftime('%Y-%m-%dT%H:%M:%S'))
    out = Path(paths.CKPTS) / cfg['exp_id'] / cfg['revision'] / time.strftime('%Y%m%d-%H%M')
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(identity, out / 'run_identity.json')
    return out


def asset_inputs(paths, cfg):
    up = Path(paths.CKPTS) / 'exp_004'
    pkg = Path(paths.CANDIDATES) / cfg['ranker_dataset']
    inputs = dict(train=paths.TRAIN_PARQUET)
    inputs.update({name: up / name for name in ('canonical_keys.parquet',
                  'canonical_keys.meta.json', 'fold_assignments.parquet')})
    inputs.update({'ranker/' + name: pkg / name for name in rp.DATASET_FILES})
    coconut = Path(paths.CANDIDATES) / cfg['external_dataset'] / 'coconut_pool.parquet'
    inputs['coconut'] = coconut
    for meta in sorted(coconut.parent.glob('*.json')):
        inputs['coconut/' + meta.name] = meta
    return inputs


def verify_training_split(meta, ckpts, expected_fold):
    """Old ranker_meta lacks heldout_fold. Read the original exp_027 run record for it.

    Never infer model exclusion from a filename, or silently call trained-on NP molecules a
    holdout: the archived exp_027 `run_identity.json` is what states the held-out fold and the
    path, and it is read here. The record is located by the `source_stamp` directory name the
    ranker package already carries and its contents are read as they are — nothing is hashed or
    re-digested to authenticate it (rules.md §0.9).
    """
    wanted = meta.get('source_stamp')
    if not wanted:
        raise ValueError('ranker has no source_stamp; recover the original exp_027 run record')
    matches = list((Path(ckpts) / 'exp_027').glob(f'*/{wanted[:20]}/run_identity.json'))
    if len(matches) != 1:
        raise ValueError(f'Need exactly one original exp_027 run_identity for {wanted}; found {matches}')
    identity = json.loads(matches[0].read_text())
    cfg = identity['config']
    if cfg['heldout_fold'] != expected_fold or not cfg['external_data']:
        raise ValueError('wrong model fold/path for these diagnostics')
    return dict(path=str(matches[0]), source_stamp=wanted, heldout_fold=expected_fold,
                seed=int(cfg['seed']))


def load_train(paths):
    """One full load, before group construction; High-RAM Colab required."""
    cols = ['normalized_smiles', 'precursor_mz', 'adduct', 'ingest_lib',
            'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks', 'collision_energy_ev',
            'ionization_mode', 'instrument_type', 'precursor_error_ppm']
    frame = pd.read_parquet(paths.TRAIN_PARQUET, columns=cols)
    up = Path(paths.CKPTS) / 'exp_004'
    keys = pd.read_parquet(up / 'canonical_keys.parquet',
                           columns=['normalized_smiles', 'canonical_key'])
    keys = keys.drop_duplicates('normalized_smiles')
    frame = frame.merge(keys, how='left', on='normalized_smiles', validate='many_to_one')
    frame = frame.dropna(subset=['canonical_key'])
    frame = frame[pd.to_numeric(frame.num_peaks, errors='coerce').fillna(0) > 0].copy()
    folds = pd.read_parquet(up / 'fold_assignments.parquet').drop_duplicates('canonical_key')
    fmap = folds.set_index('canonical_key').fold
    frame['fold'] = frame.canonical_key.map(fmap)
    if frame.fold.isna().any():
        raise ValueError('spectrum keys missing from frozen exp_004 folds')
    return frame.reset_index(drop=True)


def old_split(frame, pool, fold, seed):
    held = sorted(set(frame.loc[frame.fold == fold, 'canonical_key']) & set(pool.at))
    rng = np.random.default_rng(seed)
    rng.shuffle(held)
    return held, set(held[0::2]), set(held[1::2])


def cohort(frame, pool, cfg, split_seed):
    """All NP report identities, plus deterministic per-library support samples.

    This deliberately does not pretend that increasing the old 900-query cap
    creates more NP holdouts. Calibration identities stay excluded from report.
    """
    held, select, report = old_split(frame, pool, cfg['heldout_fold'], split_seed)
    libsets = frame.groupby('canonical_key', sort=True).ingest_lib.agg(lambda s: sorted(set(s)))
    rng = np.random.default_rng(cfg['seed'])
    chosen = set(k for k in report if cfg['np_library'] in libsets[k])
    for lib in cfg['support_libraries']:
        eligible = sorted(k for k in report if lib in libsets[k] and k not in chosen)
        n = min(len(eligible), cfg['support_per_library'])
        if n:
            chosen.update(rng.choice(eligible, n, replace=False).tolist())
    rows = [dict(canonical_key=k, role='report', libraries=libsets[k],
                 is_np=cfg['np_library'] in libsets[k]) for k in sorted(chosen)]
    return pd.DataFrame(rows), held, select, report


def canonical_smiles(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def formula(smi):
    mol = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def rank_with_prior(models, rows, pool, cfg, lam, device='cpu', embedding=None, n=25):
    masses = [rp.query_mass(r, cfg) for r in rows]
    masses = [m for m in masses if np.isfinite(m)]
    if not masses:
        return {0.: [], float(lam): []}, 0
    mass = float(np.median(masses))
    ids = pool.window(mass, cfg['candidate_ppm'])
    score = None
    if len(ids):
        a, b = embedding if embedding is not None else rp.embed(models, rows, mass, cfg, device)
        score = fr.two_view_scores(a, b, pool.fps(ids))
    ext = pool.frame.source.to_numpy() == 'external'
    out = {}
    for arm in sorted({0., float(lam)}):
        adjusted = None if score is None else sp.apply_prior(score, ext[ids], arm)
        order = rp.order_from_scores(ids, adjusted, pool, mass, n)
        out[arm] = dedupe_candidates([pool.smiles[i] for i in order], n)
    return out, len(ids)


def random_mrr(n, cutoff=25):
    return sum(1. / r for r in range(1, min(int(n), cutoff) + 1)) / n if n else 0.


def key_rr(order, truth, cutoff=25):
    return next((1. / r for r, key in enumerate(order[:cutoff], 1) if key == truth), 0.)


def interval(a, b, seed=42, draws=2000):
    if not len(a):
        return dict(n=0, estimate=None, ci95=None)
    return ev.paired_interval(np.asarray(a)[None, :], np.asarray(b)[None, :], seed, draws)


def validate_full(path, ids, n=25):
    from .submission import validate
    validate(str(path), set(ids))
    frame = pd.read_csv(path)
    if not (frame.smiles.str.count(';') + 1 == n).all():
        raise ValueError('submission must fill all 25 slots')
    return frame


def finish(cfg, stamp, metrics, out, paths, started):
    """Print results first; bounded Drive/archive writes; no automatic publishing."""
    import datetime
    elapsed = time.time() - started
    filename = f"{cfg['exp_id']}_{cfg['slug']}__{datetime.datetime.now():%Y%m%d-%H%M}.ipynb"
    payload = dict(author='J', notebook=filename, code=stamp, config=cfg,
                   elapsed_minutes=elapsed / 60, metrics=metrics, artifacts=str(out),
                   eligibility='Competition data; registered COCONUT CC0/CC BY 4.0; own weights; no NIST',
                   scope='Proxy results only. No measured hidden class shares or guaranteed route to 0.7.')
    report = '# ' + cfg['exp_id'] + '\n\n' + json.dumps(ev.json_safe(payload), indent=2)
    print(report, flush=True)
    local = Path(tempfile.mkdtemp(prefix=cfg['exp_id'] + '_archive_'))
    (local / 'results.md').write_text(report, encoding='utf-8')
    archive = Path(paths.WORK) / 'executed_experiments' / cfg['exp_id'] / Path(out).name
    state = {}

    def write_results():
        archive.mkdir(parents=True, exist_ok=True)
        (archive / 'results.md').write_text(report, encoding='utf-8')
        state['results'] = str(archive / 'results.md')

    def write_notebook():
        from google.colab import _message
        doc = _message.blocking_request('get_ipynb', timeout_sec=30)['ipynb']
        atomic_json(doc, archive / filename)
        state['notebook'] = str(archive / filename)

    def guarded(fn):
        try:
            fn()
        except Exception as exc:
            state[fn.__name__] = f'{type(exc).__name__}: {str(exc)[:300]}'

    for fn in (write_results, write_notebook):
        worker = threading.Thread(target=guarded, args=(fn,), daemon=True)
        worker.start()
        worker.join(cfg['archive_timeout_s'])
    print('Archive:', state, 'VM fallback:', local)
    if 'notebook' not in state:
        print('Download executed .ipynb WITH OUTPUTS and retain beside:', archive / filename)
    print('Review adds experiments.csv, ideas.md and PROJECT_STATE.md entries; no notebook writes Git.')
    print(f"[final cell done] {elapsed / 60:.1f} min; verdict {metrics.get('verdict', 'INCONCLUSIVE')}")
