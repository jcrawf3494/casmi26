"""Fresh offline core43 inference; preserve its order and only complete short tails."""
from __future__ import annotations

import ast
import base64
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from . import sprint_io as io
from .sprint_baseline import REFERENCE, resolve_competition
from .metric import smiles_to_inchikey14

REVISION = 1
STOP_CELL = 43


def frozen_cells():
    """Read the attributed resource as data; never import its embedded modules here."""
    found = []
    for cell in json.loads(REFERENCE.read_text(encoding='utf-8'))['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'FROZEN_B64' for t in node.targets
            ):
                found.append(json.loads(base64.b64decode(ast.literal_eval(node.value))))
    if len(found) != 1:
        raise ValueError('Expected exactly one attributed frozen pipeline')
    return found[0]['cells']


def execution_plan():
    """Keep every upstream calculation; stop before the first Engine2 fusion cell."""
    from . import baseline_engine2
    cells = frozen_cells()
    if ('def candidate_promotion_evidence(' not in ''.join(cells[43]['source'])
            or 'def fuse2(' not in ''.join(cells[45]['source'])):
        raise ValueError('Frozen pipeline boundary changed; refuse an ambiguous cutoff')
    plan = []
    for index, cell in enumerate(cells[:STOP_CELL + 1]):
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if index == 30:
            if 'SMOKE_N = 12' not in source:
                raise ValueError('Unrecognized visible smoke switch')
            source = "IS_RERUN = True\nprint('Full current-input inference; smoke truncation disabled', flush=True)\n"
        if index == 32:
            source = baseline_engine2.adapt(source)
        compile(source, f'prefusion_cell_{index}', 'exec')
        plan.append((index, source))
    if not plan or plan[-1][0] != STOP_CELL:
        raise ValueError('Missing core43 output stage')
    return plan


def complete_tails(frame, expected_order, pool_smiles, pool_mass, targets):
    """Order-preserving metric dedupe, then nearest-mass pool entries in vacant slots.

    No query labels, benchmark evidence, Engine2 list or learned overlay enters here.
    Unavailable neutral mass uses stable attached-pool row order. Existing valid
    guesses (including an upstream ethanol fallback) retain their relative order.
    """
    import numpy as np
    import pandas as pd

    expected_order = list(map(str, expected_order))
    if (list(frame.columns) != ['molecule_id', 'smiles'] or frame.isna().any().any()
            or frame.molecule_id.astype(str).duplicated().any()
            or set(frame.molecule_id.astype(str)) != set(expected_order)
            or len(expected_order) != len(set(expected_order))):
        raise ValueError('Core43 output does not cover the current input exactly')
    pool_mass = np.asarray(pool_mass, dtype=float)
    if len(pool_smiles) != len(pool_mass):
        raise ValueError('Attached pool mass/structure rows differ')
    lookup = frame.assign(molecule_id=frame.molecule_id.astype(str)).set_index('molecule_id')
    rows, changes = [], []
    for mid in expected_order:
        raw = str(lookup.loc[mid, 'smiles']).split(';')
        if len(raw) > 25:
            raise ValueError(f'Unexpected core43 list longer than 25: {mid}')
        result, keys = [], set()
        for smi in raw:
            key = smiles_to_inchikey14(smi)
            if key is None:
                raise ValueError(f'Invalid core43 structure for {mid}')
            if key not in keys:
                result.append(smi)
                keys.add(key)
        prefix = list(result)
        target = targets.get(mid, float('nan'))
        target = float(target) if target is not None else float('nan')
        mode = 'none'
        if len(result) < 25:
            usable = np.isfinite(pool_mass) & (pool_mass > 0)
            if np.isfinite(target) and target > 0:
                order = np.argsort(np.where(usable, np.abs(pool_mass - target), np.inf), kind='stable')
                mode = 'nearest_observed_mass'
            else:
                order = np.arange(len(pool_mass))
                mode = 'pool_order_no_neutral_mass'
            for index in order:
                if not usable[index]:
                    continue
                value = pool_smiles[index]
                smi = value.decode('utf-8') if isinstance(value, bytes) else str(value)
                key = smiles_to_inchikey14(smi)
                if key is None or key in keys:
                    continue
                result.append(smi)
                keys.add(key)
                if len(result) == 25:
                    break
        if len(result) != 25 or result[:len(prefix)] != prefix:
            raise ValueError(f'Unable to preserve prefix and fill 25 distinct guesses: {mid}')
        rows.append(dict(molecule_id=mid, smiles=';'.join(result)))
        changes.append(dict(molecule_id=mid, raw_slots=len(raw), unique_prefix_slots=len(prefix),
                            duplicates_removed=len(raw)-len(prefix), appended=25-len(prefix),
                            padding_mode=mode, leader_preserved=result[0] == raw[0],
                            prefix_preserved=True))
    return pd.DataFrame(rows), pd.DataFrame(changes)


def run_process(command, log, env, cwd, seconds, heartbeat_seconds):
    """Stream child output to disk; terminate its process group on the runtime limit."""
    if seconds <= 0 or heartbeat_seconds <= 0:
        raise ValueError('No runtime budget or invalid heartbeat interval')
    start = time.monotonic()
    next_status = start
    proc = None
    try:
        with Path(log).open('w', encoding='utf-8') as handle:
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, start_new_session=os.name != 'nt')
            while proc.poll() is None:
                now = time.monotonic()
                if now-start >= seconds:
                    raise TimeoutError('Pre-fusion inference exceeded its runtime budget')
                if now >= next_status:
                    with Path(log).open('rb') as stream:
                        stream.seek(max(0, Path(log).stat().st_size-2048))
                        lines = stream.read().decode('utf-8', errors='replace').splitlines()
                    print(f'[114 status] {(now-start)/60:.1f} min | '
                          f'{lines[-1][:250] if lines else "starting child"} '
                          '(inner subprocess output can be buffered)', flush=True)
                    next_status = now + heartbeat_seconds
                time.sleep(min(1., heartbeat_seconds))
            if proc.returncode:
                with Path(log).open('rb') as stream:
                    stream.seek(max(0, Path(log).stat().st_size-8000))
                    print(stream.read().decode('utf-8', errors='replace'), flush=True)
                raise RuntimeError(f'Pre-fusion child exited {proc.returncode}; see {log}')
    finally:
        if proc is not None and proc.poll() is None:
            if os.name == 'nt':
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run(cfg, out, input_root, work, started=None):
    """Fresh full visible/hidden inference; publish only a validated current-input file."""
    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import rdBase
    out, work = Path(out).resolve(), Path(work).resolve()
    started = time.monotonic() if started is None else started
    final = work/'submission.csv'
    pending = work/'prefusion_publish.pending.csv'
    out.mkdir(parents=True, exist_ok=True)
    # Never resume cached predictions: same visible ids can have different hidden spectra.
    if final.exists() or (work/'work/spec_meta.parquet').exists() or (out/'execution_receipt.json').exists():
        raise ValueError('Use a fresh Kaggle session; cached inference is not accepted')
    try:
        if rdBase.rdkitVersion != '2026.03.3':
            raise ValueError('RDKit 2026.03.3 is required')
        if cfg.get('runs_on') != 'kaggle' or not cfg.get('external_data'):
            raise ValueError('This is an offline Kaggle external-data experiment')
        if cfg.get('predicted_lb') is None or cfg.get('resume_run'):
            raise ValueError('Record a predicted LB and use a fresh run')
        limit = float(cfg['runtime_limit_seconds'])
        if not 0 < limit <= 8.5*3600:
            raise ValueError('Runtime limit must leave headroom under nine hours')
        manifest = io.read_json(cfg['asset_manifest'])
        io.require_assets(manifest)
        competition = resolve_competition(input_root)
        required = {'molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode',
                    'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'}
        missing = required - set(pq.ParquetFile(competition/'test.parquet').schema_arrow.names)
        if missing:
            raise ValueError(f'Current query measurements missing: {sorted(missing)}')
        sample = pd.read_csv(competition/'sample_submission.csv', dtype=str)
        queries = pd.read_parquet(competition/'test.parquet', columns=['molecule_id'])
        ids = sample.molecule_id.astype(str).tolist()
        if not ids or sample.molecule_id.duplicated().any() or set(ids) != set(queries.molecule_id.astype(str)):
            raise ValueError('Current test/sample molecule coverage differs')
        plan = execution_plan()
        io.write_json(out/'input_record.json', dict(competition=str(competition), molecules=len(ids),
            spectra=len(queries), stop_cell=STOP_CELL, cells=[i for i, _ in plan],
            hidden_rerun=bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')),
            benchmark_predictions_used=False, resume=False))
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONHASHSEED='0',
                   CASMI_AUDIT_OUT=str(out),
                   PYTHONPATH=str(Path(__file__).parent.parent)+os.pathsep+os.environ.get('PYTHONPATH', ''))
        env.pop('INC_PANEL', None)
        command = [sys.executable, str(Path(__file__).with_name('prefusion_runner.py')),
                   str(out), str(competition), str(work)]
        run_process(command, out/'prefusion_pipeline.log', env, work,
                    limit-(time.monotonic()-started), float(cfg['heartbeat_seconds']))
        receipt = io.read_json(out/'execution_receipt.json')
        if (receipt.get('complete') is not True or receipt.get('stop_cell') != STOP_CELL
                or receipt.get('input_ids') != ids or not receipt.get('all_prefixes_preserved')):
            raise ValueError('Missing complete current-input pre-fusion receipt')
        result = pd.read_csv(out/'validated_predictions.csv', dtype=str, keep_default_na=False)
        if (result.molecule_id.tolist() != ids or list(result.columns) != ['molecule_id', 'smiles']
                or not result.smiles.str.split(';').map(len).eq(25).all()):
            raise ValueError('Validated child predictions do not match current input')
        if time.monotonic()-started >= limit:
            raise TimeoutError('Runtime budget exhausted before publishing predictions')
        shutil.copy2(out/'validated_predictions.csv', pending)
        os.replace(pending, final)
        metrics = dict(verdict='READY_FOR_SCORING', molecules=len(ids), stop_cell=STOP_CELL,
            output=str(final), elapsed_seconds=time.monotonic()-started,
            short_lists_completed=receipt['short_lists_completed'],
            all_prefixes_preserved=True, public_lb=None, predicted_lb=cfg['predicted_lb'],
            prediction_basis='0.481 control reference, not a measured forecast',
            cv={c: None for c in ['C1', 'C2', 'C3', 'all']})
        io.write_json(out/'submission_manifest.json', metrics)
        print('SUBMISSION READY:', final, '|', len(ids), 'molecules | prefixes preserved | all 25 slots', flush=True)
        return metrics
    except BaseException as exc:
        final.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
        io.write_json(out/'failure.json', dict(complete=False, error=f'{type(exc).__name__}: {exc}',
                                             submission_removed=True))
        raise
