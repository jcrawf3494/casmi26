"""Shared, frozen validation contract for the repaired own-weights experiments."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import numpy as np
from . import ownweights as ow
from .metric import dedupe_candidates


PROXY_NOTE = ('C1/C2/C3 are inherited pool-membership strata. All report identities '
              'are absent from training spectra; C1 is NOT a known-library spectrum holdout. '
              'Results concern this fold/configuration, not hidden-test performance.')


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)
    getattr(os, 'sync', lambda: None)()


def json_safe(value):
    """Recursively replace NaN/Inf with None so a finished run can always write its record.

    A non-finite number here is a genuine outcome (a class with no eligible molecule, a
    slate nothing could judge), not a bug to hide — `atomic_json` sets allow_nan=False, so
    without this a complete run would lose its results at the last line.
    """
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def prepare_run(cfg, code_stamp, paths, upstream):
    """A plain timestamped run directory, plus a record naming config, code stamp and inputs.

    No file is hashed, digested or checksummed, and the directory is never named after a
    content digest (rules.md §0.9). The directory is
    `ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>`, so two runs cannot collide, and
    `run_identity.json` names every input by path — which is what a reader needs in order to
    see which run produced an artifact and what it was built from.

    `cfg['source_stamp']` carries that same timestamp, so the modules that compare it across a
    resumed run (`audited_experiments`, `training_runtime`) still see exactly one value per run.
    It is a run name, not a content identity: a re-run with the same inputs gets a new one, and
    nothing may be inferred from two stamps being different.
    """
    upstream = Path(upstream)
    sources = {'train': paths.TRAIN_PARQUET,
               'keys': upstream / 'canonical_keys.parquet',
               'folds': upstream / 'fold_assignments.parquet',
               'key_metadata': upstream / 'canonical_keys.meta.json'}
    missing = sorted(name for name, path in sources.items() if not Path(path).exists())
    if missing:
        raise FileNotFoundError(f'missing inputs: {missing}')
    stamp = time.strftime('%Y%m%d-%H%M')
    out = Path(paths.CKPTS) / cfg['exp_id'] / cfg['revision'] / stamp
    out.mkdir(parents=True, exist_ok=True)
    cfg['source_stamp'] = stamp
    identity = dict(config=json_safe({k: v for k, v in cfg.items()}),
                    code_stamp=code_stamp,
                    inputs={name: str(path) for name, path in sorted(sources.items())})
    marker = out / 'run_identity.json'
    if marker.exists():
        # Re-running Setup inside the same minute lands in the same directory. That is fine for
        # an identical re-run and not fine if the config changed underneath it, which is the one
        # thing the old digest name caught for free.
        previous = json.loads(marker.read_text())
        if {k: previous.get(k) for k in identity} != json.loads(
                json.dumps(identity, sort_keys=True, allow_nan=False)):
            raise ValueError(
                f'{marker} already describes a different run of {cfg["exp_id"]} '
                f'{cfg["revision"]} in this same minute; bump revision or wait a minute '
                'rather than overwriting it')
    atomic_json(dict(identity, started=time.strftime('%Y-%m-%dT%H:%M:%S')), marker)
    return out


def configure(cfg):
    """Apply scale without silently changing the chosen report/calibration folds."""
    tier = cfg['tier']
    if tier not in ('Good', 'Better', 'Best'):
        raise ValueError('unknown tier')
    folds = tuple(cfg['fold_ids'])
    report, calibration = cfg['report_fold'], cfg['calibration_fold']
    if report not in folds or calibration not in folds or report == calibration:
        raise ValueError('invalid report/calibration fold pair')
    cfg['train_folds'] = tuple(f for f in folds if f not in (report, calibration))
    # Better/Best retain full training fidelity. Good is explicitly a smoke test.
    cfg['max_train_keys'] = cfg['smoke_train_keys'] if tier == 'Good' else None
    # Better and Best were identical here, so a notebook header promising Best more data or
    # more spectra than Better was describing something no code path could produce (found in
    # review, 2026-10-18). `best_overrides` is the one place a notebook may say what Best
    # actually changes; absent or empty, Best stays exactly Better and the header must say so.
    overrides = cfg.get('best_overrides') or {}
    if tier == 'Best' and overrides:
        unknown = [k for k in overrides if k not in cfg]
        if unknown:
            raise ValueError(f'best_overrides names keys absent from CONFIG: {sorted(unknown)}')
        cfg.update(overrides)
    cfg['applied_best_overrides'] = dict(overrides) if tier == 'Best' else {}
    cfg['max_report_per_class'] = (cfg['smoke_report_per_class'] if tier == 'Good'
                                   else cfg['report_per_class'])
    if 'training_seeds' in cfg:
        if len(set(cfg['training_seeds'])) != len(cfg['training_seeds']):
            raise ValueError('training seeds must be distinct')
        if tier == 'Good':
            cfg['training_seeds'] = cfg['training_seeds'][:1]
            cfg['epochs'] = cfg['smoke_epochs']
            if 'export_oof' in cfg:
                cfg['export_oof'] = False  # too few molecules for the production OOF split
    return cfg


def sample_report(groups, cfg):
    rng = np.random.default_rng(cfg['report_seed'])
    selected, population = [], {}
    for cls in ('C1', 'C2', 'C3'):
        rows = sorted(((k, g) for k, g in groups if str(g.iloc[0].novelty) == cls),
                      key=lambda pair: pair[0])
        population[cls] = len(rows)
        cap = cfg['max_report_per_class']
        count = len(rows) if cap is None else min(cap, len(rows))
        if count < cfg['min_report_per_class']:
            raise ValueError(f'{cls}: insufficient report population ({count})')
        ids = np.sort(rng.choice(len(rows), size=count, replace=False))
        selected.extend(rows[int(i)] for i in ids)
    return selected, population


def mass_diagnostics(groups):
    unknown = {}
    missing = 0
    for _, group in groups:
        missing += int(not np.isfinite(ow.group_neutral_mass(group)))
        for row in group.itertuples():
            if not np.isfinite(ow.neutral_mass(row.precursor_mz, row.adduct)):
                label = str(row.adduct)
                unknown[label] = unknown.get(label, 0) + 1
    return dict(molecules=len(groups), missing_mass_molecules=missing,
                unsupported_or_invalid_mass_spectra=unknown)


def validate_cached_rows(rows, expected_keys, complete=False):
    keys = [row['key'] for row in rows]
    expected = set(expected_keys)
    if len(keys) != len(set(keys)) or not set(keys).issubset(expected):
        raise ValueError('duplicate or foreign query keys in proposal cache')
    if complete and set(keys) != expected:
        raise ValueError('incomplete query cache')


def fill_predictions(predictions, records, fallback, slots=25):
    """Training-only fallback cannot insert a held-out answer into diagnostics."""
    if {r['key'] for r in records} & {r['key'] for r in fallback}:
        raise ValueError('fallback must exclude report identities')
    masses = np.asarray([r['mass'] for r in fallback])
    order = np.argsort(np.where(np.isfinite(masses), masses, np.inf), kind='stable')
    sorted_mass = masses[order]
    result = {}
    for row in records:
        chosen = dedupe_candidates(predictions.get(row['key'], []), slots)
        if len(chosen) == slots:
            result[row['key']] = chosen
            continue
        used = {ow.smiles_to_inchikey14(s) for s in chosen}
        for index in nearest_mass_indices(sorted_mass, order, row['mass']):
            if len(chosen) >= slots:
                break
            candidate = fallback[int(index)]
            key = ow.smiles_to_inchikey14(candidate['smiles'])
            if key and key not in used:
                chosen.append(candidate['smiles'])
                used.add(key)
        if len(chosen) != slots:
            raise ValueError(f'cannot fill {slots} unique valid predictions')
        result[row['key']] = chosen
    return result


def nearest_mass_indices(sorted_mass, order, target):
    """Walk outward from a binary search; do not sort the full pool per query."""
    if not np.isfinite(target):
        yield from order
        return
    right = int(np.searchsorted(sorted_mass, target))
    left = right - 1
    while left >= 0 or right < len(order):
        dl = abs(sorted_mass[left]-target) if left >= 0 else np.inf
        dr = abs(sorted_mass[right]-target) if right < len(order) else np.inf
        dl = dl if np.isfinite(dl) else np.inf
        dr = dr if np.isfinite(dr) else np.inf
        if left >= 0 and (right >= len(order) or dl <= dr):
            yield order[left]
            left -= 1
        else:
            yield order[right]
            right += 1


def prevalence(records, smoothing=1.):
    labels = np.stack([r['fp'] for r in records]).astype(float)
    return (labels.sum(0) + smoothing) / (len(labels) + 2 * smoothing)


def probability_scores(labels, probabilities, top_k=32):
    y = np.asarray(labels, dtype=float)
    p = np.broadcast_to(np.asarray(probabilities, dtype=float), y.shape)
    if not len(y) or y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError('finite aligned nonempty probability arrays required')
    p = np.clip(p, 1e-7, 1 - 1e-7)
    k = min(top_k, y.shape[1])
    ix = np.argsort(-p, axis=1, kind='stable')[:, :k]
    hits = np.take_along_axis(y, ix, axis=1).sum(1)
    per_query = dict(bce=-(y * np.log(p) + (1-y) * np.log1p(-p)).mean(1),
                     brier=((y-p)**2).mean(1), precision_at_k=hits/k,
                     recall_at_k=hits/np.maximum(y.sum(1), 1))
    summary = {key: float(value.mean()) for key, value in per_query.items()}
    summary.update(ece=float(ow.ece(y, p)), top_k=k, n=len(y))
    return summary, per_query


def paired_interval(treatment, control, seed=42, draws=2000, relative=False):
    """Crossed resampling of training seeds and molecules, preserving arm pairing.

    Inputs are [seed, molecule]. For loss metrics, relative=True estimates
    (control-treatment)/control. This is a single-fold interval, not fold uncertainty.
    """
    new, base = np.atleast_2d(treatment), np.atleast_2d(control)
    if new.shape != base.shape or not new.size or not np.isfinite([new, base]).all():
        raise ValueError('finite aligned paired measurements required')
    if relative and np.any(base.mean(1) <= 1e-12):
        return dict(n=new.shape[1], seeds=new.shape[0], estimate=None, ci95=None,
                    reason='baseline loss at numerical floor')
    def statistic(a, b):
        return float((b.mean()-a.mean())/b.mean() if relative else (a-b).mean())
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        si = rng.integers(new.shape[0], size=new.shape[0])
        qi = rng.integers(new.shape[1], size=new.shape[1])
        samples.append(statistic(new[np.ix_(si, qi)], base[np.ix_(si, qi)]))
    return dict(n=new.shape[1], seeds=new.shape[0], estimate=statistic(new, base),
                ci95=np.quantile(samples, [.025, .975]).tolist())


def gate_intervals(criteria, decision_grade=True):
    """Each tuple is (paired interval, minimum acceptable effect)."""
    if not decision_grade or any(x['ci95'] is None for x, _ in criteria):
        return 'INCONCLUSIVE'
    if all(x['ci95'][0] >= threshold for x, threshold in criteria):
        return 'SUPPORTED'
    if any(x['ci95'][1] < threshold for x, threshold in criteria):
        return 'REJECTED'
    return 'INCONCLUSIVE'


def recall_interval(hits):
    """Wilson interval for a report-sample proportion, descriptive for a fixed fold."""
    hits = np.asarray(hits, dtype=float)
    if not len(hits):
        return dict(n=0, hits=0, rate=None, ci95=None)
    n, p, z = len(hits), hits.mean(), 1.959963984540054
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n, hits=int(hits.sum()), rate=float(p),
                ci95=[float(center-half), float(center+half)])
