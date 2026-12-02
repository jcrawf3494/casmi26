"""exp_151: the 0.481 lists with our own layers, each switchable, on Kaggle (Author: J).

Reproduces the 0.481 lists with the supplied pipeline, then applies the layers listed in CONFIG ``layers``
in ORDER: the network layers of `set_network` (network, anchors, mass_sync, library, linked), then the
structure priors of `np_priors` (aprior, npx, e180x), fitted at run time on the competition train parquet
and the edit pilot's registered pool (COCONUT rows). Every list no layer touches is the 0.481 list exactly.
``network`` and ``linked`` read the hidden molecules together and refuse to run without CONFIG ``host_ruling``.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pandas as pd

from . import sprint_io as io

REVISION = 1
ORDER = ('network', 'anchors', 'mass_sync', 'library', 'linked', 'aprior', 'npx', 'e180x')


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def canary(report, cfg):
    if report['changed'] < int(cfg['min_changed']):
        raise RuntimeError(f"The layers changed {report['changed']} lists (minimum {cfg['min_changed']}). No submission.csv was written.")
    if report['leaders_changed'] > float(cfg['max_leader_share']) * report['molecules']:
        raise RuntimeError(f"The layers changed {report['leaders_changed']} leaders of {report['molecules']} (maximum share "
                           f"{cfg['max_leader_share']}). No submission.csv was written.")


def infer(cfg, paths, out, edit_folder):
    import gc
    import sys
    import torch
    from . import np_priors as npp, set_network as sn, sprint_baseline as baseline, edit_pilot
    from .edit_pilot import metric_clean
    from .metric import smiles_to_inchikey14
    from .submission import validate
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    layers = tuple(l for l in ORDER if l in set(cfg['layers']))
    if not layers or set(cfg['layers']) - set(ORDER):
        raise ValueError(f'layers must be a non-empty subset of {ORDER}')
    if set(layers) & set(sn.TRANSDUCTIVE) and not str(cfg.get('host_ruling') or '').strip():
        raise RuntimeError(f'{sorted(set(layers) & set(sn.TRANSDUCTIVE))} read the hidden molecules together; '
                           'set CONFIG host_ruling (J\'s recorded basis) or drop them from layers')
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    python = f'{sys.version_info.major}.{sys.version_info.minor}'
    if io.read_json(Path(edit_folder) / 'offline_target.json')['target_python'] != python:
        raise RuntimeError(f'The edit pilot package targets another Kaggle Python than {python}')
    pool_files = list(Path(edit_folder).rglob('pool.parquet'))
    if len(pool_files) != 1:
        raise ValueError('The edit pilot package must hold exactly one pool.parquet')
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1:
        raise ValueError('Attach the completed exp072 baseline source package')
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists():
        submission.unlink()
    try:
        bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce', force_full_visible=bool(cfg.get('force_full_visible', True)))
        bresult = baseline.run(bc, out / f'{t}_baseline_stage', input_root, paths.WORK)
        if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
            raise RuntimeError('Baseline did not complete full inference')
        baseline_seconds = time.monotonic() - started
        control = out / f'{t}_baseline_submission.csv'; shutil.move(submission, control)
        frame = pd.read_csv(control, dtype=str, keep_default_na=False)
        comp = baseline.resolve_competition(input_root)
        test = pd.read_parquet(comp / 'test.parquet', columns=['molecule_id', 'adduct']); test.molecule_id = test.molecule_id.astype(str)
        expected = set(test.molecule_id)
        baseline_audit = edit_pilot.submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        base = frame.drop_duplicates('molecule_id').set_index('molecule_id')
        lists = {m: metric_clean([s for s in str(base.at[m, 'smiles']).split(';') if s]) or [''] for m in sorted(base.index)}
        report = dict(molecules=len(lists), layers=list(layers)); start_lists = {m: list(v) for m, v in lists.items()}
        net = tuple(l for l in layers if l in sn.LAYERS); pri = tuple(l for l in layers if l in npp.LAYERS)
        if net:
            spectra = pd.read_parquet(comp / 'test.parquet', columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs',
                                                                      'ms2_normalized_intensities'])
            spectra['molecule_id'] = spectra.molecule_id.astype(str)
            evidence = Path(paths.WORK) / 'frozen_candidate_evidence.parquet'
            lib_max = {}
            if evidence.exists():
                ev = pd.read_parquet(evidence, columns=['molecule_id', 'library_max'])
                lib_max = ev.groupby(ev.molecule_id.astype(str)).library_max.max().astype(float).to_dict()
            print(f'Baseline library_max for {len(lib_max)} molecules ({evidence.name} {"found" if evidence.exists() else "absent: rank 1 stays locked, linked has no seeds"})', flush=True)
            key_cache = {}
            def key_of(s):
                if s not in key_cache:
                    key_cache[s] = smiles_to_inchikey14(s)
                return key_cache[s]
            ctx, report['network_context'] = sn.board_context(cfg, net, spectra, lists, key_of, comp / 'train.parquet', lib_max,
                                                              int(cfg.get('workers', 4)))
            lists, report['network_layers'] = sn.apply(lists, key_of, ctx, cfg, net)
            print('NETWORK LAYERS:', report['network_context'], report['network_layers'], flush=True)
            del spectra, ctx; gc.collect()
        if pri:
            train = npp.read_train(comp / 'train.parquet')
            coconut_files = list(input_root.rglob('coconut_pool.parquet'))
            if len(coconut_files) != 1:
                raise ValueError('Attach casmi26-coconut-pool (exactly one coconut_pool.parquet): NPX and E180X need COCONUT membership')
            priors = npp.Priors(cfg, train, npp.coconut_table(coconut_files[0]))
            print('PRIORS FIT:', priors.report, flush=True)
            observed = npp.observed_adducts(test, 'molecule_id')
            lists, report['prior_layers'] = npp.apply(lists, observed, priors, cfg, pri)
            report['fit'] = priors.report
        report['changed'] = sum(lists[m] != start_lists[m] for m in lists)
        report['leaders_changed'] = sum(lists[m][0] != start_lists[m][0] for m in lists)
        io.write_json(out / f'{t}_participation.json', report)
        print('=' * 100, flush=True)
        print(f"LAYERS {layers}: changed {report['changed']} of {report['molecules']} lists, new leader on {report['leaders_changed']}; "
              f"network {report.get('network_layers')}; priors {report.get('prior_layers')}", flush=True)
        print(f"RUNTIME: baseline {baseline_seconds / 3600:.2f} h; total {(time.monotonic() - started) / 3600:.2f} h of 9 h.", flush=True)
        print('=' * 100, flush=True)
        canary(report, cfg)
        rows = []
        for mid in sorted(base.index):
            smiles = lists[mid]; keys = [smiles_to_inchikey14(x) for x in smiles]
            need = min(25, max(len(start_lists[mid]), 1))
            if not need <= len(smiles) <= 25 or None in keys or len(set(keys)) != len(keys):
                raise ValueError(f'Final list for {mid}: {len(smiles)} entries (baseline {len(start_lists[mid])}), '
                                 f'{sum(k is None for k in keys)} unparseable, {len(set(keys) - {None})} unique metric keys. '
                                 'Every row must hold parseable, unique keys and at least its baseline length. No submission.csv was written.')
            rows.append(dict(molecule_id=mid, smiles=';'.join(smiles)))
        pending = out / f'{t}_submission.pending.csv'; pd.DataFrame(rows).to_csv(pending, index=False)
        audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if audit['unparseable'] != 0:
            raise ValueError(f'Submission audit failed: {audit} (baseline {baseline_audit}). No submission.csv was written.')
        validate(str(pending), expected)  # strict: every row parses and has unique keys, always run
        short = audit['short_rows']
        if short:
            print(f'NOTE: {short} rows hold fewer than 25 entries, inherited from the baseline lists (baseline short rows: '
                  f"{baseline_audit['short_rows']}).", flush=True)
        result = dict(verdict='LAYERS_WRITTEN', layers=list(layers), hidden_rerun=bresult['hidden_rerun'], baseline=bresult, report=report,
                      baseline_seconds=baseline_seconds, baseline_audit=baseline_audit, submission_audit=audit,
                      seconds=time.monotonic() - started, predicted_lb=cfg['predicted_lb'],
                      host_ruling=cfg.get('host_ruling'),
                      validation='exp_150 / exp_152 offline checks on the 250 Enveda examples; this board read is the hidden-set measurement.')
        io.write_json(out / f'{t}_submission_manifest.json', result)
        shutil.copy2(pending, submission)
        return result
    except BaseException:
        if submission.exists():
            submission.unlink()
        raise


def finish(out, cfg, metrics, code):
    out = Path(out); t = tag(cfg)
    io.write_json(out / f'{t}_metrics.json', metrics); io.write_json(out / f'{t}_code_version.json', code)
    r = metrics.get('report') or {}
    (out / f'{t}_results.md').write_text(
        f"# {cfg['exp_id']} ({', '.join(cfg['layers'])})\n\nAuthor: J\n\nHypothesis: the layers exp_150 and exp_152 passed raise hidden "
        "MRR@25 over the reproduced 0.481 lists.\n\n"
        f"Verdict: {metrics['verdict']}\n\nReport: {r}\n\nPredicted LB {cfg['predicted_lb']}; actual LB pending. "
        "No hidden labels, so C1/C2/C3 CV are unavailable here.\n", encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
