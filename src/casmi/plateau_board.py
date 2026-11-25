"""exp_147: the 0.481 lists with the taxonomy prior and the class 3 ranker (Kaggle; Author: J).

Reproduces the 0.481 lists with the supplied pipeline, then applies, per CONFIG ``arm``:

* ``taxonomy``: exp_145's chemotaxonomy rerank inside the top ``depth`` of every list
  (`taxonomy_prior.apply_lists`). ``taxonomy_source`` picks the profile: ``enveda`` (the host's
  `enveda-np-examples` structures), or ``consensus`` / ``both`` (the other hidden molecules'
  0.481 leaders, leave-one-out), which refuse to run without CONFIG ``host_ruling``.
* ``class3``: the exp_100 judge window, the mined library's proposals from the 20 best band
  relatives, exp_136's gate p per molecule, exp_146's ranker over each molecule's head proposals,
  and the promotion rule (slot 1, slot 2 or nothing per molecule) with exp_146's safety multiplier.
* ``both``: taxonomy first, then class 3 on the reranked lists.

Nothing is added below the promoted slot and nothing is dropped except the 26th entry a promotion
pushes out. Every list the arm does not touch is the 0.481 list exactly.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 1
HARD_LIMIT_SECONDS = 9 * 3600
ARMS = ('taxonomy', 'class3', 'both')


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def promote_slots(lists, chosen):
    """chosen: molecule -> (smiles, slot). Inserts at the slot; drops a duplicate of the same SMILES."""
    out = {}
    for mid, smiles in lists.items():
        if mid in chosen:
            smi, slot = chosen[mid]
            new = [s for s in smiles if s != smi]
            new.insert(min(int(slot) - 1, len(new)), smi)
            out[mid] = new[:25]
        else:
            out[mid] = list(smiles)
    return out


# --------------------------------------------------------------------------- taxonomy arm

def taxonomy_lists(lists, folder, cfg):
    """Rerank inside the top depth of each list by the exp_145 taxonomy term."""
    from tqdm.auto import tqdm
    from . import taxonomy_prior as tp
    from .metric import smiles_to_inchikey14
    manifest, tax, enveda = tp.load_package(folder)
    source = cfg['taxonomy_source']
    if source not in tp.DEPLOYABLE:
        raise ValueError(f'taxonomy_source must be one of {tp.DEPLOYABLE}')
    if source in ('consensus', 'both') and not cfg.get('host_ruling'):
        raise RuntimeError('The consensus profile reads the hidden set together; set CONFIG host_ruling to the host answer first')
    settings = dict(manifest['settings'][source], **(cfg.get('taxonomy_override') or {}))
    depth = int(settings['depth'])
    keyed = {}
    for mid, smiles in tqdm(sorted(lists.items()), desc='Taxonomy: metric keys of the top of each list', miniters=20, maxinterval=20):
        keyed[mid] = [(s, smiles_to_inchikey14(s) if i < depth else None) for i, s in enumerate(smiles)]
    leaders = {m: items[0][1] for m, items in keyed.items() if items and items[0][1]}
    if source == 'enveda':
        profile = enveda
    else:
        profile = tp.Profile(tax, list(leaders.values()), manifest['smoothing'])
        if source == 'both':
            profile = tp.Profile(tax, [], manifest['smoothing']).add(enveda).add(profile)
    terms = {}
    for mid, items in keyed.items():
        exclude = (leaders[mid],) if source != 'enveda' and mid in leaders else ()
        terms[mid] = [profile.terms(k, exclude) if k else (0., 0.) for _, k in items]
    out, moves = tp.apply_lists(keyed, terms, settings)
    covered = [tax.has(k) for items in keyed.values() for _, k in items if k]
    report = dict(source=source, settings=settings, molecules=len(lists), lotus_share_top_depth=float(np.mean(covered)) if covered else None,
                  profile_structures=profile.size, host_ruling=cfg.get('host_ruling'), **moves)
    return out, report


# --------------------------------------------------------------------------- class 3 arm

def class3_lists(lists, test, cfg, edit_folder, mined_folder, gate_folder, ranker_folder, tax_folder, out, started, deadline):
    from tqdm.auto import tqdm
    from .edit_pilot import LiveJudge
    from .mined_pilot import propose_all, score_packed, validate_package as validate_mined, LIBRARY
    from .metric import smiles_to_inchikey14
    from .router_board import live_rows
    from .duel import peaks_from
    from . import slot1_checks as sc, class3_ranker as cr, taxonomy_prior as tp
    t0 = time.monotonic(); t = tag(cfg)
    gate = sc.validate_package(gate_folder); mined = validate_mined(mined_folder); mcfg = mined['mined']
    rk = cr.validate_package(ranker_folder)
    window = dict(gate['window'], seeds=mcfg['seeds'])
    judge = LiveJudge(Path(edit_folder), test, cfg['device'], cfg['pool_batch'])
    lib = pd.read_parquet(Path(mined_folder) / LIBRARY)
    tax_term = None
    if rk.get('uses_taxonomy'):
        _, _, profile = tp.load_package(tax_folder)
        tax_term = cr.tax_term_function(profile, rk['tax_settings'])
    state = {}
    for mid in tqdm(sorted(lists), desc='Judge: window, relatives, seeds', miniters=5, maxinterval=20):
        s = dict(status='NO_ACCEPTED_SPECTRA', detail=''); state[mid] = s
        if mid not in judge.view.groups:
            continue
        try:
            live = live_rows(judge, mid, window, int(gate['window']['baseline_keep']))
            if live is None:
                s['status'] = 'NO_NEUTRAL_MASS'; continue
            s.update(live)
            s['seed_scores'] = [float(v) for v in judge.score(live['z'], live['seeds'])] if live['seeds'] else []
            s['status'] = 'SEEDED' if live['seeds'] else 'NO_RELATIVES'
        except Exception as error:
            s.update(status='JUDGE_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
    judge_seconds = time.monotonic() - t0
    hard = min(deadline, started + HARD_LIMIT_SECONDS) - float(cfg['reserve_seconds'])
    items = [(m, s['mass'], s['seeds']) for m, s in state.items() if s['status'] == 'SEEDED']
    done, stopped = propose_all(items, lib, mcfg, int(cfg['workers']), hard)
    propose_seconds = time.monotonic() - t0 - judge_seconds
    records, feature_items, top1 = [], [], {}
    for mid in tqdm(sorted(lists), desc='Judge scores, gate features, ranker items', miniters=5, maxinterval=20):
        s = state[mid]; record = dict(molecule_id=mid, status=s['status'], detail=s['detail'], proposals=0, has_proposal=False)
        if s['status'] == 'SEEDED':
            r = done.get(mid)
            if r is None:
                record['status'] = 'BUDGET_STOPPED'
            elif r[1] is None:
                record.update(status='PROPOSER_ERROR', detail=r[4])
            else:
                try:
                    keys = {smiles_to_inchikey14(x) for x in lists[mid]}
                    fresh = [x for x in r[1] if x[1] not in keys]
                    j = score_packed(judge.models, s['z'], [x[3] for x in fresh], judge.device) if fresh else np.zeros(0)
                    f = sc.window_features(s['window'])
                    f.update(sc.context_features(f['top1'], s['relative_score'], s['relative_mass'], s['mass'], s['n_spectra'], s['positive']))
                    f.update(sc.proposer_features(j, [x[4] for x in fresh], f['top1']))
                    record.update(status='COMPLETE', proposals=len(fresh), has_proposal=bool(len(fresh)), **f)
                    top1[mid] = f['top1']
                    if len(fresh):
                        order = sorted(range(len(fresh)), key=lambda i: (-j[i], fresh[i][1]))[:int(rk['head'])]
                        props = [dict(smiles=fresh[i][0], key=fresh[i][1], packed=fresh[i][3], proposer_score=fresh[i][4], judge=float(j[i]))
                                 for i in order]
                        peaks, positive = peaks_from(*judge.view.spectra(s['rows']))
                        feature_items.append((mid, props, list(zip(s['seeds'], s['seed_scores'])), peaks, positive, rk['fragments']))
                except Exception as error:
                    record.update(status='FEATURE_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
        records.append(record)
    frame = pd.DataFrame(records)
    for name in sc.GATE_FEATURES:
        if name not in frame:
            frame[name] = np.nan
    ok = frame.status.eq('COMPLETE'); frame['p'] = np.nan
    if ok.any():
        frame.loc[ok, 'p'] = sc.apply_gate(gate['gate'], frame.loc[ok])
    done_f, stopped_f = cr.featurize_all(feature_items, int(cfg['workers']), deadline=hard)
    rows = [x for r in done_f.values() if r[1] is not None for x in r[1]]
    feats = cr.feature_frame(rows, top1, tax_term)
    io.write_frame(out / f'{t}_class3_proposals.parquet', feats.drop(columns=['seed_key'], errors='ignore'))
    q = pd.Series(dtype=float); best = pd.DataFrame(columns=['smiles'])
    if len(feats):
        best = cr.tops(feats, cr.apply_ranker(rk['ranker'], feats))
        q = pd.Series(cr.calibrate(best.score.to_numpy(), rk['ranker']['calibrator']), index=best.index)
    frame['q'] = frame.molecule_id.map(q).astype(float)
    frame['pi'] = cr.shift_prior(frame.p.fillna(.5), rk['base_rate'], rk['hidden_c3_rate'])
    m = float(cfg['safety_override']) if cfg.get('safety_override') is not None else float(rk['safety'])
    frame['slot'] = cr.decide(frame.pi, frame.q, rk['losses'], m)
    frame.loc[~ok | frame.p.isna(), 'slot'] = 0
    frame['expected_gain'] = np.where(frame.slot.eq(1), frame.pi * frame.q - (1 - frame.pi) * rk['losses']['L1'],
                                      np.where(frame.slot.eq(2), frame.pi * frame.q / 2 - (1 - frame.pi) * rk['losses']['L2'], 0.))
    cap = int(cfg['max_promotions']) if cfg.get('max_promotions') is not None else int(rk['max_promotions'])
    picked = frame[frame.slot.gt(0)].sort_values(['expected_gain', 'molecule_id'], ascending=[False, True], kind='stable').head(cap)
    frame['promoted'] = frame.molecule_id.isin(set(picked.molecule_id))
    frame['proposal'] = frame.molecule_id.map(best.smiles) if len(best) else None
    io.write_frame(out / f'{t}_class3_execution.parquet', frame)
    chosen = {r.molecule_id: (best.at[r.molecule_id, 'smiles'], int(r.slot)) for r in picked.itertuples()}
    final = promote_slots(lists, chosen)
    report = dict(molecules=len(lists), complete=int(ok.sum()), with_proposals=int(frame.has_proposal.sum()), ranked=int(len(q)),
                  safety=m, cap=cap, promoted=len(chosen), slot1=int(sum(v[1] == 1 for v in chosen.values())),
                  slot2=int(sum(v[1] == 2 for v in chosen.values())),
                  expected_board_gain=float(picked.expected_gain.sum() / max(len(lists), 1)),
                  pi_quantiles={k: float(frame.pi.quantile(k)) for k in (.5, .9, .99)} if ok.any() else None,
                  q_quantiles={k: float(frame.q.quantile(k)) for k in (.5, .9, .99)} if frame.q.notna().any() else None,
                  fallback_counts=frame[~ok].status.value_counts().to_dict(), propose_stopped_by_deadline=stopped,
                  features_stopped_by_deadline=stopped_f, judge_seconds=judge_seconds, propose_seconds=propose_seconds,
                  seconds=time.monotonic() - t0)
    return final, report


# --------------------------------------------------------------------------- Kaggle run

def canary(report, cfg):
    tx, c3 = report.get('taxonomy'), report.get('class3')
    if tx is not None and tx['changed'] < int(cfg['min_taxonomy_changed']):
        raise RuntimeError(f"Taxonomy changed {tx['changed']} lists (minimum {cfg['min_taxonomy_changed']}). No submission.csv was written.")
    if c3 is not None and c3['complete'] < float(cfg['min_class3_complete_fraction']) * c3['molecules']:
        raise RuntimeError(f"Class 3 scored only {c3['complete']} of {c3['molecules']} molecules; fallbacks {c3['fallback_counts']}. "
                           'No submission.csv was written.')


def print_report(report, baseline_seconds, started):
    elapsed = time.monotonic() - started
    print('=' * 100, flush=True)
    tx, c3 = report.get('taxonomy'), report.get('class3')
    if tx:
        print(f"TAXONOMY ({tx['source']}, {tx['settings']}): reordered {tx['changed']} of {tx['molecules']} lists, new leader on "
              f"{tx['leaders_changed']}; LOTUS share in the reranked tops {tx['lotus_share_top_depth']}", flush=True)
    if c3:
        print(f"CLASS 3: {c3['complete']}/{c3['molecules']} scored, {c3['with_proposals']} with fresh proposals; promoted {c3['promoted']} "
              f"(slot 1 {c3['slot1']}, slot 2 {c3['slot2']}) at safety {c3['safety']}, cap {c3['cap']}; expected board gain "
              f"{c3['expected_board_gain']:+.4f}; pi {c3['pi_quantiles']}, q {c3['q_quantiles']}; fallbacks {c3['fallback_counts']}", flush=True)
    print(f"RUNTIME: baseline {baseline_seconds / 3600:.2f} h; total {elapsed / 3600:.2f} h of 9 h.", flush=True)
    print('=' * 100, flush=True)


def infer(cfg, paths, out, folders):
    """folders: edit, mined, gate, ranker, taxonomy package folders (the arm decides which are read)."""
    import gc
    import sys
    import torch
    from . import sprint_baseline as baseline, edit_pilot
    from .edit_pilot import metric_clean
    from .submission import validate
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if cfg['arm'] not in ARMS:
        raise ValueError(f'arm must be one of {ARMS}')
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    if cfg['arm'] in ('taxonomy', 'both') and cfg['taxonomy_source'] != 'enveda' and not cfg.get('host_ruling'):
        raise RuntimeError('consensus / both taxonomy sources need CONFIG host_ruling')
    if cfg['arm'] in ('taxonomy', 'both'):
        from .taxonomy_prior import validate_package as validate_taxonomy
        chosen = dict(validate_taxonomy(folders['taxonomy'])['settings'][cfg['taxonomy_source']], **(cfg.get('taxonomy_override') or {}))
        if float(chosen['lam']) <= 0:
            raise RuntimeError(f"exp_145 chose lambda 0 for {cfg['taxonomy_source']}: the taxonomy arm would change nothing. "
                               'Run arm class3, or set taxonomy_override deliberately.')
    if cfg['arm'] in ('class3', 'both'):
        from .class3_ranker import validate_package as validate_ranker
        validate_ranker(folders['ranker'])
    python = f'{sys.version_info.major}.{sys.version_info.minor}'
    if io.read_json(Path(folders['edit']) / 'offline_target.json')['target_python'] != python:
        raise RuntimeError(f'The edit pilot package targets another Kaggle Python than {python}')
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
        test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
        expected = set(test.molecule_id)
        baseline_audit = edit_pilot.submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        base = frame.drop_duplicates('molecule_id').set_index('molecule_id')
        lists = {m: metric_clean([s for s in str(base.at[m, 'smiles']).split(';') if s]) or [''] for m in sorted(base.index)}
        report = dict(arm=cfg['arm'])
        if cfg['arm'] in ('taxonomy', 'both'):
            lists, report['taxonomy'] = taxonomy_lists(lists, folders['taxonomy'], cfg)
        if cfg['arm'] in ('class3', 'both'):
            lists, report['class3'] = class3_lists(lists, test, cfg, folders['edit'], folders['mined'], folders['gate'], folders['ranker'],
                                                   folders['taxonomy'], out, started, started + float(cfg['maximum_seconds']))
        io.write_json(out / f'{t}_participation.json', report)
        print_report(report, baseline_seconds, started)
        canary(report, cfg)
        from .metric import smiles_to_inchikey14
        rows = []
        for mid in sorted(base.index):
            smiles = lists[mid]; keys = [k for k in (smiles_to_inchikey14(x) for x in smiles) if k is not None]
            if len(smiles) > 25 or len(set(keys)) != len(keys):
                raise ValueError(f'Final list for {mid} is not unique/within 25')
            rows.append(dict(molecule_id=mid, smiles=';'.join(smiles)))
        pending = out / f'{t}_submission.pending.csv'; pd.DataFrame(rows).to_csv(pending, index=False)
        audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if audit['unparseable'] == 0 and audit['min_slots'] == 25:
            validate(str(pending), expected)
        result = dict(verdict='PLATEAU_ARM_WRITTEN', arm=cfg['arm'], hidden_rerun=bresult['hidden_rerun'], baseline=bresult, report=report,
                      baseline_seconds=baseline_seconds, baseline_audit=baseline_audit, submission_audit=audit,
                      seconds=time.monotonic() - started, predicted_lb=cfg['predicted_lb'],
                      validation='exp_145 / exp_146 offline reads only; this board read is the hidden-set measurement.')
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
        f"# {cfg['exp_id']} ({cfg['arm']})\n\nAuthor: J\n\nHypothesis: the exp_145 taxonomy rerank and / or the exp_146 class 3 "
        "promotion raise hidden MRR@25 over the reproduced 0.481 lists.\n\n"
        f"Verdict: {metrics['verdict']}\n\nTaxonomy: {r.get('taxonomy')}\n\nClass 3: {r.get('class3')}\n\n"
        f"Predicted LB {cfg['predicted_lb'][cfg['arm']] if isinstance(cfg['predicted_lb'], dict) else cfg['predicted_lb']}; actual LB pending. "
        "No hidden labels, so C1/C2/C3 CV are unavailable here.\n", encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
