"""exp_137: buy the router's hidden-set precision on the board (Author: J).

The reproduced 0.481 lists are kept exactly, except on the K hidden molecules the exp_136 gate
scores most likely to have no fitting database candidate. On those K, the best-judged fresh
exp_121 mined-edit proposal goes into ``slot`` (1: the whole list moves down one place;
2: the leader stays). Nothing else changes: no tail insertions, so the score difference from
0.481 is the promotion alone.

One submission per (K, slot). Three reads at K = 20 / 50 / 100 give the board's precision curve:
with g (proposal hit rate on true class 3) and the demotion loss L from exp_136, each read solves
for the hidden precision at that K. exp_125's cut probes pin L.

The run computes, per hidden molecule and from the exp_112 judge package only: the judge's mass
window scores, its best relative within the band, the mined proposals (exp_128 package), and the
exp_136 gate features; it never reads any baseline neural column. It refuses to write
submission.csv if it promoted fewer than ``min_promoted_fraction`` of K.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
HARD_LIMIT_SECONDS = 9 * 3600


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def unpack(source, work):
    from .edit_pilot import unpack_pilot
    from .slot1_checks import MANIFEST
    source = Path(source); found = list(source.rglob(MANIFEST))
    if len(found) == 1 and not any(source.rglob('*.zip')):
        return found[0].parent
    return unpack_pilot(source, work, manifest=MANIFEST, folder='exp137_gate_input')


def promote(lists, chosen, slot):
    """lists: molecule -> SMILES list; chosen: molecule -> fresh proposal SMILES. Slot 1 or 2."""
    out = {}
    for mid, smiles in lists.items():
        if mid in chosen:
            new = [s for s in smiles if s != chosen[mid]]
            new.insert(min(slot - 1, len(new)), chosen[mid])
            out[mid] = new[:25]
        else:
            out[mid] = list(smiles)
    return out


def select(frame, k):
    """The k highest-p molecules with a fresh proposal; ties by molecule id for a stable order."""
    eligible = frame[frame.has_proposal & np.isfinite(frame.p)]
    return eligible.sort_values(['p', 'molecule_id'], ascending=[False, True], kind='stable').head(int(k))


def live_rows(judge, mid, window_cfg, keep):
    """Window scores and the best band relative for one hidden molecule (exp_100's arithmetic)."""
    import torch
    rows = judge.view.groups[mid]
    masses = pd.to_numeric(judge.view.spec.loc[rows, 'neutral_mass'], errors='coerce').dropna()
    mass = float(masses.median()) if len(masses) else np.nan
    if not np.isfinite(mass):
        return None
    z = judge.encode(mid)
    pool = judge.pool

    def scores(lo, hi):
        with torch.inference_mode():
            return torch.stack([(e[lo:hi].float() @ torch.as_tensor(z[j], device=judge.device)) / c['temperature']
                                for j, (e, (_, _, c)) in enumerate(zip(judge.emb, judge.models))]).mean(0).cpu().numpy()
    ids = pool.window(mass, window_cfg['candidate_ppm'])
    w = scores(int(ids.min()), int(ids.max()) + 1)[ids - int(ids.min())] if len(ids) else np.zeros(0)
    w = np.sort(w)[::-1][:keep]
    lo, hi = np.searchsorted(pool.mass, [mass - window_cfg['relative_band_da'], mass + window_cfg['relative_band_da']])
    band = scores(lo, hi) if hi > lo else np.zeros(0)
    best = int(np.argmax(band)) if len(band) else None
    _, meta = judge.view.spectra(rows)
    order = np.argsort(-band, kind='stable')[:window_cfg.get('seeds', 20)] + lo if len(band) else []
    return dict(rows=rows, mass=mass, z=z, window=w, relative_score=float(band[best]) if best is not None else np.nan,
                relative_mass=float(pool.mass[lo + best]) if best is not None else np.nan, n_spectra=len(rows),
                positive=bool((meta[:, 3] > 0).any()), seeds=pool.frame.smiles.iloc[list(order)].tolist())


def apply_to_baseline(edit_folder, mined_folder, gate_folder, baseline, test, cfg, out, started, deadline):
    from tqdm.auto import tqdm
    from .edit_pilot import LiveJudge, metric_clean
    from .mined_pilot import propose_all, score_packed, validate_package as validate_mined, LIBRARY
    from .metric import smiles_to_inchikey14
    from . import slot1_checks as sc
    t0 = time.monotonic(); out = Path(out); t = tag(cfg)
    gate = sc.validate_package(gate_folder); mined = validate_mined(mined_folder); mcfg = mined['mined']
    window = dict(gate['window'], seeds=mcfg['seeds'])
    judge = LiveJudge(Path(edit_folder), test, cfg['device'], cfg['pool_batch'])
    lib = pd.read_parquet(Path(mined_folder) / LIBRARY)
    base = baseline.drop_duplicates('molecule_id').set_index('molecule_id')
    state, records = {}, []
    for mid in tqdm(sorted(base.index), desc='Judge: window, relatives, seeds', miniters=5, maxinterval=20):
        original = [s for s in str(base.at[mid, 'smiles']).split(';') if s]
        s = dict(original=original, control=metric_clean(original) or [''], status='NO_ACCEPTED_SPECTRA', detail='')
        state[mid] = s
        if mid not in judge.view.groups:
            continue
        try:
            live = live_rows(judge, mid, window, int(gate['window']['baseline_keep']))
            if live is None:
                s['status'] = 'NO_NEUTRAL_MASS'; continue
            s.update(live); s['status'] = 'SEEDED' if live['seeds'] else 'NO_RELATIVES'
        except Exception as error:
            s.update(status='JUDGE_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
    judge_seconds = time.monotonic() - t0
    items = [(m, s['mass'], s['seeds']) for m, s in state.items() if s['status'] == 'SEEDED']
    done, stopped = propose_all(items, lib, mcfg, int(cfg['workers']), min(deadline, started + HARD_LIMIT_SECONDS) - float(cfg['reserve_seconds']))
    propose_seconds = time.monotonic() - t0 - judge_seconds
    feature_rows, chosen_smiles = [], {}
    for mid in tqdm(sorted(base.index), desc='Judge scores and gate features', miniters=5, maxinterval=20):
        s = state[mid]; record = dict(molecule_id=mid, status=s['status'], detail=s['detail'], proposals=0, has_proposal=False)
        if s['status'] == 'SEEDED':
            r = done.get(mid)
            if r is None:
                record['status'] = 'BUDGET_STOPPED'
            elif r[1] is None:
                record.update(status='PROPOSER_ERROR', detail=r[4])
            else:
                try:
                    rows = r[1]; keys = {smiles_to_inchikey14(x) for x in s['control']}
                    fresh = [x for x in rows if x[1] not in keys]
                    j = score_packed(judge.models, s['z'], [x[3] for x in fresh], judge.device) if fresh else np.zeros(0)
                    f = sc.window_features(s['window'])
                    f.update(sc.context_features(f['top1'], s['relative_score'], s['relative_mass'], s['mass'], s['n_spectra'], s['positive']))
                    f.update(sc.proposer_features(j, [x[4] for x in fresh], f['top1']))
                    record.update(status='COMPLETE', proposals=len(fresh), has_proposal=bool(len(fresh)), **f)
                    if len(fresh):
                        best = sorted(zip(j, [x[1] for x in fresh], [x[0] for x in fresh]), key=lambda v: (-v[0], v[1]))[0]
                        chosen_smiles[mid] = best[2]; record.update(top_proposal=best[2], top_judge_score=float(best[0]))
                except Exception as error:
                    record.update(status='FEATURE_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
        feature_rows.append(record)
    frame = pd.DataFrame(feature_rows)
    for name in sc.GATE_FEATURES:
        if name not in frame:
            frame[name] = np.nan
    ok = frame.status.eq('COMPLETE')
    frame['p'] = np.nan
    if ok.any():
        frame.loc[ok, 'p'] = sc.apply_gate(gate['gate'], frame.loc[ok])
    picked = select(frame, cfg['flags'])
    lists = {m: s['control'] for m, s in state.items()}
    final = promote(lists, {m: chosen_smiles[m] for m in picked.molecule_id}, int(cfg['slot']))
    frame['promoted'] = frame.molecule_id.isin(set(picked.molecule_id))
    io.write_frame(out / f'{t}_router_execution.parquet', frame)
    results = []
    for mid in sorted(base.index):
        smiles = final[mid]
        keys = [smiles_to_inchikey14(x) for x in smiles]; parsed = [k for k in keys if k is not None]
        if len(smiles) > 25 or len(set(parsed)) != len(parsed):
            raise ValueError('Final list is not unique/within 25')
        if int(cfg['slot']) == 2 and mid in final and lists[mid][:1] != smiles[:1]:
            raise AssertionError('slot 2 changed a leader')
        results.append(dict(molecule_id=mid, smiles=';'.join(smiles)))
    report = dict(molecules=len(base), complete=int(ok.sum()), with_proposals=int(frame.has_proposal.sum()),
                  flags=int(cfg['flags']), slot=int(cfg['slot']), promoted=int(frame.promoted.sum()),
                  promoted_p_min=float(picked.p.min()) if len(picked) else None, promoted_p_max=float(picked.p.max()) if len(picked) else None,
                  p_quantiles={q: float(frame.p.quantile(q)) for q in (.5, .75, .9, .95)} if ok.any() else None,
                  fallback_counts=frame[~ok].status.value_counts().to_dict(), propose_stopped_by_deadline=stopped,
                  judge_seconds=judge_seconds, propose_seconds=propose_seconds, seconds=time.monotonic() - t0,
                  gate_report_table={r['flags']: r for r in gate['report_tables']})
    io.write_json(out / f'{t}_router_participation.json', report)
    return pd.DataFrame(results), report


def canary(report, cfg):
    need = int(np.ceil(float(cfg['min_promoted_fraction']) * int(cfg['flags'])))
    if report['promoted'] < need:
        raise RuntimeError(f"NOT WORTH A SLOT: promoted {report['promoted']} of the {cfg['flags']} requested molecules "
                           f"(minimum {need}); fallbacks {report['fallback_counts']}. No submission.csv was written.")


def print_report(report, baseline_seconds, started):
    elapsed = time.monotonic() - started
    print('=' * 100, flush=True)
    print(f"ROUTER PROMOTED {report['promoted']} OF {report['flags']} REQUESTED MOLECULES INTO SLOT {report['slot']} "
          f"(gate p from {report['promoted_p_min']} to {report['promoted_p_max']}); {report['complete']}/{report['molecules']} "
          f"molecules scored, {report['with_proposals']} with fresh proposals. Every other list is the 0.481 list.", flush=True)
    print(f"Gate p quantiles over the hidden molecules: {report['p_quantiles']}; fallbacks {report['fallback_counts']}", flush=True)
    print(f"RUNTIME: baseline {baseline_seconds / 3600:.2f} h, judge {report['judge_seconds'] / 60:.1f} min, proposals "
          f"{report['propose_seconds'] / 60:.1f} min; total {elapsed / 3600:.2f} h of 9 h.", flush=True)
    print('=' * 100, flush=True)


def infer(cfg, paths, out, edit_folder, mined_folder, gate_folder):
    """Full baseline, then the router promotion, in the visible run and Kaggle's hidden rerun."""
    import gc
    import sys
    import torch
    from . import sprint_baseline as baseline, edit_pilot
    from .mined_pilot import validate_package as validate_mined
    from .slot1_checks import validate_package as validate_gate
    from .submission import validate
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    if int(cfg['slot']) not in (1, 2) or int(cfg['flags']) < 1:
        raise ValueError('slot must be 1 or 2 and flags positive')
    edit_pilot.validate_package(edit_folder); validate_mined(mined_folder); validate_gate(gate_folder)
    python = f'{sys.version_info.major}.{sys.version_info.minor}'
    if io.read_json(Path(edit_folder) / 'offline_target.json')['target_python'] != python:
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
        final, report = apply_to_baseline(edit_folder, mined_folder, gate_folder, frame, test, cfg, out, started,
                                          started + float(cfg['maximum_seconds']))
        print_report(report, baseline_seconds, started)
        canary(report, cfg)
        pending = out / f'{t}_submission.pending.csv'; final.to_csv(pending, index=False)
        audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if audit['unparseable'] == 0 and audit['min_slots'] == 25:
            validate(str(pending), expected)
        result = dict(verdict='ROUTER_PROMOTION_WRITTEN', hidden_rerun=bresult['hidden_rerun'], baseline=bresult, router=report,
                      baseline_seconds=baseline_seconds, baseline_audit=baseline_audit, submission_audit=audit,
                      seconds=time.monotonic() - started, predicted_lb=cfg['predicted_lb'],
                      validation='exp_136 benchmark precision only; this read is the hidden-set measurement.')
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
    r = metrics.get('router') or {}
    (out / f'{t}_results.md').write_text(
        f"# {cfg['exp_id']}\n\nAuthor: J\n\nHypothesis: on the K={cfg['flags']} hidden molecules the exp_136 gate ranks highest, "
        f"putting the best fresh mined-edit proposal in slot {cfg['slot']} of the 0.481 list raises hidden MRR@25.\n\n"
        f"Verdict: {metrics['verdict']}\n\nPromoted {r.get('promoted')} of {r.get('flags')}; predicted LB {cfg['predicted_lb']}; "
        "actual LB pending. No hidden labels, so C1/C2/C3 CV are unavailable here.\n", encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
