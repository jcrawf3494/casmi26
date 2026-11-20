"""exp_130: a faster, gated FRIGID on the class 3 benchmark, measured as slot-1/2 promotion (Author: J).

exp_104 showed FRIGID with the adapted MIST encoder is our strongest generator (deployable L3
+0.018 [0.007, 0.031] on report, 14 better, 0 worse) but at 75 s per molecule, and the gain was
measured as a delta-margin merge into the judge's list. On the public 0.481 list that kind of tail
insertion changed 1 leader in 400 (exp_118). So this experiment measures two things together:

1. Speed: generate only where a label-free detector says nothing in the database fits (the gate),
   and with fewer formula hypotheses and decoding attempts. Each arm is a setting of
   ``hypotheses``, ``n_required``, ``max_attempts``, ``max_spectra``, ``fp_threshold`` and the
   formula source, run at L3 only with the exp_104 encoder state.
2. Accuracy where it can transfer: per arm, the best-judged fresh FRIGID structure is promoted to
   slot 1 or 2 on molecules the exp_119 style detector flags (threshold and slot chosen on
   calibration out-of-fold), and the report role is scored once. The exp_100 delta merge is
   reported alongside for comparison with exp_104.

The reference arm reuses exp_104's own generated rows on the gated molecules, so it costs no GPU.
Comparison sources (``compare``: exp_121's mined edits, the best class 3 proposer so far) are scored
with the same promotion on the same gated molecules but never chosen, so the table says whether
gated FRIGID adds anything beside them.
The arm that goes to Kaggle is chosen on calibration MRR among arms whose projected hidden-set
time fits the budget; the report role only says whether that choice holds.
"""
from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
ARM_KEYS = {'hypotheses', 'n_required', 'max_attempts', 'max_spectra', 'fp_threshold', 'formula_v2', 'reuse_exp104'}


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def scaler_record(scaler):
    """A fitted nothing_fits.Scaler as plain JSON, so the Kaggle run applies the same gate."""
    return dict(names=list(scaler.names), fill=[float(x) for x in scaler.fill], flag=list(scaler.flag),
                mean=[float(x) for x in scaler.mean], std=[float(x) for x in scaler.std])


def apply_gate(record, frame):
    """p(nothing fits) from a saved gate record; the same arithmetic as Scaler + predict."""
    names = record['names']; x = frame[names].to_numpy(float); missing = ~np.isfinite(x)
    x = np.where(missing, np.asarray(record['fill']), x)
    flags = [missing[:, names.index(n)] for n in record['flag']]
    z = np.hstack([x, np.stack(flags, 1).astype(float)]) if flags else x
    z = (z - np.asarray(record['mean'])) / np.asarray(record['std'])
    w = np.asarray(record['weights'])
    return 1 / (1 + np.exp(-np.clip(w[0] + z @ w[1:], -30, 30)))


def gate(frame, cfg):
    """Base-feature detector (no proposer features): out-of-fold on calibration, refit for report.

    The threshold is the calibration quantile that sends ``gate_share`` of molecules to FRIGID.
    Returns per-molecule p and the record (coefficients, scaler, threshold, AUCs)."""
    from . import nothing_fits as nf
    names = list(nf.BASE_FEATURES)
    cal = frame[frame.role.eq('calibration')].reset_index(drop=True)
    rep = frame[frame.role.eq('report')].reset_index(drop=True)
    y_cal, y_rep = cal.nothing_fits.to_numpy(), rep.nothing_fits.to_numpy()
    grid = []
    for l2 in cfg['l2_grid']:
        oof = nf.out_of_fold(cal, names, y_cal, l2, cfg['folds'], cfg['seed'])
        grid.append(dict(l2=l2, oof_log_loss=nf.log_loss(y_cal, oof), oof=oof))
    chosen = min(grid, key=lambda g: (round(g['oof_log_loss'], 9), -g['l2']))
    scaler = nf.Scaler(cal, names); w = nf.fit_logistic(scaler(cal), y_cal, chosen['l2'])
    p = pd.Series(np.concatenate([chosen['oof'], nf.predict(w, scaler(rep))]),
                  index=list(cal.molecule_id) + list(rep.molecule_id))
    threshold = float(np.quantile(chosen['oof'], 1 - cfg['gate_share'])) if cfg['gate_share'] < 1 else -np.inf
    record = dict(scaler_record(scaler), weights=[float(v) for v in w], l2=chosen['l2'], threshold=threshold,
                  gate_share=cfg['gate_share'], calibration_oof_auc=nf.auc(y_cal, chosen['oof']),
                  report_auc=nf.auc(y_rep, p[rep.molecule_id].to_numpy()),
                  calibration_c3_captured=float(y_cal[chosen['oof'] >= threshold].sum() / max(y_cal.sum(), 1)),
                  report_c3_captured=float(y_rep[p[rep.molecule_id].to_numpy() >= threshold].sum() / max(y_rep.sum(), 1)))
    return p, record


def arm_config(cfg, name):
    spec = dict(cfg['arms'][name]); unknown = set(spec) - ARM_KEYS
    if unknown:
        raise KeyError(f'arm {name} sets unknown keys {sorted(unknown)}; allowed {sorted(ARM_KEYS)}')
    return {**cfg, **spec, 'levels': [3]}


def arms_for_tier(cfg):
    names = cfg['tier_arms'][cfg['tier']]
    missing = [n for n in names if n not in cfg['arms']]
    if missing:
        raise KeyError(f'tier {cfg["tier"]} lists undefined arms {missing}')
    return names


def gated_jobs(jobs, gated):
    return [j for j in jobs if j['molecule_id'] in gated]


def timing(rows):
    """Seconds per generated molecule (all of a molecule's formula jobs) and per job."""
    if not rows:
        return dict(molecules=0, jobs=0, seconds=0., seconds_per_molecule=None, seconds_per_job=None)
    seconds = float(sum(r.get('seconds', 0.) for r in rows)); molecules = len({r['molecule_id'] for r in rows})
    return dict(molecules=molecules, jobs=len(rows), seconds=seconds, seconds_per_molecule=seconds / molecules,
                seconds_per_job=seconds / len(rows))


def projected_seconds(time_record, cfg):
    """Hidden-set FRIGID seconds on Kaggle: test molecules x gate share x s/mol x the T4 factor (unmeasured)."""
    spm = time_record['seconds_per_molecule']
    if spm is None:
        return None
    return float(cfg['hidden_molecules'] * cfg['gate_share'] * spm * cfg['t4_slowdown'])


def promotion(frame, best, answers, base, arm, cfg):
    """exp_119's promotion rule for one arm: detector with this arm's proposer features, tau and
    slot chosen on calibration out-of-fold, the report role scored once."""
    from . import nothing_fits as nf
    from .class3_eval import reciprocal, bootstrap, breakdown
    names = nf.feature_names([arm])
    cal = frame[frame.role.eq('calibration')].reset_index(drop=True); rep = frame[frame.role.eq('report')].reset_index(drop=True)
    y_cal, y_rep = cal.nothing_fits.to_numpy(), rep.nothing_fits.to_numpy()
    grid = []
    for l2 in cfg['l2_grid']:
        oof = nf.out_of_fold(cal, names, y_cal, l2, cfg['folds'], cfg['seed'])
        grid.append(dict(l2=l2, loss=nf.log_loss(y_cal, oof), oof=oof))
    chosen = min(grid, key=lambda g: (round(g['loss'], 9), -g['l2']))
    scaler = nf.Scaler(cal, names); w = nf.fit_logistic(scaler(cal), y_cal, chosen['l2'])
    cal = cal.assign(p=chosen['oof']); rep = rep.assign(p=nf.predict(w, scaler(rep)))
    pick = nf.choices(best[best.source.eq(arm)], [arm])[arm]
    a_cal = answers[answers.role.eq('calibration')]; a_rep = answers[answers.role.eq('report')]
    base_cal, base_rep = reciprocal(base, a_cal), reciprocal(base, a_rep)
    rules = [dict(tau=None, slot=None, calibration_mrr25=float(base_cal.mean()), flagged=0, promoted=0, rank1_lost=0)]
    for tau in cfg['thresholds']:
        flagged = set(cal.molecule_id[cal.p >= tau])
        for slot in cfg['slots']:
            rr = reciprocal(nf.promote(base, pick, flagged, slot, a_cal.molecule_id), a_cal)
            rules.append(dict(tau=tau, slot=slot, calibration_mrr25=float(rr.mean()), flagged=len(flagged),
                              promoted=len(flagged & set(pick)), rank1_lost=int(((base_cal == 1) & (rr < 1)).sum())))
    rule = sorted(rules, key=lambda r: (-round(r['calibration_mrr25'], 9), r['tau'] is not None, -(r['tau'] or 0.), -(r['slot'] or 0)))[0]

    def scored(mask, slot):
        flagged = set(rep.molecule_id[mask]); new = reciprocal(nf.promote(base, pick, flagged, slot, a_rep.molecule_id), a_rep)
        return dict(flagged=len(flagged), promoted=len(flagged & set(pick)), baseline=breakdown(base_rep, a_rep),
                    new=breakdown(new, a_rep), paired=bootstrap(new - base_rep, cfg['seed'], cfg['bootstrap_draws']),
                    rank1_lost=int(((base_rep == 1) & (new < 1)).sum()), worse=int((new < base_rep).sum()),
                    better=int((new > base_rep).sum()))
    report = scored(rep.p.to_numpy() >= rule['tau'], rule['slot']) if rule['tau'] is not None else None
    oracle = scored(y_rep == 1, rule['slot'] or 2)
    detector = dict(l2=chosen['l2'], calibration_oof_auc=nf.auc(y_cal, chosen['oof']), report_auc=nf.auc(y_rep, rep.p.to_numpy()),
                    coefficients=dict(zip(['intercept'] + scaler.columns(), map(float, w))), scaler=scaler_record(scaler))
    return dict(rule=rule, policy_grid=rules, report=report, oracle_c3_only=oracle, detector=detector)


def supported(arm_result):
    r = arm_result['promotion']['report']
    return bool(r and r['paired']['ci95'] and r['paired']['ci95'][0] > 0 and r['rank1_lost'] == 0)


def choose(results, cfg):
    """Pre-registered: among arms that fit the time budget, the best calibration promotion MRR
    (ties: fewer projected seconds). The report role does not choose; it confirms or not."""
    fits = [(n, r) for n, r in results.items()
            if r['projected_hidden_seconds'] is not None and r['projected_hidden_seconds'] <= cfg['budget_seconds']]
    if not fits:
        return None, 'NO_ARM_FITS_BUDGET'
    name, r = sorted(fits, key=lambda x: (-round(x[1]['promotion']['rule']['calibration_mrr25'], 9),
                                          x[1]['projected_hidden_seconds'], x[0]))[0]
    if r['promotion']['rule']['tau'] is None:
        return name, 'CALIBRATION_PROMOTES_NOTHING'
    return name, 'SUPPORTED' if supported(r) else 'NOT_SUPPORTED'


def reference_rows(folder, gated):
    rows = [json.loads(x) for x in (Path(folder) / 'generated.jsonl').read_text().splitlines() if x.strip()]
    return [r for r in rows if r['level'] == 3 and r['molecule_id'] in gated]


def generate_arm(name, acfg, bench, answers, env, gated, state, paths, out):
    """L3 jobs for gated molecules only; resumable (the driver skips finished job lines)."""
    from . import frigid_bridge as fb
    t = tag(acfg); folder = Path(out) / f'{t}_arm_{name}'; folder.mkdir(parents=True, exist_ok=True)
    jobs, _ = fb.benchmark_jobs(bench, answers, acfg); jobs = gated_jobs(jobs, gated)
    job_path = folder / f'{t}_{name}_jobs.jsonl'; job_path.write_text(''.join(json.dumps(j) + '\n' for j in jobs))
    output = folder / f'{t}_{name}_generated.jsonl'
    fb.driver(env, 'generate', fb.settings_for(env, acfg, Path(paths.SCRATCH) / f'{t}_frigid_work_{name}', jobs=str(job_path),
              output=str(output), encoder_state=str(state)), folder, prefix=f'{t}_{name}_')
    rows = [json.loads(x) for x in output.read_text().splitlines() if x.strip()]
    if len(rows) < len(jobs):
        raise RuntimeError(f'arm {name}: driver finished {len(rows)} of {len(jobs)} jobs; rerun with resume_run')
    return rows, len(gated) - len({j['molecule_id'] for j in jobs})


def run(cfg, paths, out):
    from tqdm.auto import tqdm
    from . import frigid_bridge as fb, nothing_fits as nf, formula_v2
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages, locate
    from .class3_eval import canonical, score_with_judge, evaluate, recall
    from .class3_judge import Judge
    started = time.monotonic(); out = Path(out); t = tag(cfg)
    arms = arms_for_tier(cfg)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',),
                                       'frigid_adapted': ('generated.jsonl', 'mist_adapted.pt')})
    needs_v2 = any(arm_config(cfg, a).get('formula_v2') for a in arms)
    if needs_v2:
        runs.update(require_stages(cfg, paths, {'formula_v2': ('complete.json',)}))
    bench = Bench(runs['benchmark']); judge_folder = runs['judge']; ref = runs['frigid_adapted']
    hyp099 = bench.hypotheses
    hyp_v2 = formula_v2.override(bench, dict(cfg, use_formula_v2=True), paths)[0].hypotheses if needs_v2 else None
    bench.hypotheses = hyp099
    answers = bench.answers().set_index('molecule_id').loc[sorted(bench.queries.molecule_id)].reset_index()
    labels = answers[['molecule_id', 'role', 'novelty_proxy', 'cohort']]

    # 1. Gate from base features only (what a submission has before any generation).
    base_frame, _ = nf.features(bench, judge_folder, {})
    base_frame = base_frame.merge(labels, on='molecule_id', validate='one_to_one')
    base_frame['nothing_fits'] = base_frame.novelty_proxy.eq('C3').astype(float)
    p_gate, gate_record = gate(base_frame, cfg)
    gated = set(p_gate.index[p_gate.to_numpy() >= gate_record['threshold']])
    if cfg['molecules_limit']:
        gated = set(sorted(gated)[:cfg['molecules_limit']])
    gate_record['gated'] = len(gated)
    io.write_json(out / f'{t}_gate.json', gate_record)
    print(f"Gate: {len(gated)} of {len(p_gate)} molecules (share {cfg['gate_share']}); C3 captured calibration "
          f"{gate_record['calibration_c3_captured']:.2f}, report {gate_record['report_c3_captured']:.2f}; report AUC {gate_record['report_auc']}", flush=True)

    # 2. Arms. The GPU environment is built only if some arm generates.
    env = fb.environment(cfg, paths) if any(not cfg['arms'][a].get('reuse_exp104') for a in arms) else None
    judge = Judge(judge_folder); baseline = pd.read_parquet(judge_folder / 'baseline.parquet')
    sources, info = {}, {}
    for name in arms:
        acfg = arm_config(cfg, name)
        bench.hypotheses = hyp_v2 if acfg.get('formula_v2') else hyp099
        if acfg.get('reuse_exp104'):
            rows, unsupported = reference_rows(ref, gated), None
        else:
            rows, unsupported = generate_arm(name, acfg, bench, answers, env, gated, ref / 'mist_adapted.pt', paths, out)
        props, stats = canonical(fb.to_proposals(rows, name))
        props = score_with_judge(judge, props)
        props['proposer'] = name
        folder = out / f'{t}_arm_{name}'; folder.mkdir(parents=True, exist_ok=True)
        io.write_frame(folder / f'{t}_{name}_proposals.parquet', props)
        sources[name] = props
        info[name] = dict(settings={k: acfg.get(k) for k in sorted(ARM_KEYS - {'reuse_exp104'})}, reuse_exp104=bool(acfg.get('reuse_exp104')),
                          timing=timing(rows), proposals=stats, unsupported_gated=unsupported,
                          hypotheses_source='exp_122' if acfg.get('formula_v2') else 'exp_099', merge_hypotheses=bench.hypotheses)
        print(f"arm {name}: {info[name]['timing']['molecules']} molecules, {info[name]['timing']['seconds_per_molecule']} s/mol, "
              f"{stats['valid_unique_rows']} unique structures", flush=True)
    bench.hypotheses = hyp099
    for name, spec in cfg.get('compare', {}).items():
        folder = locate(paths.WORK, spec['run'])
        props = pd.read_parquet(folder / 'proposals.parquet')
        props = props[props.proposer.eq(spec['proposer']) & props.molecule_id.isin(gated)].assign(proposer=name)
        if 'formula' not in props:  # the merge's formula prior needs it; keys and judge scores are kept
            scores = props[['molecule_id', 'candidate_key', 'judge_score']].drop_duplicates(['molecule_id', 'candidate_key'])
            props = canonical(props)[0].merge(scores, on=['molecule_id', 'candidate_key'], how='inner', validate='one_to_one')
        record = io.read_json(folder / 'proposers.json')[spec['proposer']]
        sources[name] = props
        info[name] = dict(settings=dict(run=str(folder), proposer=spec['proposer']), comparison=True,
                          timing=dict(molecules=int(props.molecule_id.nunique()), seconds_per_molecule=record['seconds'] / max(record['molecules'], 1)),
                          proposals=dict(valid_unique_rows=len(props)), hypotheses_source='exp_099', merge_hypotheses=hyp099)
        print(f"comparison {name}: {len(props)} proposals on {props.molecule_id.nunique()} gated molecules", flush=True)

    # 3. One feature pass with every arm, then per arm: delta merge (exp_100 measure) and promotion.
    frame, best = nf.features(bench, judge_folder, sources)
    frame = frame.merge(labels, on='molecule_id', validate='one_to_one')
    frame['nothing_fits'] = frame.novelty_proxy.eq('C3').astype(float)
    base25 = baseline[baseline['rank'] <= 25]
    absent = answers[answers.cohort.eq('absent')]
    results = {}
    for name in tqdm(list(sources), desc='evaluate arms'):
        props = sources[name]; hyps = info[name].pop('merge_hypotheses')
        merge = evaluate(baseline, props, answers, hyps, cfg)
        rec = recall(props, answers).get(name, {})
        gated_absent = absent[absent.molecule_id.isin(gated)]
        hits = props[props.candidate_key.eq(props.molecule_id.map(answers.set_index('molecule_id').answer_key))]
        r = dict(info[name], recall=rec,
                 recall_gated_absent=float(gated_absent.molecule_id.isin(hits.molecule_id).mean()) if len(gated_absent) else None,
                 merge=dict(selected=merge['selected'], paired=merge['paired_vs_baseline'], damage=merge['damage']),
                 promotion=promotion(frame, best, answers, base25, name, cfg))
        r['projected_hidden_seconds'] = None if r.get('comparison') else projected_seconds(r['timing'], cfg)
        io.write_frame(out / f'{t}_arm_{name}' / f'{t}_{name}_policy_grid.parquet', pd.DataFrame(r['promotion'].pop('policy_grid')))
        results[name] = r
    io.write_frame(out / f'{t}_features.parquet', frame.drop(columns=['novelty_proxy', 'cohort', 'nothing_fits']))
    chosen, verdict = choose({n: r for n, r in results.items() if not r.get('comparison')}, cfg)
    selection = None
    if chosen:
        c = results[chosen]
        selection = dict(arm=chosen, settings=c['settings'], hypotheses_source=c['hypotheses_source'], gate=gate_record,
                         promotion_rule=c['promotion']['rule'], promotion_detector=c['promotion']['detector'],
                         projected_hidden_seconds=c['projected_hidden_seconds'], verdict=verdict)
        io.write_json(out / f'{t}_selection.json', selection)
    from .class3_bench import finite
    io.write_json(out / f'{t}_arms.json', finite(results))
    print_table(results, chosen, verdict)
    return finite(dict(verdict=verdict, chosen_arm=chosen, revision=REVISION, arms=arms, gate={k: v for k, v in gate_record.items()
                       if k not in ('names', 'fill', 'flag', 'mean', 'std', 'weights')},
                       summary={n: summary_row(r) for n, r in results.items()}, budget_seconds=cfg['budget_seconds'],
                       inputs={k: str(v) for k, v in runs.items()}, seconds=time.monotonic() - started,
                       caveat='Judge baseline, not the public 0.481 list; report role already read by exp_101/104/105/119. '
                              'T4 slowdown factor is assumed, not measured; exp_132 measures it.'))


def summary_row(r):
    p = r['promotion']; rep = p['report'] or {}
    return dict(seconds_per_molecule=r['timing']['seconds_per_molecule'], projected_hidden_seconds=r['projected_hidden_seconds'],
                recall_any_absent=r['recall'].get('absent', {}).get('any'), recall_gated_absent=r['recall_gated_absent'],
                merge_delta=r['merge']['paired']['delta'], merge_ci95=r['merge']['paired']['ci95'],
                rule=dict(tau=p['rule']['tau'], slot=p['rule']['slot']), calibration_mrr25=p['rule']['calibration_mrr25'],
                promotion_delta=(rep.get('paired') or {}).get('delta'), promotion_ci95=(rep.get('paired') or {}).get('ci95'),
                promoted=rep.get('promoted'), better=rep.get('better'), worse=rep.get('worse'), rank1_lost=rep.get('rank1_lost'),
                oracle_delta=p['oracle_c3_only']['paired']['delta'])


def print_table(results, chosen, verdict):
    rows = []
    for n, r in results.items():
        s = summary_row(r); f = lambda v, d=3: '-' if v is None else f'{v:.{d}f}'
        ci = s['promotion_ci95'] or [None, None]
        rows.append(dict(arm=n + (' *' if n == chosen else ''), s_per_mol=f(s['seconds_per_molecule'], 1),
                         hidden_h=f(s['projected_hidden_seconds'] and s['projected_hidden_seconds'] / 3600, 2),
                         recall_absent=f(s['recall_any_absent']), recall_gated=f(s['recall_gated_absent']),
                         merge=f(s['merge_delta'], 4), rule=f"tau {s['rule']['tau']} slot {s['rule']['slot']}",
                         promote=f(s['promotion_delta'], 4), ci=f'[{f(ci[0], 4)}, {f(ci[1], 4)}]',
                         better_worse=f"{s['better']}/{s['worse']}", lost1=s['rank1_lost'], oracle=f(s['oracle_delta'], 4)))
    print(pd.DataFrame(rows).to_string(index=False))
    print('Chosen arm (calibration, within budget):', chosen, '| VERDICT:', verdict, flush=True)
