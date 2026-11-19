"""exp_126: one calibrated reranker over the candidate union, and its density slope (Author: J)

Reads the completed exp_089 union run (mass window ∪ the baseline's final 25, scored by the four
076 models, with the baseline's own neural features) and, if present, exp_098's legacy evidence.

Two feature arms, each a seed-bagged LightGBM LambdaRank model fit on the `train` role:

* `clean`: our own identity-disjoint 076 scores (raw, within-molecule rank and z), mass error and
  the timsTOF-corrected mass error (exp_109's offset), window size, same-formula multiplicity.
* `public`: `clean` plus the baseline's rank and its public neural / outsider features and the
  legacy scores. Using it in a submission extends the Nov 8 competitor-asset scope (J's call).

Selected on `calibration` only: boosting rounds and the leader rule. The leader rule is the
reframed leader protection: the reranker takes slot 1 from the baseline leader only where its top
candidate beats the leader by more than tau (per-molecule z units); tau = inf is a fully protected
leader, tau = 0 a fully open one. `report` is scored once per arm.

Density slope (label-using diagnostic, report role): mass-window-only candidates other than the
answer are thinned to 1/8, 1/4, 1/2 of the window, features recomputed and the fixed models
re-applied. The slope of MRR given reach per doubling of the window is compared with exp_048 v2's
-0.0493 for our own scorer. A shallow slope is what would let a denser pool pay.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import sprint_io as io, sprint_train as old
from . import post079_data as data

REVISION = 1
PUBLIC_PREFIXES = ('neural_', 'outsider_')


def own_models(scopes):
    return sorted(n for n, status in scopes.items() if status == 'identity_disjoint')


def add_features(frame, queries, models, cfg):
    """Within-molecule features; recomputed whenever the window changes (density arm)."""
    f = frame.copy()
    g = f.groupby('molecule_id', sort=True)
    for m in models:
        f[m + '_rank'] = g[m].rank(ascending=False, method='min')
        mu, sd = g[m].transform('mean'), g[m].transform('std').fillna(0).replace(0, 1)
        f[m + '_z'] = (f[m] - mu) / sd
    if models:
        f['own_mean_z'] = f[[m + '_z' for m in models]].mean(axis=1)
    f['window_log2'] = np.log2(g.candidate_key.transform('size').astype(float))
    f['formula_multiplicity'] = f.groupby(['molecule_id', 'formula'], sort=True).candidate_key.transform('size').astype(float)
    masses = queries.set_index('molecule_id').neutral_mass
    neutral = f.molecule_id.map(masses)
    offset_ppm = cfg['tims_offset_mda'] * 1e-3 / neutral * 1e6
    f['mass_error_abs_ppm'] = f.mass_error_ppm.abs()
    f['mass_error_corrected_abs_ppm'] = (f.mass_error_ppm - offset_ppm).abs()
    return f


def columns_for(arm, frame, models, legacy):
    own = list(models) + [m + s for m in models for s in ('_rank', '_z')]
    own += (['own_mean_z'] if models else []) + ['mass_error_abs_ppm', 'mass_error_corrected_abs_ppm', 'mass_source',
                                                 'window_log2', 'formula_multiplicity']
    if arm == 'clean':
        return own
    public = ['baseline_rr', 'baseline_rank'] + [c for c in frame if c.startswith(PUBLIC_PREFIXES)] + list(legacy)
    return own + public


def matrix(frame, columns):
    arr = frame[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    return np.concatenate([arr.fillna(0).to_numpy(np.float32), arr.isna().to_numpy(np.float32)], axis=1)


def fit_bag(train, columns, answers, cfg, rounds):
    import lightgbm as lgb
    train = train.sort_values(['molecule_id', 'candidate_key'])
    y = train.candidate_key.eq(train.molecule_id.map(answers)).astype(int).to_numpy()
    if not y.any():
        raise ValueError('No reachable positives in the train role; inspect union coverage')
    groups = train.groupby('molecule_id', sort=True).size().to_numpy()
    x = matrix(train, columns)
    boosters = []
    for seed in cfg['seeds']:
        ds = lgb.Dataset(x, label=y, group=groups, free_raw_data=False)
        boosters.append(lgb.train(dict(objective='lambdarank', metric='ndcg', verbosity=-1, seed=seed,
                                       num_threads=cfg['cpu_threads'], num_leaves=cfg['num_leaves'],
                                       learning_rate=cfg['learning_rate'], feature_fraction=cfg['feature_fraction'],
                                       bagging_fraction=cfg['bagging_fraction'], bagging_freq=1,
                                       deterministic=True, force_col_wise=True), ds, num_boost_round=rounds))
    return boosters


def bag_predict(boosters, frame, columns):
    x = matrix(frame, columns)
    return np.mean([b.predict(x) for b in boosters], axis=0)


def apply_leader_rule(frame, score, tau):
    """Score table with the leader rule applied: the baseline leader stays first unless beaten by > tau (z)."""
    t = frame[['molecule_id', 'candidate_key', 'baseline_rank']].copy()
    t['raw'] = score
    g = t.groupby('molecule_id', sort=True).raw
    t['z'] = (t.raw - g.transform('mean')) / g.transform('std').fillna(0).replace(0, 1)
    t['score'] = t.z
    if np.isfinite(tau):
        leader = t.baseline_rank.eq(1)
        best_other = t[~leader].groupby('molecule_id', sort=True).z.max()
        lead_z = t[leader].set_index('molecule_id').z
        keep = (best_other.reindex(lead_z.index).fillna(-np.inf) - lead_z) <= tau
        protect = t.molecule_id.isin(keep[keep].index) & leader
        t.loc[protect, 'score'] = t.z.max() + 1.0
    elif tau == np.inf:
        t.loc[t.baseline_rank.eq(1), 'score'] = t.z.max() + 1.0
    return t[['molecule_id', 'candidate_key', 'score']]


def baseline_table(frame):
    return frame[['molecule_id', 'candidate_key']].assign(score=np.where(frame.baseline_rank.gt(0), 1.0 / (3 + frame.baseline_rank), 0.0))


def leaders(table, base, queries):
    a = old.per_query(table, queries).set_index('molecule_id').top1
    b = old.per_query(base, queries).set_index('molecule_id').top1
    return dict(gained=int((a & ~b).sum()), lost=int((~a & b).sum()))


def tau_label(tau):
    """JSON has no infinity: a fully protected leader is written as 'inf'."""
    return 'inf' if tau == float('inf') else float(tau)


def taus(cfg):
    return [float('inf') if t == 'inf' else float(t) for t in cfg['tau_grid']]


def select(arm, feats, q, models, legacy, cfg, answers):
    columns = columns_for(arm, feats, models, legacy)
    train = feats[feats.molecule_id.isin(q.loc[q.role.eq('train'), 'molecule_id'])]
    cal_q = q[q.role.eq('calibration')]; cal = feats[feats.molecule_id.isin(cal_q.molecule_id)]
    grid = []
    bags = {}
    for rounds in tqdm(cfg['rounds_grid'], desc=f'{arm}: rounds grid', miniters=1):
        bags[rounds] = fit_bag(train, columns, answers, cfg, rounds)
        score = bag_predict(bags[rounds], cal, columns)
        for tau in taus(cfg):
            m = old.metrics(apply_leader_rule(cal, score, tau), cal_q)['all']['mrr25']
            grid.append(dict(arm=arm, rounds=rounds, tau=tau, calibration_mrr25=m))
    table = pd.DataFrame(grid)
    # Ties go to the more protected leader, then to fewer rounds (pre-registered).
    best = table.sort_values(['calibration_mrr25', 'tau', 'rounds'], ascending=[False, False, True]).iloc[0]
    return dict(columns=columns, rounds=int(best.rounds), tau=float(best.tau), bag=bags[int(best.rounds)]), table


def evaluate(choice, feats, q, cfg):
    rep_q = q[q.role.eq('report')]; rep = feats[feats.molecule_id.isin(rep_q.molecule_id)]
    table = apply_leader_rule(rep, bag_predict(choice['bag'], rep, choice['columns']), choice['tau'])
    base = baseline_table(rep)
    return dict(metrics=old.metrics(table, rep_q), baseline=old.metrics(base, rep_q),
                paired=old.paired(table, base, rep_q, cfg['seed'], cfg['bootstrap_draws']),
                leaders=leaders(table, base, rep_q)), table


def thin(frame, answers, fraction, seed):
    """Keep baseline candidates and the answer; keep `fraction` of the other mass-window rows."""
    rng = np.random.default_rng(seed)
    keep = frame.baseline_rank.gt(0) | frame.candidate_key.eq(frame.molecule_id.map(answers))
    keep |= rng.random(len(frame)) < fraction
    return frame[keep]


def density(choices, feats_raw, q, models, cfg, answers):
    rep_q = q[q.role.eq('report')]
    reach = rep_q[[a in set(feats_raw.loc[feats_raw.molecule_id.eq(m), 'candidate_key']) for m, a in zip(rep_q.molecule_id, rep_q.answer_key)]]
    raw = feats_raw[feats_raw.molecule_id.isin(reach.molecule_id)]
    rows = []
    for fraction in tqdm(cfg['density_fractions'], desc='Density: thinned windows', miniters=1):
        sub = add_features(thin(raw, answers, fraction, cfg['seed']), q, models, cfg)
        window = float(sub.groupby('molecule_id', sort=True).size().median())
        for arm, choice in choices.items():
            t = apply_leader_rule(sub, bag_predict(choice['bag'], sub, choice['columns']), float('-inf'))
            rows.append(dict(scorer=arm, fraction=fraction, median_window=window, mrr_given_reach=old.metrics(t, reach)['all']['mrr25']))
        if models:
            t = sub[['molecule_id', 'candidate_key']].assign(score=sub['own_mean_z'])
            rows.append(dict(scorer='own_mean_z', fraction=fraction, median_window=window, mrr_given_reach=old.metrics(t, reach)['all']['mrr25']))
    table = pd.DataFrame(rows)
    slopes = {}
    for scorer, g in table.groupby('scorer', sort=True):
        x = np.log2(g.median_window.to_numpy()); y = g.mrr_given_reach.to_numpy()
        slopes[scorer] = float(np.polyfit(x, y, 1)[0]) if len(g) > 1 and np.ptp(x) > 0 else None
    return table, dict(slope_per_doubling=slopes, reachable_report=int(len(reach)), exp048_own_scorer=-0.0493)


def decide(result, cfg):
    p, lead = result['paired'], result['leaders']
    if p['delta'] >= cfg['bar_delta'] and p['ci95'][0] > 0 and lead['lost'] < max(lead['gained'], 1):
        return 'SUPPORTED'
    if p['ci95'][1] < 0:
        return 'REJECTED'
    return 'INCONCLUSIVE'


def run(cfg, paths, out):
    out = Path(out)
    root = data.require_files(data.upstream(cfg, paths, 'union'), ('queries.parquet', 'features.parquet', 'inputs.json'), 'union_run')
    q = pd.read_parquet(root / 'queries.parquet'); f = pd.read_parquet(root / 'features.parquet')
    if 'formula' not in f:
        slates = pd.read_parquet(root / 'slates.parquet', columns=['molecule_id', 'candidate_key', 'formula'])
        f = f.merge(slates, on=['molecule_id', 'candidate_key'], how='left', validate='one_to_one')
    legacy = []
    if cfg.get('include_legacy'):
        lroot = data.require_files(data.upstream(cfg, paths, 'legacy'), ('inputs.json', 'final046.parquet', 'forward050.parquet', 'fragment_coverage.parquet'), 'legacy_run')
        if Path(io.read_json(lroot / 'inputs.json')['union']).resolve() != root.resolve():
            raise ValueError('Legacy evidence belongs to another candidate union')
        for name in ['final046', 'forward050', 'fragment_coverage']:
            t = pd.read_parquet(lroot / (name + '.parquet'))
            f = f.merge(t[['molecule_id', 'candidate_key', 'score']].rename(columns={'score': name}), on=['molecule_id', 'candidate_key'], how='left', validate='one_to_one')
            legacy.append(name)
    models = own_models(io.read_json(root / 'inputs.json')['scopes'])
    print(f'Union {root}: {len(q)} molecules, {len(f)} candidate rows; own identity-disjoint models {models}; legacy {legacy}', flush=True)
    answers = q.set_index('molecule_id').answer_key
    feats = add_features(f, q, models, cfg)
    choices, grids, results, verdicts = {}, [], {}, {}
    for arm in cfg['arms']:
        choice, grid = select(arm, feats, q, models, legacy if arm == 'public' else [], cfg, answers)
        grids.append(grid); choices[arm] = choice
        results[arm], table = evaluate(choice, feats, q, cfg)
        io.write_frame(out / f'exp126_{arm}_report_scores.parquet', table)
        verdicts[arm] = decide(results[arm], cfg)
        r = results[arm]
        print(f"ARM {arm}: rounds {choice['rounds']}, tau {choice['tau']}; report MRR {r['metrics']['all']['mrr25']:.4f} vs baseline "
              f"{r['baseline']['all']['mrr25']:.4f}, delta {r['paired']['delta']:+.4f} CI {np.round(r['paired']['ci95'], 4).tolist()}, "
              f"leaders +{r['leaders']['gained']}/-{r['leaders']['lost']} -> {verdicts[arm]}", flush=True)
        for c in ('C1', 'C2', 'C3'):
            print(f"   {c}: n={r['metrics'][c]['n']} MRR {r['metrics'][c]['mrr25']} (baseline {r['baseline'][c]['mrr25']})")
    grid = pd.concat(grids, ignore_index=True); grid['tau'] = grid.tau.map(lambda t: str(tau_label(t)))
    io.write_frame(out / 'exp126_calibration_grid.parquet', grid)
    dtable, dsummary = density(choices, f, q, models, cfg, answers)
    io.write_frame(out / 'exp126_density.parquet', dtable)
    print('DENSITY (report, given reach):\n' + dtable.to_string(index=False))
    print('Slope of MRR given reach per doubling:', dsummary['slope_per_doubling'], '| exp_048 v2 own scorer -0.0493', flush=True)
    for arm, choice in choices.items():
        folder = out / f'exp126_{arm}_model'; folder.mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(choice['bag']):
            b.save_model(str(folder / f'exp126_{arm}_seed{i}.txt'))
        io.write_json(folder / f'exp126_{arm}_model.json', dict(columns=choice['columns'], rounds=choice['rounds'], tau=tau_label(choice['tau']), seeds=cfg['seeds']))
    verdict = verdicts.get('clean') if 'public' not in verdicts else verdicts['public']
    return dict(verdict=verdict, verdicts=verdicts, results=results,
                selected={a: dict(rounds=c['rounds'], tau=tau_label(c['tau']), features=len(c['columns'])) for a, c in choices.items()},
                density=dsummary, union_run=str(root),
                validation='exp_088 cohort is exposed C2 development evidence; a SUPPORTED arm needs a board read, not a forecast.')
