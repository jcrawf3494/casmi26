"""exp_119 / idea_189: a "nothing fits" detector on the exp_099 benchmark (Author: J).

Every generated proposal so far went into the tail of a list (exp_101 edits, exp_105 Qwen, the
exp_113 v3 submission), so it could add at most 1/2 per molecule and in practice scored the
same 0.481. A generated structure can only earn slot one where the database has nothing that
fits. This module learns that signal from label-free evidence and tests it.

Label: ``novelty_proxy == 'C3'`` (the answer is not reachable in the candidate pool). Features
come only from what a submission run also has: the exp_100 judge's window list, predicted
fingerprint and relatives, the exp_099 formula hypotheses, and the proposers' outputs with
their judge scores. A small L2 logistic regression is fit on the calibration role, with
out-of-fold predictions used to choose a promotion rule; the report role is scored once.

Promotion rule: for a flagged molecule (p >= tau) the best-judged generated proposal from the
chosen source is placed at ``slot`` (1, or 2 to keep the leader); the rest keep their order.
The baseline here is the judge's list, not the public 0.481 list, and the report role was read
by exp_101/105 already: a positive result is a reason to build the Kaggle version, not a score.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
BASE_FEATURES = ['log_window', 'missing_window', 'top1', 'gap12', 'top1_z', 'spread25', 'fp_tanimoto_top1',
                 'fp_tanimoto_best5', 'fp_expected_bits', 'hyp_log_prior1', 'hyp_gap12', 'top1_formula_is_hyp1',
                 'top25_hyp1_share', 'relative_gap', 'relative_mass_offset', 'neutral_mass', 'log_spectra', 'positive']


def soft_tanimoto(p, bits):
    """Tanimoto of a probability vector against binary rows (1 x 2048 vs n x 2048)."""
    bits = np.asarray(bits, dtype=np.float32); p = np.asarray(p, dtype=np.float32)
    dot = bits @ p
    return dot / np.maximum(float(p @ p) + bits.sum(1) - dot, 1e-6)


def proposer_features(proposals, base_keys, top1):
    """Best generated judge score over the database leader, list size, and agreement."""
    if proposals is None or not len(proposals):
        return dict(best_minus_top1=np.nan, log_count=0., top_count=0.), None
    fresh = proposals[~proposals.candidate_key.isin(base_keys)]
    if not len(fresh):
        return dict(best_minus_top1=np.nan, log_count=0., top_count=float(proposals.proposer_score.max())), None
    best = fresh.sort_values(['judge_score', 'candidate_key'], ascending=[False, True], kind='stable').iloc[0]
    return dict(best_minus_top1=float(best.judge_score) - top1 if np.isfinite(top1) else float(best.judge_score),
                log_count=float(np.log1p(len(fresh))), top_count=float(proposals.proposer_score.max())), best


def features(bench, judge_folder, sources):
    """One label-free row per benchmark molecule, plus the best fresh proposal per source."""
    from tqdm.auto import tqdm
    from . import sprint_data as sd
    judge_folder = Path(judge_folder)
    baseline = pd.read_parquet(judge_folder / 'baseline.parquet').sort_values(['molecule_id', 'rank'], kind='stable')
    index = pd.read_parquet(judge_folder / 'index.parquet').set_index('molecule_id').row
    fps = np.load(judge_folder / 'fingerprints.npy', mmap_mode='r')
    rel = pd.read_parquet(judge_folder / 'relatives.parquet')
    rel = rel[rel.relative_rank.eq(1)].set_index('molecule_id')
    hyp = bench.hypotheses.sort_values(['molecule_id', 'rank'], kind='stable')
    hyp_by = {m: g for m, g in hyp.groupby('molecule_id', sort=True)}
    base_by = {m: g for m, g in baseline.groupby('molecule_id', sort=True)}
    props_by = {name: {m: g for m, g in frame.groupby('molecule_id', sort=True)} for name, frame in sources.items()}
    q = bench.queries.set_index('molecule_id')
    rows, best = [], []
    for mid in tqdm(sorted(q.index), desc='nothing-fits features', miniters=10, maxinterval=20):
        b = base_by.get(mid, baseline.iloc[:0]); s = b.score.to_numpy(float); top = b.head(25)
        h = hyp_by.get(mid, hyp.iloc[:0]); p = np.asarray(fps[int(index[mid])], dtype=np.float32)
        r = dict(molecule_id=mid, log_window=float(np.log1p(len(b))), missing_window=float(not len(b)),
                 top1=s[0] if len(s) else np.nan, gap12=s[0] - s[1] if len(s) > 1 else np.nan,
                 top1_z=(s[0] - s[:25].mean()) / (s[:25].std() + 1e-6) if len(s) > 1 else np.nan,
                 spread25=s[0] - s[:25][-1] if len(s) > 1 else np.nan, fp_expected_bits=float(p.sum()),
                 hyp_log_prior1=float(h.log_prior.iloc[0]) if len(h) else np.nan,
                 hyp_gap12=float(h.log_prior.iloc[0] - h.log_prior.iloc[1]) if len(h) > 1 else np.nan,
                 neutral_mass=float(q.at[mid, 'neutral_mass']), log_spectra=float(np.log1p(q.at[mid, 'n_spectra'])),
                 positive=float(q.at[mid, 'ionization'] == 'positive'))
        if len(top):
            chem = [sd.chemistry(x) for x in top.smiles.head(5)]
            sims = soft_tanimoto(p, np.unpackbits(np.stack([c[-1] for c in chem]), axis=-1))
            formulas = [sd.chemistry(x)[3] for x in top.smiles] if len(h) else []
            r.update(fp_tanimoto_top1=float(sims[0]), fp_tanimoto_best5=float(sims.max()),
                     top1_formula_is_hyp1=float(bool(formulas) and formulas[0] == h.formula.iloc[0]),
                     top25_hyp1_share=float(np.mean([f == h.formula.iloc[0] for f in formulas])) if formulas else np.nan)
        else:
            r.update(fp_tanimoto_top1=np.nan, fp_tanimoto_best5=np.nan, top1_formula_is_hyp1=0., top25_hyp1_share=np.nan)
        if mid in rel.index:
            r.update(relative_gap=float(rel.at[mid, 'score']) - r['top1'] if len(s) else np.nan,
                     relative_mass_offset=abs(float(rel.at[mid, 'mass']) - r['neutral_mass']))
        else:
            r.update(relative_gap=np.nan, relative_mass_offset=np.nan)
        keys = set(top.candidate_key)
        for name in sources:
            f, chosen = proposer_features(props_by[name].get(mid), keys, r['top1'])
            r.update({f'{name}_{k}': v for k, v in f.items()})
            if chosen is not None:
                best.append(dict(molecule_id=mid, source=name, candidate_key=chosen.candidate_key,
                                 smiles=chosen.smiles, judge_score=float(chosen.judge_score)))
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(best, columns=['molecule_id', 'source', 'candidate_key', 'smiles', 'judge_score'])


def feature_names(sources):
    return BASE_FEATURES + [f'{n}_{k}' for n in sources for k in ('best_minus_top1', 'log_count', 'top_count')]


class Scaler:
    """Median-fill from the training rows, missing indicators, then z-scores."""

    def __init__(self, frame, names):
        self.names = names; x = frame[names].astype(float).replace([np.inf, -np.inf], np.nan)
        self.fill = x.median().fillna(0.).to_numpy()
        self.flag = [n for n in names if x[n].isna().any()]
        z = self._raw(frame); self.mean = z.mean(0); self.std = np.where(z.std(0) > 1e-9, z.std(0), 1.)

    def _raw(self, frame):
        x = frame[self.names].to_numpy(float); missing = ~np.isfinite(x)
        x = np.where(missing, self.fill, x)
        flags = np.stack([missing[:, self.names.index(n)] for n in self.flag], 1).astype(float) if self.flag else np.zeros((len(x), 0))
        return np.hstack([x, flags])

    def __call__(self, frame):
        return (self._raw(frame) - self.mean) / self.std

    def columns(self):
        return self.names + [f'{n}_missing' for n in self.flag]


def fit_logistic(x, y, l2, iterations=50):
    """Ridge-penalised logistic regression by Newton steps (intercept unpenalised)."""
    x1 = np.hstack([np.ones((len(x), 1)), x]); w = np.zeros(x1.shape[1])
    penalty = np.full(x1.shape[1], l2); penalty[0] = 0.
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(x1 @ w, -30, 30)))
        grad = x1.T @ (p - y) + penalty * w
        hess = (x1 * (p * (1 - p))[:, None]).T @ x1 + np.diag(penalty) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(hess, grad); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, x):
    return 1 / (1 + np.exp(-np.clip(np.hstack([np.ones((len(x), 1)), x]) @ w, -30, 30)))


def auc(y, p):
    """Mann-Whitney AUC with average ranks for ties."""
    y = np.asarray(y, bool); p = np.asarray(p, float)
    if y.all() or not y.any():
        return None
    ranks = pd.Series(p).rank(method='average').to_numpy()
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def auc_ci(y, p, seed, draws):
    rng = np.random.default_rng(seed); values = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y)); a = auc(y[i], p[i])
        if a is not None:
            values.append(a)
    return np.quantile(values, [.025, .975]).tolist() if values else None


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def out_of_fold(frame, names, y, l2, folds, seed):
    rng = np.random.default_rng(seed); fold = rng.permutation(len(frame)) % folds; oof = np.zeros(len(frame))
    for k in range(folds):
        train, test = fold != k, fold == k
        scaler = Scaler(frame[train], names)
        oof[test] = predict(fit_logistic(scaler(frame[train]), y[train], l2), scaler(frame[test]))
    return oof


def promote(base, best, flagged, slot, molecules):
    """Place each flagged molecule's chosen proposal at ``slot``; everything else keeps its order."""
    by = {m: g.sort_values('rank', kind='stable').candidate_key.tolist() for m, g in base.groupby('molecule_id', sort=True)}
    rows = []
    for mid in molecules:
        keys = list(by.get(mid, []))
        if mid in flagged and mid in best:
            keys = [k for k in keys if k != best[mid]]; keys.insert(min(slot - 1, len(keys)), best[mid])
        rows += [dict(molecule_id=mid, candidate_key=k, rank=i + 1) for i, k in enumerate(keys[:25])]
    return pd.DataFrame(rows, columns=['molecule_id', 'candidate_key', 'rank'])


def choices(best, sources):
    """Best fresh proposal per molecule for each source and for any source."""
    out = {name: dict(zip(g.molecule_id, g.candidate_key)) for name, g in best.groupby('source', sort=True)}
    out = {name: out.get(name, {}) for name in sources}
    if len(sources) > 1:
        top = best.sort_values(['molecule_id', 'judge_score', 'candidate_key'], ascending=[True, False, True], kind='stable')
        out['any'] = dict(zip(*top.drop_duplicates('molecule_id')[['molecule_id', 'candidate_key']].to_numpy().T))
    return out


def run(cfg, paths, out):
    """Detector on calibration (out-of-fold), frozen promotion rule, one report scoring."""
    from .class3_bench import Bench, upstream, require_stages, BENCH_FILES, JUDGE_FILES
    from .class3_eval import reciprocal, bootstrap, breakdown
    started = time.monotonic(); out = Path(out); t = cfg['exp_id'].replace('_', '')
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',)})
    bench = Bench(runs['benchmark']); judge = runs['judge']
    sources, missing = {}, []
    for stage, proposer in cfg['proposers'].items():
        try:
            folder = upstream(cfg, paths, stage)
            frame = pd.read_parquet(folder / 'proposals.parquet')
        except FileNotFoundError as error:
            if not cfg['allow_missing_stages']:
                raise
            missing.append(f'{stage}: {error}'[:200]); continue
        frame = frame[frame.proposer.eq(proposer)]
        if len(frame):
            sources[proposer] = frame
        else:
            missing.append(f'{stage}: no {proposer} rows')
    if not sources:
        raise ValueError(f'No proposer outputs found: {missing}')
    print('Proposers used:', sorted(sources), '| skipped:', missing or 'none', flush=True)
    answers = bench.answers().set_index('molecule_id').loc[sorted(bench.queries.molecule_id)].reset_index()
    frame, best = features(bench, judge, sources)
    frame = frame.merge(answers[['molecule_id', 'role', 'novelty_proxy', 'cohort']], on='molecule_id', validate='one_to_one')
    frame['nothing_fits'] = frame.novelty_proxy.eq('C3').astype(float)
    names = feature_names(sources)
    cal = frame[frame.role.eq('calibration')].reset_index(drop=True); rep = frame[frame.role.eq('report')].reset_index(drop=True)
    y_cal, y_rep = cal.nothing_fits.to_numpy(), rep.nothing_fits.to_numpy()
    grid = []
    for l2 in cfg['l2_grid']:
        oof = out_of_fold(cal, names, y_cal, l2, cfg['folds'], cfg['seed'])
        grid.append(dict(l2=l2, oof_log_loss=log_loss(y_cal, oof), oof_auc=auc(y_cal, oof), oof=oof))
    chosen = min(grid, key=lambda g: (round(g['oof_log_loss'], 9), -g['l2']))
    scaler = Scaler(cal, names); w = fit_logistic(scaler(cal), y_cal, chosen['l2'])
    cal['p'] = chosen['oof']; rep['p'] = predict(w, scaler(rep))
    single = {n: auc(y_rep, rep[n].fillna(rep[n].median()).to_numpy()) for n in ('top1', 'gap12', 'relative_gap', 'fp_tanimoto_top1')}
    detector = dict(l2=chosen['l2'], l2_grid=[{k: v for k, v in g.items() if k != 'oof'} for g in grid],
                    calibration_oof_auc=chosen['oof_auc'], report_auc=auc(y_rep, rep.p.to_numpy()),
                    report_auc_ci95=auc_ci(y_rep, rep.p.to_numpy(), cfg['seed'], cfg['bootstrap_draws']),
                    report_log_loss=log_loss(y_rep, rep.p.to_numpy()), report_brier=float(np.mean((rep.p - y_rep) ** 2)),
                    report_c3_rate=float(y_rep.mean()), single_feature_report_auc=single,
                    coefficients=dict(zip(['intercept'] + scaler.columns(), map(float, w))))
    io.write_json(out / f'{t}_detector.json', detector)
    # Promotion rule: chosen on out-of-fold calibration probabilities only.
    base = pd.read_parquet(judge / 'baseline.parquet'); base = base[base['rank'] <= 25]
    picks = choices(best, list(sources))
    a_cal, a_rep = answers[answers.role.eq('calibration')], answers[answers.role.eq('report')]
    base_cal = reciprocal(base, a_cal); base_rep = reciprocal(base, a_rep)
    rules = [dict(tau=None, source=None, slot=None, calibration_mrr25=float(base_cal.mean()), flagged=0, promoted=0, rank1_lost=0)]
    for tau in cfg['thresholds']:
        flagged = set(cal.molecule_id[cal.p >= tau])
        for source, pick in picks.items():
            for slot in cfg['slots']:
                rr = reciprocal(promote(base, pick, flagged, slot, a_cal.molecule_id), a_cal)
                rules.append(dict(tau=tau, source=source, slot=slot, calibration_mrr25=float(rr.mean()), flagged=len(flagged),
                                  promoted=len(flagged & set(pick)), rank1_lost=int(((base_cal == 1) & (rr < 1)).sum())))
    order = list(picks)
    rule = sorted(rules, key=lambda r: (-round(r['calibration_mrr25'], 9), r['tau'] is not None, -(r['tau'] or 0.),
                                        -(r['slot'] or 0), order.index(r['source']) if r['source'] else -1))[0]
    io.write_frame(out / f'{t}_policy_grid.parquet', pd.DataFrame(rules))

    def scored(tau_mask, r):
        flagged = set(rep.molecule_id[tau_mask])
        table = promote(base, picks[r['source']], flagged, r['slot'], a_rep.molecule_id)
        new = reciprocal(table, a_rep)
        return dict(flagged=len(flagged), promoted=len(flagged & set(picks[r['source']])), baseline=breakdown(base_rep, a_rep),
                    new=breakdown(new, a_rep), paired=bootstrap(new - base_rep, cfg['seed'], cfg['bootstrap_draws']),
                    rank1_lost=int(((base_rep == 1) & (new < 1)).sum()), worse=int((new < base_rep).sum()),
                    better=int((new > base_rep).sum())), new
    report, diagnostics = None, {}
    per = rep[['molecule_id', 'cohort', 'novelty_proxy', 'p']].assign(base_rr=base_rep)
    if rule['tau'] is not None:
        report, new = scored(rep.p.to_numpy() >= rule['tau'], rule); per['rule_rr'] = new
        diagnostics['always_promote'] = scored(np.ones(len(rep), bool), rule)[0]
        diagnostics['oracle_c3_only'] = scored(y_rep == 1, rule)[0]
    io.write_frame(out / f'{t}_per_molecule.parquet', per)
    io.write_frame(out / f'{t}_features.parquet', frame.drop(columns=['novelty_proxy', 'cohort', 'nothing_fits']))
    supported = bool(report and report['paired']['ci95'] and report['paired']['ci95'][0] > 0 and report['rank1_lost'] == 0)
    ci = detector['report_auc_ci95']
    metrics = dict(verdict=('PROMOTION_SUPPORTED' if supported else 'PROMOTION_NOT_SUPPORTED') + '; detector AUC '
                   + (f"{detector['report_auc']:.3f}" if detector['report_auc'] is not None else 'n/a'),
                   revision=REVISION, proposers=sorted(sources), skipped_stages=missing, molecules=len(frame),
                   detector={k: v for k, v in detector.items() if k != 'coefficients'}, selected_rule=rule,
                   report=report, diagnostics=diagnostics, seconds=time.monotonic() - started,
                   caveat='Judge baseline, not the public 0.481 list; report role already read in exp_101/105.')
    io.write_json(out / f'{t}_evaluation.json', metrics)
    ci = ci or [float('nan')] * 2; value = detector['report_auc'] if detector['report_auc'] is not None else float('nan')
    print(f"Detector: report AUC {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (C3 rate {detector['report_c3_rate']:.2f}); "
          f"single features {', '.join(f'{k} {v:.3f}' for k, v in single.items() if v is not None)}", flush=True)
    print('Selected on calibration (out-of-fold):', rule, flush=True)
    if report:
        for name, r in [('rule', report)] + list(diagnostics.items()):
            c = {k: r['new']['novelty_proxy'][k]['mrr25'] - r['baseline']['novelty_proxy'][k]['mrr25']
                 for k in ('C2', 'C3') if k in r['baseline'].get('novelty_proxy', {})}
            print(f"  report {name:<15} flagged {r['flagged']:>3} promoted {r['promoted']:>3}  MRR {r['baseline']['all']['mrr25']:.4f} -> "
                  f"{r['new']['all']['mrr25']:.4f}  delta {r['paired']['delta']:+.4f} {r['paired']['ci95']}  C2 {c.get('C2', np.nan):+.4f} "
                  f"C3 {c.get('C3', np.nan):+.4f}  better {r['better']} worse {r['worse']} rank-1 lost {r['rank1_lost']}", flush=True)
    else:
        print('  Calibration chose to promote nothing; the report role is not scored for a rule.', flush=True)
    return metrics
