"""exp_136: two CPU checks that decide whether class 3 can take slot 1 (Author: J).

Both read only runs already on disk (exp_099 benchmark, exp_100 judge, exp_121 mined edits,
exp_103/104 FRIGID). No GPU, no new model weights.

1. Router precision. Replacing slot 1 on a flagged molecule pays when

       pi * g  >  (1 - pi) * L1

   pi is the router's precision for "nothing in the database fits" (class 3), g the chance the
   best-judged fresh proposal is the answer on a flagged class 3 molecule, and L1 the expected
   reciprocal-rank loss on a non-class-3 molecule whose whole 0.481 list moves down one slot
   (a correct leader goes 1 -> 1/2). Inserting at slot 2 instead keeps the leader: the gain is
   pi * g / 2 and the loss L2 counts only ranks 2 and below. exp_119 tested the gate with edit020
   (g about 0.10); this check uses the exp_121 mined edits (absent recall 0.236).

   The detector is fit on features a Kaggle run can recompute from the judge package alone
   (the judge's own mass window, relatives and the mined proposals), so exp_137 applies the same
   coefficients to the hidden molecules. The benchmark is half class 3; precision is restated at
   the hidden base rate ``hidden_c3_rate`` (0.39 from the 16/45/39 shares) for the flag counts
   ``flag_counts`` (of ``hidden_molecules``), with bootstrap intervals.

2. Relative fingerprint quality. exp_103 showed FRIGID recovers 86% of absent answers from the
   true fingerprint but 10% from MIST's (mean Tanimoto 0.41). This measures the 4096-bit radius-2
   Morgan Tanimoto of the judge's top pool relatives to the truth on the same absent molecules,
   next to MIST's per-molecule value from the exp_103/104 L2 rows. A relative clearly above MIST
   makes relative-conditioned FRIGID (exp_141) worth GPU hours.

The gate package (coefficients, scaler, feature names, judge window settings) is published as the
private Dataset ``casmi26-router-gate-v1`` for exp_137 when ``publish`` is set.
"""
from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
MANIFEST = 'exp136_router_gate.json'
PROPOSER = 'mined_edit'
SOURCE = 'mined'
# Features a Kaggle run recomputes from the judge package (no judge fingerprint head, no formula scorer).
WINDOW_FEATURES = ['log_window', 'missing_window', 'top1', 'gap12', 'top1_z', 'spread25']
CONTEXT_FEATURES = ['relative_gap', 'relative_mass_offset', 'neutral_mass', 'log_spectra', 'positive']
PROPOSER_FEATURES = [f'{SOURCE}_best_minus_top1', f'{SOURCE}_log_count', f'{SOURCE}_top_count']
GATE_FEATURES = WINDOW_FEATURES + CONTEXT_FEATURES + PROPOSER_FEATURES


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


# --------------------------------------------------------------------------- shared feature math

def window_features(scores):
    """Judge scores of the mass window, best first (same arithmetic as nothing_fits.features)."""
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    return dict(log_window=float(np.log1p(len(s))), missing_window=float(not len(s)),
                top1=float(s[0]) if len(s) else np.nan, gap12=float(s[0] - s[1]) if len(s) > 1 else np.nan,
                top1_z=float((s[0] - s[:25].mean()) / (s[:25].std() + 1e-6)) if len(s) > 1 else np.nan,
                spread25=float(s[0] - s[:25][-1]) if len(s) > 1 else np.nan)


def context_features(top1, relative_score, relative_mass, neutral_mass, n_spectra, positive):
    return dict(relative_gap=float(relative_score) - top1 if np.isfinite(top1) and np.isfinite(relative_score) else np.nan,
                relative_mass_offset=abs(float(relative_mass) - neutral_mass) if np.isfinite(relative_mass) else np.nan,
                neutral_mass=float(neutral_mass), log_spectra=float(np.log1p(n_spectra)), positive=float(bool(positive)))


def proposer_features(judge_scores, proposer_scores, top1):
    """Fresh proposals only (already excluding the list's own candidates)."""
    j = np.asarray(judge_scores, dtype=float)
    if not len(j):
        return {f'{SOURCE}_best_minus_top1': np.nan, f'{SOURCE}_log_count': 0., f'{SOURCE}_top_count': 0.}
    best = float(j.max())
    return {f'{SOURCE}_best_minus_top1': best - top1 if np.isfinite(top1) else best,
            f'{SOURCE}_log_count': float(np.log1p(len(j))),
            f'{SOURCE}_top_count': float(np.max(proposer_scores)) if len(proposer_scores) else 0.}


def apply_gate(record, frame):
    """p(nothing fits) from a saved record; same arithmetic as nothing_fits.Scaler + predict."""
    from .frigid_fast import apply_gate as apply
    return apply(record, frame)


# --------------------------------------------------------------------------- benchmark features

def benchmark_features(bench, judge_folder, proposals):
    """One row per benchmark molecule with GATE_FEATURES, plus the best fresh proposal per molecule.

    Window, relatives and n_spectra come from the exp_100 judge run exactly as a Kaggle run would
    recompute them; the proposals are exp_121's judge-scored mined edits."""
    from tqdm.auto import tqdm
    judge_folder = Path(judge_folder)
    base = pd.read_parquet(judge_folder / 'baseline.parquet').sort_values(['molecule_id', 'rank'], kind='stable')
    rel = pd.read_parquet(judge_folder / 'relatives.parquet')
    rel = rel[rel.relative_rank.eq(1)].set_index('molecule_id')
    base_by = {m: g for m, g in base.groupby('molecule_id', sort=True)}
    prop_by = {m: g for m, g in proposals.groupby('molecule_id', sort=True)}
    q = bench.queries.set_index('molecule_id')
    rows, best = [], []
    for mid in tqdm(sorted(q.index), desc='router features', miniters=10, maxinterval=20):
        b = base_by.get(mid, base.iloc[:0])
        r = dict(molecule_id=mid, **window_features(b.score.to_numpy(float)))
        rs, rm = (float(rel.at[mid, 'score']), float(rel.at[mid, 'mass'])) if mid in rel.index else (np.nan, np.nan)
        r.update(context_features(r['top1'], rs, rm, float(q.at[mid, 'neutral_mass']), int(q.at[mid, 'n_spectra']),
                                  q.at[mid, 'ionization'] == 'positive'))
        p = prop_by.get(mid)
        keys = set(b.head(25).candidate_key)
        fresh = p[~p.candidate_key.isin(keys)] if p is not None else None
        if fresh is not None and len(fresh):
            r.update(proposer_features(fresh.judge_score.to_numpy(), fresh.proposer_score.to_numpy(), r['top1']))
            top = fresh.sort_values(['judge_score', 'candidate_key'], ascending=[False, True], kind='stable').iloc[0]
            best.append(dict(molecule_id=mid, candidate_key=top.candidate_key, smiles=top.smiles, judge_score=float(top.judge_score)))
        else:
            r.update(proposer_features([], [], r['top1']))
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(best, columns=['molecule_id', 'candidate_key', 'smiles', 'judge_score'])


# --------------------------------------------------------------------------- router arithmetic

def demotion_losses(rank_shares):
    """Expected reciprocal-rank loss on a non-class-3 molecule when its list moves down one slot
    from slot 1 (L1) or from slot 2 (L2). ``rank_shares`` maps rank -> share of non-C3 molecules."""
    shares = {int(k): float(v) for k, v in rank_shares.items()}
    step = lambda k: 1. / k - 1. / (k + 1)
    l1 = sum(p * step(k) for k, p in shares.items())
    l2 = sum(p * step(k) for k, p in shares.items() if k >= 2)
    return dict(L1=l1, L2=l2, implied_non_c3_mrr=sum(p / k for k, p in shares.items()))


def break_even(g, loss, gain_factor=1.):
    """Smallest precision at which replacement pays: pi * g * f = (1 - pi) * loss."""
    gain = g * gain_factor
    return float(loss / (gain + loss)) if gain + loss > 0 else None


def operating_points(p, c3, hit, flags, n_hidden, base_rate):
    """For each hidden flag count K, the threshold whose expected flagged share at ``base_rate``
    is K / n_hidden, with precision pi and proposer hit rate g on flagged class 3 molecules."""
    p = np.asarray(p, float); c3 = np.asarray(c3, bool); hit = np.asarray(hit, bool)
    pos, neg = p[c3], p[~c3]
    out = []
    for k in flags:
        share = k / n_hidden
        best = None
        for t in np.unique(p)[::-1]:
            tpr = float((pos >= t).mean()) if len(pos) else 0.; fpr = float((neg >= t).mean()) if len(neg) else 0.
            s = base_rate * tpr + (1 - base_rate) * fpr
            if s <= share + 1e-12:
                best = (t, tpr, fpr, s)
            else:
                break
        if best is None:
            out.append(dict(flags=k, threshold=None, tpr=0., fpr=0., share=0., precision=None, g=None)); continue
        t, tpr, fpr, s = best
        flagged_c3 = c3 & (p >= t)
        precision = base_rate * tpr / s if s > 0 else None
        g = float(hit[flagged_c3].mean()) if flagged_c3.any() else None
        out.append(dict(flags=k, threshold=float(t), tpr=tpr, fpr=fpr, share=s, precision=precision, g=g,
                        flagged_benchmark=int((p >= t).sum()), flagged_c3_benchmark=int(flagged_c3.sum())))
    return out


def router_table(p, c3, hit, cfg, losses):
    """Point estimates and bootstrap intervals of pi, g and the expected board change per K."""
    rng = np.random.default_rng(cfg['seed'])
    n_hidden = cfg['hidden_molecules']; b = cfg['hidden_c3_rate']
    point = operating_points(p, c3, hit, cfg['flag_counts'], n_hidden, b)
    draws = {k: dict(precision=[], g=[]) for k in cfg['flag_counts']}
    for _ in range(cfg['bootstrap_draws']):
        i = rng.integers(0, len(p), len(p))
        for row in operating_points(p[i], c3[i], hit[i], cfg['flag_counts'], n_hidden, b):
            if row['precision'] is not None:
                draws[row['flags']]['precision'].append(row['precision'])
            if row['g'] is not None:
                draws[row['flags']]['g'].append(row['g'])
    rows = []
    for row in point:
        k = row['flags']; pi, g = row['precision'], row['g']
        ci = {name: (np.quantile(v, [.025, .975]).tolist() if len(v) > 20 else None) for name, v in draws[k].items()}
        r = dict(row, precision_ci95=ci['precision'], g_ci95=ci['g'])
        for slot, factor, loss in ((1, 1., losses['L1']), (2, .5, losses['L2'])):
            be = break_even(g, loss, factor) if g is not None else None
            ev = (k * (pi * g * factor - (1 - pi) * loss) / n_hidden) if (pi is not None and g is not None) else None
            low = ci['precision'][0] if ci['precision'] else None
            verdict = ('NO_DATA' if be is None or pi is None else 'PAYS' if low is not None and low > be
                       else 'MAYBE' if pi > be else 'NO')
            r[f'slot{slot}'] = dict(break_even_precision=be, expected_board_delta=ev, verdict=verdict)
        rows.append(r)
    return rows


def detector(frame, names, cfg):
    """Ridge logistic on calibration (out-of-fold for the curves), refit, applied once to report."""
    from . import nothing_fits as nf
    from .frigid_fast import scaler_record
    cal = frame[frame.role.eq('calibration')].reset_index(drop=True); rep = frame[frame.role.eq('report')].reset_index(drop=True)
    y_cal, y_rep = cal.nothing_fits.to_numpy(), rep.nothing_fits.to_numpy()
    grid = []
    for l2 in cfg['l2_grid']:
        oof = nf.out_of_fold(cal, names, y_cal, l2, cfg['folds'], cfg['seed'])
        grid.append(dict(l2=l2, oof_log_loss=nf.log_loss(y_cal, oof), oof_auc=nf.auc(y_cal, oof), oof=oof))
    chosen = min(grid, key=lambda g: (round(g['oof_log_loss'], 9), -g['l2']))
    scaler = nf.Scaler(cal, names); w = nf.fit_logistic(scaler(cal), y_cal, chosen['l2'])
    p_rep = nf.predict(w, scaler(rep))
    record = dict(scaler_record(scaler), weights=[float(v) for v in w], l2=chosen['l2'],
                  calibration_oof_auc=chosen['oof_auc'], report_auc=nf.auc(y_rep, p_rep),
                  report_auc_ci95=nf.auc_ci(y_rep, p_rep, cfg['seed'], cfg['bootstrap_draws']),
                  l2_grid=[{k: v for k, v in g.items() if k != 'oof'} for g in grid])
    return cal.assign(p=chosen['oof']), rep.assign(p=p_rep), record


def router(cfg, bench, judge_folder, mined, out):
    from .class3_bench import finite
    t = tag(cfg)
    answers = bench.answers().set_index('molecule_id').loc[sorted(bench.queries.molecule_id)].reset_index()
    frame, best = benchmark_features(bench, judge_folder, mined)
    frame = frame.merge(answers[['molecule_id', 'role', 'novelty_proxy', 'cohort', 'answer_key']], on='molecule_id', validate='one_to_one')
    frame['nothing_fits'] = frame.novelty_proxy.eq('C3').astype(float)
    pick = dict(zip(best.molecule_id, best.candidate_key))
    frame['proposal_hit'] = [pick.get(m) == a for m, a in zip(frame.molecule_id, frame.answer_key)]
    cal, rep, record = detector(frame, list(GATE_FEATURES), cfg)
    losses = demotion_losses(cfg['non_c3_rank_shares'])
    tables = {}
    for role, part in (('report', rep), ('calibration_oof', cal)):
        tables[role] = router_table(part.p.to_numpy(), part.nothing_fits.to_numpy() == 1, part.proposal_hit.to_numpy(), cfg, losses)
    benchmark_rate = dict(report=float(rep.nothing_fits.mean()), calibration=float(cal.nothing_fits.mean()))
    g_all = dict(report=float(rep.loc[rep.nothing_fits.eq(1), 'proposal_hit'].mean()),
                 calibration=float(cal.loc[cal.nothing_fits.eq(1), 'proposal_hit'].mean()))
    per = pd.concat([cal.assign(split='calibration_oof'), rep.assign(split='report')], ignore_index=True)
    io.write_frame(Path(out) / f'{t}_router_per_molecule.parquet',
                   per.drop(columns=['answer_key', 'novelty_proxy', 'cohort']).assign(c3=per.nothing_fits))
    verdicts = [r['slot1']['verdict'] for r in tables['report']] + [r['slot2']['verdict'] for r in tables['report']]
    verdict = ('ROUTER_WORTH_BOARD_READS' if any(v in ('PAYS', 'MAYBE') for v in verdicts) else 'ROUTER_CLOSED')
    return finite(dict(verdict=verdict, detector={k: v for k, v in record.items() if k not in ('names', 'fill', 'flag', 'mean', 'std', 'weights')},
                       losses=losses, benchmark_c3_rate=benchmark_rate, g_unconditional_c3=g_all, tables=tables,
                       hidden_c3_rate=cfg['hidden_c3_rate'], hidden_molecules=cfg['hidden_molecules'])), record


# --------------------------------------------------------------------------- relative fingerprints

def morgan4096(smiles):
    """FRIGID's fingerprint space: Morgan radius 2, 4096 bits, binary."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprintAsNumPy(mol).astype(bool)


def tanimoto(a, b):
    if a is None or b is None:
        return np.nan
    return float((a & b).sum() / max((a | b).sum(), 1))


def mist_tanimoto(folder):
    """Per molecule L2 Tanimoto (true formula, MIST fingerprint) from a FRIGID run's generated.jsonl."""
    path = Path(folder) / 'generated.jsonl'
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get('level') == 2 and 'fp_tanimoto_to_truth' in r:
                out[r['molecule_id']] = float(r['fp_tanimoto_to_truth'])
    return out


def relative_fingerprints(cfg, bench, judge_folder, frigid_runs):
    from tqdm.auto import tqdm
    answers = bench.answers()
    absent = answers[answers.cohort.eq('absent')].set_index('molecule_id')
    rel = pd.read_parquet(Path(judge_folder) / 'relatives.parquet').sort_values(['molecule_id', 'relative_rank'], kind='stable')
    rel_by = {m: g.smiles.head(cfg['relative_depth']).tolist() for m, g in rel.groupby('molecule_id', sort=True)}
    mist = {name: mist_tanimoto(folder) for name, folder in frigid_runs.items()}
    rows = []
    for mid in tqdm(sorted(absent.index), desc='relative fingerprints', miniters=10, maxinterval=20):
        truth = morgan4096(absent.at[mid, 'smiles']) if 'smiles' in absent else None
        rels = [morgan4096(s) for s in rel_by.get(mid, [])]
        sims = [tanimoto(truth, r) for r in rels]
        row = dict(molecule_id=mid, role=absent.at[mid, 'role'], n_relatives=len(rels),
                   relative_top1=sims[0] if sims else np.nan,
                   relative_top3_mean=float(np.nanmean(sims[:3])) if sims else np.nan,
                   relative_best_of_depth=float(np.nanmax(sims)) if sims else np.nan)
        if len(rels) >= 3:
            vote = (np.stack(rels[:3]).sum(0) >= 2)
            row['relative_top3_majority'] = tanimoto(truth, vote)
        else:
            row['relative_top3_majority'] = np.nan
        for name, values in mist.items():
            row[f'{name}_mist_l2'] = values.get(mid, np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    columns = [c for c in table.columns if c.startswith('relative_') or c.endswith('_mist_l2')]
    summary = {}
    for role in ('report', 'calibration', 'all'):
        part = table if role == 'all' else table[table.role.eq(role)]
        summary[role] = {c: dict(n=int(part[c].notna().sum()), mean=float(part[c].mean()) if part[c].notna().any() else None,
                                 median=float(part[c].median()) if part[c].notna().any() else None) for c in columns}
        summary[role]['n'] = len(part)
    paired = {}
    for name in mist:
        col = f'{name}_mist_l2'
        both = table[table[col].notna() & table.relative_top1.notna()]
        if len(both):
            d = (both.relative_top1 - both[col]).to_numpy()
            from .class3_eval import bootstrap
            paired[name] = dict(relative_top1_minus_mist=bootstrap(d, cfg['seed'], cfg['bootstrap_draws']),
                                relative_better_share=float((d > 0).mean()))
    top1 = summary['all']['relative_top1']['mean']
    verdict = ('RELATIVE_CONDITIONING_WORTH_GPU' if top1 is not None and top1 >= cfg['relative_tanimoto_bar']
               else 'RELATIVE_CONDITIONING_WEAK')
    return table, dict(verdict=verdict, bar=cfg['relative_tanimoto_bar'], summary=summary, paired=paired,
                       mist_runs={k: str(v) for k, v in frigid_runs.items()},
                       note='Relatives are allowed pool structures (absent answers are blocked), ranked by the judge; '
                            'best_of_depth uses the label to choose among them and is a ceiling, not deployable.')


# --------------------------------------------------------------------------- notebook entry point

def run(cfg, paths, out, code):
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages, upstream
    from .class3_bench import finite
    started = time.monotonic(); out = Path(out); t = tag(cfg)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',),
                                       'mined_edits': ('proposals.parquet', 'evaluation.json')})
    frigid_runs = {}
    for stage in ('frigid', 'frigid_adapted'):
        try:
            frigid_runs[stage] = upstream(cfg, paths, stage)
        except FileNotFoundError as error:
            print(f'{stage}: not found ({error}); its MIST column is skipped', flush=True)
    bench = Bench(runs['benchmark'])
    mined = pd.read_parquet(runs['mined_edits'] / 'proposals.parquet')
    mined = mined[mined.proposer.eq(PROPOSER)]
    if not len(mined) or 'judge_score' not in mined:
        raise ValueError('exp_121 proposals lack judge-scored mined_edit rows')
    # 1. Router precision.
    router_metrics, record = router(cfg, bench, runs['judge'], mined, out)
    print_router(router_metrics)
    # 2. Relative fingerprints.
    table, relative = relative_fingerprints(cfg, bench, runs['judge'], frigid_runs)
    io.write_frame(out / f'{t}_relative_fingerprints.parquet', table)
    print_relative(relative)
    # 3. Gate package for exp_137.
    judge_cfg = io.read_json(runs['judge'] / 'config.json') if (runs['judge'] / 'config.json').is_file() else {}
    window = {k: judge_cfg.get(k, cfg['judge_defaults'][k]) for k in ('candidate_ppm', 'baseline_keep', 'relative_band_da')}
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    io.write_json(folder / MANIFEST, finite(dict(complete=True, revision=REVISION, rdkit='2026.03.3', features=list(GATE_FEATURES),
                  gate=record, window=window, proposer=PROPOSER, router_verdict=router_metrics['verdict'],
                  report_tables=router_metrics['tables']['report'], losses=router_metrics['losses'],
                  source_paths={k: str(v) for k, v in runs.items()}, code=code,
                  validation='exp_099 benchmark (deleted-answer class 3 proxy); hidden precision is what exp_137 measures.')))
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp136 router gate')
    io.write_json(out / f'{t}_publication.json', publication)
    verdict = f"{router_metrics['verdict']}; {relative['verdict']}"
    return finite(dict(verdict=verdict, revision=REVISION, router=router_metrics, relative_fingerprints=relative,
                       package=str(folder), publication=publication, inputs={k: str(v) for k, v in runs.items()},
                       seconds=time.monotonic() - started,
                       caveat='Benchmark class 3 is a deleted-answer proxy and the report role was read by exp_101-130; '
                              'precision is restated at the assumed hidden base rate. Board reads (exp_137) are the test.'))


def print_router(m):
    d = m['detector']
    print(f"Router detector (Kaggle-computable features): report AUC {d['report_auc']} {d['report_auc_ci95']}, "
          f"calibration OOF AUC {d['calibration_oof_auc']}; benchmark C3 rate {m['benchmark_c3_rate']}", flush=True)
    print(f"Demotion losses from the assumed non-C3 rank shares: L1 {m['losses']['L1']:.3f} (slot 1), "
          f"L2 {m['losses']['L2']:.3f} (slot 2); implied non-C3 MRR {m['losses']['implied_non_c3_mrr']:.3f}", flush=True)
    print(f"Proposer hit rate on all class 3 molecules: {m['g_unconditional_c3']}", flush=True)
    rows = []
    for split, table in m['tables'].items():
        for r in table:
            rows.append(dict(split=split, K=r['flags'], pi=r['precision'], pi_ci=r['precision_ci95'], g=r['g'], g_ci=r['g_ci95'],
                             s1_break_even=r['slot1']['break_even_precision'], s1_board=r['slot1']['expected_board_delta'],
                             s1=r['slot1']['verdict'], s2_break_even=r['slot2']['break_even_precision'],
                             s2_board=r['slot2']['expected_board_delta'], s2=r['slot2']['verdict']))
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.3f}'.format):
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print('VERDICT (router):', m['verdict'], flush=True)


def print_relative(r):
    rows = [dict(role=role, column=c, **v) for role, s in r['summary'].items() for c, v in s.items() if isinstance(v, dict)]
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    for name, p in r['paired'].items():
        b = p['relative_top1_minus_mist']
        print(f"relative top-1 minus {name} MIST: {b['delta']:+.3f} {b['ci95']} (n={b['n']}), relative better on "
              f"{p['relative_better_share']:.0%}", flush=True)
    print('VERDICT (relative fingerprints):', r['verdict'], f"(bar: mean relative top-1 Tanimoto >= {r['bar']})", flush=True)


def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION:
        raise ValueError(f'Incomplete router gate package or another revision (need {REVISION})')
    if manifest.get('features') != list(GATE_FEATURES) or manifest['gate'].get('names') != list(GATE_FEATURES):
        raise ValueError('Router gate features differ from this code revision')
    missing = [k for k in ('candidate_ppm', 'baseline_keep', 'relative_band_da') if k not in manifest.get('window', {})]
    if missing:
        raise ValueError(f'Router gate lacks window settings {missing}')
    return manifest


def finish(out, cfg, metrics, code):
    io.finish(out, cfg, metrics, code, prefix=tag(cfg))
