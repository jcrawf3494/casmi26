"""exp_143/144: a top-two duel model for class 2 (Author: J).

Board arithmetic (MRR = 0.16 m1 + 0.45 m2 + 0.39 m3, with m2 about 0.74 at 0.481) says the largest
remaining class 2 loss is the order of the first two answers, not recall: when the 0.481 list has
the truth at rank 2, swapping ranks 1 and 2 gains 0.5; when the truth is at rank 1 it costs 0.5,
and otherwise it changes nothing. So a swap pays exactly when P(rank 2 is the truth | the truth is
one of the two) > 0.5.

The duel model estimates that probability from features a Kaggle run can compute for any two
SMILES: the exp_112 judge score of each, their judge window ranks, and our own fragment
explanation (the share of spectrum intensity matched by single and double bond cleavage
fragments of each candidate, RDKit only; no ICEBERG, no competitor model).

exp_143 (Colab) trains it on truth-vs-hard-negative pairs, randomly ordered:
  - exp_100 adaptation molecules (out-of-sample judge outputs; the window is the ppm slice of their
    judge relatives, which is exact for every candidate listed because relatives are the band's top);
  - benchmark calibration present molecules choose L2;
  - benchmark report present molecules are read once: pair accuracy, AUC, and the simulated swap
    gain on judge top-two lists at K = 10/25/50.
It writes and publishes the ``casmi26-duel-v1`` package.

exp_144 (Kaggle) reproduces the 0.481 lists, scores every list's first two, and swaps the K
molecules with the highest p (only where p > ``min_p``). One submission per K.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
MANIFEST = 'exp143_duel.json'
HARD_LIMIT_SECONDS = 9 * 3600
PROTON, HYDROGEN = 1.007276, 1.007825
SIDE = ['judge', 'log_rank', 'frag']
FEATURES = ['judge_b_minus_a', 'log_rank_a', 'log_rank_b', 'frag_a', 'frag_b', 'frag_b_minus_a', 'log_spectra']


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


# --------------------------------------------------------------------------- fragment explanation

@lru_cache(maxsize=200000)
def fragment_masses(smiles, max_pairs=300):
    """Neutral masses of fragments from every single-bond cut and up to ``max_pairs`` two-bond cuts."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.zeros(0)
    bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE]
    cuts = [(b,) for b in bonds] + list(combinations(bonds, 2))[:max_pairs]
    out = set()
    for cut in cuts:
        try:
            pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, list(cut), addDummies=False), asMols=True, sanitizeFrags=False)
        except Exception:
            continue
        if len(pieces) < 2:
            continue
        for p in pieces:
            p.UpdatePropertyCache(strict=False)
            out.add(round(rdMolDescriptors.CalcExactMolWt(p), 5))
    return np.asarray(sorted(out))


def explained(smiles, peaks, positive, cfg):
    """Mean over spectra of the intensity share matched by a fragment ion (+-H shifts) within tolerance."""
    frags = fragment_masses(smiles, cfg['max_pairs'])
    if not len(frags) or not peaks:
        return np.nan
    shifts = np.arange(-cfg['h_shifts'], cfg['h_shifts'] + 1) * HYDROGEN
    ions = (frags[:, None] + shifts[None, :] + (PROTON if positive else -PROTON)).ravel(); ions.sort()
    shares = []
    for mz, inten in peaks:
        if not len(mz) or inten.sum() <= 0:
            continue
        tol = np.maximum(mz * cfg['ppm'] * 1e-6, cfg['min_da'])
        i = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1)
        near = np.minimum(np.abs(ions[i] - mz), np.abs(ions[i - 1] - mz))
        shares.append(float(inten[near <= tol].sum() / inten.sum()))
    return float(np.mean(shares)) if shares else np.nan


def peaks_from(x, meta):
    """(mz, intensity) per spectrum from the 074 cache / QueryCache arrays; positive if any spectrum is."""
    out = []
    for xi in x:
        keep = xi[:, 3] > 0
        out.append((xi[keep, 0].astype(float), xi[keep, 1].astype(float) ** 2))
    return out, bool((meta[:, 3] > 0).any())


def pair_features(a, b, n_spectra):
    """a, b: dicts with judge, rank (1-based window rank) and frag for the current rank 1 and rank 2."""
    return dict(judge_b_minus_a=b['judge'] - a['judge'], log_rank_a=float(np.log1p(a['rank'])), log_rank_b=float(np.log1p(b['rank'])),
                frag_a=a['frag'], frag_b=b['frag'], frag_b_minus_a=b['frag'] - a['frag'] if np.isfinite(a['frag'] + b['frag']) else np.nan,
                log_spectra=float(np.log1p(n_spectra)))


# --------------------------------------------------------------------------- exp_143 training

def candidate_tables(judge_folder, bench, cfg):
    """Per molecule: judge window candidates (key, smiles, score, rank) and the truth key.

    Benchmark molecules use the judge baseline; adaptation molecules the ppm slice of their relatives."""
    folder = Path(judge_folder)
    answers = bench.answers().set_index('molecule_id')
    base = pd.read_parquet(folder / 'baseline.parquet').sort_values(['molecule_id', 'rank'], kind='stable')
    tables = {}
    for mid, g in base.groupby('molecule_id', sort=True):
        tables[mid] = dict(cands=g[['candidate_key', 'smiles', 'score', 'rank']].head(cfg['window_depth']).reset_index(drop=True),
                           truth=answers.at[mid, 'answer_key'], rows=bench.rows[mid], role=answers.at[mid, 'role'],
                           cohort=answers.at[mid, 'cohort'])
    adapt = pd.read_parquet(folder / 'adaptation.parquet').set_index('molecule_id')
    rel = pd.read_parquet(folder / 'relatives.parquet')
    rel = rel[rel.molecule_id.isin(adapt.index)].sort_values(['molecule_id', 'score'], ascending=[True, False], kind='stable')
    for mid, g in rel.groupby('molecule_id', sort=True):
        m = adapt.at[mid, 'neutral_mass']
        g = g[np.abs(g.mass - m) <= m * cfg['candidate_ppm'] * 1e-6].reset_index(drop=True)
        g = g.assign(rank=np.arange(1, len(g) + 1))
        tables[mid] = dict(cands=g[['candidate_key', 'smiles', 'score', 'rank']].head(cfg['window_depth']),
                           truth=adapt.at[mid, 'key'], rows=list(adapt.at[mid, 'spectrum_rows']), role='adaptation', cohort='present')
    return tables


def pairs(tables, cache, cfg, roles):
    """Truth vs up to n_negatives hard negatives (best-judged non-truth), each pair randomly oriented."""
    from tqdm.auto import tqdm
    rng = np.random.default_rng(cfg['seed']); rows = []
    items = [(m, t) for m, t in tables.items() if t['role'] in roles and t['cohort'] == 'present']
    for mid, t in tqdm(items, desc='duel pairs', miniters=50, maxinterval=20):
        c = t['cands']; hit = c[c.candidate_key.eq(t['truth'])]
        if not len(hit):
            continue
        peaks, positive = peaks_from(*cache.spectra(np.asarray(t['rows'], dtype=np.int64)))
        side = lambda r: dict(judge=float(r.score), rank=int(r['rank']), frag=explained(r.smiles, peaks, positive, cfg))
        truth = side(hit.iloc[0])
        for _, neg in c[c.candidate_key.ne(t['truth'])].head(cfg['n_negatives']).iterrows():
            other = side(neg); flip = bool(rng.random() < .5)
            a, b = (other, truth) if flip else (truth, other)
            rows.append(dict(molecule_id=mid, role=t['role'], y=float(flip), **pair_features(a, b, len(t['rows']))))
    return pd.DataFrame(rows)


def top_two_swaps(tables, cache, cfg, roles, model):
    """Judge top-two lists (present molecules): p(swap) and the reciprocal-rank change of swapping."""
    rows = []
    for mid, t in tables.items():
        if t['role'] not in roles or t['cohort'] != 'present' or len(t['cands']) < 2:
            continue
        c = t['cands']; peaks, positive = peaks_from(*cache.spectra(np.asarray(t['rows'], dtype=np.int64)))
        a, b = [dict(judge=float(r.score), rank=int(r['rank']), frag=explained(r.smiles, peaks, positive, cfg)) for _, r in c.head(2).iterrows()]
        f = pair_features(a, b, len(t['rows'])); p = float(model(pd.DataFrame([f]))[0])
        top = c.candidate_key.head(2).tolist()
        gain = .5 if top[1] == t['truth'] else -.5 if top[0] == t['truth'] else 0.
        rows.append(dict(molecule_id=mid, p=p, gain=gain, truth_in_top2=t['truth'] in top))
    return pd.DataFrame(rows)


def swap_table(frame, ks, min_p, molecules):
    out = []
    for k in ks:
        pick = frame[frame.p > min_p].sort_values(['p', 'molecule_id'], ascending=[False, True], kind='stable').head(k)
        out.append(dict(K=int(k), swapped=len(pick), helped=int((pick.gain > 0).sum()), hurt=int((pick.gain < 0).sum()),
                        mrr_delta=float(pick.gain.sum() / max(molecules, 1)), precision=float((pick.gain > 0).sum() / max((pick.gain != 0).sum(), 1))))
    return out


def train(cfg, paths, out, code):
    from . import nothing_fits as nf, frigid_fast as ff
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages, finite
    started = time.monotonic(); out = Path(out); t = tag(cfg)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet', 'adaptation.parquet')})
    bench = Bench(runs['benchmark'])
    bench.assert_disjoint(pd.read_parquet(runs['judge'] / 'adaptation.parquet').key, 'duel training set')
    tables = candidate_tables(runs['judge'], bench, cfg)
    train_pairs = pairs(tables, bench.cache, cfg, {'adaptation'}); cal_pairs = pairs(tables, bench.cache, cfg, {'calibration'})
    rep_pairs = pairs(tables, bench.cache, cfg, {'report'})
    for name, frame in (('train', train_pairs), ('calibration', cal_pairs), ('report', rep_pairs)):
        io.write_frame(out / f'{t}_{name}_pairs.parquet', frame)
        print(f'{name}: {len(frame)} pairs from {frame.molecule_id.nunique() if len(frame) else 0} molecules', flush=True)
    grid = []
    for l2 in cfg['l2_grid']:
        scaler = nf.Scaler(train_pairs, FEATURES); w = nf.fit_logistic(scaler(train_pairs), train_pairs.y.to_numpy(), l2)
        p = nf.predict(w, scaler(cal_pairs)); grid.append(dict(l2=l2, log_loss=nf.log_loss(cal_pairs.y.to_numpy(), p), w=w, scaler=scaler))
    best = min(grid, key=lambda g: (round(g['log_loss'], 9), -g['l2']))
    record = dict(ff.scaler_record(best['scaler']), weights=[float(v) for v in best['w']], l2=best['l2'])
    model = lambda frame: ff.apply_gate(record, frame)
    p_rep = model(rep_pairs); y_rep = rep_pairs.y.to_numpy()
    judge_only = (rep_pairs.judge_b_minus_a > 0).astype(float).to_numpy()
    report = dict(pairs=len(rep_pairs), auc=nf.auc(y_rep, p_rep), auc_ci95=nf.auc_ci(y_rep, p_rep, cfg['seed'], cfg['bootstrap_draws']),
                  accuracy=float(((p_rep > .5) == (y_rep > .5)).mean()), judge_only_accuracy=float((judge_only == y_rep).mean()),
                  log_loss=nf.log_loss(y_rep, p_rep))
    swaps = {}
    for role in ('calibration', 'report'):
        frame = top_two_swaps(tables, bench.cache, cfg, {role}, model)
        swaps[role] = dict(molecules=int(sum(1 for x in tables.values() if x['role'] == role)), present_with_top2=len(frame),
                           truth_in_top2=int(frame.truth_in_top2.sum()) if len(frame) else 0,
                           table=swap_table(frame, cfg['swap_counts'], cfg['min_p'], sum(1 for x in tables.values() if x['role'] == role)))
    rep_table = swaps['report']['table']
    verdict = ('DUEL_WORTH_BOARD_READS' if report['accuracy'] > report['judge_only_accuracy'] and any(r['mrr_delta'] > 0 for r in rep_table)
               else 'DUEL_NOT_BETTER_THAN_JUDGE')
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    judge_cfg = io.read_json(runs['judge'] / 'config.json') if (runs['judge'] / 'config.json').is_file() else {}
    window = {k: judge_cfg.get(k, cfg['judge_defaults'][k]) for k in ('candidate_ppm', 'baseline_keep', 'relative_band_da')}
    io.write_json(folder / MANIFEST, finite(dict(complete=True, revision=REVISION, rdkit='2026.03.3', features=FEATURES, model=record,
                  fragments={k: cfg[k] for k in ('max_pairs', 'h_shifts', 'ppm', 'min_da')}, window=window, verdict=verdict,
                  report=report, swaps=swaps, code=code, source_paths={k: str(v) for k, v in runs.items()})))
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp143 duel model')
    io.write_json(out / f'{t}_publication.json', publication)
    print(f"Report pairs: AUC {report['auc']} {report['auc_ci95']}, accuracy {report['accuracy']:.3f} vs judge-only {report['judge_only_accuracy']:.3f}", flush=True)
    for role, s in swaps.items():
        print(f"{role}: {s['present_with_top2']} present molecules, truth in judge top two on {s['truth_in_top2']}", flush=True)
        print(pd.DataFrame(s['table']).to_string(index=False), flush=True)
    print('VERDICT:', verdict, flush=True)
    return finite(dict(verdict=verdict, revision=REVISION, l2=best['l2'], report=report, swaps=swaps,
                       coefficients=dict(zip(['intercept'] + best['scaler'].columns(), map(float, best['w']))),
                       package=str(folder), publication=publication, inputs={k: str(v) for k, v in runs.items()},
                       seconds=time.monotonic() - started,
                       caveat='Judge top-two lists stand in for the 0.481 lists, which are ordered by a different ranker; '
                              'benchmark C2 is a present-in-pool proxy. exp_144 board reads are the test.'))


def validate_package(folder):
    manifest = io.read_json(Path(folder) / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION or manifest.get('features') != FEATURES:
        raise ValueError(f'Incomplete duel package, another revision, or other features (need revision {REVISION})')
    return manifest


def unpack(source, work):
    from .edit_pilot import unpack_pilot
    source = Path(source); found = list(source.rglob(MANIFEST))
    if len(found) == 1 and not any(source.rglob('*.zip')):
        return found[0].parent
    return unpack_pilot(source, work, manifest=MANIFEST, folder='exp144_duel_input')


# --------------------------------------------------------------------------- exp_144 Kaggle board read

def apply_to_baseline(edit_folder, duel_folder, baseline, test, cfg, out):
    from tqdm.auto import tqdm
    from .edit_pilot import LiveJudge, metric_clean
    from .frigid_fast import apply_gate
    from .router_board import live_rows
    t0 = time.monotonic(); out = Path(out); t = tag(cfg)
    pkg = validate_package(duel_folder); window = dict(pkg['window'], seeds=1)
    judge = LiveJudge(Path(edit_folder), test, cfg['device'], cfg['pool_batch'])
    base = baseline.drop_duplicates('molecule_id').set_index('molecule_id'); rows, lists = [], {}
    for mid in tqdm(sorted(base.index), desc='Duel features', miniters=5, maxinterval=20):
        smiles = metric_clean([s for s in str(base.at[mid, 'smiles']).split(';') if s]) or ['']
        lists[mid] = smiles; record = dict(molecule_id=mid, status='NO_ACCEPTED_SPECTRA')
        if mid in judge.view.groups and len(smiles) >= 2:
            try:
                live = live_rows(judge, mid, window, int(pkg['window']['baseline_keep']))
                if live is None:
                    record['status'] = 'NO_NEUTRAL_MASS'
                else:
                    s = judge.score(live['z'], smiles[:2]); peaks, positive = peaks_from(*judge.view.spectra(live['rows']))
                    sides = [dict(judge=float(v), rank=int((live['window'] > v).sum()) + 1, frag=explained(x, peaks, positive, pkg['fragments']))
                             for v, x in zip(s, smiles[:2])]
                    record.update(status='COMPLETE', **pair_features(sides[0], sides[1], live['n_spectra']))
            except Exception as error:
                record.update(status='FEATURE_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
        rows.append(record)
    frame = pd.DataFrame(rows)
    for name in FEATURES:
        if name not in frame:
            frame[name] = np.nan
    ok = frame.status.eq('COMPLETE'); frame['p'] = np.nan
    if ok.any():
        frame.loc[ok, 'p'] = apply_gate(pkg['model'], frame.loc[ok])
    pick = frame[ok & (frame.p > float(cfg['min_p']))].sort_values(['p', 'molecule_id'], ascending=[False, True], kind='stable').head(int(cfg['swaps']))
    chosen = set(pick.molecule_id); frame['swapped'] = frame.molecule_id.isin(chosen)
    io.write_frame(out / f'{t}_duel_execution.parquet', frame)
    results = []
    for mid in sorted(base.index):
        smiles = list(lists[mid])
        if mid in chosen:
            smiles[0], smiles[1] = smiles[1], smiles[0]
        results.append(dict(molecule_id=mid, smiles=';'.join(smiles)))
    report = dict(molecules=len(base), complete=int(ok.sum()), swaps_requested=int(cfg['swaps']), swapped=len(chosen),
                  p_min=float(pick.p.min()) if len(pick) else None, p_quantiles={q: float(frame.p.quantile(q)) for q in (.5, .9, .99)} if ok.any() else None,
                  expected_board_delta_if_truth_in_top2=float((2 * pick.p - 1).sum() * .5 / max(len(base), 1)) if len(pick) else 0.,
                  fallback_counts=frame[~ok].status.value_counts().to_dict(), seconds=time.monotonic() - t0)
    io.write_json(out / f'{t}_duel_participation.json', report)
    return pd.DataFrame(results), report


def infer(cfg, paths, out, edit_folder, duel_folder):
    import gc
    import sys
    import torch
    from . import sprint_baseline as baseline, edit_pilot
    from .submission import validate
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    edit_pilot.validate_package(edit_folder); validate_package(duel_folder)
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
        expected = set(test.molecule_id); baseline_audit = edit_pilot.submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        final, report = apply_to_baseline(edit_folder, duel_folder, frame, test, cfg, out)
        print('=' * 100, flush=True)
        print(f"DUEL SWAPPED RANKS 1 AND 2 ON {report['swapped']} OF {report['swaps_requested']} REQUESTED MOLECULES "
              f"(p from {report['p_min']}); {report['complete']}/{report['molecules']} scored; fallbacks {report['fallback_counts']}. "
              f"Baseline {baseline_seconds / 3600:.2f} h, duel {report['seconds'] / 60:.1f} min.", flush=True)
        print('=' * 100, flush=True)
        need = int(np.ceil(float(cfg['min_swapped_fraction']) * int(cfg['swaps'])))
        if report['swapped'] < need:
            raise RuntimeError(f"NOT WORTH A SLOT: swapped {report['swapped']} of {cfg['swaps']} (minimum {need}). No submission.csv was written.")
        pending = out / f'{t}_submission.pending.csv'; final.to_csv(pending, index=False)
        audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if audit['unparseable'] == 0 and audit['min_slots'] == 25:
            validate(str(pending), expected)
        result = dict(verdict='DUEL_SWAPS_WRITTEN', hidden_rerun=bresult['hidden_rerun'], baseline=bresult, duel=report,
                      baseline_seconds=baseline_seconds, baseline_audit=baseline_audit, submission_audit=audit,
                      seconds=time.monotonic() - started, predicted_lb=cfg['predicted_lb'])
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
    lines = [f"# {cfg['exp_id']}", '', 'Author: J', '', f"Verdict: {metrics['verdict']}", '']
    if 'duel' in metrics:
        d = metrics['duel']
        lines.append(f"Swapped ranks 1 and 2 on {d['swapped']} of {d['swaps_requested']} hidden molecules; predicted LB {cfg['predicted_lb']}; "
                     'actual LB pending. No hidden labels, so C1/C2/C3 CV are unavailable here.')
    else:
        r = metrics['report']
        lines.append(f"Report pairs: AUC {r['auc']}, accuracy {r['accuracy']} vs judge-only {r['judge_only_accuracy']}. Per-K swap tables are in the metrics.")
    (out / f'{t}_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb')) if len(out.parents) > 3 else []
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, flush=True)
