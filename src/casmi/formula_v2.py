"""exp_122 (idea_193): timsTOF-aware formula hypotheses (Author: J).

exp_109 measured that timsTOF precursor m/z reads high (median +0.707 mDa positive, +0.204 mDa
negative; other instruments ~0), and exp_110 that timsTOF peak lists keep 13C satellites at close
to the per-carbon expectation. The test is 100% timsTOF. This module retrains the exp_099 formula
scorer (same features, same train-role molecules, no benchmark molecule) in five arms:

- ``recorded``: exp_099's hypotheses as frozen in the benchmark (no retraining; the reference);
- ``retrained``: the same features retrained here (controls for retraining noise);
- ``offset``: timsTOF neutral masses corrected by the exp_109 offset before enumeration and features;
- ``isotope``: four isotope columns added (precursor M+1 ratio vs the candidate's expected ratio,
  and a fragment carbon-count upper bound vs the candidate's carbons);
- ``offset_isotope``: both.

The arm is chosen on the benchmark CALIBRATION role (top-1 formula accuracy; ties go to the simpler
arm) and reported once on the REPORT role, overall and for timsTOF molecules. The chosen arm's
hypotheses are written in the benchmark's own schema so proposers can read them
(``hypotheses_override``), and its scorer is saved for a Kaggle run.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_io as io
from . import formula_model as fm

REVISION = 1
ISOTOPE_DA = 1.003355
# Expected M+1 / M per atom inside a 3 mDa window around +1.003355 Da: 13C, plus 2H (+1.00628) and
# 17O (+1.00422), which fall inside it. 15N (+0.99703) and 33S (+0.99939) fall outside.
M1_PER_ATOM = {'C': 0.010816, 'H': 0.000115, 'O': 0.000381}
ISOTOPE_COLUMNS = ['precursor_satellite_seen', 'precursor_m1_log_ratio', 'fragment_satellites_seen', 'fragment_carbon_excess']
ARMS = ['recorded', 'retrained', 'offset', 'isotope', 'offset_isotope']
SIMPLER = {a: i for i, a in enumerate(ARMS)}
# Everything a Kaggle run needs to rebuild the chosen arm's slates exactly.
SETTINGS = ('element_bounds', 'formula_ppm', 'max_nodes', 'formula_infer_candidates', 'max_peaks', 'min_loss_da', 'max_loss_da',
            'loss_tol_da', 'max_loss_matches', 'null_offset_da', 'formula_hidden', 'formula_top_k', 'tims_precursor_offset_mda',
            'isotope_min_intensity', 'isotope_tol_da', 'precursor_tol_da', 'min_fragment_satellites', 'fragment_quantile')


def expected_m1(counts):
    c = np.asarray(counts, float)
    return c[..., 0] * M1_PER_ATOM['C'] + c[..., 1] * M1_PER_ATOM['H'] + c[..., 3] * M1_PER_ATOM['O']


def satellites(frame, cfg):
    """Label-free satellite evidence from a molecule's spectra.

    Returns (precursor M+1/M ratios, fragment carbon estimates). Intensities are linear (the
    cache stores square-root intensities; ``cache_frame`` squares them back).
    """
    prec, frag = [], []
    for r in frame.itertuples(index=False):
        mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
        if not len(mz):
            continue
        top = it.max()
        strong = np.flatnonzero(it >= cfg['isotope_min_intensity'] * top)
        for k in strong:
            hit = np.flatnonzero(np.abs(mz - (mz[k] + ISOTOPE_DA)) <= cfg['isotope_tol_da'])
            ratio = float(it[hit].max() / it[k]) if len(hit) else 0.
            if abs(mz[k] - float(r.precursor_mz)) <= cfg['precursor_tol_da']:
                prec.append(ratio)
            elif ratio > 0:
                frag.append(ratio / M1_PER_ATOM['C'])
    return np.asarray(prec, float), np.asarray(frag, float)


def isotope_features(frame, comps, cfg):
    """Four columns per candidate formula; zeros when the spectra show no evidence."""
    prec, frag = satellites(frame, cfg)
    comps = np.asarray(comps, float); n = len(comps)
    out = np.zeros((n, len(ISOTOPE_COLUMNS)), np.float32)
    seen = prec[prec > 0]
    if len(seen):
        observed = float(np.median(seen))
        expected = np.maximum(expected_m1(comps), 1e-4)
        out[:, 0] = 1.
        out[:, 1] = np.clip(np.log(observed / expected), -2., 2.)
    if len(frag) >= cfg['min_fragment_satellites']:
        high = float(np.quantile(frag, cfg['fragment_quantile']))
        out[:, 2] = 1.
        out[:, 3] = np.clip((high - comps[:, 0]) / np.maximum(comps[:, 0], 1.), -2., 2.)
    return out


def corrected_mass(cache, rows, cfg):
    """Median neutral mass over spectra, with the exp_109 timsTOF offset removed (charge-scaled)."""
    neutral = cache.spec.neutral_mass.to_numpy().astype(float)[np.asarray(rows)]
    _, meta = cache.spectra(np.asarray(rows, dtype=np.int64))
    from . import sprint_data as sd
    values = []
    for value, m in zip(neutral, meta):
        if not np.isfinite(value):
            continue
        if m[4]:  # timsTOF flag in the 074 cache metadata
            ai = int(round(float(m[6]) * len(sd.ADDUCTS))); adduct = sd.ADDUCTS[ai - 1] if ai else ''
            mode = 'negative' if m[3] < 0 else 'positive'
            value -= cfg['tims_precursor_offset_mda'][mode] * 1e-3 * fm.adduct_charge(adduct)
        values.append(value)
    return float(np.median(values)) if values else np.nan


def tims_share(cache, rows):
    _, meta = cache.spectra(np.asarray(rows, dtype=np.int64))
    return float(np.mean(meta[:, 4] > 0)) if len(meta) else 0.


def slate(frame, mass, cfg, n_candidates):
    cands, meta = fm.enumerate_formulas(mass, cfg['formula_ppm'], cfg['element_bounds'], cfg['max_nodes'], n_candidates)
    if not cands:
        return cands, None, meta
    base = fm.candidate_features(frame, cands, mass, cfg)
    iso = isotope_features(frame, [c[1] for c in cands], cfg)
    return cands, np.concatenate([base, iso], 1).astype(np.float32), meta


def columns(arm):
    width = fm.feature_width()
    return np.arange(width + (len(ISOTOPE_COLUMNS) if 'isotope' in arm else 0))


def train_arm(slates, arm, cfg, device):
    """exp_099's listwise scorer on one arm's columns; best epoch by held-out cross-entropy."""
    import torch
    cols = columns(arm); rng = np.random.default_rng(cfg['seed'])
    order = rng.permutation(len(slates)); hold = set(order[:max(1, len(slates) // 10)].tolist())
    train = [s for i, s in enumerate(slates) if i not in hold]; valid = [s for i, s in enumerate(slates) if i in hold]
    torch.manual_seed(cfg['seed'])
    model = fm.scorer_model(cfg['formula_hidden'], len(cols)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['formula_lr'], weight_decay=cfg['formula_weight_decay'])
    best, best_state, log = float('inf'), None, []
    for epoch in range(cfg['formula_epochs']):
        model.train(); opt.zero_grad(set_to_none=True)
        for n, j in enumerate(np.random.default_rng(cfg['seed'] + epoch).permutation(len(train))):
            x, i = train[j]
            loss = fm.batch_formula_loss(model(torch.from_numpy(x[:, cols]).to(device)).squeeze(-1), i) / cfg['formula_batch']
            loss.backward()
            if (n + 1) % cfg['formula_batch'] == 0:
                opt.step(); opt.zero_grad(set_to_none=True)
        opt.step(); opt.zero_grad(set_to_none=True); model.eval()
        with torch.no_grad():
            ce = float(np.mean([fm.batch_formula_loss(model(torch.from_numpy(x[:, cols]).to(device)).squeeze(-1), i).item() for x, i in valid]))
        log.append(dict(epoch=epoch, validation_ce=ce))
        if ce < best:
            best, best_state = ce, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    return model, best_state, dict(training_slates=len(train), validation_slates=len(valid), best_validation_ce=best, log=log)


def accuracy(hyp, truth, ids, k_values=(1, 3, 5)):
    h = hyp[hyp.molecule_id.isin(ids)]
    first = h[h.formula.eq(h.molecule_id.map(truth))].groupby('molecule_id')['rank'].min()
    n = max(len(ids), 1)
    return {f'top{k}': float((first <= k).sum() / n) for k in k_values} | dict(n=len(ids))


def paired_top1(hyp_a, hyp_b, truth, ids, seed, draws):
    def hits(h):
        top = h[h['rank'].eq(1)].set_index('molecule_id').formula
        return np.array([float(top.get(m) == truth[m]) for m in ids])
    d = hits(hyp_a) - hits(hyp_b)
    if not len(d):
        return dict(delta=None, ci95=None, n=0)
    rng = np.random.default_rng(seed)
    samples = [rng.choice(d, len(d)).mean() for _ in range(draws)]
    return dict(delta=float(d.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(), n=len(d),
                gained=int((d > 0).sum()), lost=int((d < 0).sum()))


def run(cfg, paths, out):
    import torch
    from tqdm.auto import tqdm
    from .class3_bench import Bench, require_stages, BENCH_FILES, cache_frame, completed, finite
    started = time.monotonic(); out = Path(out); t = cfg['exp_id'].replace('_', '')
    bench = Bench(require_stages(cfg, paths, {'benchmark': BENCH_FILES})['benchmark']); cache = bench.cache
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(cfg['seed'])
    keys = cache.mol.loc[cache.mol.role.eq('train'), 'key'].to_numpy().copy(); rng.shuffle(keys)
    keys = [k for k in keys if k in cache.groups][:cfg['formula_train_molecules']]
    bench.assert_disjoint(keys, 'formula training molecules')
    slates = {'plain': [], 'offset': []}; skipped = 0
    for key in tqdm(keys, desc='Formula training slates (plain and offset)', miniters=10, maxinterval=20):
        rows = cache.groups[key]; counts = fm.parse_formula(str(cache.by_key.at[key, 'formula']))
        if counts is None:
            skipped += 1; continue
        frame = cache_frame(cache, rows); truth = fm.to_formula(counts)
        masses = dict(plain=float(np.nanmedian(cache.spec.neutral_mass.to_numpy()[rows].astype(float))),
                      offset=corrected_mass(cache, rows, cfg))
        for kind, mass in masses.items():
            if not np.isfinite(mass):
                continue
            cands, x, _ = slate(frame, mass, cfg, cfg['max_train_candidates'])
            index = next((i for i, c in enumerate(cands) if c[0] == truth), None)
            if index is not None:
                slates[kind].append((x, index))
    print(f"Training slates: plain {len(slates['plain'])}, offset {len(slates['offset'])} (skipped {skipped})", flush=True)
    models, fits, states = {}, {}, {}
    for arm in ARMS[1:]:
        models[arm], states[arm], fits[arm] = train_arm(slates['offset' if 'offset' in arm else 'plain'], arm, cfg, device)
        print(f"  {arm}: best validation CE {fits[arm]['best_validation_ce']:.4f}", flush=True)
    queries = bench.queries; hyps = {'recorded': bench.hypotheses}
    rows_by_arm = {a: [] for a in ARMS[1:]}; tims = {}
    for q in tqdm(queries.itertuples(index=False), total=len(queries), desc='Benchmark formula hypotheses (4 arms)', miniters=10, maxinterval=20):
        frame = cache_frame(cache, q.spectrum_rows); tims[q.molecule_id] = tims_share(cache, q.spectrum_rows)
        masses = dict(plain=float(q.neutral_mass), offset=corrected_mass(cache, q.spectrum_rows, cfg))
        built = {}
        for kind, mass in masses.items():
            built[kind] = (slate(frame, mass, cfg, cfg['formula_infer_candidates']), mass)
        for arm in ARMS[1:]:
            (cands, x, meta), mass = built['offset' if 'offset' in arm else 'plain']
            if not cands:
                continue
            with torch.no_grad():
                scores = models[arm](torch.from_numpy(x[:, columns(arm)]).to(device)).squeeze(-1).cpu().numpy()
            for rank, h in enumerate(fm.pick_candidates(cands, scores, cfg['formula_top_k']), 1):
                rows_by_arm[arm].append(dict(molecule_id=q.molecule_id, rank=rank, formula=h['formula'], log_prior=h['score'],
                                             neutral_mass=h['neutral_mass'], enumeration_truncated=bool(meta['truncated'])))
    for arm, rows in rows_by_arm.items():
        hyps[arm] = pd.DataFrame(rows, columns=['molecule_id', 'rank', 'formula', 'log_prior', 'neutral_mass', 'enumeration_truncated'])
    answers = bench.answers(); truth = answers.set_index('molecule_id').formula
    groups = dict(calibration=answers.molecule_id[answers.role.eq('calibration')].tolist(),
                  report=answers.molecule_id[answers.role.eq('report')].tolist())
    tims_ids = {m for m, s in tims.items() if s >= .5}
    table = []
    for arm in ARMS:
        for role, ids in groups.items():
            for scope, sub in (('all', ids), ('timsTOF', [m for m in ids if m in tims_ids]), ('other', [m for m in ids if m not in tims_ids])):
                table.append(dict(arm=arm, role=role, scope=scope, **accuracy(hyps[arm], truth, sub)))
    table = pd.DataFrame(table)
    scope = cfg['selection_scope']
    if int(table[table.role.eq('calibration') & table.scope.eq(scope)].n.max()) < cfg['min_selection_molecules']:
        print(f"Only {int(table[table.role.eq('calibration') & table.scope.eq(scope)].n.max())} calibration molecules in scope "
              f"{scope!r}; selecting on 'all' instead", flush=True)
        scope = 'all'
    cal = table[table.role.eq('calibration') & table.scope.eq(scope)]
    chosen = sorted(cal.to_dict('records'), key=lambda r: (-round(r['top1'], 9), -round(r['top3'], 9), SIMPLER[r['arm']]))[0]['arm']
    report_ids = groups['report']; tims_report = [m for m in report_ids if m in tims_ids]
    paired = {f'{scope}_vs_{ref}': paired_top1(hyps[chosen], hyps[ref], truth, ids, cfg['seed'], cfg['bootstrap_draws'])
              for ref in ('recorded', 'retrained') for scope, ids in (('all', report_ids), ('timsTOF', tims_report))}
    io.write_frame(out / f'{t}_accuracy.parquet', table)
    for arm in ARMS[1:]:
        io.write_frame(out / f'{t}_hypotheses_{arm}.parquet', hyps[arm])
    io.write_frame(out / f'{t}_formula_hypotheses.parquet', hyps[chosen])
    if chosen != 'recorded':
        torch.save(dict(state=states[chosen], columns=columns(chosen).tolist(), arm=chosen,
                        hidden=cfg['formula_hidden']), out / f'{t}_formula_scorer.pt')
    io.write_json(out / f'{t}_formula_config.json', dict(arm=chosen, isotope_columns=ISOTOPE_COLUMNS, settings={k: cfg[k] for k in SETTINGS}))
    print('Formula accuracy by arm (exp_099 benchmark; top-k = true formula among the first k hypotheses):', flush=True)
    view = table.pivot_table(index=['arm'], columns=['role', 'scope'], values='top1').reindex(ARMS)
    print(view.to_string(float_format=lambda x: f'{x:.3f}'), flush=True)
    n_view = table[table.arm.eq('recorded')].set_index(['role', 'scope']).n.to_dict()
    print('Molecules per (role, scope):', {f'{a}/{b}': v for (a, b), v in n_view.items()}, flush=True)
    print(f'Chosen on calibration ({scope}): {chosen}', flush=True)
    for name, p in paired.items():
        print(f'  report top-1, {chosen} minus {name}: {p}', flush=True)
    verdict = 'FORMULA_IMPROVED' if chosen not in ('recorded', 'retrained') and (paired['all_vs_recorded']['delta'] or 0) > 0 else 'NO_FORMULA_GAIN'
    metrics = dict(verdict=verdict, chosen_arm=chosen, selection_scope=scope, accuracy=table.to_dict('records'), paired_report_top1=paired,
                   fits={a: {k: v for k, v in f.items() if k != 'log'} for a, f in fits.items()},
                   timsTOF_molecules=dict(calibration=len([m for m in groups['calibration'] if m in tims_ids]), report=len(tims_report)),
                   hypotheses_file=f'{t}_formula_hypotheses.parquet', seconds=time.monotonic() - started)
    return completed(out, 'formula_v2', paths, finite(metrics))


def override(bench, cfg, paths):
    """Swap a Bench's formula hypotheses for exp_122's when CONFIG asks for it (proposers only)."""
    from .class3_bench import upstream
    if not cfg.get('use_formula_v2'):
        return bench, 'exp_099'
    folder = upstream(cfg, paths, 'formula_v2')
    record = io.read_json(folder / 'complete.json')['metrics']
    bench.hypotheses = pd.read_parquet(folder / record['hypotheses_file'])
    return bench, f"exp_122 {record['chosen_arm']}"


SCORER_FILES = ('exp122_formula_scorer.pt', 'exp122_formula_config.json')


def load_scorer(folder, device):
    """exp_122's chosen scorer for a Kaggle run: (model, formula settings, source label).

    Only arms without isotope columns are accepted, because the shared ``formula_hypotheses``
    builds the base features only; exp_122 chose ``offset``."""
    import torch
    folder = Path(folder)
    missing = [f for f in SCORER_FILES if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f'{folder} is missing {missing}: attach the exp_122 formula Dataset')
    record = io.read_json(folder / 'exp122_formula_config.json')
    if 'isotope' in record['arm']:
        raise ValueError(f"arm {record['arm']!r} needs isotope features; only offset/retrained are supported here")
    saved = torch.load(folder / 'exp122_formula_scorer.pt', map_location=device, weights_only=True)
    if len(saved['columns']) != fm.feature_width():
        raise ValueError('scorer width differs from the base formula features')
    model = fm.scorer_model(saved['hidden'], fm.feature_width()).to(device)
    model.load_state_dict(saved['state']); model.eval()
    return model, dict(record['settings']), f"exp_122 {record['arm']}"
