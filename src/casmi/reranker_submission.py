"""exp_134/135: the exp_126 PUBLIC ARM reranker as one Kaggle board read (Author: J).

PUBLIC ARM. The reranker reads the 0.481 pipeline's own rank and its ten neural_/outsider_
prediction columns, which come from competitor checkpoints (the public scorers and the fold-safe
FPNet). Training our model on them is outside the no-competitor-weights rule; J waived that rule
for this one board read on 2026-11-20. Nothing here may feed another submission without a new
waiver, and both notebooks refuse to run unless CONFIG carries the label and the waiver line.

exp_134 (Colab) reads only finished runs:

1. rebuilds the exp_089 union features from the union run's own queries, baseline lists, pool and
   the baseline's neural exports, with the code the Kaggle notebook uses, and requires them to
   equal exp_089's ``features.parquet`` on every model column;
2. re-scores exp_126's report role with the saved public model and requires exp_126's saved
   scores (report MRR 0.8008); the changed-list and changed-leader shares there are what exp_135's
   canary compares against;
3. refits the same model (same columns, rounds, seeds, hyperparameters) on all 512 molecules,
   and packages both bags, the pool and the manifest as the private Dataset
   ``casmi26-union-reranker-public-v1``.

exp_135 (Kaggle) reproduces the baseline, then per test molecule: the neutral mass from the test
spectra (encoded as the 074 cache encoded training spectra), the union of the baseline's 25 and
the pool's 10 ppm window, the same features, the bag's scores and exp_126's leader rule (tau 0.5),
and the top 25. It prints what changed next to the training-cohort shares and refuses to write
submission.csv if the features are missing or drifted, or the changes look like a broken
integration: a returned score is then a real read of the reranker, never the baseline renamed.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from . import sprint_io as io, sprint_train as old
from . import post079_data as data, union_reranker as ur

REVISION = 1
LABEL = "PUBLIC ARM: trained on competitor-model predictions under J's 2026-11-20 waiver, board read only"
MANIFEST = 'exp134_reranker_manifest.json'
POOL = 'exp134_pool.parquet'
MODELS = ('refit', 'evaluated')
HARD_LIMIT_SECONDS = 9 * 3600
SLOTS = 25


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def require_waiver(cfg):
    """Both notebooks stop unless CONFIG names the public arm and J's waiver."""
    if cfg.get('public_arm') != LABEL or not str(cfg.get('public_arm_waiver') or '').strip():
        raise PermissionError('PUBLIC ARM: CONFIG must carry public_arm = reranker_submission.LABEL and the public_arm_waiver line. '
                              "The features are competitor-model predictions; J's 2026-11-20 waiver covers this board read only.")


class MassPool:
    """The exp_089 pool's mass window without its fingerprints (``sprint_data.Pool.window``, unchanged)."""

    def __init__(self, path):
        self.frame = pd.read_parquet(path, columns=['key', 'smiles', 'mass'])
        self.mass = self.frame.mass.to_numpy()
        if not np.isfinite(self.mass).all() or np.any(np.diff(self.mass) < 0) or self.frame.key.duplicated().any():
            raise ValueError('pool must be unique and mass sorted')

    def __len__(self):
        return len(self.frame)

    def window(self, mass, ppm):
        if not np.isfinite(mass):
            return np.array([], dtype=int)
        return np.arange(np.searchsorted(self.mass, mass * (1 - ppm * 1e-6), 'left'),
                         np.searchsorted(self.mass, mass * (1 + ppm * 1e-6), 'right'))


# --------------------------------------------------------------------------- shared features

def base_features(slates, queries):
    """exp_089's two derived columns (post079_workflow.union), without the 076 scores."""
    f = slates.copy()
    f['baseline_rr'] = np.where(f.baseline_rank.gt(0), 1 / (3 + f.baseline_rank), 0.)
    masses = queries.set_index('molecule_id').neutral_mass
    f['mass_error_ppm'] = (f.mass / f.molecule_id.map(masses) - 1) * 1e6
    return f


def union_features(queries, pool, baseline, roots, settings):
    """The public reranker's inputs: union rows, baseline rank, mass error, neural merge, add_features."""
    slates = data.candidate_union(queries, pool, baseline, settings)
    f = data.neural_features(base_features(slates, queries), roots)
    return ur.add_features(f, queries, [], settings)


def neural_columns(columns):
    return [c for c in columns if c.startswith(ur.PUBLIC_PREFIXES)]


def coverage(frame, columns):
    """Share of baseline candidates carrying each neural column; a drop means the export changed."""
    base = frame[frame.baseline_rank.gt(0)]
    return {c: float(base[c].notna().mean()) if c in base and len(base) else 0. for c in neural_columns(columns)}


def ranked(table, frame, limit=SLOTS):
    """Per molecule, the first `limit` rows in sprint_train.per_query's order: score down, then key."""
    t = table.merge(frame[['molecule_id', 'candidate_key', 'smiles']], on=['molecule_id', 'candidate_key'], validate='one_to_one')
    t = t.sort_values(['molecule_id', 'score', 'candidate_key'], ascending=[True, False, True])
    return {m: g.head(limit) for m, g in t.groupby('molecule_id', sort=True)}


def baseline_keys(frame):
    b = frame[frame.baseline_rank.gt(0)].sort_values(['molecule_id', 'baseline_rank'])
    return b.groupby('molecule_id', sort=True).candidate_key.apply(list).to_dict()


def changes(lists, frame):
    """Shares of molecules whose top 25 or whose leader differs from the baseline order."""
    before = baseline_keys(frame)
    after = {m: g.candidate_key.tolist() for m, g in lists.items()}
    n = max(len(after), 1)
    lists_changed = sum(after[m] != before.get(m, [])[:SLOTS] for m in after)
    leaders_changed = sum(after[m][:1] != before.get(m, [])[:1] for m in after)
    return dict(molecules=len(after), changed_lists=lists_changed, changed_leaders=leaders_changed,
                changed_lists_fraction=lists_changed / n, changed_leaders_fraction=leaders_changed / n)


def tau_value(value):
    return float('inf') if value in ('inf', float('inf')) else float(value)


def load_bag(folder, files):
    import lightgbm as lgb
    return [lgb.Booster(model_file=str(Path(folder) / f)) for f in files]


# --------------------------------------------------------------------------- exp_134 (Colab)

def compare(stored, rebuilt, columns):
    """exp_089's stored features against the rebuild, on the row keys and every model column."""
    keys = ['molecule_id', 'candidate_key']
    if stored.duplicated(keys).any() or rebuilt.duplicated(keys).any():
        raise ValueError('Duplicate union rows')
    a, b = stored.set_index(keys).sort_index(), rebuilt.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise ValueError(f'Rebuilt union differs from exp_089: {len(a.index.difference(b.index))} rows only in exp_089, '
                         f'{len(b.index.difference(a.index))} only in the rebuild. Check the pool and baseline paths.')
    diffs = {}
    for c in columns:
        x, y = a[c].astype(float).to_numpy(), b[c].astype(float).to_numpy()
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            raise ValueError(f'{c}: missing values differ between exp_089 and the rebuild')
        ok = ~np.isnan(x)
        diffs[c] = float(np.abs(x[ok] - y[ok]).max()) if ok.any() else 0.
    bad = {c: d for c, d in diffs.items() if d > 1e-9}
    if bad:
        raise ValueError(f'Rebuilt features differ from exp_089: {bad}')
    return dict(rows=int(len(a)), molecules=int(a.index.get_level_values(0).nunique()), max_abs_diff=diffs)


def sources(cfg, paths):
    """Every input, resolved and checked in the first seconds."""
    union = data.locate(paths.WORK, cfg['union_run']) if cfg.get('union_run') else data.upstream(cfg, paths, 'union')
    union = data.require_files(union, ('queries.parquet', 'features.parquet', 'inputs.json', 'baseline.csv'), 'union_run')
    run = data.require_files(data.locate(paths.WORK, cfg['reranker_run']),
                             ('config.json', 'exp126_public_report_scores.parquet', 'exp126_public_model/exp126_public_model.json'),
                             'reranker_run')
    inputs = io.read_json(union / 'inputs.json')
    bench = data.require_files(data.locate(paths.WORK, inputs['benchmark']), ('benchmark.json',), 'benchmark_run')
    record = io.read_json(bench / 'benchmark.json')
    pool = data.require_files(data.locate(paths.WORK, record['pool']), ('pool.parquet',), 'pool')
    cache = data.require_files(data.locate(paths.WORK, record['cache']), ('contract.json',), 'cache')
    root = Path(inputs['baseline'])
    if not all((root / n).exists() for n in data.NEURAL_FILES):
        from .baseline_diagnostics import evidence
        root, _ = evidence(data.require_input(paths.WORK, cfg['baseline_evidence'], 'baseline_evidence', '*.zip'))
    missing = [n for n in data.NEURAL_FILES if not (Path(root) / n).exists()]
    if missing:
        raise FileNotFoundError(f'The baseline evidence at {root} lacks {missing}; exp_089 merged both files')
    return dict(union=union, reranker=run, benchmark=bench, pool=pool, cache=cache, neural=Path(root))


def package(cfg, paths, out, code):
    """exp_134: reproduce exp_089's features and exp_126's report scores, refit on all 512, package."""
    require_waiver(cfg)
    out = Path(out); t = tag(cfg); started = time.monotonic()
    src = sources(cfg, paths)
    run_cfg = io.read_json(src['reranker'] / 'config.json')
    folder126 = src['reranker'] / 'exp126_public_model'
    meta = io.read_json(folder126 / 'exp126_public_model.json')
    columns, rounds, tau = list(meta['columns']), int(meta['rounds']), tau_value(meta['tau'])
    if list(meta['seeds']) != list(run_cfg['seeds']):
        raise ValueError('exp_126 model seeds differ from its config')
    legacy = [c for c in columns if c in ('final046', 'forward050', 'fragment_coverage')]
    if legacy:
        raise ValueError(f'The public model uses legacy columns {legacy}, which the Kaggle notebook cannot produce')
    recorded_union = None
    if (src['reranker'] / 'exp126_metrics.json').exists():
        rec = io.read_json(src['reranker'] / 'exp126_metrics.json')
        recorded_union = rec.get('union_run')
        if recorded_union and Path(recorded_union).resolve() != src['union'].resolve():
            raise ValueError(f'exp_126 read the union {recorded_union}, not {src["union"]}; set CONFIG["union_run"] to it')
    contract = io.read_json(src['cache'] / 'contract.json')
    settings = dict(candidate_ppm=float(cfg['candidate_ppm']), tims_offset_mda=float(run_cfg['tims_offset_mda']),
                    spectrum=dict(max_peaks=int(contract['max_peaks']), min_peaks=int(contract['min_peaks'])))
    union_cfg = src['union'] / 'config.json'
    if union_cfg.exists() and float(io.read_json(union_cfg).get('candidate_ppm', settings['candidate_ppm'])) != settings['candidate_ppm']:
        raise ValueError('CONFIG candidate_ppm differs from the exp_089 union run')
    print(f'{LABEL}\nUnion {src["union"]}\nexp_126 public model {folder126}: {len(columns)} columns, {rounds} rounds, tau {meta["tau"]}, '
          f'seeds {meta["seeds"]}\nPool {src["pool"]}; neural exports {src["neural"]}; spectrum encoding {settings["spectrum"]}', flush=True)

    # 1. The rebuild the Kaggle notebook does, against exp_089's stored features.
    q = pd.read_parquet(src['union'] / 'queries.parquet')
    baseline = pd.read_csv(src['union'] / 'baseline.csv', dtype=str)
    pool = MassPool(src['pool'] / 'pool.parquet')
    rebuilt = union_features(q, pool, baseline, [src['neural']], settings)
    stored = pd.read_parquet(src['union'] / 'features.parquet')
    if 'formula' not in stored:
        slates = pd.read_parquet(src['union'] / 'slates.parquet', columns=['molecule_id', 'candidate_key', 'formula'])
        stored = stored.merge(slates, on=['molecule_id', 'candidate_key'], how='left', validate='one_to_one')
    missing = [c for c in columns if c not in rebuilt]
    if missing:
        raise ValueError(f'The rebuild lacks model columns {missing}')
    reproduction = compare(ur.add_features(stored, q, [], settings), rebuilt, columns)
    print(f"1. Rebuilt union equals exp_089 on {reproduction['rows']:,} rows of {reproduction['molecules']} molecules and all "
          f"{len(columns)} model columns.", flush=True)

    # 2. exp_126's saved public model on the report role, against its saved scores.
    files126 = [f'exp126_public_seed{i}.txt' for i in range(len(meta['seeds']))]
    evaluated = load_bag(folder126, files126)
    rep_q = q[q.role.eq('report')]; rep = rebuilt[rebuilt.molecule_id.isin(rep_q.molecule_id)]
    table = ur.apply_leader_rule(rep, ur.bag_predict(evaluated, rep, columns), tau)
    saved = pd.read_parquet(src['reranker'] / 'exp126_public_report_scores.parquet')
    joined = saved.merge(table, on=['molecule_id', 'candidate_key'], how='outer', validate='one_to_one', suffixes=('_saved', '_new'))
    if joined.isna().any().any() or not np.allclose(joined.score_saved, joined.score_new, atol=1e-6):
        raise ValueError('exp_126 report scores do not reproduce from the rebuilt features and the saved model')
    report = dict(mrr25=old.metrics(table, rep_q)['all']['mrr25'], baseline=old.metrics(ur.baseline_table(rep), rep_q)['all']['mrr25'],
                  n=int(len(rep_q)), recorded=None)
    if (src['reranker'] / 'exp126_metrics.json').exists():
        report['recorded'] = io.read_json(src['reranker'] / 'exp126_metrics.json')['results']['public']['metrics']['all']['mrr25']
        if not np.isclose(report['mrr25'], report['recorded'], atol=1e-9):
            raise ValueError(f"Report MRR {report['mrr25']:.6f} differs from exp_126's recorded {report['recorded']:.6f}")
    expected = changes(ranked(table, rep), rep)
    print(f"2. exp_126 report reproduced: MRR@25 {report['mrr25']:.4f} vs baseline order {report['baseline']:.4f} (n={report['n']}); "
          f"changed lists {expected['changed_lists_fraction']:.1%}, changed leaders {expected['changed_leaders_fraction']:.1%}.", flush=True)

    # 3. The same model refit on all 512 molecules; both bags are packaged.
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    files = {'evaluated': [f'{t}_public_evaluated_seed{i}.txt' for i in range(len(files126))]}
    for a, b in zip(files126, files['evaluated']):
        shutil.copy2(folder126 / a, folder / b)
    answers = q.set_index('molecule_id').answer_key
    refit = ur.fit_bag(rebuilt, columns, answers, dict(run_cfg, cpu_threads=cfg['cpu_threads']), rounds)
    files['refit'] = [f'{t}_public_refit_seed{i}.txt' for i in range(len(refit))]
    for b, name in zip(refit, files['refit']):
        b.save_model(str(folder / name))
    in_sample = changes(ranked(ur.apply_leader_rule(rebuilt, ur.bag_predict(refit, rebuilt, columns), tau), rebuilt), rebuilt)
    print(f"3. Refit on all {q.molecule_id.nunique()} molecules ({rounds} rounds x {len(refit)} seeds). In-sample (not a score): "
          f"changed lists {in_sample['changed_lists_fraction']:.1%}, changed leaders {in_sample['changed_leaders_fraction']:.1%}.", flush=True)
    shutil.copy2(src['pool'] / 'pool.parquet', folder / POOL)
    import lightgbm
    manifest = dict(complete=True, revision=REVISION, rdkit='2026.03.3', lightgbm=lightgbm.__version__, label=LABEL,
                    waiver=cfg['public_arm_waiver'], columns=columns, rounds=rounds, tau=ur.tau_label(tau), seeds=list(meta['seeds']),
                    hyperparameters={k: run_cfg[k] for k in ('num_leaves', 'learning_rate', 'feature_fraction', 'bagging_fraction')},
                    models=files, pool_file=POOL, pool_rows=len(pool), candidate_ppm=settings['candidate_ppm'],
                    tims_offset_mda=settings['tims_offset_mda'], spectrum=settings['spectrum'], neural_files=list(data.NEURAL_FILES),
                    coverage=coverage(rebuilt, columns), expected=expected, refit_in_sample=in_sample, report=report,
                    reproduction=reproduction, molecules=int(q.molecule_id.nunique()),
                    median_union_rows=float(rebuilt.groupby('molecule_id').size().median()),
                    source_paths={k: str(v) for k, v in src.items()}, code=code, predicted_lb=cfg['predicted_lb'],
                    validation='exp_088 cohort is exposed C2 development evidence; the board is the only valid test.')
    io.write_json(folder / MANIFEST, manifest)
    validate_package(folder)
    # The packaged evaluated bag must score exactly as the one just checked.
    again = ur.apply_leader_rule(rep, ur.bag_predict(load_bag(folder, files['evaluated']), rep, columns), tau)
    if not np.allclose(again.score.to_numpy(), table.score.to_numpy(), atol=1e-9):
        raise ValueError('The packaged evaluated bag scores differently')
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp126 public-arm reranker (board read)')
    io.write_json(out / f'{t}_publication.json', publication)
    return dict(verdict='PUBLIC_ARM_PACKAGED', label=LABEL, package=str(folder), reproduction=reproduction, report=report,
                expected=expected, refit_in_sample=in_sample, coverage=manifest['coverage'], publication=publication,
                seconds=time.monotonic() - started,
                next=f'Wait for Kaggle to finish processing {cfg["package_dataset"]}, then run exp_135 on Kaggle.')


def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION:
        raise ValueError(f'Incomplete reranker package or another revision (need {REVISION})')
    if manifest.get('label') != LABEL or not manifest.get('waiver'):
        raise ValueError('The package does not carry the PUBLIC ARM label and waiver')
    if manifest.get('rdkit') != '2026.03.3' or not manifest.get('columns'):
        raise ValueError('Unexpected RDKit or empty column list')
    need = ('tau', 'rounds', 'pool_rows', 'candidate_ppm', 'tims_offset_mda', 'spectrum', 'coverage', 'expected')
    missing = [k for k in need if k not in manifest]
    if missing:
        raise ValueError(f'Reranker manifest lacks {missing}')
    for name in MODELS:
        for f in manifest['models'].get(name, []) or [None]:
            if f is None or not (folder / f).is_file():
                raise FileNotFoundError(f'{folder} lacks the {name} bag file {f}')
    if not (folder / POOL).is_file():
        raise FileNotFoundError(folder / POOL)
    return manifest


def unpack(source, work):
    """The package folder, whether Kaggle shows the files flat or zipped."""
    from .edit_pilot import unpack_pilot
    source = Path(source); found = list(source.rglob(MANIFEST))
    if len(found) == 1 and not any(source.rglob('*.zip')):
        return found[0].parent
    return unpack_pilot(source, work, manifest=MANIFEST, folder='exp135_reranker_input')


# --------------------------------------------------------------------------- exp_135 (Kaggle)

def hidden_queries(test, spectrum):
    """Median neutral mass of each molecule's accepted test spectra (the 074 cache's rule)."""
    from .sprint_pipeline import QueryCache
    cache = QueryCache(test, spectrum)
    masses = pd.to_numeric(cache.spec.neutral_mass, errors='coerce').groupby(cache.spec.key).median()
    ids = sorted(set(test.molecule_id.astype(str)))
    return pd.DataFrame(dict(molecule_id=ids, neutral_mass=[float(masses.get(m, np.nan)) for m in ids]))


def rerank_hidden(package, manifest, baseline, test, roots, cfg, out):
    """Rerank every molecule it can; the rest keep their baseline list. Problems are reported, not hidden."""
    from tqdm.auto import tqdm
    from .edit_pilot import metric_clean
    from .metric import smiles_to_inchikey14
    from .mined_pilot import rank_moves
    t0 = time.monotonic(); out = Path(out); t = tag(cfg); package = Path(package)
    name = cfg.get('model') or 'refit'
    if name not in MODELS:
        raise ValueError(f'model must be one of {MODELS}')
    tau = tau_value(manifest['tau'] if cfg.get('tau') is None else cfg['tau'])
    columns = list(manifest['columns'])
    bag = load_bag(package, manifest['models'][name])
    pool = MassPool(package / POOL)
    if len(pool) != manifest['pool_rows']:
        raise ValueError('Pool row count differs from the manifest')
    queries = hidden_queries(test, manifest['spectrum'])
    lists = {str(m): str(s).split(';') for m, s in zip(baseline.molecule_id, baseline.smiles)}
    if set(lists) != set(queries.molecule_id):
        raise ValueError('Baseline submission and test cohort differ')
    load_seconds = time.monotonic() - t0
    records, rows = {}, []
    for q in tqdm(queries.itertuples(index=False), total=len(queries), desc='Union: baseline 25 + pool mass window', miniters=5, maxinterval=20):
        rec = dict(molecule_id=q.molecule_id, neutral_mass=q.neutral_mass, status='RERANKED', detail='', union_rows=0, window_rows=0)
        if not np.isfinite(q.neutral_mass):
            rec['status'] = 'NO_NEUTRAL_MASS'
        else:
            try:
                r = data.union_rows(q.molecule_id, q.neutral_mass, lists[q.molecule_id], pool, manifest['candidate_ppm'])
                if not any(x['baseline_rank'] for x in r):
                    rec['status'] = 'NO_PARSEABLE_BASELINE'
                else:
                    rows.extend(r); rec.update(union_rows=len(r), window_rows=sum(x['mass_source'] for x in r))
            except Exception as error:
                rec.update(status='UNION_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
        records[q.molecule_id] = rec
    union_seconds = time.monotonic() - t0 - load_seconds
    ok_q = queries[queries.molecule_id.isin([m for m, r in records.items() if r['status'] == 'RERANKED'])]
    slates = pd.DataFrame(rows, columns=['molecule_id', 'candidate_key', 'smiles', 'mass', 'formula', 'baseline_rank', 'mass_source'])
    f = data.neural_features(base_features(slates, ok_q), roots)
    neural_seconds = time.monotonic() - t0 - load_seconds - union_seconds
    problems = []
    if len(f):
        f = ur.add_features(f, ok_q, [], manifest)
    absent = [c for c in columns if c not in f]
    if absent:
        problems.append(f'the baseline run did not export the model columns {absent} (roots {[str(r) for r in roots]})')
    hidden_cov = coverage(f, columns); tol = float(cfg['coverage_tolerance'])
    cov_rows = [dict(column=c, training=manifest['coverage'].get(c), hidden=hidden_cov.get(c)) for c in neural_columns(columns)]
    drift = [r['column'] for r in cov_rows if r['training'] is not None and r['hidden'] is not None and r['hidden'] < r['training'] - tol]
    if drift:
        problems.append(f'neural coverage of baseline candidates fell by more than {tol:.0%} on {drift}')
    chosen = {}
    if not absent and len(f):
        table = ur.apply_leader_rule(f, ur.bag_predict(bag, f, columns), tau)
        chosen = ranked(table, f)
        io.write_frame(out / f'{t}_reranked_top25.parquet', pd.concat(chosen.values(), ignore_index=True))
    score_seconds = time.monotonic() - t0 - load_seconds - union_seconds - neural_seconds
    results, execution = [], []
    for mid in sorted(lists):
        rec = records[mid]; control = metric_clean(lists[mid]) or ['']
        final = control
        if rec['status'] == 'RERANKED':
            if mid in chosen:
                final = chosen[mid].smiles.tolist()
            else:
                rec['status'] = 'NOT_SCORED'
        keys = [smiles_to_inchikey14(x) for x in final]
        parsed = [k for k in keys if k is not None]
        if len(final) > SLOTS or len(set(parsed)) != len(parsed):
            raise ValueError(f'{mid}: final list is not unique within {SLOTS}')
        before = [smiles_to_inchikey14(x) for x in control]
        moved, shift, pushed = rank_moves(before, keys)
        rec.update(list_changed=keys != before, leader_changed=keys[:1] != before[:1], ranks_moved=moved, rank_shift=shift,
                   pushed_out=pushed, slots=len(final), control_slots=len(control))
        execution.append(rec); results.append(dict(molecule_id=mid, smiles=';'.join(final)))
    execution = pd.DataFrame(execution)
    io.write_frame(out / f'{t}_rerank_execution.parquet', execution)
    n = max(len(execution), 1); done = execution.status.eq('RERANKED')
    result = dict(molecules=int(len(execution)), reranked=int(done.sum()), reranked_fraction=float(done.mean()) if len(execution) else 0.,
                  fallback_counts=execution[~done].status.value_counts().to_dict(),
                  errors=execution[execution.detail.ne('')].detail.value_counts().head(10).to_dict(),
                  changed_lists=int(execution.list_changed.sum()), changed_leaders=int(execution.leader_changed.sum()),
                  changed_lists_fraction=float(execution.list_changed.sum() / n),
                  changed_leaders_fraction=float(execution.leader_changed.sum() / n),
                  ranks_moved=int(execution.ranks_moved.sum()), rank_shift=int(execution.rank_shift.sum()),
                  pushed_out=int(execution.pushed_out.sum()),
                  median_union_rows=float(execution.loc[done, 'union_rows'].median()) if done.any() else None,
                  training_median_union_rows=manifest.get('median_union_rows'),
                  window_rows=int(execution.window_rows.sum()), coverage=cov_rows, problems=problems,
                  expected=manifest['expected'], model=name, tau=ur.tau_label(tau), columns=len(columns),
                  load_seconds=load_seconds, union_seconds=union_seconds, neural_seconds=neural_seconds, score_seconds=score_seconds,
                  seconds=time.monotonic() - t0, label=LABEL)
    io.write_json(out / f'{t}_rerank_report.json', result)
    return pd.DataFrame(results), result


def print_report(report, baseline_seconds, started, cfg):
    """The block J reads before the file exists: the label, what changed against training, the clock."""
    elapsed = time.monotonic() - started; n = report['molecules']; e = report['expected']
    print('=' * 100, flush=True)
    print(LABEL, flush=True)
    print(f"RERANKER ({report['model']} bag, tau {report['tau']}, {report['columns']} features) CHANGED {report['changed_lists']} OF {n} "
          f"LISTS ({report['changed_lists_fraction']:.1%}; exp_126 report {e['changed_lists_fraction']:.1%}) and {report['changed_leaders']} "
          f"LEADERS ({report['changed_leaders_fraction']:.1%}; exp_126 report {e['changed_leaders_fraction']:.1%}); {report['ranks_moved']} "
          f"baseline ranks moved (total shift {report['rank_shift']} slots, {report['pushed_out']} pushed out of the 25).", flush=True)
    print(f"Reranked {report['reranked']}/{n} molecules; fallbacks {report['fallback_counts']}; median union {report['median_union_rows']} "
          f"rows (training {report['training_median_union_rows']}); {report['window_rows']:,} pool-window rows in all.", flush=True)
    print('Neural coverage of baseline candidates, training vs hidden:', flush=True)
    for r in report['coverage']:
        print(f"   {r['column']}: {r['training']} vs {r['hidden']}", flush=True)
    print(f"PROBLEMS: {report['problems'] or 'none'}", flush=True)
    print("If there is any problem, or the changed shares are far from exp_126's, this submission is not a read of the reranker: "
          "the run stops below without writing submission.csv.", flush=True)
    print(f"RUNTIME: baseline {baseline_seconds / 3600:.2f} h, package load {report['load_seconds'] / 60:.1f} min, union "
          f"{report['union_seconds'] / 60:.1f} min, neural merge {report['neural_seconds'] / 60:.1f} min, scoring "
          f"{report['score_seconds'] / 60:.1f} min. Total {elapsed / 3600:.2f} h of the 9 h limit; "
          f"{(HARD_LIMIT_SECONDS - elapsed) / 3600:.2f} h remain (own deadline {cfg['maximum_seconds'] / 3600:.1f} h).", flush=True)
    print('=' * 100, flush=True)


def canary(report, cfg):
    """Refuse a file that would not measure the reranker: missing or drifted features, or implausible changes."""
    problems = list(report['problems']); e = report['expected']
    if report['reranked_fraction'] < float(cfg['min_reranked_fraction']):
        problems.append(f"only {report['reranked']} of {report['molecules']} molecules reranked (minimum "
                        f"{cfg['min_reranked_fraction']:.0%}); fallbacks {report['fallback_counts']}, errors {report['errors']}")
    floor = float(cfg['min_changed_ratio']) * e['changed_lists_fraction']
    if report['changed_lists_fraction'] < floor:
        problems.append(f"only {report['changed_lists_fraction']:.1%} of lists changed (exp_126 report {e['changed_lists_fraction']:.1%}, "
                        f'minimum {floor:.1%})')
    cap = max(float(cfg['max_leader_ratio']) * e['changed_leaders_fraction'], float(cfg['max_leader_floor']))
    if report['changed_leaders_fraction'] > cap:
        problems.append(f"{report['changed_leaders_fraction']:.1%} of leaders changed (exp_126 report {e['changed_leaders_fraction']:.1%}, "
                        f'maximum {cap:.1%}): the features are probably misaligned')
    if problems:
        raise RuntimeError('NOT WORTH A SLOT (PUBLIC ARM): ' + '; '.join(problems) + '. No submission.csv was written.')


def infer(cfg, paths, out, package):
    """Full baseline, then the public-arm reranker, in the visible run and in Kaggle's hidden rerun."""
    import gc
    import torch
    from . import sprint_baseline as baseline, edit_pilot
    from .submission import validate
    require_waiver(cfg)
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    manifest = validate_package(package)
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1:
        raise ValueError('Attach the completed exp072 baseline source package')
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists():
        submission.unlink()
    budget = float(cfg['maximum_seconds'])
    try:
        stage = out / f'{t}_baseline_stage'
        bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce', force_full_visible=bool(cfg.get('force_full_visible', True)))
        bresult = baseline.run(bc, stage, input_root, paths.WORK)
        if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
            raise RuntimeError('Baseline did not complete full inference')
        baseline_seconds = time.monotonic() - started
        print(f'Baseline finished in {baseline_seconds / 3600:.2f} h; {(HARD_LIMIT_SECONDS - baseline_seconds) / 3600:.2f} h of the 9 h remain.', flush=True)
        if baseline_seconds > budget - float(cfg['reserve_seconds']):
            raise RuntimeError(f'NOT WORTH A SLOT (PUBLIC ARM): the baseline used {baseline_seconds / 3600:.2f} h, inside the '
                               f"{cfg['reserve_seconds'] / 60:.0f} min reserve of the {budget / 3600:.1f} h deadline. No submission.csv was written.")
        control = out / f'{t}_baseline_submission.csv'; shutil.move(submission, control)
        frame = pd.read_csv(control, dtype=str, keep_default_na=False)
        comp = baseline.resolve_competition(input_root)
        test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
        expected = set(test.molecule_id)
        baseline_audit = edit_pilot.submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        final, report = rerank_hidden(package, manifest, frame, test, [stage, Path(paths.WORK)], cfg, out)
        print_report(report, baseline_seconds, started, cfg)
        canary(report, cfg)
        pending = out / f'{t}_submission.pending.csv'; final.to_csv(pending, index=False)
        submission_audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if submission_audit['unparseable'] == 0 and submission_audit['min_slots'] == SLOTS:
            validate(str(pending), expected)
        result = dict(verdict='PUBLIC_ARM_RERANKED', label=LABEL, waiver=cfg['public_arm_waiver'], hidden_rerun=bresult['hidden_rerun'],
                      baseline=bresult, rerank=report, baseline_seconds=baseline_seconds, baseline_audit=baseline_audit,
                      submission_audit=submission_audit, budget_seconds=budget, budget_exceeded=bool(time.monotonic() - started > budget),
                      seconds=time.monotonic() - started, predicted_lb=cfg['predicted_lb'],
                      validation='exp_126 report on exposed C2 development evidence only; hidden labels unavailable.')
        io.write_json(out / f'{t}_submission_manifest.json', result)
        shutil.copy2(pending, submission)
        return result
    except BaseException:
        if submission.exists():
            submission.unlink()
        raise


def finish(out, cfg, metrics, code):
    out = Path(out); t = tag(cfg)
    if cfg['runs_on'] == 'colab':
        io.finish(out, cfg, metrics, code, prefix=t)
        return
    io.write_json(out / f'{t}_metrics.json', metrics); io.write_json(out / f'{t}_code_version.json', code)
    r = metrics.get('rerank') or {}
    (out / f'{t}_results.md').write_text(
        f'# {cfg["exp_id"]}\n\nAuthor: J\n\n**{LABEL}.** Waiver: {cfg["public_arm_waiver"]}\n\nHypothesis: the exp_126 public-arm '
        f'reranker (report +0.0437 on exposed C2) raises hidden MRR@25 above the reproduced 0.481 baseline.\n\nVerdict: '
        f'{metrics["verdict"]}\n\nReranked {r.get("reranked")}/{r.get("molecules")} molecules; {r.get("changed_lists")} lists and '
        f'{r.get("changed_leaders")} leaders changed ({r.get("model")} bag, tau {r.get("tau")}). Predicted LB {cfg["predicted_lb"]}; '
        f'actual LB pending. No hidden labels, so C1/C2/C3 and overall CV are unavailable here. See {t}_submission_manifest.json and '
        f'{t}_rerank_execution.parquet.\n', encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
