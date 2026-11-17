"""Package and apply exp_101 edits to the reproduced baseline (exp_112/113).

The native exp_101 merge is replayed unchanged for attribution. Production uses a
different, explicit insertion policy: retain the baseline order and first answer;
insert an edit only above a tail whose every judge score it exceeds. This pilot
policy has no matched validation against the public baseline yet.
"""
from pathlib import Path
import gc
import os
import shutil
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 2
MODELS = ['compact_42', 'compact_1337', 'qwen_42', 'qwen_1337']
POLICY = dict(seeds=20, ppm=10., limit=1000, relative_band_da=150., delta=1., lam=1.,
              formula_floor=-10., protect_leader=True)


def insert_edits(base, proposals, delta, lam, floor=-10.):
    """Preserve baseline relative order; require strict evidence over a tail envelope.

    Inputs use OFFICIAL metric keys. Proposal log_prior is predicted, never a label.
    Empty proposals reproduce base exactly. Ties favor base; baseline slot one is
    always retained. No padding is invented: the complete baseline supplies it.
    """
    if len(base) < 2 or base.candidate_key.duplicated().any():
        raise ValueError('Need a unique, ordered baseline with at least two entries')
    if not np.isfinite(base.score.to_numpy(float)).all():
        raise ValueError('Nonfinite baseline judge scores')
    p = proposals[~proposals.candidate_key.isin(set(base.candidate_key))].copy()
    p['adjusted'] = p.judge_score.to_numpy(float) - delta + lam * np.maximum(p.log_prior.to_numpy(float), floor)
    p = p[np.isfinite(p.adjusted)].sort_values(['adjusted', 'candidate_key'], ascending=[False, True], kind='stable')
    p = p.drop_duplicates('candidate_key')
    threshold = np.maximum.accumulate(base.score.to_numpy(float)[::-1])[::-1]
    rows = [dict(base.iloc[0], origin='baseline')]; queue = iter(p.to_dict('records')); next_p = next(queue, None)
    for i in range(1, len(base)):
        while next_p is not None and next_p['adjusted'] > threshold[i]:
            rows.append(dict(next_p, origin='edit')); next_p = next(queue, None)
        rows.append(dict(base.iloc[i], origin='baseline'))
    # Proposals below every baseline item cannot improve a full final-25 list.
    out = pd.DataFrame(rows[:25]); out['rank'] = np.arange(1, len(out) + 1)
    return out


def metric_clean(smiles_list):
    """Order-preserving official-key clean-up of ONE supplied baseline list.

    The supplied pipeline keys its own candidates; the hidden test can still leave a list
    with an RDKit-unparseable entry or two entries that share an InChIKey14 under the
    competition's tautomer canonicalization. Those are dropped so no slot is wasted and the
    insertion policy keeps its unique-baseline contract. Nothing is invented: a short list
    stays short. A list with no parseable entry at all keeps its first raw string, which
    scores zero either way but keeps the molecule's row.
    """
    from .metric import dedupe_candidates
    kept = dedupe_candidates([s for s in smiles_list if s])
    return kept if kept else [s for s in smiles_list if s][:1]


def submittable(frame, expected):
    """Final file check that survives the hidden rerun; returns an audit, not a verdict.

    Coverage, uniqueness and wasted slots are still hard failures. One unparseable SMILES
    inherited from the supplied pipeline is reported, not raised: it only scores zero.
    """
    from .metric import MAX_GUESSES, smiles_to_inchikey14
    if list(frame.columns) != ['molecule_id', 'smiles']:
        raise ValueError(f'submission columns: {list(frame.columns)}')
    if frame.isnull().any().any():
        raise ValueError('null in submission')
    if not frame.molecule_id.is_unique or set(frame.molecule_id) != set(expected):
        raise ValueError(f'submission covers {frame.molecule_id.nunique()} molecules against {len(set(expected))} test molecules')
    report = dict(rows=int(len(frame)), full25=0, unparseable=0, min_slots=MAX_GUESSES, short_rows=0)
    for mid, text in zip(frame.molecule_id, frame.smiles):
        items = str(text).split(';')
        if not 1 <= len(items) <= MAX_GUESSES:
            raise ValueError(f'{mid}: {len(items)} guesses')
        keys = [smiles_to_inchikey14(s) for s in items]
        parsed = [k for k in keys if k is not None]
        if len(set(parsed)) != len(parsed):
            raise ValueError(f'{mid}: InChIKey14 duplicates waste slots')
        report['unparseable'] += len(items) - len(parsed)
        report['full25'] += int(len(items) == MAX_GUESSES)
        report['short_rows'] += int(len(items) < MAX_GUESSES)
        report['min_slots'] = min(report['min_slots'], len(items))
    print(f"OK: {report['rows']} molecules, {report['full25']} with all {MAX_GUESSES} slots filled, "
          f"{report['short_rows']} short, {report['unparseable']} unparseable candidates", flush=True)
    return report


def official(frame):
    from .metric import smiles_to_inchikey14
    frame = frame.copy(); frame['candidate_key'] = frame.smiles.map(smiles_to_inchikey14)
    if frame.candidate_key.isna().any():
        raise ValueError('Unparseable candidate under the official metric')
    return frame.drop_duplicates(['molecule_id', 'candidate_key'], keep='first')


def score_candidates(models, z, smiles, device):
    """Full precision individual-candidate math shared by replay and live insertion."""
    import torch
    from .sprint_data import chemistry
    if not smiles: return np.zeros(0)
    packed = np.stack([chemistry(s)[-1] for s in smiles])
    fp = torch.as_tensor(np.unpackbits(packed, axis=-1).astype(np.float32), device=device)
    with torch.inference_mode():
        return np.mean([(m.candidates(fp) @ torch.tensor(np.asarray(z[j]), dtype=torch.float32, device=device)).cpu().numpy() / c['temperature']
            for j, (_, m, c) in enumerate(models)], axis=0)


def replay(bench, judge_folder, edits_folder, policy, out, models, device):
    """Replay native results, then measure the new insertion policy on saved lists."""
    from .class3_eval import evaluate, reciprocal, bootstrap, breakdown
    answers = bench.answers(); hyp = bench.hypotheses
    baseline = pd.read_parquet(judge_folder / 'baseline.parquet')
    proposals = pd.read_parquet(edits_folder / 'proposals.parquet')
    cfg = dict(delta_grid=[0., 1., 2., 4., 8.], lambda_grid=[0., .5, 1.], seed=42, bootstrap_draws=2000)
    native = evaluate(baseline, proposals, answers, hyp, cfg)
    previous = io.read_json(edits_folder / 'evaluation.json')['edit020']
    for k in ('delta', 'lam', 'calibration_mrr25'):
        if not np.isclose(native['selected'][k], previous['selected'][k], atol=1e-10):
            raise ValueError('Native calibration replay differs; check exact benchmark/judge/edits paths')
    if not np.isclose(native['paired_vs_baseline']['delta'], previous['paired_vs_baseline']['delta'], atol=1e-10):
        raise ValueError('Native report replay differs')
    if native['selected']['delta'] != policy['delta'] or native['selected']['lam'] != policy['lam']:
        raise ValueError('This package expects the recorded exp101 margin=1/formula weight=1')
    # Repair metric keys for BOTH predictions and truths, only after exact legacy replay.
    from .metric import smiles_to_inchikey14
    answers = answers.copy(); answers['answer_key'] = answers.smiles.map(smiles_to_inchikey14)
    base = official(baseline.sort_values(['molecule_id', 'rank']))
    base['rank'] = base.groupby('molecule_id').cumcount() + 1; base = base[base['rank'] <= 25]
    props = official(proposals.sort_values(['molecule_id', 'proposer_rank']))
    # Native baseline scores used half-precision pool vectors. Production scores
    # arbitrary final baseline SMILES individually in full precision. Replay that
    # exact math while preserving native ordering as the control.
    from tqdm.auto import tqdm
    zs = np.load(judge_folder / 'z.npy', mmap_mode='r')
    index = pd.read_parquet(judge_folder / 'index.parquet').set_index('molecule_id')
    for table in (base, props):
        column = 'score' if table is base else 'judge_score'
        table[column] = table[column].astype(float)
        for mid, g in tqdm(table.groupby('molecule_id', sort=True), desc='Replay production candidate scoring', miniters=5, maxinterval=20):
            values = score_candidates(models, zs[int(index.at[mid, 'row'])], g.smiles.tolist(), device)
            table.loc[g.index, column] = values
    prior = hyp.set_index(['molecule_id', 'formula']).log_prior
    props['log_prior'] = [prior.get((m, f), policy['formula_floor']) for m, f in zip(props.molecule_id, props.formula)]
    groups = {m:g for m,g in props.groupby('molecule_id')}; merged = []
    for mid, g in base.groupby('molecule_id', sort=True):
        # The public pipeline always supplies 25 entries. Sparse native windows do
        # not represent that context; leave those controls unchanged in this replay.
        merged.append(insert_edits(g, groups.get(mid, props.iloc[:0]), policy['delta'], policy['lam'], policy['formula_floor'])
                      if len(g) >= 2 else g)
    merged = pd.concat(merged, ignore_index=True)
    rep = answers[answers.role.eq('report')]
    a = reciprocal(base, rep); b = reciprocal(merged, rep)
    result = dict(native=native, insertion=dict(report_baseline=breakdown(a, rep), report_merged=breakdown(b, rep),
        paired=bootstrap(b-a), rank1_lost=int(((a == 1) & (b < 1)).sum()),
        sparse_native_baselines_unchanged=int(sum(len(g)<2 for _,g in base.groupby('molecule_id'))),
        caveat='Previously inspected development molecules; baseline here is the neural judge, not public LB0.481. Native windows with <2 candidates unchanged.'))
    io.write_json(out / 'replay.json', result)
    io.write_frame(out / 'replay_per_query.parquet', rep[['molecule_id', 'cohort', 'novelty_proxy']].assign(base_rr=a, edit_rr=b))
    return result


def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / 'edit_pilot.json')
    if manifest.get('complete') is not True or manifest.get('policy') != POLICY:
        raise ValueError('Incomplete or different edit pilot policy')
    if manifest.get('rdkit') != '2026.03.3' or manifest.get('models') != MODELS:
        raise ValueError('Unexpected RDKit or judge ensemble')
    for n in MODELS:
        for f in ('best.pt', 'config.json', 'training_scope.json'):
            if not (folder / 'judge' / n / f).is_file(): raise FileNotFoundError(folder / 'judge' / n / f)
        if io.read_json(folder / 'judge' / n / 'training_scope.json').get('production_refit'):
            raise ValueError('Pilot uses evaluated development weights, not 078 refits')
    for f in ('formula_scorer.pt', 'formula_config.json', 'pool/pool.parquet', 'pool/fingerprints.npy', 'replay.json'):
        if not (folder / f).is_file(): raise FileNotFoundError(folder / f)
    from .sprint_data import Pool
    pool = Pool(folder / 'pool')
    if len(pool.keys) != manifest['pool_rows']: raise ValueError('Pool row count differs')
    return manifest


def unpack_pilot(source, work, manifest='edit_pilot.json', folder='edit_pilot_input'):
    """Normalize extracted/dir_mode=zip Kaggle layouts, including rooted ZIPs.

    ``manifest`` names the one file that marks the package root; exp_118 reuses this for the
    exp_117 Qwen package. The defaults are the exp_112 edit pilot's, unchanged.
    """
    import zipfile
    import stat
    from pathlib import PurePosixPath
    source = Path(source); target = Path(work) / folder
    target.mkdir(parents=True, exist_ok=True)
    for p in source.rglob('*'):
        if p.is_file() and p.suffix != '.zip':
            dest = target / p.relative_to(source); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    for archive in sorted(source.rglob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            members = z.infolist(); parts = [PurePosixPath(i.filename) for i in members]
            if any(p.is_absolute() or '..' in p.parts or '\\' in str(p) or ':' in str(p) for p in parts):
                raise ValueError('Unsafe package ZIP member')
            if any(stat.S_ISLNK(i.external_attr >> 16) for i in members): raise ValueError('Package symlink not supported')
            parent = target / archive.parent.relative_to(source)
            rooted = any(p.parts and p.parts[0] == archive.stem for p in parts)
            whole = any(p.name == manifest for p in parts)
            dest = parent if rooted or whole else parent / archive.stem
            z.extractall(dest)
    manifests = list(target.rglob(manifest))
    if len(manifests) != 1: raise ValueError(f'Need exactly one package holding {manifest}')
    return manifests[0].parent


def package(cfg, paths, out, code):
    """Copy only weights/pool/config; never package held-out answers or spectra."""
    import torch
    from tqdm.auto import tqdm
    from .class3_bench import Bench, upstream, locate
    from .class3_judge import encode, load_models
    out = Path(out); benchmark = upstream(cfg, paths, 'benchmark'); judge = upstream(cfg, paths, 'judge')
    edits = upstream(cfg, paths, 'edits'); bench = Bench(benchmark)
    record = io.read_json(judge / 'judge.json'); pair = Path(record['pair'])
    if record['models'] != MODELS: raise ValueError('Unexpected judge models or order')
    for key, value in POLICY.items():
        if cfg['policy'].get(key) != value: raise ValueError('Policy must stay frozen for this pilot')
    old = io.read_json(edits / 'config.json')
    if any(old[k] != POLICY[k] for k in ('seeds', 'ppm', 'limit')): raise ValueError('Different edit settings')
    # All query embeddings are checked: reused c3_ ids cannot silently select another benchmark.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = load_models(pair, MODELS, device); z = np.load(judge / 'z.npy', mmap_mode='r')
    index = pd.read_parquet(judge / 'index.parquet').set_index('molecule_id')
    for name, _, _ in models:
        scope = io.read_json(pair / name / 'training_scope.json')
        if scope.get('production_refit') or not scope.get('training_keys'): raise ValueError('Missing development scope')
        bench.assert_disjoint(scope['training_keys'], name)
    for q in tqdm(bench.queries.itertuples(), total=len(bench.queries), desc='Verify saved benchmark/judge cohort', miniters=5, maxinterval=20):
        actual, _ = encode(models, bench.cache, np.asarray(q.spectrum_rows), device)
        if not np.allclose(actual, z[int(index.at[q.molecule_id, 'row'])], atol=2e-5, rtol=2e-5):
            raise ValueError('Judge embeddings do not match this benchmark and model run')
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    metrics = replay(bench, judge, edits, POLICY, folder, models, device)
    del models; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if metrics['insertion']['rank1_lost'] != 0: raise ValueError('Insertion policy broke leader protection')
    if metrics['insertion']['paired']['ci95'][0] <= 0:
        raise ValueError('New insertion policy lacks positive development evidence; package was not published. Read replay.json.')
    for name in tqdm(MODELS, desc='Copy evaluated judge checkpoints', miniters=5, maxinterval=20):
        target = folder / 'judge' / name; target.mkdir(parents=True, exist_ok=True)
        for f in ('best.pt', 'config.json', 'training_scope.json'):
            shutil.copy2(pair / name / f, target / f)
    (folder / 'pool').mkdir(exist_ok=True)
    for name in ('pool.parquet', 'fingerprints.npy'):
        shutil.copy2(bench.pool.folder / name, folder / 'pool' / name)
    shutil.copy2(benchmark / 'formula_scorer.pt', folder / 'formula_scorer.pt')
    io.write_json(folder / 'formula_config.json', io.read_json(benchmark / 'config.json'))
    io.write_json(folder / 'edit_pilot.json', dict(complete=True, rdkit='2026.03.3', models=MODELS, policy=POLICY,
        pool_rows=len(bench.pool.keys), code=code, source_paths=dict(benchmark=str(benchmark), judge=str(judge), edits=str(edits), pair=str(pair)),
        predicted_lb=cfg['predicted_lb'], deployment_validation='New insertion policy; research-judge replay only; no matched public-baseline CV.'))
    validate_package(folder)
    # Build Linux wheels now; the Kaggle notebook will never download anything.
    from .sprint_baseline import download_wheels
    wheels = download_wheels(folder, cfg['wheel_requirements'], python_version=cfg['kaggle_python'], platforms=cfg['linux_platforms'])
    io.write_json(folder / 'offline_target.json', wheels)
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp101 edit pilot')
    io.write_json(out / 'publication.json', publication)
    return dict(verdict='EDIT_PILOT_PACKAGED', package=str(folder), replay=metrics, publication=publication,
                next='Wait for Dataset processing, attach its integer version to exp113 with original baseline inputs.')


class LiveJudge:
    """Same mean-logit model math as exp100; fresh query spectra, no labels."""
    def __init__(self, folder, test, device, pool_batch):
        from .class3_judge import load_models, pool_embeddings
        from .sprint_pipeline import QueryCache
        from .sprint_data import Pool
        self.device = device; self.models = load_models(folder / 'judge', MODELS, device)
        first = self.models[0][2]
        for _, _, c in self.models:
            if (c['max_peaks'], c['min_peaks']) != (first['max_peaks'], first['min_peaks']):
                raise ValueError('Judge requires common query encoding')
        self.view = QueryCache(test, first); self.pool = Pool(folder / 'pool')
        self.emb = pool_embeddings(self.models, self.pool, device, batch=pool_batch)

    def encode(self, mid):
        from .class3_judge import encode
        return encode(self.models, self.view, self.view.groups[mid], self.device)[0]

    def score(self, z, smiles):
        return score_candidates(self.models, z, smiles, self.device)

    def relatives(self, z, mass, policy):
        import torch
        pool = self.pool; lo, hi = np.searchsorted(pool.mass, [mass-policy['relative_band_da'], mass+policy['relative_band_da']])
        if lo == hi: return []
        with torch.inference_mode():
            scores = torch.stack([(e[lo:hi].float() @ torch.as_tensor(z[j], device=self.device)) / c['temperature']
                for j, (e, (_, _, c)) in enumerate(zip(self.emb, self.models))]).mean(0).cpu().numpy()
        # Same stable pool order and FP16 embeddings as exp100.
        ids = np.argsort(-scores, kind='stable')[:policy['seeds']] + lo
        return pool.frame.smiles.iloc[ids].tolist()


def apply_to_baseline(folder, baseline, test, cfg, out, deadline=None):
    """Compute only molecule-local edits; every model/spectrum group is accounted for.

    Every molecule is always answered. An edit that cannot be computed for one molecule --
    unseen chemistry, no usable spectrum, no mass, or the runtime budget running out --
    leaves that molecule on its reproduced baseline list and is recorded per molecule.
    The whole scored rerun is never lost to one molecule (exp_113 v3).
    """
    import torch
    from tqdm.auto import tqdm
    from .class3_bench import formula_hypotheses
    from .parallel_avenues import mass_filtered_edits
    from .formula_model import scorer_model, feature_width
    from .metric import smiles_to_inchikey14
    started = time.monotonic(); policy = validate_package(folder)['policy']
    judge = LiveJudge(folder, test, cfg['device'], cfg['pool_batch'])
    fcfg = io.read_json(folder / 'formula_config.json')
    model = scorer_model(fcfg['formula_hidden'], feature_width()).to(cfg['device'])
    model.load_state_dict(torch.load(folder / 'formula_scorer.pt', map_location=cfg['device'], weights_only=True)); model.eval()
    results, records, generated = [], [], []
    base = baseline.drop_duplicates('molecule_id').set_index('molecule_id')
    for mid in tqdm(sorted(base.index), desc='exp101 edit pilot per molecule', miniters=5, maxinterval=20):
        before = time.monotonic(); original = [s for s in str(base.at[mid, 'smiles']).split(';') if s]
        # An empty supplied row would be a broken baseline for that molecule, not a reason to
        # lose every other molecule's answer: it keeps a placeholder row and is recorded.
        control = metric_clean(original) or ['']
        final = control
        record = dict(molecule_id=mid, models_completed=0, accepted_spectra=0, status='NO_ACCEPTED_SPECTRA',
                      proposals=0, inserted=0, baseline_slots=len(original), control_slots=len(control),
                      invalid_generated=0, detail='')
        if deadline is not None and time.monotonic() > deadline:
            record['status'] = 'BUDGET_STOPPED'
        elif len(control) < 2:
            record['status'] = 'BASELINE_TOO_SHORT'
        elif mid in judge.view.groups:
            try:
                rows = judge.view.groups[mid]; record['accepted_spectra'] = len(rows)
                masses = pd.to_numeric(judge.view.spec.loc[rows, 'neutral_mass'], errors='coerce').dropna()
                mass = float(masses.median()) if len(masses) else np.nan
                if np.isfinite(mass):
                    z = judge.encode(mid); record['models_completed'] = len(MODELS)
                    seeds = judge.relatives(z, mass, policy)
                    edits = mass_filtered_edits(seeds, mass, policy['ppm'], policy['limit'])
                    h = formula_hypotheses(model, judge.view, {mid:rows}, {mid:mass}, fcfg, cfg['device'])
                    prior = h.set_index('formula').log_prior
                    from .sprint_data import chemistry
                    p = pd.DataFrame([dict(molecule_id=mid, smiles=s, candidate_key=smiles_to_inchikey14(s),
                        log_prior=float(prior.get(chemistry(s)[3], policy['formula_floor']))) for _, s in edits],
                        columns=['molecule_id', 'smiles', 'candidate_key', 'log_prior'])
                    # A generated structure RDKit parses but InChI cannot key is dropped, not fatal:
                    # it could never enter a list the official metric reads.
                    record['invalid_generated'] = int(p.candidate_key.isna().sum())
                    p = p[p.candidate_key.notna()].drop_duplicates('candidate_key')
                    p['judge_score'] = judge.score(z, p.smiles.tolist())
                    b = pd.DataFrame(dict(molecule_id=mid, smiles=control,
                        candidate_key=[smiles_to_inchikey14(s) for s in control], score=judge.score(z, control)))
                    ranked = insert_edits(b, p, policy['delta'], policy['lam'], policy['formula_floor'])
                    final = ranked.smiles.tolist(); record.update(status='COMPLETE', proposals=len(p), inserted=int(ranked.origin.eq('edit').sum()))
                    generated.append(p)
                else: record['status'] = 'NO_NEUTRAL_MASS'
            except Exception as error:
                # One molecule's unseen chemistry must not cost the whole scored rerun: keep its
                # reproduced baseline list, name the failure, carry on.
                final = control
                record.update(status='EDIT_ERROR', proposals=0, inserted=0,
                              detail=f'{type(error).__name__}: {error}'[:300])
        if final[0] != control[0]: raise AssertionError('Protected baseline leader changed')
        keys = [smiles_to_inchikey14(s) for s in final]
        parsed = [k for k in keys if k is not None]
        if len(final) > 25 or len(set(parsed)) != len(parsed): raise ValueError('Final list is not unique/within 25')
        record.update(list_changed=final != original, leader_changed=False,
                      leader_dropped=bool(original) and control[0] != original[0],
                      slots=len(final), seconds=time.monotonic()-before)
        records.append(record); results.append(dict(molecule_id=mid, smiles=';'.join(final)))
        # Permanent Kaggle working outputs, flushed after each expensive molecule.
        io.write_frame(out / 'edit_execution.parquet', pd.DataFrame(records))
        io.write_frame(out / 'partial_predictions.parquet', pd.DataFrame(results))
    if generated: io.write_frame(out / 'generated_edits.parquet', pd.concat(generated, ignore_index=True))
    execution = pd.DataFrame(records)
    if len(execution) != len(base) or execution.molecule_id.duplicated().any(): raise RuntimeError('Incomplete cohort')
    result = dict(molecules=len(base), edited_molecules=int(execution.status.eq('COMPLETE').sum()),
        changed_lists=int(execution.list_changed.sum()), changed_leaders=0,
        inserted_edits=int(execution.inserted.sum()), fallback_counts=execution[execution.status.ne('COMPLETE')].status.value_counts().to_dict(),
        short_control_lists=int((execution.control_slots < 25).sum()), dropped_leaders=int(execution.leader_dropped.sum()),
        invalid_generated=int(execution.invalid_generated.sum()), budget_stopped=int(execution.status.eq('BUDGET_STOPPED').sum()),
        edit_errors=execution[execution.status.eq('EDIT_ERROR')].detail.value_counts().head(10).to_dict(),
        seconds=time.monotonic()-started, model_names=MODELS, policy=policy)
    io.write_json(out / 'edit_participation.json', result)
    return pd.DataFrame(results), result


def infer(cfg, paths, out, package_folder=None):
    """Full baseline and edit inference in BOTH visible and hidden runs; never SETUP_ONLY."""
    import torch
    from . import sprint_baseline as baseline
    from .submission import validate
    out = Path(out); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if not torch.cuda.is_available(): raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None: raise ValueError('Record predicted LB before submission')
    roots = [p for p in input_root.rglob(cfg['package_dataset']) if p.is_dir()]
    if len(roots) != 1: raise ValueError('Attach one processed casmi26-edit-pilot-v1 Dataset version')
    folder = Path(package_folder) if package_folder else unpack_pilot(roots[0], out)
    validate_package(folder)
    target = io.read_json(folder / 'offline_target.json')
    import sys
    if target['target_python'] != f'{sys.version_info.major}.{sys.version_info.minor}':
        raise RuntimeError('Package wheels target another Kaggle Python; rebuild exp112 with the printed version')
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1: raise ValueError('Attach the completed exp072 baseline source package')
    # Remove stale selectable outputs before starting; the baseline creates its own CSV.
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists(): submission.unlink()
    budget = float(cfg.get('maximum_seconds', 28800))
    try:
        bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce',
                  force_full_visible=bool(cfg.get('force_full_visible', True)))
        bresult = baseline.run(bc, out / 'baseline', input_root, paths.WORK)
        if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
            raise RuntimeError('Baseline did not complete full inference')
        control = out / 'baseline_current.csv'; shutil.move(submission, control)
        frame = pd.read_csv(control, dtype=str, keep_default_na=False)
        comp = baseline.resolve_competition(input_root)
        test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
        expected = set(test.molecule_id)
        # Coverage is still absolute. Slot counts and candidate parsing are audited, because the
        # hidden test's chemistry is not the visible format example's (exp_113 v3).
        baseline_audit = submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        final, report = apply_to_baseline(folder, frame, test, cfg, out, started + budget)
        pending = out / 'submission.pending.csv'; final.to_csv(pending, index=False)
        submission_audit = submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if submission_audit['unparseable'] == 0 and submission_audit['min_slots'] == 25:
            validate(str(pending), expected)
        complete = bool(report.get('molecules')) and report.get('edited_molecules') == report['molecules']
        result = dict(verdict='EDIT_PILOT_FULL_INFERENCE' if complete else 'EDIT_PILOT_PARTIAL_INFERENCE',
            hidden_rerun=bresult['hidden_rerun'], baseline=bresult, edits=report,
            baseline_audit=baseline_audit, submission_audit=submission_audit,
            budget_seconds=budget, budget_exceeded=bool(time.monotonic()-started > budget),
            seconds=time.monotonic()-started, predicted_lb=cfg['predicted_lb'],
            validation='Research development replay only; hidden labels unavailable.', input_paths=[str(p) for p in roots])
        io.write_json(out / 'submission_manifest.json', result)
        shutil.copy2(pending, submission)
        return result
    except BaseException:
        # A baseline CSV or half-run must never be selected as this pilot's submission.
        if submission.exists(): submission.unlink()
        raise


def finish(out, cfg, metrics, code):
    """Notebook archive without importing Colab in the offline submission path."""
    if cfg['runs_on'] == 'colab':
        io.finish(out, cfg, metrics, code); return
    out = Path(out); io.write_json(out / 'metrics.json', metrics); io.write_json(out / 'code_version.json', code)
    (out / 'results.md').write_text(f'# {cfg["exp_id"]}\n\nAuthor: J\n\nHypothesis: exp101 edits may improve the reproduced baseline tail.\n\n'
        f'Verdict: {metrics["verdict"]}\n\nPredicted LB {cfg["predicted_lb"]}; actual LB pending. '
        'C1/C2/C3 and overall hidden CV unavailable. See submission_manifest.json and edit_execution.parquet.\n', encoding='utf8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1: shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Full inference archived:', out, '| submit submission.csv only after successful Save Version; score pending.', flush=True)
