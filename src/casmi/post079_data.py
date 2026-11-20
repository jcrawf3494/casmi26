"""Hard benchmark and truth-free candidate union for exp_087–097 (Author: J)."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from . import sprint_data as sd, sprint_io as io
from .metric import smiles_to_inchikey14


def locate(base, value):
    p = Path(value)
    return p if p.is_absolute() else Path(base) / p


def require_input(base, value, key, pattern='*'):
    """Resolve a configured input path in the first seconds, naming what is actually there.

    A stale default filename must not surface as a FileNotFoundError hours into a run, and
    the fix is never a guess: the message lists the sibling files so the exact path can be
    put in CONFIG.
    """
    path = locate(base, value)
    if path.exists():
        return path
    parent = path.parent
    nearby = sorted(p.name for p in parent.glob(pattern) if p.name != path.name) if parent.is_dir() else []
    detail = f'{parent} holds: {nearby}' if nearby else f'nothing matching {pattern} in {parent}'
    raise FileNotFoundError(f'CONFIG["{key}"]={value!r} does not exist at {path} ({detail}). '
                            f'Set CONFIG["{key}"] to the exact path of the input on Drive.')


def require_files(run, names, key):
    """A resolved upstream run really holds the files this stage reads."""
    run = Path(run)
    missing = [n for n in names if not (run / n).exists()]
    if missing:
        present = sorted(p.name for p in run.iterdir()) if run.is_dir() else []
        raise FileNotFoundError(f'{run} is missing {missing} (holds: {present}). '
                                f'Point CONFIG["{key}"] at a completed run.')
    return run


def single_run(root, pattern, key, hint):
    """One auto-discovered run, or an error that names every candidate it found."""
    found = sorted(Path(root).glob(pattern))
    if len(found) == 1:
        return found[0].parent
    raise ValueError(f'{len(found)} runs match {pattern} under {root}: {[str(p.parent) for p in found]}. '
                     f'Set CONFIG["{key}"] to the right one' + (' once it exists. ' if not found else '. ') + hint)


def development_pair(cfg, paths, names=()):
    """The 076 development run and its per-model folders, checked before any scoring."""
    if cfg.get('pair_run'):
        pair = locate(paths.WORK, cfg['pair_run'])
        if not pair.is_dir():
            raise FileNotFoundError(f'CONFIG["pair_run"]={cfg["pair_run"]!r} is not a folder at {pair}')
    else:
        pair = single_run(paths.CKPTS, 'exp_076/*/*/pair_results.json', 'pair_run',
                          'Production 078 weights are ineligible here.')
    missing = [n for n in names if not (pair / n / 'training_scope.json').exists()]
    if missing:
        present = sorted(p.name for p in pair.iterdir() if p.is_dir())
        raise FileNotFoundError(f'{pair} has no completed model folder for {missing} '
                                f'(folders present: {present}). Check CONFIG["pair_run"] and '
                                f'CONFIG["existing_models"].')
    return pair


def original_competition(root):
    """The attached frozen benchmark also has test/sample files, but has no train file."""
    choices=sorted({p.parent.resolve() for p in Path(root).rglob('train.parquet')
        if (p.parent/'test.parquet').exists() and (p.parent/'sample_submission.csv').exists()})
    if len(choices)!=1:raise ValueError(f'Need one original competition train/test/sample attachment: {choices}')
    return choices[0]


def upstream(cfg, paths, name):
    value = cfg.get(name + '_run')
    if value:
        return locate(paths.WORK, value)
    record = locate(paths.WORK, 'workflow/post079') / (name + '.json')
    if not record.exists():
        raise FileNotFoundError(f'Run {name} first, or set CONFIG["{name}_run"] to its completed run.')
    return Path(io.read_json(record)['run'])


def completed(out, name, paths, metrics):
    io.write_json(Path(out) / 'complete.json', dict(stage=name, metrics=metrics))
    io.write_json(locate(paths.WORK, 'workflow/post079') / (name + '.json'), dict(run=str(Path(out).resolve())))
    return metrics


class View:
    """Read-only 074 arrays with new molecule/scaffold split metadata."""
    def __init__(self, benchmark):
        self.benchmark = Path(benchmark)
        self.record = io.read_json(self.benchmark / 'benchmark.json')
        self.base = sd.Cache(self.record['cache'])
        self.mol = pd.read_parquet(self.benchmark / 'molecules.parquet')
        self.by_key = self.mol.set_index('key')
        self.groups = self.base.groups

    def spectra(self, ids):
        return self.base.spectra(ids)


def audit_labels(labels):
    """Validate replay labels and adapt already-published 087 benchmarks."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    required = {'molecule_id', 'answer_key', 'answer_smiles', 'role', 'novelty_proxy'}
    missing = required - set(labels)
    if missing:
        raise ValueError(f'Benchmark labels missing required audit fields: {sorted(missing)}')
    labels = labels.copy()
    if 'exact_mass' not in labels:
        # This is a truth-only source-membership diagnostic. The observed neutral_mass
        # is a retrieval input and must not substitute for the structure's exact mass.
        masses = []
        for row in labels.itertuples(index=False):
            mol = Chem.MolFromSmiles(str(row.answer_smiles))
            if mol is None:
                raise ValueError(f'Invalid benchmark answer structure: {row.molecule_id}')
            masses.append(ExactMolWt(mol))
        labels['exact_mass'] = masses
    labels['exact_mass'] = pd.to_numeric(labels.exact_mass, errors='coerce')
    if not (np.isfinite(labels.exact_mass) & labels.exact_mass.gt(0)).all():
        raise ValueError('Benchmark labels require finite positive exact_mass values')
    return labels


def benchmark(cfg, paths, out):
    """Freeze scaffold splits BEFORE predictions; no difficulty selection using report answers."""
    out = Path(out)
    cache = sd.Cache(locate(paths.WORK, cfg['cache']))
    pool = sd.Pool(locate(paths.WORK, cfg['pool']))
    train_path=locate(paths.WORK,cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    if not train_path.is_file():raise FileNotFoundError(f'Original training parquet is required: {train_path}')
    if not cache.info['full_input'] and cfg['tier'] != 'Good':
        raise ValueError('Full benchmark requires a completed full-input 074 cache')
    mol = cache.mol.copy()
    units = np.array(sorted(mol.scaffold.unique()))
    rng = np.random.default_rng(cfg['seed']); rng.shuffle(units)
    a, b = int(len(units) * cfg['train_fraction']), int(len(units) * cfg['calibration_end'])
    roles = {s: 'train' if i < a else 'calibration' if i < b else 'report' for i, s in enumerate(units)}
    mol['role'] = mol.scaffold.map(roles)
    heldout_keys=set()
    if cfg.get('holdout_instruments'):
        meta=pd.read_parquet(train_path,columns=['normalized_smiles','instrument_type'])
        selected_instruments=meta.instrument_type.astype(str).isin(cfg['holdout_instruments'])
        heldout_keys=set(meta.loc[selected_instruments,'normalized_smiles'].map(smiles_to_inchikey14))
        scaffolds=set(mol.loc[mol.key.isin(heldout_keys),'scaffold'])
        mol.loc[mol.scaffold.isin(scaffolds),'role']='report'
    io.write_frame(out / 'molecules.parquet', mol)
    queries = []
    for role in ('train', 'calibration', 'report'):
        keys = mol.loc[mol.role.eq(role), 'key'].to_numpy().copy(); rng.shuffle(keys)
        if role=='report' and heldout_keys:
            keys=np.array([k for k in keys if k in heldout_keys]+[k for k in keys if k not in heldout_keys])
        cap = cfg['queries_per_role'][role]
        for key in tqdm(keys[:cap] if cap else keys, desc=f'Freeze {role} molecules', miniters=5):
            sr = cache.groups[key]
            masses = pd.to_numeric(cache.spec.loc[sr, 'neutral_mass'], errors='coerce').dropna()
            mass = float(masses.median()) if len(masses) else np.nan
            window = pool.window(mass, cfg['candidate_ppm'])
            row = cache.by_key.loc[key]
            queries.append(dict(molecule_id=key, answer_key=key, answer_smiles=row.smiles,
                role=role, neutral_mass=mass, scaffold=row.scaffold, in_database=key in pool.at,
                in_window=key in pool.at and pool.at[key] in window,
                novelty_proxy='C2' if key in pool.at else 'C3', spectra=len(sr),
                source=';'.join(sorted(set(cache.spec.loc[sr, 'ingest_lib'].astype(str)))),
                exposure='new models: scaffold-disjoint; imported models: check training_scope'))
    q = audit_labels(pd.DataFrame(queries))
    if not {'train','calibration','report'} <= set(q.role):
        raise ValueError('Need nonempty training, calibration and report groups')
    io.write_frame(out / 'queries.parquet', q)
    target = out / 'baseline_input'; target.mkdir(exist_ok=True)
    import pyarrow.parquet as pq
    selected=set(q.molecule_id);parts=[];offset=0
    label_cols={'normalized_smiles','inchikey','inchikey14','molecular_formula','num_peaks','precursor_error_ppm','ingest_lib','adduct_orig'}
    for batch in tqdm(pq.ParquetFile(train_path).iter_batches(batch_size=cfg['batch_rows']),desc='Export original full spectra',miniters=5):
        f=batch.to_pandas();keys=f.normalized_smiles.map(smiles_to_inchikey14);keep=keys.isin(selected)
        sub=f.loc[keep].drop(columns=list(label_cols & set(f))).copy()
        sub['molecule_id']=keys[keep];sub['spectrum_id']=[f'p079_{offset+int(i)}' for i in f.index[keep]]
        parts.append(sub);offset+=len(f)
    spectra=pd.concat(parts,ignore_index=True)
    if set(spectra.molecule_id)!=selected:raise ValueError('Original spectra do not cover the frozen benchmark')
    io.write_frame(target / 'test.parquet', spectra)
    instruments=spectra.groupby('molecule_id',sort=True).instrument_type.agg(lambda s:';'.join(sorted(set(s.astype(str)))))
    q['instrument_group']=q.molecule_id.map(instruments)
    q['instrument_heldout']=q.molecule_id.isin(heldout_keys)
    io.write_frame(out/'queries.parquet',q)
    q[['molecule_id']].assign(smiles='CCO').to_csv(target/'sample_submission.csv',index=False)
    io.write_frame(target/'labels.parquet', q)
    # Cache truncation is explicit; no claim of replaying the original untruncated baseline.
    record = dict(cache=str(cache.folder.resolve()), pool=str(pool.folder.resolve()),
        split='scaffold',holdout_instruments=cfg.get('holdout_instruments',[]),roles=q.role.value_counts().to_dict(), full_input=cache.info['full_input'],
        query_measurements='baseline: original full spectra and metadata; neural: existing 074 numerical encoding',
        report_reuse='new development split of previously available training data, not fresh external validation',
        public_baseline_exposure='unknown; all comparisons diagnostic for that upstream model')
    io.write_json(out/'benchmark.json',record)
    return completed(out,'benchmark',paths,dict(verdict='BENCHMARK_FROZEN',**record))


def prebuilt_cohort(train, out, cfg):
    """Adapter consumed by 088; never select a second, easier cohort."""
    source = Path(cfg['prebuilt_input']); out = Path(out)
    q = audit_labels(pd.read_parquet(source/'labels.parquet'))
    spectra = pd.read_parquet(source/'test.parquet')
    missing = {'molecule_id', 'precursor_mz', 'adduct', 'ionization_mode'} - set(spectra)
    if missing:
        raise ValueError(f'Benchmark spectra missing required audit fields: {sorted(missing)}')
    if q.molecule_id.duplicated().any() or set(q.molecule_id) != set(spectra.molecule_id):
        raise ValueError('Frozen benchmark identity coverage differs')
    forbidden = {'answer_key','answer_smiles','inchikey14','normalized_smiles','scaffold','role'} & set(spectra)
    if forbidden: raise ValueError(f'Labels leaked into query measurements: {forbidden}')
    target = out/'input'; target.mkdir(parents=True,exist_ok=True)
    for name in ('test.parquet','sample_submission.csv'): shutil.copy2(source/name,target/name)
    # Remove benchmark identities from the local spectral reference. Public weights and
    # bundled libraries remain exposure-unknown; this does not erase upstream training.
    if not (target/'train.parquet').exists():
        import pyarrow.parquet as pq
        writer=None;removed=0;temporary=target/'reference.pending.parquet'
        try:
            for batch in tqdm(pq.ParquetFile(train).iter_batches(batch_size=cfg['batch_rows']),desc='Exclude benchmark reference identities',miniters=5):
                frame=batch.to_pandas();keys=frame.normalized_smiles.map(smiles_to_inchikey14)
                keep=~keys.isin(set(q.answer_key));removed+=int((~keep).sum())
                filtered=batch.filter(__import__('pyarrow').array(keep.to_numpy()))
                if writer is None:writer=pq.ParquetWriter(temporary,filtered.schema)
                writer.write_table(__import__('pyarrow').Table.from_batches([filtered]))
        finally:
            if writer is not None:writer.close()
        temporary.replace(target/'train.parquet')
        io.write_json(out/'reference_exclusion.json',dict(removed_rows=removed,excluded_keys=q.answer_key.tolist(),
            limitation='Only COMP/train.parquet references excluded; pretrained weights/bundled libraries remain exposure-unknown'))
    io.write_frame(out/'labels.parquet',q); io.write_frame(out/'queries.parquet',spectra)
    io.write_json(out/'cohort.json',dict(config=cfg,molecules=len(q),spectra=len(spectra),exposure='upstream unknown'))
    return target


def union_rows(molecule_id, neutral_mass, shortlist, pool, ppm):
    """One molecule's union: its baseline shortlist in order, then the pool's mass window."""
    candidates = [(s,'baseline',i+1) for i,s in enumerate(shortlist)]
    candidates += [(pool.frame.smiles.iloc[i],'mass',0) for i in pool.window(neutral_mass,ppm)]
    seen = {}
    for smi, source, rank in candidates:
        key = smiles_to_inchikey14(smi)
        if not key: continue
        if key not in seen:
            k,s,m,f,_,fp = sd.chemistry(smi)
            # The metric key is authoritative, including on a second canonicalization pass.
            seen[key] = dict(molecule_id=molecule_id,candidate_key=key,smiles=smi,
                mass=m,formula=f,baseline_rank=0,mass_source=0)
        if source=='baseline' and not seen[key]['baseline_rank']:seen[key]['baseline_rank']=rank
        if source=='mass':seen[key]['mass_source']=1
    return list(seen.values())


def candidate_union(queries, pool, baseline, cfg):
    """No answers consumed: union mass retrieval and each baseline shortlist."""
    rows = []; lookup = {str(r.molecule_id): str(r.smiles).split(';') for r in baseline.itertuples()}
    if set(lookup) != set(queries.molecule_id): raise ValueError('Baseline cohort is incomplete or stale')
    for q in tqdm(queries[['molecule_id','neutral_mass']].itertuples(index=False),total=len(queries),desc='Union candidates',miniters=5):
        rows.extend(union_rows(q.molecule_id, q.neutral_mass, lookup[q.molecule_id], pool, cfg['candidate_ppm']))
    return pd.DataFrame(rows)


NEURAL_FILES = ('neural_candidate_features.parquet', 'outsider_neural_features.parquet')


def neural_features(features, roots):
    """Merge the baseline pipeline's own neural exports onto union rows (exp_089's merge, unchanged).

    Each file is taken from the first root that holds it; a missing file, or one without SMILES,
    adds no columns. Columns are prefixed with the file stem, e.g.
    ``neural_candidate_features_neural_score``."""
    for name in NEURAL_FILES:
        path = next((Path(r) / name for r in roots if (Path(r) / name).exists()), None)
        if path is None:
            continue
        f = pd.read_parquet(path)
        if 'smiles' not in f:
            continue
        f['candidate_key'] = f.smiles.map(smiles_to_inchikey14)
        cols = [c for c in f if c.startswith('neural_') and pd.api.types.is_numeric_dtype(f[c])]
        f = f[['molecule_id', 'candidate_key'] + cols].drop_duplicates(['molecule_id', 'candidate_key'])
        f = f.rename(columns={c: name.split('.')[0] + '_' + c for c in cols})
        features = features.merge(f, on=['molecule_id', 'candidate_key'], how='left', validate='one_to_one')
    return features


def audit_table(table, queries, name):
    if table.duplicated(['molecule_id','candidate_key']).any():raise ValueError(f'{name}: duplicate candidates')
    if set(table.molecule_id)-set(queries.molecule_id):raise ValueError(f'{name}: foreign molecules')
    if len(table) and not np.isfinite(table.score).all():raise ValueError(f'{name}: nonfinite scores')


def exposure(scope, queries):
    train=set(scope.get('training_keys',[]))
    if not train or scope.get('production_refit'):return 'unknown_or_production'
    return 'overlap' if train & set(queries.loc[queries.role.ne('train'),'answer_key']) else 'identity_disjoint'
