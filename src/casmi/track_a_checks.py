"""Track A CPU checks, exp_108–111 (Author: J).

108 pool key hygiene: would LargestFragmentChooser + Uncharger change pool or label keys?
109 m/z offset: precursor and fragment residuals against true-formula assignments, by library,
    ionization mode and instrument (host thread 743395 reports positive mode ~0.5 mDa high).
110 isotope satellites: are +1.003355 Da satellites present, and at the expected 1.07% x nC ratio?
111 off-database count: NPAtlas structures in neither our pool nor PubChem (first-block match to
    PubChem is approximate because PubChem keys are not tautomer-canonical).
None of these trains a model or changes a submission.
"""
from __future__ import annotations
from pathlib import Path
import gzip
import urllib.request
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io, formula_model as fm

PROTON = 1.007276
SODIUM = 22.989218
ISOTOPE = 1.003355
CHARGED = ('.', '+', '-]')


def require_path(base, value, key, pattern='*'):
    """Check a configured input in the first seconds, naming what is actually there.

    These checks are cheap; the sampling loops below are not. A wrong pool/cache/parquet path
    must not surface at the end of a long run.
    """
    path = Path(value) if Path(value).is_absolute() else Path(base) / value
    if not path.exists():
        parent = path.parent
        nearby = sorted(p.name for p in parent.glob(pattern)) if parent.is_dir() else []
        detail = f'{parent} holds: {nearby}' if nearby else f'nothing matching {pattern} in {parent}'
        raise FileNotFoundError(f'CONFIG["{key}"]={value!r} does not exist at {path} ({detail}). '
                                f'Set CONFIG["{key}"] to the exact path on Drive.')
    return path


def train_parquet(cfg, paths):
    """The labelled training parquet, checked before any sampling."""
    if cfg.get('train_path'):
        return require_path(paths.WORK, cfg['train_path'], 'train_path', '*.parquet')
    path = Path(paths.TRAIN_PARQUET)
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing. Set CONFIG["train_path"] to the training '
                                'parquet on Drive.')
    return path


def clean_key(smiles):
    """Metric key after keeping the largest fragment and neutralising charges."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
    mol = rdMolStandardize.Uncharger().uncharge(mol)
    try:
        return sd.chemistry(Chem.MolToSmiles(mol))[0]
    except ValueError:
        return None


def pool_hygiene(cfg, paths, out):
    from tqdm.auto import tqdm
    from .class3_bench import locate, completed
    pool_path = require_path(paths.WORK, cfg['pool'], 'pool')
    cache_path = require_path(paths.WORK, cfg['cache'], 'cache')
    label_path = train_parquet(cfg, paths)
    pool = sd.Pool(pool_path); cache = sd.Cache(cache_path)
    frame = pool.frame; suspect = frame[frame.smiles.map(lambda s: any(c in s for c in CHARGED))]
    rows = [dict(key=k, smiles=s, source=src, clean_key=clean_key(s)) for k, s, src in
        tqdm(zip(suspect.key, suspect.smiles, suspect.source), total=len(suspect), desc='Pool salts/charges', miniters=50, maxinterval=20)]
    changed = pd.DataFrame(rows, columns=['key', 'smiles', 'source', 'clean_key'])
    changed = changed[changed.clean_key.notna() & changed.clean_key.ne(changed.key)]
    io.write_frame(out / 'pool_changed_keys.parquet', changed)
    train = pd.read_parquet(label_path, columns=['normalized_smiles']).drop_duplicates()
    labels = train[train.normalized_smiles.map(lambda s: any(c in str(s) for c in CHARGED))]
    label_rows = [dict(smiles=s, clean_key=clean_key(s)) for s in tqdm(labels.normalized_smiles, desc='Label salts/charges', miniters=50, maxinterval=20)]
    label_rows = pd.DataFrame(label_rows, columns=['smiles', 'clean_key'])
    label_rows['key'] = label_rows.smiles.map(lambda s: sd.chemistry(s)[0] if _parses(s) else None)
    io.write_frame(out / 'label_charged_keys.parquet', label_rows)
    pool_keys = set(pool.keys); cache_keys = set(cache.mol.key)
    newly = set(changed.clean_key) & cache_keys - pool_keys
    metrics = dict(verdict='MEASURED', pool_rows=len(frame), pool_rows_with_salt_or_charge=len(suspect),
        pool_keys_changed_by_cleanup=len(changed), changed_by_source=changed.source.value_counts().to_dict(),
        newly_matched_train_keys=len(newly), labels_with_salt_or_charge=len(labels),
        labels_with_dot=int(train.normalized_smiles.str.contains('.', regex=False).sum()),
        label_keys_changed_by_cleanup=int((label_rows.clean_key.notna() & label_rows.clean_key.ne(label_rows.key)).sum()),
        note='Metric keys answers by the hidden SMILES as given; cleanup helps only if the hidden labels are salt-free too.')
    return completed(out, 'pool_hygiene', paths, metrics)


def _parses(s):
    try:
        sd.chemistry(s); return True
    except ValueError:
        return False


def sample_rows(train_path, cfg, columns):
    """Seeded per-library sample of raw training spectra, read batch by batch."""
    import pyarrow.parquet as pq
    libs = pd.read_parquet(train_path, columns=['ingest_lib']).ingest_lib.astype(str).to_numpy()
    rng = np.random.default_rng(cfg['seed']); picked = []
    for lib in sorted(set(libs)):
        ids = np.flatnonzero(libs == lib); rng.shuffle(ids); picked.extend(ids[:cfg['spectra_per_library']].tolist())
    picked = np.array(sorted(picked)); parts = []; offset = 0
    for batch in pq.ParquetFile(train_path).iter_batches(batch_size=65536, columns=columns):
        n = batch.num_rows; local = picked[(picked >= offset) & (picked < offset + n)] - offset
        if len(local):
            parts.append(batch.take(local).to_pandas())
        offset += n
    return pd.concat(parts, ignore_index=True)


def subformula_masses(counts, cap):
    counts = np.asarray(counts, int)
    if int(np.prod(counts + 1)) > cap:
        return None
    grids = np.meshgrid(*[np.arange(c + 1) for c in counts], indexing='ij')
    vecs = np.stack([g.ravel() for g in grids], 1)
    return vecs, vecs @ fm.MASS


def residuals(row, cfg):
    counts = fm.parse_formula(str(row.molecular_formula)); adduct = str(row.adduct)
    if counts is None or adduct not in sd.ADDUCTS:
        return None
    shift = sd.SHIFTS[sd.ADDUCTS.index(adduct)]; charge = 2 if adduct == '[M+2H]2+' else 1
    precursor_theory = (float(counts @ fm.MASS) + shift) / charge
    out = dict(precursor_mDa=(float(row.precursor_mz) - precursor_theory) * 1000)
    sub = subformula_masses(counts, cfg['max_subformulae'])
    mz = np.asarray(row.ms2_mzs, float); it = np.asarray(row.ms2_normalized_intensities, float)
    if sub is None or not len(mz) or adduct not in ('[M+H]+', '[M-H]-'):
        return out
    vecs, masses = sub; ions = masses + (PROTON if adduct == '[M+H]+' else -PROTON)
    order = np.argsort(ions); ions = ions[order]; vecs = vecs[order]
    j = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1)
    near = np.where(np.abs(ions[j - 1] - mz) < np.abs(ions[j] - mz), j - 1, j)
    err = mz - ions[near]; ok = np.abs(err) / mz * 1e6 <= cfg['match_ppm']
    out.update(fragment_mDa=float(np.median(err[ok]) * 1000) if ok.any() else None, fragments_matched=int(ok.sum()))
    # Isotope satellites of strong assigned peaks: observed ratio vs ~1.07% per carbon.
    strong = ok & (it >= cfg['isotope_min_intensity'])
    ratios = []
    for k in np.flatnonzero(strong):
        hit = np.flatnonzero(np.abs(mz - (mz[k] + ISOTOPE)) <= cfg['isotope_tol_da'])
        n_c = int(vecs[near[k], 0])
        if n_c:
            ratios.append((float(it[hit].max() / it[k]) if len(hit) else 0.) / (0.0107 * n_c))
    if ratios:
        out.update(strong_peaks=len(ratios), satellite_rate=float(np.mean(np.array(ratios) > 0)),
            satellite_ratio_vs_expected=float(np.median([r for r in ratios if r > 0])) if any(r > 0 for r in ratios) else None)
    return out


def summarize(table, keys):
    out = []
    for k, g in table.groupby(keys, sort=True):
        out.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), n=len(g),
            precursor_mDa_median=float(g.precursor_mDa.median()),
            fragment_mDa_median=float(g.fragment_mDa.median()) if g.fragment_mDa.notna().any() else None,
            satellite_rate=float(g.satellite_rate.mean()) if 'satellite_rate' in g and g.satellite_rate.notna().any() else None,
            satellite_ratio_vs_expected=float(g.satellite_ratio_vs_expected.median()) if 'satellite_ratio_vs_expected' in g and g.satellite_ratio_vs_expected.notna().any() else None))
    return out


def spectra_checks(cfg, paths, out, stage):
    """Shared by 109 (offset) and 110 (isotopes): one labelled sample, two readings."""
    from tqdm.auto import tqdm
    from .class3_bench import locate, completed
    train_path = train_parquet(cfg, paths)
    if stage == 'isotopes' and not Path(paths.TEST_PARQUET).exists():
        # 110 reads the unlabelled test parquet only after the full training sample.
        raise FileNotFoundError(f'{paths.TEST_PARQUET} is missing; 110 needs the competition test parquet')
    frame = sample_rows(train_path, cfg, ['ingest_lib', 'ionization_mode', 'instrument_type', 'adduct', 'precursor_mz', 'molecular_formula', 'ms2_mzs', 'ms2_normalized_intensities'])
    rows = []
    for r in tqdm(frame.itertuples(index=False), total=len(frame), desc=f'{stage}: residuals and satellites', miniters=50, maxinterval=20):
        res = residuals(r, cfg)
        if res:
            rows.append(dict(ingest_lib=r.ingest_lib, ionization_mode=r.ionization_mode, instrument_type=r.instrument_type, adduct=r.adduct, **res))
    table = pd.DataFrame(rows); io.write_frame(out / 'residuals.parquet', table)
    pos = table[table.adduct.eq('[M+H]+')]; neg = table[table.adduct.eq('[M-H]-')]
    metrics = dict(verdict='MEASURED', spectra=len(table), by_library_mode=summarize(table, ['ingest_lib', 'ionization_mode']),
        by_instrument=summarize(table, ['instrument_type', 'ionization_mode']),
        positive_minus_negative_fragment_mDa=float(pos.fragment_mDa.median() - neg.fragment_mDa.median()) if len(pos) and len(neg) else None,
        electron_mass_mDa=0.5486)
    if stage == 'isotopes':
        test = pd.read_parquet(paths.TEST_PARQUET, columns=['instrument_type', 'ms2_mzs', 'ms2_normalized_intensities'])
        rates = []
        for r in tqdm(test.itertuples(index=False), total=len(test), desc='Test satellites (label-free)', miniters=50, maxinterval=20):
            mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float); strong = np.flatnonzero(it >= cfg['isotope_min_intensity'])
            if len(strong):
                hits = [np.any(np.abs(mz - (mz[k] + ISOTOPE)) <= cfg['isotope_tol_da']) for k in strong]
                rates.append(dict(instrument_type=r.instrument_type, satellite_rate=float(np.mean(hits))))
        t = pd.DataFrame(rates)
        metrics['test_satellite_rate_by_instrument'] = t.groupby('instrument_type').satellite_rate.agg(['mean', 'size']).reset_index().to_dict('records') if len(t) else []
    return completed(out, stage, paths, metrics)


def mz_offset(cfg, paths, out):
    return spectra_checks(cfg, paths, out, 'mz_offset')


def isotopes(cfg, paths, out):
    return spectra_checks(cfg, paths, out, 'isotopes')


def _fetch(url, target):
    target = Path(target)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r, open(target.with_suffix('.part'), 'wb') as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
        target.with_suffix('.part').rename(target)
    return target


def off_database(cfg, paths, out):
    from tqdm.auto import tqdm
    from .class3_bench import locate, completed
    pool = sd.Pool(require_path(paths.WORK, cfg['pool'], 'pool')); pool_keys = set(pool.keys)
    coconut = set(pool.frame.key[pool.frame.source.eq('external')])
    np_file = _fetch(cfg['npatlas_url'], locate(paths.WORK, cfg['download_dir']) / Path(cfg['npatlas_url']).name)
    table = pd.read_csv(np_file, sep='\t', dtype=str)
    smiles_col = next(c for c in table.columns if 'smiles' in c.lower()); key_col = next(c for c in table.columns if 'inchikey' in c.lower())
    rows = []
    for s, raw in tqdm(zip(table[smiles_col], table[key_col]), total=len(table), desc='NPAtlas metric keys', miniters=200, maxinterval=20):
        try:
            rows.append(dict(key=sd.chemistry(s)[0], raw=str(raw)[:14]))
        except (ValueError, TypeError):
            continue
    np_keys = pd.DataFrame(rows).drop_duplicates('key')
    np_keys['in_pool'] = np_keys.key.isin(pool_keys); np_keys['in_coconut'] = np_keys.key.isin(coconut)
    wanted = set(np_keys.raw) | set(np_keys.key); found = set()
    if cfg['pubchem_check']:
        with urllib.request.urlopen(cfg['pubchem_url']) as r, gzip.open(r, 'rt') as lines:
            for n, line in enumerate(tqdm(lines, desc='Stream PubChem CID-InChIKey', miniters=1_000_000, maxinterval=20)):
                block = line.rstrip('\n').rsplit('\t', 1)[-1][:14]
                if block in wanted:
                    found.add(block)
    np_keys['in_pubchem_first_block'] = np_keys.raw.isin(found) | np_keys.key.isin(found)
    io.write_frame(out / 'npatlas_membership.parquet', np_keys)
    neither = np_keys[~np_keys.in_pool & ~np_keys.in_pubchem_first_block]
    metrics = dict(verdict='MEASURED', npatlas_structures=len(np_keys), in_pool=int(np_keys.in_pool.sum()),
        in_coconut=int(np_keys.in_coconut.sum()), not_in_pool=int((~np_keys.in_pool).sum()),
        in_pubchem_first_block=int(np_keys.in_pubchem_first_block.sum()) if cfg['pubchem_check'] else None,
        in_neither=len(neither) if cfg['pubchem_check'] else None,
        note='PubChem first blocks are not tautomer-canonical, so in_neither is an upper bound.')
    return completed(out, 'off_database', paths, metrics)
