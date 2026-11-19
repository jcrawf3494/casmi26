"""exp_124: are the test-like libraries' structures in vendor catalogues and not in our pool? (Author: J)

The question behind the plan's "find the structures" bet. If the Enveda libraries are purchased
standards, and the hidden class 3 is standards that were never deposited publicly, then a
compound-vendor catalogue should hold structures our pool (train ∪ COCONUT) does not.

Measured here, all by the competition metric key (tautomer-canonical InChIKey14):

1. Pool coverage per cohort (`enveda-np-examples`, `enveda-180`): in another
   train library, in COCONUT, in either; and, for structures absent from the pool, whether their
   molecular formula is present (an isomer problem) or not (a new composition).
2. For every vendor file J places on Drive (nothing is downloaded here): its size, the share of it
   that is already in the pool (its novelty), and how many cohort structures it holds, above all
   the pool-ABSENT structures of `enveda-180`, which is the mechanism test.

Reading vendor files locally for a count redistributes nothing. Whether catalogue structures may
enter a Kaggle Dataset is a separate host question.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import sprint_io as io
from .metric import smiles_to_inchikey14

REVISION = 1
SMILES_COLUMNS = ('smiles', 'SMILES', 'Smiles', 'canonical_smiles', 'isomeric_smiles', 'CanonicalSMILES')


def wilson(hits, n):
    """95% Wilson interval for hits out of n; None when n is 0."""
    if not n:
        return None
    z, p = 1.959963984540054, hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def formula_of(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def _sdf_smiles(path):
    from rdkit import Chem
    handle = gzip.open(path, 'rb') if str(path).endswith('.gz') else open(path, 'rb')
    with handle:
        for mol in Chem.ForwardSDMolSupplier(handle, sanitize=True):
            if mol is not None:
                yield Chem.MolToSmiles(mol)


def read_structures(path):
    """SMILES from an .sdf(.gz), .csv/.tsv (a SMILES column) or .smi file."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith(('.sdf', '.sdf.gz', '.mol2')):
        return list(_sdf_smiles(path))
    if name.endswith(('.csv', '.tsv', '.txt')) and not name.endswith('.smi'):
        frame = pd.read_csv(path, sep='\t' if name.endswith('.tsv') else ',', dtype=str)
        column = next((c for c in SMILES_COLUMNS if c in frame), None)
        if column is None:
            raise ValueError(f'{path.name}: no SMILES column among {SMILES_COLUMNS}; columns {list(frame)[:12]}')
        return frame[column].dropna().tolist()
    if name.endswith('.smi'):
        return [line.split()[0] for line in path.read_text(encoding='utf-8', errors='replace').splitlines() if line.strip()]
    raise ValueError(f'{path.name}: unsupported vendor file type (use .sdf, .sdf.gz, .csv, .tsv or .smi)')


def key_structures(smiles, label):
    keys = [smiles_to_inchikey14(s) for s in tqdm(smiles, desc=f'Key {label}', miniters=5, mininterval=5)]
    parsed = [k for k in keys if k]
    return set(parsed), dict(rows=len(smiles), parsed=len(parsed), unique_keys=len(set(parsed)))


def cohort_table(train, coconut_keys, coconut_formulas, cohorts):
    """One row per cohort structure with its pool membership."""
    structures = train[['ingest_lib', 'canonical_key', 'normalized_smiles']].dropna().drop_duplicates(['ingest_lib', 'canonical_key'])
    by_key = structures.groupby('canonical_key', sort=True).ingest_lib.agg(lambda s: set(s))
    rows = []
    for lib in cohorts:
        sub = structures[structures.ingest_lib.eq(lib)].drop_duplicates('canonical_key')
        for r in sub.itertuples(index=False):
            # "Another library" means a non-cohort train library: an np-examples structure that
            # is also in enveda-180 is not counted as covered by that.
            in_other = bool(by_key[r.canonical_key] - set(cohorts))
            in_coconut = r.canonical_key in coconut_keys
            rows.append(dict(cohort=lib, canonical_key=r.canonical_key, smiles=r.normalized_smiles,
                             in_other_library=in_other, in_coconut=in_coconut, in_pool=in_other or in_coconut))
    frame = pd.DataFrame(rows)
    absent = ~frame.in_pool
    frame['formula'] = None
    frame.loc[absent, 'formula'] = [formula_of(s) for s in tqdm(frame.loc[absent, 'smiles'], desc='Formulas of pool-absent structures', miniters=5)]
    frame['formula_in_coconut'] = frame.formula.isin(coconut_formulas) & absent
    return frame


def summarise(frame):
    out = {}
    for lib, g in frame.groupby('cohort', sort=True):
        n = len(g); absent = g[~g.in_pool]
        out[lib] = dict(structures=n, in_other_library=int(g.in_other_library.sum()), in_coconut=int(g.in_coconut.sum()),
                        in_pool=int(g.in_pool.sum()), pool_share=float(g.in_pool.mean()) if n else None,
                        pool_share_ci95=wilson(int(g.in_pool.sum()), n), pool_absent=int(len(absent)),
                        absent_with_formula_in_coconut=int(absent.formula_in_coconut.sum()))
    return out


def vendor_overlap(frame, vendor_keys, pool_keys, cohorts):
    """Per cohort: structures in the vendor set, overall and among pool-absent ones."""
    result = dict(vendor_structures=len(vendor_keys), vendor_in_pool=len(vendor_keys & pool_keys),
                  vendor_novel=len(vendor_keys - pool_keys),
                  vendor_novel_share=float(len(vendor_keys - pool_keys) / len(vendor_keys)) if vendor_keys else None)
    for lib in cohorts:
        g = frame[frame.cohort.eq(lib)]; absent = g[~g.in_pool]
        hit = g.canonical_key.isin(vendor_keys); hit_absent = absent.canonical_key.isin(vendor_keys)
        result[lib] = dict(structures=len(g), in_vendor=int(hit.sum()), in_vendor_share=float(hit.mean()) if len(g) else None,
                           in_vendor_ci95=wilson(int(hit.sum()), len(g)), pool_absent=len(absent),
                           pool_absent_in_vendor=int(hit_absent.sum()),
                           pool_absent_in_vendor_share=float(hit_absent.mean()) if len(absent) else None,
                           pool_absent_in_vendor_ci95=wilson(int(hit_absent.sum()), len(absent)))
    return result


def decide(overlap, cfg):
    """Pre-registered on the mechanism cohort's pool-absent structures (union of vendor files).

    CATALOGUE_LEAD when the Wilson lower bound clears `lead_bar`; NO_LEAD when the upper bound is
    below it; INCONCLUSIVE otherwise or with fewer than `min_absent` absent structures. Without any
    vendor file the run reports pool coverage only (POOL_COVERAGE_ONLY).
    """
    if overlap is None:
        return 'POOL_COVERAGE_ONLY'
    row = overlap[cfg['mechanism_cohort']]
    ci = row['pool_absent_in_vendor_ci95']
    if ci is None or row['pool_absent'] < cfg['min_absent']:
        return 'INCONCLUSIVE'
    if ci[0] >= cfg['lead_bar']:
        return 'CATALOGUE_LEAD'
    if ci[1] < cfg['lead_bar']:
        return 'NO_LEAD'
    return 'INCONCLUSIVE'


def run(cfg, paths, out):
    from . import external_pool as xp
    out = Path(out)
    key_path = Path(paths.CKPTS) / 'exp_004' / 'canonical_keys.parquet'
    coconut_path = Path(paths.CANDIDATES) / cfg['coconut_dataset'] / 'coconut_pool.parquet'
    vendor_files = {name: Path(paths.WORK) / rel for name, rel in (cfg.get('vendor_files') or {}).items()}
    missing = [str(p) for p in [key_path, coconut_path, paths.TRAIN_PARQUET, *vendor_files.values()] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f'missing inputs: {missing}')
    train = xp.load_train_keys(paths.TRAIN_PARQUET, key_path)
    libraries = sorted(train.ingest_lib.unique())
    absent_cohorts = [c for c in cfg['cohorts'] if c not in libraries]
    if absent_cohorts:
        raise ValueError(f'cohorts {absent_cohorts} not in train ingest_lib; libraries are {libraries}')
    coconut, _ = xp.load_pool(coconut_path)
    coconut_keys = set(coconut.canonical_key); coconut_formulas = set(coconut.formula.dropna())
    frame = cohort_table(train, coconut_keys, coconut_formulas, list(cfg['cohorts']))
    io.write_frame(out / 'exp124_cohort_structures.parquet', frame.drop(columns=['smiles']))
    pool_keys = coconut_keys | set(train.canonical_key)
    coverage = summarise(frame)
    vendors, union = {}, set()
    for name, path in vendor_files.items():
        keys, parse = key_structures(read_structures(path), name)
        union |= keys
        vendors[name] = dict(file=str(path), parse=parse, **vendor_overlap(frame, keys, pool_keys, list(cfg['cohorts'])))
    overlap = vendor_overlap(frame, union, pool_keys, list(cfg['cohorts'])) if vendor_files else None
    verdict = decide(overlap, cfg)
    metrics = dict(verdict=verdict, coverage=coverage, vendors=vendors, vendor_union=overlap,
                   lead_bar=cfg['lead_bar'], mechanism_cohort=cfg['mechanism_cohort'],
                   validation='Structure counts by metric key; no ranking, no MRR, nothing downloaded.')
    io.write_json(out / 'exp124_coverage.json', metrics)
    print('POOL COVERAGE (by metric key):')
    print(pd.DataFrame(coverage).T[['structures', 'in_other_library', 'in_coconut', 'in_pool', 'pool_share',
                                    'pool_absent', 'absent_with_formula_in_coconut']].to_string())
    for name, v in vendors.items():
        m = v[cfg['mechanism_cohort']]
        print(f"VENDOR {name}: {v['vendor_structures']} structures, {v['vendor_novel']} not in pool; "
              f"{cfg['mechanism_cohort']} pool-absent found {m['pool_absent_in_vendor']}/{m['pool_absent']}")
    print('VERDICT:', verdict)
    return metrics
