"""External candidate pool (path B, J 2026-10-18) and the external-data switch both paths obey.

J lifted the external-data hold as a SECOND path: one path stays on competition data only and
is pushed as far as it goes, the other may use external assets. The two only stay comparable if
a path-A result can be shown to be asset-free, so every notebook from 2026-10-18 on carries
`CONFIG['external_data']` and calls `check_external_policy` before it reads anything:

- `external_data=False` (path A): any external asset named in CONFIG, or an attached Kaggle
  Dataset that carries external data or is not ours, stops the run. Our own unread `casmi26-*`
  Datasets are listed under `ignored` instead.
- `external_data=True` (path B): every asset named must be in `REGISTERED_ASSETS`, which mirrors
  the PROJECT_STATE §7 licensing register (rules §5.7: the register entry exists BEFORE use).

The pool itself is keyed exactly as the metric keys a prediction (`metric.smiles_to_inchikey14`:
strip stereo, tautomer-canonicalize, InChIKey14). exp_005 v1 deferred that step and deduped on
the source's own InChIKey, which cannot be compared with exp_004's canonical train keys, so
neither coverage nor answer-in-pool could be measured against it.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiment_validation as ev, ownweights as ow
from .fp_ranker import mass_window_sorted

# Mirrors PROJECT_STATE §7. Adding a name here without the register row breaks rules §5.7.
REGISTERED_ASSETS = {
    'qwen3_06b': 'Official Qwen/Qwen3-0.6B, Apache-2.0 model card and LICENSE verified 2026-11-11. '
                 'Pretraining corpus undisclosed; J cleared it as a NIST-free base on 2026-11-16 (working assumption, not a host ruling). '
                 'Staged by exp093 run 20261117-0402 with documented provenance evidence; see PROJECT_STATE §7.',
    'public_baseline': 'Scoped reuse authorized by J 2026-11-08 and extended to diagnostics 081–086 on 2026-11-09; public Gold Apex lineage. '
                       'Exact asset versions, licences and no-NIST gradient evidence must pass '
                       'sprint_io.require_assets before loading (PROJECT_STATE 2026-11-08).',
    'coconut': 'COCONUT, CC0 / CC BY 4.0, host-cleared by name (743234); register row 2026-10-17',
    'pubchem': 'PubChem, public domain (NLM), host-cleared by name (745072); register row in §7',
    'massspecgym': 'MassSpecGym, MIT (code; HF dataset card read 2026-10-11), host-cleared by '
                   'name (742991); aggregate licence governs per §5.3; register row 2026-10-11',
    'frigid': 'FRIGID (coleygroup/FRIGID) code Apache-2.0 at commit 5adba44b; DLM decoder checkpoint Apache-2.0 (Zenodo 23543494); '
              'data/exclude_inchikeys.csv used only for an evaluation group. Register row 2026-11-12. Used under J\'s 2026-11-12 '
              'working assumption that FRIGID is cleared; NIST gradient provenance of the decoder pretraining set and host ruling open.',
    'mist_encoders': 'MIST encoder checkpoints (coleygroup/MIST), MIT (Zenodo 23303289); mist_msg_aug.ckpt only. Register row '
                     '2026-11-12. Same working assumption as frigid; MassSpecGym-based training, augmentation provenance open.',
    'mist_msg_real_only': 'Official mist_msg_noaug.ckpt from Zenodo 23303289 (MIT), trained on measured MassSpecGym only. '
                          'Public recipe in coleygroup/MIST; register row 2026-12-04.',
    'ms_gpt_50m': 'VIKI623/MS-GPT 50M from-scratch MassSpecGym decoder and its paired tokenizer only. '
                   'Exact checkpoint eligibility must be recorded in the offline package before loading; register row 2026-12-04.',
    'npatlas': 'The Natural Products Atlas structure download, count-only diagnostic in exp_111 (no training, nothing redistributed). '
               'Register row 2026-11-12; licence to confirm on npatlas.org before the run (recorded as CC BY 4.0, unverified).',
    'lotus': 'LOTUS frozen metadata (Zenodo record 19360665, file 260413_frozen_metadata.csv.gz), CC BY 4.0: structure to organism '
             'family / genus pairs for the exp_145 taxonomy prior; redistributed as a derived key -> family/genus table in '
             'casmi26-taxonomy-v1 with attribution. No spectra, no NIST content. Register row 2026-11-24.',
    'dreams_ssl': 'DreaMS ssl_model.ckpt ONLY (Zenodo 10997887, CC BY 4.0; code MIT), NIST-free '
                  'gradient path, host-cleared by name (744556); register row 2026-10-17. '
                  'embedding_model.ckpt is DO NOT USE',
}
# Kaggle Datasets that carry only competition data or our own artifacts (path A may attach them).
COMPETITION_ONLY_DATASETS = ('enveda-casmi26-molecule-id-mass-spectra', 'casmi26-wheels',
                             'casmi26-exp004-keys', 'casmi26-matchms-wheels')
# Our own Datasets that DO carry external data. Path A refuses these even when the run would not
# read them; any other `casmi26-*` input is ours, unread, and only noted (J 2026-10-19).
EXTERNAL_OWN_DATASETS = ('casmi26-coconut-pool', 'casmi26-ranker-b', 'casmi26-pubchem-np', 'casmi26-taxonomy-v1')


def check_external_policy(cfg, attached=None):
    """Raise unless the run's external assets agree with `cfg['external_data']`.

    `cfg['external_assets']` lists the external assets this notebook reads. `attached` is the
    list of Kaggle input directory names (see `kaggle_attached`); None off Kaggle.
    Returns a small record for results.md.
    """
    if 'external_data' not in cfg:
        raise ValueError("CONFIG must set 'external_data' (rules §0.8): False for the "
                         'competition-only path, True for the external path')
    flag = bool(cfg['external_data'])
    assets = [str(a).lower() for a in cfg.get('external_assets', [])]
    if not flag and assets:
        raise ValueError(f'external_data=False but CONFIG names external assets {assets}; a '
                         'competition-only result must not touch them')
    unregistered = [a for a in assets if a not in REGISTERED_ASSETS]
    if unregistered:
        raise ValueError(f'unregistered external assets {unregistered}: log them in '
                         'PROJECT_STATE §7 and REGISTERED_ASSETS first (rules §5.7)')
    foreign, ignored = [], []
    if attached is not None and not flag:
        allowed = {d.lower() for d in COMPETITION_ONLY_DATASETS} | {
            d.lower() for d in cfg.get('own_datasets', [])}
        # The competition's own mount slug is not fixed across Kaggle layouts (docs/ENV.md).
        rest = sorted(d for d in attached if d.lower() not in allowed
                      and not re.match(r'enveda.*casmi', d.lower()))
        # Our own casmi26-* Datasets the run does not read (e.g. casmi26-repo) are harmless;
        # external-data ones and anything not ours (rules §0.7) still stop the run.
        ignored = [d for d in rest if d.lower().startswith('casmi26-')
                   and d.lower() not in EXTERNAL_OWN_DATASETS]
        foreign = [d for d in rest if d not in ignored]
        if foreign:
            raise ValueError(f'external_data=False but these Kaggle inputs are attached: {foreign}. '
                             'Detach them: path A may not attach external-data or non-casmi26 '
                             "Datasets, and our own competition-only ones go in CONFIG['own_datasets']")
    return dict(external_data=flag, external_assets=assets,
                registered={a: REGISTERED_ASSETS[a] for a in assets},
                attached=sorted(attached) if attached is not None else None,
                ignored=ignored)


def kaggle_attached(root='/kaggle/input'):
    """Slugs of the Kaggle inputs attached to this session (empty off Kaggle).

    Kaggle mounts inputs either flat (`/kaggle/input/<slug>`) or grouped
    (`/kaggle/input/datasets/<owner>/<slug>`, `/kaggle/input/competitions/<slug>`), so the
    grouping directories are descended rather than reported as inputs.
    """
    root = Path(root)
    if not root.exists():
        return []
    found = []
    for top in sorted(p for p in root.iterdir() if p.is_dir()):
        if top.name in ('datasets', 'models', 'notebooks'):
            found += [leaf.name for owner in sorted(top.iterdir()) if owner.is_dir()
                      for leaf in sorted(owner.iterdir()) if leaf.is_dir()]
        elif top.name == 'competitions':
            found += [leaf.name for leaf in sorted(top.iterdir()) if leaf.is_dir()]
        else:
            found.append(top.name)
    return sorted(set(found))


def key_fingerprint():
    """Same fingerprint exp_004 v3 writes, so pool keys are provably the train keys' function."""
    import rdkit
    from .metric import smiles_to_inchikey14
    raw = inspect.getsource(smiles_to_inchikey14) + '\0' + rdkit.__version__
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def discover_url(page_html, pattern):
    """Newest download link on a page matching `pattern` (COCONUT's file names carry MM-YYYY)."""
    found = sorted(set(re.findall(pattern, page_html)))
    if not found:
        return None

    def stamp(url):
        m = re.search(r'(\d{2})-(\d{4})', url)
        return (int(m.group(2)), int(m.group(1))) if m else (0, 0)
    return max(found, key=stamp)


def resolve_columns(columns, wanted):
    """Map roles to real column names, case-insensitively; missing roles map to None."""
    lower = {c.lower(): c for c in columns}
    return {role: next((lower[n.lower()] for n in names if n.lower() in lower), None)
            for role, names in wanted.items()}


def _record(item):
    """(source id, SMILES) -> metric key, structure mass and formula. Runs in a worker."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from .metric import smiles_to_inchikey14
    sid, smiles = item
    mol = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) else None
    if mol is None:
        return (sid, smiles, None, np.nan, None)
    return (sid, smiles, smiles_to_inchikey14(smiles),
            float(rdMolDescriptors.CalcExactMolWt(mol)), rdMolDescriptors.CalcMolFormula(mol))


def key_shard(frame, workers=None, chunksize=256):
    """Metric-canonical records for one source chunk (columns `source_id`, `smiles`)."""
    items = list(zip(frame['source_id'].astype(str), frame['smiles']))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        rows = [_record(i) for i in items]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_record, items, chunksize=chunksize))
    return pd.DataFrame(rows, columns=['source_id', 'smiles', 'canonical_key', 'mass', 'formula'])


def build_pool(shards, mass_min, mass_max, source):
    """One row per metric key inside the mass slice, mass-sorted for `searchsorted` windows.

    Duplicate keys (stereo variants and tautomers collapse to one key) keep the smallest SMILES
    and record how many source rows they absorbed, so dedupe is deterministic and auditable.
    """
    frame = pd.concat(list(shards), ignore_index=True)
    counts = dict(rows=int(len(frame)), unparsed=int(frame.canonical_key.isna().sum()))
    frame = frame.dropna(subset=['canonical_key', 'mass'])
    frame = frame[(frame.mass >= mass_min) & (frame.mass <= mass_max)]
    counts['in_slice'] = int(len(frame))
    frame = frame.sort_values(['canonical_key', 'smiles'], kind='stable')
    grouped = frame.groupby('canonical_key', sort=True)
    pool = grouped.first().reset_index()
    pool['source_rows'] = grouped.size().to_numpy()
    pool['source'] = source
    pool = pool.sort_values(['mass', 'canonical_key'], kind='stable').reset_index(drop=True)
    counts['unique_keys'] = int(len(pool))
    return pool[['canonical_key', 'smiles', 'mass', 'formula', 'source_id', 'source',
                 'source_rows']], counts


def coverage_by_library(frame, pool_keys):
    """Share of train STRUCTURES (not spectra) whose metric key is in the pool, per library.

    A structure appearing in several libraries counts once per library and once overall.
    """
    keys = frame[['ingest_lib', 'canonical_key']].dropna().drop_duplicates()
    keys = keys.assign(in_pool=keys.canonical_key.isin(pool_keys))
    table = (keys.groupby('ingest_lib', sort=True).in_pool.agg(['size', 'sum', 'mean'])
             .rename(columns={'size': 'structures', 'sum': 'in_pool', 'mean': 'share'})
             .reset_index())
    unique = keys.drop_duplicates('canonical_key')
    overall = dict(ingest_lib='ALL', structures=int(len(unique)),
                   in_pool=int(unique.in_pool.sum()), share=float(unique.in_pool.mean()))
    table = pd.concat([table, pd.DataFrame([overall])], ignore_index=True)
    table['wilson'] = [ev.recall_interval(np.r_[np.ones(int(r.in_pool)),
                                                np.zeros(int(r.structures - r.in_pool))])
                       for r in table.itertuples()]
    return table


def query_masses(frame, library):
    """One record per structure of `library`: the neutral mass inference would compute."""
    rows = []
    for key, group in frame[frame.ingest_lib == library].groupby('canonical_key', sort=True):
        rows.append(dict(key=key, mass=float(ow.group_neutral_mass(group)),
                         true_mass=float(ow.structure_mass(str(min(group.normalized_smiles))))))
    return rows


def window_density(rows, pools, ppm_grid):
    """Slate size and answer-in-window for each query, pool and ppm.

    `pools` maps a name to a frame with `canonical_key` and `mass`. The answer-in-window column
    is only meaningful where the pool holds the structure, so `in_pool` is carried alongside it.
    """
    out = []
    for name, pool in pools.items():
        masses = pool['mass'].to_numpy(dtype=float)
        order = np.argsort(masses, kind='stable')
        sorted_mass = masses[order]
        index = {k: i for i, k in enumerate(pool['canonical_key'])}
        for row in rows:
            if not np.isfinite(row['mass']):
                continue
            truth = index.get(row['key'])
            for ppm in ppm_grid:
                window = mass_window_sorted(sorted_mass, order, row['mass'], float(ppm))
                out.append(dict(pool=name, key=row['key'], library=row.get('library'),
                                ppm=float(ppm), n_window=int(len(window)),
                                in_pool=truth is not None,
                                hit=bool(truth is not None and truth in set(window.tolist()))))
    return pd.DataFrame(out)


def summarize_density(density):
    if density.empty:
        return density
    g = density.groupby(['pool', 'ppm'], sort=True)
    table = g.n_window.describe(percentiles=[.5, .9])[['mean', '50%', '90%', 'max']]
    table.columns = ['mean_window', 'median_window', 'p90_window', 'max_window']
    table['in_pool'] = g.in_pool.mean()
    reach = density[density.in_pool]
    table['hit_given_in_pool'] = reach.groupby(['pool', 'ppm'], sort=True).hit.mean()
    return table.reset_index()


def decide_coverage(table, library, cfg):
    """Pre-registered: does COCONUT alone hold enough of the test-like library's structures?

    SUPPORTED (COCONUT is enough as the first pool) when the Wilson lower bound clears the bar;
    REJECTED (add an NP-filtered PubChem slice) when the upper bound is below it.
    """
    row = table[table.ingest_lib == library]
    if row.empty:
        return dict(verdict='INCONCLUSIVE', reason=f'{library} not in train')
    w = row.iloc[0].wilson
    bar = float(cfg['coverage_bar'])
    decision_grade = cfg['tier'] != 'Good' and w['n'] >= cfg['decision_min_structures']
    if not decision_grade:
        verdict = 'INCONCLUSIVE'
    elif w['ci95'][0] >= bar:
        verdict = 'SUPPORTED'
    elif w['ci95'][1] < bar:
        verdict = 'REJECTED'
    else:
        verdict = 'INCONCLUSIVE'
    return dict(verdict=verdict, library=library, coverage_bar=bar, coverage=w)


def write_pool(pool, meta, out):
    ow.save_frame_atomic(pool, Path(out) / 'coconut_pool.parquet')
    ev.atomic_json(ev.json_safe(meta), Path(out) / 'coconut_pool.meta.json')
    return Path(out) / 'coconut_pool.parquet'


def load_pool(path, expected_fingerprint=None):
    """Load a packaged pool, refusing one built with a different key function or RDKit."""
    path = Path(path)
    meta = json.loads(path.with_name(path.stem + '.meta.json').read_text())
    if expected_fingerprint and meta.get('key_fingerprint') != expected_fingerprint:
        raise ValueError(f"pool key fingerprint {meta.get('key_fingerprint')} != "
                         f'{expected_fingerprint}; rebuild the pool')
    pool = pd.read_parquet(path)
    if not pool['mass'].is_monotonic_increasing:
        raise ValueError('pool must be mass-sorted')
    return pool, meta


def load_train_keys(train_path, key_path):
    """Train spectra with their exp_004 metric keys: only the columns coverage and masses need."""
    columns = ['normalized_smiles', 'ingest_lib', 'precursor_mz', 'adduct']
    frame = pd.read_parquet(train_path, columns=columns)
    keys = (pd.read_parquet(key_path, columns=['normalized_smiles', 'canonical_key'])
            .drop_duplicates('normalized_smiles'))
    frame = frame.merge(keys, on='normalized_smiles', how='left', validate='many_to_one')
    return frame.dropna(subset=['canonical_key']).reset_index(drop=True)


def train_pool(frame, progress=lambda x: x):
    """Every train structure with its STRUCTURE-derived mass, for the density comparison."""
    first = frame.groupby('canonical_key', sort=True).normalized_smiles.min()
    rows = [(k, s, ow.structure_mass(s)) for k, s in progress(list(first.items()))]
    pool = pd.DataFrame(rows, columns=['canonical_key', 'smiles', 'mass'])
    return pool[np.isfinite(pool.mass)].reset_index(drop=True)
