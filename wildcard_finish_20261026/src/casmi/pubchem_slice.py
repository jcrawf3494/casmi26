"""PubChem natural-product slice (exp_033, idea_081 / idea_073): a filtered PubChem for fixed slots.

Two teams added PubChem whole and gained +0.001 to +0.002: 120M structures put thousands of
candidates in every mass window and the ranker drowns. This module builds a slice instead,
restricted to compounds a natural-product or organism-source database deposited in PubChem, and
keeps it apart from the ranked pool so a later fusion can give it fixed slots.

The membership test is the depositor, read from PubChem's own SID-Map (every substance, its
source and its standardized CID). It never looks at train, so measuring train coverage against
the slice is not circular. The pipeline, each stage checkpointed by the notebook:

1. `scan_sid_map`: CIDs deposited by a source whose name matches an include pattern.
2. `filter_smiles`: those CIDs' SMILES from CID-SMILES.
3. `prekey_record` (in shards): parse once, standard InChIKey14, mass, formula, fragment count.
4. `connectivity_dedupe`: one row per standard InChIKey14 inside the mass slice.
5. Metric keys: reused from the train / COCONUT pools where the standard InChIKey14 matches
   (`reference_lookup`, audited on a sample by `reuse_audit`), computed with
   `external_pool.key_shard` for the rest. The metric key costs ~20 ms a structure
   (exp_005: 55/s on all cores), so reuse is what keeps the build to hours.
"""
from __future__ import annotations

import gzip
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiment_validation as ev, ownweights as ow

SID_MAP_COLUMNS = ['sid', 'source', 'registry_id', 'cid']
SMILES_COLUMNS = ['cid', 'smiles']
CID_SID_COLUMNS = ['cid', 'sid', 'type']


def remote_head(url, timeout=60):
    """(HTTP status or error text, Content-Length, Last-Modified) from a HEAD request.

    Size and date identify a PubChem release cheaply, so a resumed run can tell that its
    Drive checkpoints came from the same files without downloading them again to hash them.
    """
    try:
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, int(r.headers.get('Content-Length') or 0), r.headers.get('Last-Modified')
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}', 0, None


def download_resumable(url, dest, size, bar, timeout=60, block=1 << 20, retries=5, last_modified=None):
    """Fetch `url` to `dest`, resuming a `.part` file with HTTP Range after a drop.

    `bar` is a tqdm bar in bytes. A complete file (size matches) is reused untouched. With
    `last_modified`, the resume is sent with If-Range, so a file PubChem replaced in between
    comes back whole (status 200) and the stale part is discarded, never spliced.
    """
    dest = Path(dest)
    if dest.exists() and size and dest.stat().st_size == size:
        bar.update(size)
        return dest
    part = dest.with_name(dest.name + '.part')
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        bar.n = have; bar.refresh()
        if size and have >= size:
            break
        headers = {'Range': f'bytes={have}-'} if have else {}
        if have and last_modified:
            headers['If-Range'] = last_modified
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, 'ab' if have else 'wb') as fh:
                if have and r.status != 206:      # server ignored Range: start over
                    fh.seek(0); fh.truncate(); bar.n = 0
                while (buf := r.read(block)):
                    fh.write(buf); bar.update(len(buf))
            break
        except Exception as exc:
            print(f'  download interrupted ({type(exc).__name__}: {exc}); retry {attempt + 1}/{retries}',
                  flush=True)
            time.sleep(2 ** attempt)
    if size and part.stat().st_size != size:
        raise RuntimeError(f'{url}: got {part.stat().st_size:,} of {size:,} bytes; re-run to resume')
    os.replace(part, dest)
    return dest


def scan_tsv(path, names, chunk_rows, bar, dtype=None, max_rows=None):
    """Yield DataFrame chunks of a gzipped, headerless TSV; `bar` advances in compressed bytes.

    PubChem's Extras files are tab-separated with no header and no quoting, so quoting is off
    (a source name or SMILES containing a quote must not swallow the following lines).
    """
    import csv
    with open(path, 'rb') as raw, gzip.open(raw, 'rt', encoding='utf-8', errors='replace') as text:
        reader = pd.read_csv(text, sep='\t', header=None, names=names, dtype=dtype or str,
                             quoting=csv.QUOTE_NONE, chunksize=chunk_rows, nrows=max_rows,
                             on_bad_lines='skip', engine='c')
        last = 0
        for chunk in reader:
            pos = raw.tell()
            bar.update(pos - last); last = pos
            yield chunk


def match_sources(names, include, exclude=()):
    """Source names that contain any include pattern and no exclude pattern (case-insensitive)."""
    inc = [p.lower() for p in include]
    exc = [p.lower() for p in exclude]
    return sorted(n for n in set(map(str, names))
                  if any(p in n.lower() for p in inc) and not any(p in n.lower() for p in exc))


def scan_sid_map(chunks, include, exclude=()):
    """(rows, source_counts): one (sid, cid, source) row per substance from a matched depositor.

    `cid` is the standardized CID SID-Map carries, missing where the substance has none (or where
    a release ships SID-Map without that column; `map_sids` then fills it from CID-SID).
    `source_counts` covers EVERY source (substances, and how many carry a CID), so the notebook
    can show what the patterns left out as well as what they caught.
    """
    counts, kept, matched = {}, [], set()
    for chunk in chunks:
        chunk = chunk.dropna(subset=['source'])
        cid = pd.to_numeric(chunk['cid'], errors='coerce')
        for name, (n, n_cid) in (pd.DataFrame({'source': chunk.source, 'c': cid.notna()})
                                 .groupby('source', sort=False).c.agg(['size', 'sum']).iterrows()):
            old = counts.get(name, (0, 0))
            counts[name] = (old[0] + int(n), old[1] + int(n_cid))
        matched |= set(match_sources(set(chunk.source.unique()) - matched, include, exclude))
        sel = chunk.source.isin(matched)
        if sel.any():
            kept.append(pd.DataFrame({'sid': pd.to_numeric(chunk.sid[sel], errors='coerce'),
                                      'cid': cid[sel], 'source': chunk.source[sel]}).dropna(subset=['sid']))
    rows = (pd.concat(kept, ignore_index=True) if kept
            else pd.DataFrame({'sid': pd.Series(dtype='float64'), 'cid': pd.Series(dtype='float64'),
                               'source': pd.Series(dtype=str)}))
    rows = rows.astype({'sid': 'int64', 'cid': 'Int64'}).drop_duplicates().sort_values(['sid', 'source'])
    table = pd.DataFrame([(k, v[0], v[1]) for k, v in counts.items()],
                         columns=['source', 'substances', 'with_cid'])
    table['matched'] = table.source.isin(matched)
    table = table.sort_values(['matched', 'with_cid'], ascending=False).reset_index(drop=True)
    return rows.reset_index(drop=True), table


def map_sids(chunks, rows):
    """Fill missing CIDs from CID-SID chunks (cid, sid, type); only type 1, the standardized CID."""
    want = rows.loc[rows.cid.isna(), 'sid'].to_numpy(dtype=np.int64)
    found = []
    for chunk in chunks:
        typ = chunk['type'].astype(str).str.strip() == '1'
        sid = pd.to_numeric(chunk.sid, errors='coerce').to_numpy()
        keep = typ.to_numpy() & np.isin(sid, want)
        if keep.any():
            found.append(pd.DataFrame({'sid': sid[keep].astype(np.int64),
                                       'cid_map': pd.to_numeric(chunk.cid[keep]).to_numpy()}))
    if not found:
        return rows
    lookup = pd.concat(found).drop_duplicates('sid').set_index('sid').cid_map
    filled = rows.sid.map(lookup).astype('Int64')
    return rows.assign(cid=rows.cid.fillna(filled))


def slice_cids(rows):
    """(cid, source) pairs with a CID: the slice's membership, one row per depositor."""
    out = rows.dropna(subset=['cid'])[['cid', 'source']].astype({'cid': 'int64'})
    return out.drop_duplicates().sort_values(['cid', 'source']).reset_index(drop=True)


def filter_smiles(chunks, cids):
    """(cid, smiles) for the wanted CIDs only, from CID-SMILES chunks."""
    wanted = np.unique(np.asarray(list(cids), dtype=np.int64))
    out = []
    for chunk in chunks:
        cid = pd.to_numeric(chunk.cid, errors='coerce').to_numpy()
        keep = np.isin(cid, wanted)
        if keep.any():
            out.append(pd.DataFrame({'cid': cid[keep].astype(np.int64),
                                     'smiles': chunk.smiles.to_numpy()[keep]}))
    if not out:
        return pd.DataFrame({'cid': pd.Series(dtype='int64'), 'smiles': pd.Series(dtype=str)})
    return pd.concat(out, ignore_index=True).drop_duplicates('cid').sort_values('cid').reset_index(drop=True)


def prekey_record(item):
    """(cid, smiles) -> standard InChIKey14, mass, formula, fragment count. Runs in a worker.

    The standard InChIKey's first block ignores stereo, so it is a cheap stand-in for the
    metric key's connectivity; the tautomer step is what it does not do.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    cid, smiles = item
    mol = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) else None
    if mol is None:
        return (cid, smiles, None, np.nan, None, 0)
    try:
        ik = Chem.MolToInchiKey(mol)[:14] or None
    except Exception:
        ik = None
    return (cid, smiles, ik, float(rdMolDescriptors.CalcExactMolWt(mol)),
            rdMolDescriptors.CalcMolFormula(mol), len(Chem.GetMolFrags(mol)))


def ik14_record(item):
    """(key, smiles) -> (key, standard InChIKey14). Runs in a worker."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    key, smiles = item
    mol = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) else None
    try:
        return (key, Chem.MolToInchiKey(mol)[:14] or None) if mol is not None else (key, None)
    except Exception:
        return (key, None)


def parallel_map(fn, items, workers=None, chunksize=256):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, items, chunksize=chunksize))


def prekey_shard(frame, workers=None):
    rows = parallel_map(prekey_record, list(zip(frame.cid.astype('int64'), frame.smiles)), workers)
    return pd.DataFrame(rows, columns=['cid', 'smiles', 'ik14', 'mass', 'formula', 'fragments'])


def run_shards(frame, shard_rows, folder, fn, progress=lambda it, **kw: it, desc='shards'):
    """Apply `fn` to `frame` in fixed row shards, one parquet per shard on Drive; resumes.

    Returns the list of shard paths in order. A shard that exists is never recomputed, so the
    folder name must carry everything that changes the result (the notebook builds it).
    """
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(frame), shard_rows))
    paths, new = [], 0
    for i, start in enumerate(progress(starts, desc=desc)):
        path = folder / f'part-{i:05d}.parquet'
        paths.append(path)
        if path.exists():
            continue
        t = time.time()
        part = frame.iloc[start:start + shard_rows]
        ow.save_frame_atomic(fn(part), path)
        new += 1
        if new == 1:
            print(f'  {desc}: measured {len(part) / max(time.time() - t, 1e-9):.0f} rows/s', flush=True)
    return paths


def connectivity_dedupe(frame, mass_min, mass_max, drop_mixtures=True):
    """One row per standard InChIKey14 inside the mass slice (smallest CID wins); counts."""
    counts = dict(rows=int(len(frame)), unparsed=int(frame.ik14.isna().sum()))
    frame = frame.dropna(subset=['ik14', 'mass'])
    if drop_mixtures:
        counts['mixtures'] = int((frame.fragments > 1).sum())
        frame = frame[frame.fragments <= 1]
    frame = frame[(frame.mass >= mass_min) & (frame.mass <= mass_max)]
    counts['in_slice'] = int(len(frame))
    out = frame.sort_values(['ik14', 'cid'], kind='stable').drop_duplicates('ik14')
    counts['connectivities'] = int(len(out))
    return out.reset_index(drop=True), counts


def reference_lookup(pairs):
    """Standard InChIKey14 -> metric key, from (metric key, InChIKey14) pairs of a keyed pool.

    An InChIKey14 that maps to more than one metric key (tautomers the standard InChI merges and
    the metric does not) is left out, so a reused key is never a guess between two.
    """
    frame = pd.DataFrame(pairs, columns=['canonical_key', 'ik14']).dropna().drop_duplicates()
    n_keys = frame.groupby('ik14').canonical_key.nunique()
    ambiguous = set(n_keys[n_keys > 1].index)
    clean = frame[~frame.ik14.isin(ambiguous)].drop_duplicates('ik14')
    return dict(zip(clean.ik14, clean.canonical_key)), len(ambiguous)


def reuse_audit(frame, key_fn, n, seed=42, min_agreement=0.99):
    """Recompute the metric key for a sample of reused rows; refuse the reuse if they disagree.

    `key_fn` takes a frame with `source_id`, `smiles` and returns one with `canonical_key`
    (external_pool.key_shard). Returns the agreement record for results.md.
    """
    if not len(frame):
        return dict(n=0, agree=None, ok=True)
    sample = frame.sample(min(n, len(frame)), random_state=seed)
    got = key_fn(pd.DataFrame({'source_id': sample.cid.astype(str), 'smiles': sample.smiles}))
    agree = float((got.canonical_key.to_numpy() == sample.canonical_key.to_numpy()).mean())
    rec = dict(n=int(len(sample)), agree=agree, min_agreement=min_agreement,
               ok=agree >= min_agreement)
    if not rec['ok']:
        raise ValueError(f'reused metric keys agree on only {agree:.4f} of {len(sample)} sampled rows '
                         f"(< {min_agreement}); set CONFIG['reuse_keys'] = False and re-run")
    return rec


def coverage_table(frame, pools, np_exclude):
    """Share of train structures in each pool, per library, plus the NP-library aggregate.

    `pools` maps a name to a key set. `NP` is every library except `np_exclude` (enveda-180's
    drug-like chemistry), the aggregate exp_029 v2 also reports.
    """
    keys = frame[['ingest_lib', 'canonical_key']].dropna().drop_duplicates()
    np_keys = keys[~keys.ingest_lib.isin(np_exclude)].drop_duplicates('canonical_key').assign(ingest_lib='NP')
    every = keys.drop_duplicates('canonical_key').assign(ingest_lib='ALL')
    keys = pd.concat([keys, np_keys, every], ignore_index=True)
    out = keys.groupby('ingest_lib', sort=True).size().rename('structures').to_frame()
    for name, pool in pools.items():
        out[name] = keys.assign(h=keys.canonical_key.isin(pool)).groupby('ingest_lib', sort=True).h.mean()
    return out.reset_index()


def gain_hits(frame, base_keys, slice_keys, np_exclude):
    """Per NP-library structure: 1 when the slice holds it and the base pool does not."""
    keys = frame.loc[~frame.ingest_lib.isin(np_exclude), 'canonical_key'].dropna().drop_duplicates()
    return keys, np.array([(k in slice_keys) and (k not in base_keys) for k in keys], dtype=float)


def source_attribution(np_rows, slice_frame, base_keys, gained_keys):
    """Per depositor: slice structures, how many are new beyond the base pool, and NP-train gains.

    A CID deposited by several sources counts for each, so the columns do not sum to the totals.
    """
    cid_key = slice_frame[['cid', 'canonical_key']].dropna()
    joined = np_rows.merge(cid_key, on='cid', how='inner').drop_duplicates(['source', 'canonical_key'])
    g = joined.groupby('source', sort=True).canonical_key
    out = pd.DataFrame({'structures': g.size(),
                        'new_beyond_base': g.agg(lambda s: int((~s.isin(base_keys)).sum())),
                        'np_train_gains': g.agg(lambda s: int(s.isin(gained_keys).sum()))})
    return out.sort_values(['np_train_gains', 'new_beyond_base'], ascending=False).reset_index()


def decide_slice(gain, density_median, cfg):
    """Pre-registered: does the slice add enough reach without drowning its own slots?

    SUPPORTED when the Wilson lower bound of the NP-library coverage gain over COCONUT clears
    `gain_bar` AND the slice-only median slate at `density_ppm` for the dev library is at most
    `max_median_slate`. REJECTED when the gain's upper bound is below the bar or the slate is
    over the cap. INCONCLUSIVE otherwise, always at tier Good.
    """
    rec = dict(gain=gain, gain_bar=cfg['gain_bar'], median_slate=density_median,
               max_median_slate=cfg['max_median_slate'])
    if cfg['tier'] == 'Good' or gain.get('ci95') is None:
        return dict(rec, verdict='INCONCLUSIVE')
    lo, hi = gain['ci95']
    dense = density_median is not None and density_median > cfg['max_median_slate']
    if hi < cfg['gain_bar'] or dense:
        verdict = 'REJECTED'
    elif lo >= cfg['gain_bar']:
        verdict = 'SUPPORTED'
    else:
        verdict = 'INCONCLUSIVE'
    return dict(rec, verdict=verdict)


def write_package(pool, packed, meta, out):
    """The Kaggle Dataset folder a fixed-slot fusion reads: pool, packed fingerprints, meta."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ow.save_frame_atomic(pool, out / 'pubchem_np_pool.parquet')
    tmp = out / 'pubchem_np_fps.npy.tmp'
    with open(tmp, 'wb') as fh:
        np.save(fh, packed)
    os.replace(tmp, out / 'pubchem_np_fps.npy')
    ev.atomic_json(ev.json_safe(meta), out / 'pubchem_np_pool.meta.json')
    return out
