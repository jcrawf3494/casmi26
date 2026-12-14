# [cell 04 — DROP-IN REPLACEMENT] LOAD competition data + exp_004 key cache; build the key map
# Replaces cell 04 of exp_028_fused-submission_v4.ipynb. Self-contained: it re-establishes every
# name cell 05 and cell 07 need (train, test, lib_df, key_map, _cache_hits, KEY_META_HITS) and
# re-derives the competition paths itself, so it still works if cell 02 died partway through.
# Run this cell, then continue at cell 05. Nothing else in the notebook changes.
import os, sys, glob, json, time, pathlib
import pandas as pd
from tqdm.auto import tqdm
from casmi import layer_a, external_pool as xp, paths
from casmi.metric import smiles_to_inchikey14

_t0 = time.time()

# --- competition paths: use what cell 02 set, else re-glob (same rule as cell 02) -------------
if getattr(paths, 'TRAIN_PARQUET', None) is None or not pathlib.Path(paths.TRAIN_PARQUET).exists():
    _tp = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True))
    _te = sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True))
    assert len(_tp) == len(_te) == 1, (
        f'Ambiguous or missing competition input: train={_tp} test={_te} — attach the competition '
        'dataset exactly once')
    paths.TRAIN_PARQUET, paths.TEST_PARQUET = pathlib.Path(_tp[0]), pathlib.Path(_te[0])
    paths.COMP = paths.TRAIN_PARQUET.parent
    print(f'  (re-derived competition paths: {paths.COMP})')
if getattr(paths, 'CKPTS', None) is None:
    paths.CKPTS = paths.WORK / 'ckpts'
try:
    OUT
except NameError:
    OUT = paths.CKPTS / CONFIG['exp_id'] / CONFIG['revision']
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'  (re-created OUT: {OUT})')

# --- read the two tables ----------------------------------------------------------------------
TRAIN_COLS = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'ionization_mode',
              'instrument_type', 'adduct', 'precursor_mz', 'precursor_error_ppm',
              'ms2_mzs', 'ms2_normalized_intensities',
              'molecular_formula', 'num_peaks']
TEST_COLS = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities',
             'adduct', 'ionization_mode', 'precursor_mz']
train = pd.read_parquet(paths.TRAIN_PARQUET, columns=TRAIN_COLS)
test = pd.read_parquet(paths.TEST_PARQUET, columns=TEST_COLS)
assert 'spectrum_id' not in train.columns, 'train has no spectrum_id; key is inchikey14'
assert 'normalized_smiles' not in test.columns, 'test must never read label columns'

# --- precursor-ppm quality filter -> the library ----------------------------------------------
if CONFIG['train_ppm_quality'] is None:
    ok_ppm = pd.Series(True, index=train.index)
else:
    ok_ppm = (train['precursor_error_ppm'].isnull()
              | (train['precursor_error_ppm'].abs() <= CONFIG['train_ppm_quality']))
lib_df = train[ok_ppm].reset_index(drop=True)

# --- exp_004 canonical-key cache (prefix glob; exact name wins over a duplicate upload) -------
_cache = {}
_cache_hits = sorted(glob.glob('/kaggle/input/**/canonical_keys*.parquet', recursive=True))
_exact = [h for h in _cache_hits if h.endswith('/canonical_keys.parquet')]
if len(_cache_hits) > 1:
    print(f'  !! {len(_cache_hits)} canonical_keys*.parquet files attached: {_cache_hits}')
    print('     using the exact-name one if present; re-upload the Dataset to remove duplicates.')
_cache_hits = _exact + [h for h in _cache_hits if h not in _exact]
if _cache_hits:
    _ck = pd.read_parquet(_cache_hits[0]).dropna(subset=['normalized_smiles', 'canonical_key'])
    _cache = dict(zip(_ck['normalized_smiles'], _ck['canonical_key']))
    print(f'  canonical-key cache: {_cache_hits[0]} ({len(_cache):,} structures)')
else:
    print('  !! no exp_004 canonical_keys*.parquet attached — will canonicalize on the fly')
    print('     (correct but slow; attach casmi26-exp004-keys to stay well inside the budget).')

# --- complete key map over the library's structures -------------------------------------------
_uniq_smi = lib_df['normalized_smiles'].dropna().unique().tolist()
key_map = layer_a.build_key_map(
    _uniq_smi, _cache, smiles_to_inchikey14,
    progress=lambda it: tqdm(list(it), desc='cell 04 canonicalize (fallback)',
                             miniters=CONFIG['tqdm_miniters'], mininterval=0.0))
_n_fallback = len(_uniq_smi) - sum(1 for s in _uniq_smi if s in _cache and _cache[s])
print(f"[cell 04 done] {time.time()-_t0:.1f}s · train {len(train):,} rows · lib {len(lib_df):,} "
      f"(dropped {len(train)-len(lib_df):,} by |ppm| filter={CONFIG['train_ppm_quality']}) · "
      f"test {len(test):,} spectra / {test['molecule_id'].nunique():,} molecules · "
      f"key_map {len(key_map):,} (fallback canonicalized {_n_fallback:,})")

# --- cache identity, exactly as the original cell checks it -----------------------------------
assert _cache_hits, 'Attach casmi26-exp004-keys'
KEY_META_HITS = sorted(glob.glob('/kaggle/input/**/canonical_keys.meta.json', recursive=True))
assert len(KEY_META_HITS) == 1, (
    f'Need one canonical_keys.meta.json alongside the canonical-key cache, found {KEY_META_HITS}')
assert json.loads(pathlib.Path(KEY_META_HITS[0]).read_text())['key_fingerprint'] == xp.key_fingerprint()
print('[cell 04 done] key fingerprint verified')
