# [cell 07 — DROP-IN REPLACEMENT] RANKER — locate the Dataset, then the same path checks as v4
# Replaces cell 07 of exp_028_fused-submission_v4.ipynb. Same assertions; only the search for the
# ranker folder changes. v4 used glob with `**`, which can miss Kaggle's grouped mount layout
# (/kaggle/input/datasets/<owner>/<slug>/<slug>/) depending on how the input is mounted. This walks
# the tree instead, follows symlinks, prefers the folder named in CONFIG, and — if ranker_meta.json
# really is absent — prints what the Dataset DOES contain so the cause is visible immediately.
_t0 = time.time()
import os, glob, json, pathlib, time
from casmi import ranker_prod as rp, external_pool as xp, next72 as n72
from casmi import experiment_validation as ev

INPUT_ROOT = '/kaggle/input'
WANT = CONFIG['ranker_dataset']

def _walk_find(root, filename):
    """Every path named `filename` under root, following symlinked directories."""
    out = []
    for folder, _subdirs, files in os.walk(root, followlinks=True):
        if filename in files:
            out.append(os.path.join(folder, filename))
    return sorted(out)

_metas = _walk_find(INPUT_ROOT, 'ranker_meta.json')
# Prefer a hit whose path names the configured Dataset; the path check below still refuses the
# wrong path's Dataset whichever hit was taken.
_named = [m for m in _metas if WANT.lower() in m.lower()]
if _named:
    _metas = _named

if not _metas:
    # No ranker_meta.json anywhere. Say what IS attached, and whether the ranker package is there
    # under some other shape, instead of only asserting.
    print(f'  !! no ranker_meta.json under {INPUT_ROOT}. What is attached:')
    for folder, subdirs, files in os.walk(INPUT_ROOT, followlinks=True):
        depth = folder.rstrip('/').count('/') - INPUT_ROOT.rstrip('/').count('/')
        if depth > 4:
            subdirs[:] = []
            continue
        print(f"    {'  ' * depth}{folder}/  [{len(files)} files]"
              + (f" e.g. {sorted(files)[:6]}" if files else ''))
    print('  other ranker package files found (tells you if the upload is incomplete):')
    _any = False
    for name in rp.DATASET_FILES:
        hits = _walk_find(INPUT_ROOT, name)
        if hits:
            _any = True
            print(f'    {name}: {hits}')
    if not _any:
        print('    none of', list(rp.DATASET_FILES))
        print(f'    -> {WANT} is not attached to this notebook at all (or still processing).')
    else:
        print(f'    -> {WANT} IS attached but has no ranker_meta.json: re-upload the Dataset')
        print('       from the Drive folder casmi26/candidates/casmi26-ranker-b, which has all five')
        print(f'       files {list(rp.DATASET_FILES)}.')

assert len(_metas) == 1, (
    f'need exactly one ranker_meta.json under {INPUT_ROOT}, found {_metas}: attach {WANT} '
    '(see the listing above)')
RANKER_DIR = pathlib.Path(_metas[0]).parent
print(f'  ranker folder: {RANKER_DIR}')
print(f'  contents: {sorted(p.name for p in RANKER_DIR.iterdir())}')

# --- from here identical to v4 ----------------------------------------------------------------
MODELS, POOL, RANKER_META = rp.load_dataset(RANKER_DIR)
assert RANKER_META['external_data'] == CONFIG['external_data'], (
    f"ranker Dataset is path {'B' if RANKER_META['external_data'] else 'A'} but CONFIG is path "
    f"{'B' if CONFIG['external_data'] else 'A'}: attach {WANT} (rules §0.8)")
assert RANKER_META.get('verdict') == 'SUPPORTED', f"ranker verdict {RANKER_META.get('verdict')}: not shippable"
assert RANKER_META['key_fingerprint'] == xp.key_fingerprint(), 'ranker pool keyed with a different metric/RDKit'
RCFG = dict(RANKER_META['config'])
print(f"  ranker {RANKER_DIR} · pool {len(POOL.keys):,} structures · window ±{RCFG['candidate_ppm']} ppm · "
      f"report C2 {RANKER_META['report']['ensemble'].get('C2')}")
print(f'[cell 07 done] {time.time()-_t0:.1f}s')
RCFG['adduct_shifts'] = {k: tuple(v) for k, v in RCFG.get('adduct_shifts', rp.ADDUCT_SHIFTS).items()}
INPUT_IDENTITY = {name: ev.file_digest(RANKER_DIR / name) for name in rp.DATASET_FILES}
INPUT_IDENTITY.update({pathlib.Path(p).name: ev.file_digest(p) for p in
                       [_cache_hits[0], KEY_META_HITS[0], paths.TRAIN_PARQUET, paths.TEST_PARQUET]})
n72.atomic_json(dict(files=INPUT_IDENTITY, versions=CONFIG['dataset_versions'], config=CONFIG,
                     code=CASMI_STAMP), OUT / 'input_identity.json')
print('[cell 07 done] exact content fingerprints captured for both arms')
