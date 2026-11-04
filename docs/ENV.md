# ENV.md

This file is the authoritative reference for the runtime environments notebooks execute in, and
for third-party library quirks that have been verified by actually running them. Where this file
and a library's own docs (or memory, or a blog post) disagree, this file wins — every entry below
records what was observed, with the date.

## Pins (never deviate)
- `rdkit==2026.03.3` everywhere. It matches the competition metric's tautomer canonicalization;
  a different build can change InChIKey14 and silently change the score.
- Kaggle submission paths install it with internet OFF, from the private `casmi26-wheels` Dataset:
  `pip install --no-index --find-links /kaggle/input/casmi26-wheels rdkit==2026.03.3 --no-deps`
  (built by `notebooks/exp_007_offline-wheels.ipynb`; cp310–cp313 wheels). Never add a download
  call to a submission path.

## Colab (verified 2026-10-07)
- Python **3.13**. `pip install matchms` resolves to **matchms 0.33.1** (`requires_python <3.15,>=3.10`).
  Interpreter version decides the resolution, so a notebook that worked on a 3.11 runtime can
  pull a different matchms on 3.13.
- Installing anything that upgrades `requests` prints
  `google-colab 1.0.0 requires requests==2.32.4, but you have requests 2.34.2`. Cosmetic — the
  pip resolver is reporting a conflict it did not act on. Ignore it.
- Importing matchms warns `hdf5plugin is missing!` from `psims`. Cosmetic.

## Kaggle (verified 2026-10-08)
- **The Kaggle image ships the `google.colab` package.** So `import google.colab` SUCCEEDS on
  Kaggle — it is NOT a reliable "am I on Colab?" signal. Observed 2026-10-08 as a hard failure in
  exp_006 cell 02 on Kaggle: the "detect Colab positively" branch fired on Kaggle, called
  `drive.mount('/content/drive')`, and crashed with
  `NotImplementedError: Mounting drive is unsupported in this environment`.
- The 2026-10-08 fix for this ("detect Kaggle first via `/kaggle/input`") was itself wrong: see
  "Runtime contract" below.
- **Dataset mount path.** A Kaggle Dataset we upload mounts at
  **`/kaggle/input/datasets/jcrawf1077/<slug>`** (owner `jcrawf1077`) — this is the general path
  for every dataset we attach. Kaggle may also expose the short form `/kaggle/input/<slug>`.
- **Code comes from the `casmi26-code` Dataset (2026-11-04, rules.md §1.3b).** A merged PR that
  touches `src/casmi/` publishes a new version automatically (`.github/workflows/publish-code.yml`).
  New notebooks have a short loader cell 00 (`python tools/casmi_code.py cell <nb>`): Colab
  downloads the code with the `KAGGLE_API_TOKEN` secret, Kaggle finds it attached (globbing both
  `/kaggle/input/<slug>` and `/kaggle/input/datasets/<owner>/<slug>`). Notebooks from 2026-10-10 to
  2026-11-04 carry an embedded stamped copy instead (`python -m casmi.stamp`), left as is; the
  older `casmi26-repo` Dataset stays retired. The lesson from that loader still holds for any
  Dataset we attach (wheels, caches): its internal layout depends on how it was zipped, so find
  files by `glob` under `/kaggle/input`, never by a hardcoded path.
- **Submission notebooks run only on Kaggle** (internet off, Datasets only). They must not import
  `google.colab` or mount Drive at all; `casmi` comes from the attached `casmi26-code` via cell 00, and they
  assert `paths.ENV == 'kaggle'`. See rules.md §1.3 / §0.4.

## Runtime contract — the ONLY way to tell Colab from Kaggle (rules.md §1.3a, verified 2026-10-09)
Signals that exist on BOTH platforms, so must never decide the platform:
- `import google.colab` succeeds on Kaggle (the Kaggle image ships it; exp_006 mounted Drive on
  Kaggle and crashed).
- `/kaggle/input` exists on Colab. Colab mounts Kaggle datasets there: kagglehub's Colab cache
  uses `DEFAULT_COLAB_CACHE_MOUNT_FOLDER = "/kaggle/input"`. Observed 2026-10-09 when exp_009's
  "not a Kaggle run" assert fired on Colab.

Signals that exist on exactly ONE platform:
- **Colab: the file `/var/colab/hostname`.** `google.colab.drive.mount` checks it and raises
  "Mounting drive is unsupported in this environment" when it is absent, which is the exact
  error exp_006 hit on Kaggle, so Kaggle does not have it.
- **Kaggle: the env var `KAGGLE_KERNEL_RUN_TYPE`.** kagglehub uses it as its "in a Kaggle
  notebook" check.

The runtime guard. Cell 02 opens with this, copied verbatim (needs `CONFIG['runs_on']`):
```python
# Runtime guard — rules.md §1.3a, copied verbatim from docs/ENV.md "Runtime contract". Only these two
# markers decide the platform: /kaggle/input exists on Colab too, and google.colab imports on Kaggle.
ON_COLAB = os.path.exists('/var/colab/hostname')            # file only Colab VMs have
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))  # env var only Kaggle sets
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f"  runtime: {RUNTIME} (colab marker={ON_COLAB}, kaggle marker={ON_KAGGLE})")
assert RUNTIME == CONFIG['runs_on'], (
    f"{CONFIG['exp_id']} runs on {CONFIG['runs_on']} only, but this runtime is {RUNTIME} — "
    f"open it on {CONFIG['runs_on']} (rules.md §1.3a)")
```
After `from casmi import paths`, also assert `paths.ENV == CONFIG['runs_on']`. `src/casmi/paths.py`
uses the same two markers. The copy of `paths.py` a notebook runs is the one in the code version
cell 00 loaded (or, for older notebooks, the one it was stamped with; rules.md §1.3b).

Notebooks still on the old detection and without a stamped cell 00 (they fail the precheck; fix
each one when it is next revised or re-run): exp_001, exp_003, exp_004, exp_005, exp_007 and exp_008
(Colab), plus exp_006 v6 (Kaggle). exp_002 v3 and exp_009 v2 are done. exp_006 v6 forces its Kaggle
paths, so it still runs correctly.

## Kaggle API authentication — KGAT token, never kaggle.json (rules.md §1.3c, verified 2026-10-21)
The `KAGGLE_API_TOKEN` Colab Secret holds a `KGAT_…` access token. kaggle 2.x reads it from the
`KAGGLE_API_TOKEN` env var and sends it as Bearer auth. Put the same string in `KAGGLE_KEY` or a
`kaggle.json` and the client falls back to legacy username:key Basic auth, which Kaggle rejects:
`401 Unauthorized ... /v1/blobs.BlobApiService/StartBlobUpload` (exp_011, 2026-10-21). The client
looks for an access token first, so a fresh VM with only this env var set is unambiguous.

Canonical cell (Colab only, after the runtime guard):
```python
from google.colab import userdata
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN').strip()   # never printed
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'], check=True)
from kaggle.api.kaggle_api_extended import KaggleApi       # import AFTER the env var is set
api = KaggleApi(); api.authenticate()
KAGGLE_USER = api.get_config_value('username')             # owner, read from the token itself
assert KAGGLE_USER, 'token rejected: make a new one at kaggle.com > Settings > API'
print(f'[kaggle] authenticated as {KAGGLE_USER}')
```
Publishing a Dataset: write `dataset-metadata.json` with `id=f"{KAGGLE_USER}/<slug>"`, then
`exists = any(d.ref == ref for d in api.dataset_list(mine=True, search=slug) or [])` and call
`dataset_create_version` if it exists, else `dataset_create_new(..., public=False)`. Check the
response's `error` field. Never wrap `dataset_create_new` in a bare `except` that falls through to
a new version: that is what hid the 401 for a whole round.

## matchms: `ModifiedCosine` was renamed in 0.32.0
Observed 2026-10-07 as a hard failure in exp_003 cell 02 on Colab:
`ImportError: cannot import name 'ModifiedCosine' from 'matchms.similarity'`.

- **matchms <= 0.31.0** exports `ModifiedCosine`.
- **matchms >= 0.32.0** renamed it to `ModifiedCosineGreedy`, and added `ModifiedCosineHungarian`
  (the exact peak-assignment variant, where the greedy one is an approximation).
- Constructor (`tolerance`, `mz_power`, `intensity_power`) and the `.pair()` return dtype
  `[("score", float64), ("matches", int)]` are unchanged across the rename, so an alias is the
  whole fix. Verified by installing 0.33.1 in a clean venv and running exp_003's code path:
  the alias, `Spectrum(..., metadata_harmonization=False)`, and `pair()['score']` /
  `pair()['matches']` all work.

Use this in any notebook that needs modified cosine, instead of importing the name directly:

```python
from matchms.similarity import CosineGreedy
try:                                    # matchms <= 0.31
    from matchms.similarity import ModifiedCosine
    MOD_COSINE_NAME = 'ModifiedCosine'
except ImportError:                     # matchms >= 0.32 renamed it
    from matchms.similarity import ModifiedCosineGreedy as ModifiedCosine
    MOD_COSINE_NAME = 'ModifiedCosineGreedy'
```

Log `MOD_COSINE_NAME` and `matchms.__version__` in the run's `results.md`; the two versions are
not numerically interchangeable (see below).

### It is not only a rename — the zero-shift branch changed
In >= 0.32, when `abs(precursor_mz_ref - precursor_mz_query) <= tolerance` the class delegates to
`CosineGreedy`. 0.31 instead concatenated the zero-shift and the mass-shift peak-pair sets, which
double-counted the same pairs when the shift was tiny. The new behaviour is the fix, not a
regression — but it has a measurement consequence worth knowing before reading any output table:

- Same-compound pairs share a precursor m/z by definition, so **modified cosine and cosine greedy
  return identical scores on those rows** under >= 0.32. They diverge only where the precursors
  genuinely differ (different adducts, and mass-matched decoys).
- So a modified-vs-greedy column comparison is degenerate on same-compound rows. Do not read it as
  evidence that the two scores are equivalent. Comparisons against a *non-matchms* baseline (e.g.
  exp_001's naive binned cosine) are unaffected.

### Known affected notebooks
- `notebooks/exp_003_similarity-ceiling.ipynb` cell 02 still imports `ModifiedCosine` directly.
  Its 2026-10-07 run was completed by pasting the alias in as a `[cell 02b]`, so the executed copy
  carries the fix while the repo copy does not. Apply the alias above when re-running it.
- No other notebook or `src/casmi/` module imports matchms (checked 2026-10-07).
