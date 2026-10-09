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
- **The internal layout of an uploaded Dataset is not fixed.** It depends entirely on what was
  zipped: the repo may be nested (`.../src/casmi/...`), a GitHub-zip adds a `<repo>-<branch>/` top
  folder, OR — as seen on the first real `casmi26-repo` upload (2026-10-08) — the package **files**
  (`paths.py`, `metric.py`, `submission.py`, `__init__.py`) can sit directly at the Dataset root
  with **no `casmi/` folder** around them. So a notebook can rely on neither the depth nor a
  directory named `casmi`.
- **Don't hardcode a dataset path, and don't key on `casmi/` or `__init__.py`.** Find the dir that
  holds the package's real source files, then assemble a proper `casmi/` package in
  `/kaggle/working` (the Dataset is read-only) and import that:
  ```python
  import glob, os, sys, shutil, importlib
  _cands = set()
  for _root in (glob.glob('/kaggle/input/*casmi26-repo*')
                + glob.glob('/kaggle/input/datasets/*/*casmi26-repo*')):
      for _hit in glob.glob(os.path.join(_root, '**', 'paths.py'), recursive=True):
          _d = os.path.dirname(_hit)
          if all(os.path.exists(os.path.join(_d, f)) for f in ('paths.py', 'metric.py', 'submission.py')):
              _cands.add(_d)
  _pkgdir = sorted(_cands)[0]
  SRC = '/kaggle/working/_casmi_src'; _dst = os.path.join(SRC, 'casmi'); os.makedirs(_dst, exist_ok=True)
  for _f in glob.glob(os.path.join(_pkgdir, '*.py')): shutil.copy(_f, _dst)
  open(os.path.join(_dst, '__init__.py'), 'a').close()
  sys.path.insert(0, SRC); importlib.invalidate_caches()
  ```
  Cleaner long-term: upload the repo's `src/` folder as the Dataset so it nests as `src/casmi/...`;
  but the loader above works regardless.
- **Submission notebooks run only on Kaggle** (internet off, Datasets only). They must not import
  `google.colab` or mount Drive at all; they load `casmi` with the adaptive loader above and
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
uses the same two markers. A Drive or `casmi26-repo` copy older than 2026-10-09 still keys on
`/kaggle/input`, so on Colab it says `kaggle`; the assert catches that, and the fix is to re-sync
`src/`.

Notebooks still on the old detection (they fail the precheck; fix each one when it is next
revised or re-run): exp_001, exp_003, exp_004, exp_005, exp_007 and exp_008 (Colab), plus exp_002
v2 and exp_006 v6 (Kaggle). exp_002 v2 and exp_006 v6 force their Kaggle paths, so they still run
correctly; they only lack `runs_on` and the guard.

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
