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
- **Detect Kaggle FIRST**, before consulting `google.colab`:
  ```python
  IN_KAGGLE = os.path.isdir('/kaggle/input') or bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
  ```
  Only once Kaggle is ruled out is the `google.colab` import meaningful as a Colab signal. This is
  exactly what `src/casmi/paths.py` does (fixed 2026-10-08), so prefer `paths.ENV` over
  re-detecting in a notebook cell. `drive.mount` itself gates on `/var/colab/hostname`, which is
  the true Colab-host marker.
- **Dataset mount path.** A Kaggle Dataset we upload mounts at
  **`/kaggle/input/datasets/jcrawf1077/<slug>`** (owner `jcrawf1077`) — this is the general path
  for every dataset we attach. Kaggle may also expose the short form `/kaggle/input/<slug>`, and a
  GitHub-zip of a repo unpacks to a `<repo>-<branch>/` top folder inside the dataset, so the exact
  depth of a file varies. **Don't hardcode a dataset path** — search for what you need. For the
  `casmi26-repo` Dataset, locate the package by globbing for `casmi/__init__.py`:
  ```python
  import glob, os
  roots = (glob.glob('/kaggle/input/*casmi26-repo*')
           + glob.glob('/kaggle/input/datasets/*/*casmi26-repo*'))
  hits = [h for r in roots for h in glob.glob(os.path.join(r, '**', 'casmi', '__init__.py'), recursive=True)]
  SRC = os.path.dirname(os.path.dirname(hits[0]))   # dir that holds the casmi package
  ```
- **Submission notebooks run only on Kaggle** (internet off, Datasets only). They must not import
  `google.colab` or mount Drive at all; they locate `src/` by searching the `casmi26-repo` Dataset
  (glob for `casmi/__init__.py`, as above) and assert `paths.ENV == 'kaggle'`. See rules.md §1.3 / §0.4.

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
