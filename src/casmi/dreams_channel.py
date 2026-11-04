"""exp_060: DreaMS self-supervised embeddings as a second spectral engine (idea_010 / idea_121).

DreaMS (Bushuiev et al., Nat Biotech 2025) is a transformer pretrained without labels on GeMS
(public MassIVE/GNPS). **Only `ssl_model.ckpt` is allowed** (PROJECT_STATE §7, ✔ 2026-10-17,
host-cleared by name 744556). The fine-tuned `embedding_model.ckpt` is ☒ DO NOT USE (undocumented
fine-tuning data), so nothing here calls `dreams_embeddings` or names that checkpoint, and
`assert_allowed_checkpoint` refuses any other file.

The DreaMS code (MIT) is installed from GitHub on Colab. This repo's environment cannot reach
GitHub or Zenodo, so its API could not be checked while authoring. The module therefore never
hard-codes one call: `describe` prints what the installed package offers, and `make_embedder`
tries the documented-in-repo entry point `dreams.api.compute_dreams_predictions` with only the
keyword arguments its signature accepts, validates the output shape on a smoke batch, and raises
with everything it tried if nothing works — so a mismatch stops the run in minutes with the
listing needed to fix it, rather than failing obscurely an hour in.

What it computes once embeddings exist: for each (molecule, scenario) group and each slate
candidate that has library spectra, the best cosine between any of the query's spectra and any of
the candidate's library spectra **from a different library** (Layer A's own-library hold-out),
with the answer's spectra removed in the not-in-library scenario. Those become feature columns
for the evidence ranker. No hashing anywhere (rules.md §0.9).
"""
from __future__ import annotations

import importlib
import inspect
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED_CHECKPOINT = 'ssl_model.ckpt'
BANNED_CHECKPOINTS = ('embedding_model.ckpt',)
FEATURES = ('d_sim', 'd_rank', 'd_top', 'd_gap', 'd_has')
# import name -> pip name, for the ones that differ (the rest install under their own name)
PIP_NAMES = {'pytorch_lightning': 'pytorch-lightning', 'sklearn': 'scikit-learn',
             'umap': 'umap-learn', 'igraph': 'python-igraph', 'yaml': 'pyyaml',
             'cv2': 'opencv-python-headless', 'PIL': 'pillow', 'Bio': 'biopython'}
NEVER_INSTALL = ('torch', 'rdkit', 'numpy', 'pandas')   # pinned by the runtime; never replaced


# ---- the checkpoint ------------------------------------------------------------------------------

def assert_allowed_checkpoint(path):
    name = Path(path).name
    if name in BANNED_CHECKPOINTS or name != ALLOWED_CHECKPOINT:
        raise ValueError(f'{name}: only {ALLOWED_CHECKPOINT} is cleared (PROJECT_STATE §7); '
                         f'{", ".join(BANNED_CHECKPOINTS)} is DO NOT USE')
    return Path(path)


def fetch_checkpoint(url, dest, min_bytes=10_000_000, timeout=600):
    """Download `url` to `dest` unless it is already there; returns (path, size, downloaded)."""
    dest = assert_allowed_checkpoint(dest)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest, dest.stat().st_size, False
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.part')
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for chunk in r.iter_content(chunk_size=1 << 22):
                f.write(chunk)
    size = tmp.stat().st_size
    if size < min_bytes:
        raise IOError(f'{url} gave {size} bytes; expected a checkpoint of at least {min_bytes}')
    tmp.replace(dest)
    return dest, size, True


# ---- installing and describing the package -------------------------------------------------------

def apply_shims():
    """Known API renames DreaMS's code predates. Returns the shims applied.

    matchms 0.32 renamed `ModifiedCosine` to `ModifiedCosineGreedy` with the same constructor and
    `.pair()` output (docs/ENV.md); DreaMS imports the old name and Colab installs a new matchms
    (exp_060's first run stopped on exactly this ImportError).
    """
    applied = []
    try:
        import matchms.similarity as mss
    except ImportError:
        return applied
    if not hasattr(mss, 'ModifiedCosine') and hasattr(mss, 'ModifiedCosineGreedy'):
        mss.ModifiedCosine = mss.ModifiedCosineGreedy
        applied.append('matchms.similarity.ModifiedCosine = ModifiedCosineGreedy')
    return applied


def _forget(import_name):
    for m in [m for m in sys.modules if m == import_name or m.startswith(import_name + '.')]:
        del sys.modules[m]


def installed_versions():
    """{distribution name (lower case): version} for everything currently installed."""
    import importlib.metadata as md
    out = {}
    for dist in md.distributions():
        name = (dist.metadata.get('Name') or '').strip().lower()
        if name:
            out.setdefault(name, dist.version)
    return out


def install(spec, import_name='dreams', max_rounds=40, pip=None, importer=None, frozen=None):
    """Install `spec` and the modules its import reports missing, never changing anything installed.

    `spec` goes in with `--no-deps`. Each missing module is installed under a pip constraints file
    pinning every package already present, so nothing the session has loaded can be upgraded under
    it. exp_060's run: a dependency upgraded pyarrow after pandas had imported it, and every parquet
    write then failed with "scheme 'file' already registered". If the constraints cannot be met,
    that one module goes in with `--no-deps`. Returns the list of installs made; `install.changed`
    lists any package whose version still moved (expected empty).
    """
    import tempfile
    pip = pip or (lambda *args: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *args],
                                               check=True))
    importer = importer or importlib.import_module
    before = installed_versions() if frozen is None else dict(frozen)
    pins = Path(tempfile.mkdtemp(prefix='pins_')) / 'constraints.txt'
    pins.write_text(''.join(f'{n}=={v}\n' for n, v in sorted(before.items())))
    pip('--no-deps', spec)
    added = []
    for _ in range(max_rounds):
        try:
            importer(import_name)
            importer(f'{import_name}.api')
            if frozen is None:
                after = installed_versions()
                install.changed = {n: (v, after.get(n)) for n, v in before.items() if after.get(n) != v}
            return added
        except ModuleNotFoundError as exc:
            missing = (exc.name or '').split('.')[0]
            if not missing or missing in NEVER_INSTALL or missing in added:
                raise
            name = PIP_NAMES.get(missing, missing)
            try:
                pip('-c', str(pins), name)
            except subprocess.CalledProcessError:
                pip('--no-deps', name)            # its pins conflict with ours: take the module alone
            added.append(missing)
        except ImportError:
            # a renamed name inside an installed package ("cannot import name ..."): shim it once
            shims = apply_shims()
            if not shims or 'shims' in added:
                raise
            added.append('shims')
        _forget(import_name)
        importlib.invalidate_caches()
    raise RuntimeError(f'{import_name} still does not import after installing {added}')


install.changed = {}


def describe(module_name='dreams.api'):
    """{name: signature} of the public callables of the installed DreaMS API (printed by cell)."""
    mod = importlib.import_module(module_name)
    out = {}
    for name in sorted(dir(mod)):
        if name.startswith('_'):
            continue
        obj = getattr(mod, name)
        if callable(obj):
            try:
                out[name] = str(inspect.signature(obj))
            except (TypeError, ValueError):
                out[name] = '(signature unavailable)'
    return out


# ---- spectra -> MGF -> embeddings ----------------------------------------------------------------

def write_mgf(spectra, path):
    """spectra: iterable of (mzs, intensities, precursor_mz). One BEGIN/END IONS block each."""
    path = Path(path)
    lines = []
    for i, (mz, inten, prec) in enumerate(spectra):
        mz, inten = np.asarray(mz, dtype=float), np.asarray(inten, dtype=float)
        ok = np.isfinite(mz) & np.isfinite(inten) & (mz > 0) & (inten > 0)
        mz, inten = mz[ok], inten[ok]
        if not len(mz):                         # DreaMS needs at least one peak; keep the row count
            mz, inten = np.array([float(prec) if np.isfinite(prec) else 100.0]), np.array([1.0])
        order = np.argsort(mz, kind='stable')
        lines += ['BEGIN IONS', f'TITLE=s{i}', f'PEPMASS={float(prec):.6f}', 'CHARGE=1+']
        lines += [f'{a:.6f} {b:.6g}' for a, b in zip(mz[order], inten[order])]
        lines.append('END IONS')
    path.write_text('\n'.join(lines) + '\n')
    return path


def to_msdata(spectra, hdf5_path, du):
    """spectra -> a DreaMS `MSData`, numeric columns only, without the MGF reader.

    DreaMS's MGF path adds text columns (`TITLE`, `file_name`) and converts them for HDF5 only when
    they are `object` dtype; pandas 3 stores text as its own `str` dtype, so h5py raises
    "Object dtype has no native HDF5 equivalent" (found running DreaMS locally, 2026-11-04). It also
    parsed `PEPMASS=300.000000` as the integer 300. Building the frame here avoids both: a (2, n)
    peak array per spectrum (DreaMS's own layout), a float precursor m/z and an integer charge.
    """
    peaks, precs = [], []
    for mz, inten, prec in spectra:
        mz, inten = np.asarray(mz, dtype=float), np.asarray(inten, dtype=float)
        ok = np.isfinite(mz) & np.isfinite(inten) & (mz > 0) & (inten > 0)
        mz, inten = mz[ok], inten[ok]
        prec = float(prec) if np.isfinite(prec) and prec > 0 else 100.0
        if not len(mz):                           # DreaMS needs one peak; keep the row count
            mz, inten = np.array([prec]), np.array([1.0])
        order = np.argsort(mz, kind='stable')
        peaks.append(np.stack([mz[order], inten[order] / inten.max()]))
        precs.append(prec)
    frame = pd.DataFrame({'spectrum': peaks, 'precursor_mz': np.asarray(precs, dtype=float),
                          'charge': np.ones(len(precs), dtype=np.int64)})
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):          # DreaMS prints a line per load
        return du.MSData.from_pandas(frame, hdf5_pth=Path(hdf5_path), in_mem=True)


def _as_matrix(result, n):
    """Coerce whatever the API returned into an (n, d) float32 array, or raise."""
    if isinstance(result, dict):
        for key in ('embeddings', 'embedding', 'DreaMS_embedding', 'preds', 'predictions'):
            if key in result:
                result = result[key]
                break
    if hasattr(result, 'detach'):
        result = result.detach().cpu().numpy()
    arr = np.asarray(result, dtype=np.float32)
    if arr.ndim == 3:                           # (layers, n, d) or (n, layers, d): take the last layer
        arr = arr[-1] if arr.shape[1] == n else arr[:, -1, :]
    if arr.ndim != 2 or arr.shape[0] != n or arr.shape[1] < 8:
        raise ValueError(f'expected ({n}, d) embeddings, got shape {getattr(arr, "shape", None)}')
    if not np.isfinite(arr).all():
        raise ValueError('embeddings contain NaN or inf')
    return arr


def find_entry_point(package='dreams', name='compute_dreams_predictions'):
    """`name` wherever it lives in the installed package (it is not always in `dreams.api`).

    Returns (function or None, sorted 'module.func(signature)' strings of every callable whose name
    mentions predict / embed / infer), so a miss still prints what the package does offer.
    """
    import pkgutil
    root = importlib.import_module(package)
    found, seen = None, set()
    for info in pkgutil.walk_packages(getattr(root, '__path__', []), package + '.'):
        try:
            mod = importlib.import_module(info.name)
        except Exception:                       # an optional submodule that cannot import here
            continue
        for attr, obj in list(vars(mod).items()):
            if not (callable(obj) and str(getattr(obj, '__module__', '')).startswith(package)):
                continue
            if any(w in attr.lower() for w in ('predict', 'embed', 'infer')):
                try:
                    sig = str(inspect.signature(obj))
                except (TypeError, ValueError):
                    sig = '(?)'
                seen.add(f'{obj.__module__}.{attr}{sig}')
            if attr == name and found is None:
                found = obj
    return found, sorted(seen)


SAFE_GLOBAL_PREFIXES = ('dreams.', 'msml.', 'argparse.', 'pathlib.', 'collections.', 'builtins.', 'numpy.', 'datetime.',
                        'typing.', 'torch.', 'pytorch_lightning.', 'lightning_fabric.', 'lightning.')


def checkpoint_globals(ckpt):
    """Every 'module.name' a torch zip checkpoint pickles, read from its data.pkl without loading it."""
    import pickletools
    import zipfile
    with zipfile.ZipFile(ckpt) as z:
        data = z.read(next(n for n in z.namelist() if n.endswith('data.pkl')))
    return sorted({a.replace(' ', '.') for op, a, _ in pickletools.genops(data) if op.name == 'GLOBAL' and a})


def preallow_checkpoint_globals(ckpt):
    """Allow-list every class the checkpoint names, by its EXACT pickled name, before loading.

    The real ssl_model.ckpt was pickled on Python <= 3.12 and names `pathlib.PosixPath`, which
    Python 3.13 resolves to `pathlib._local.PosixPath`; allow-listing the class alone never matches
    (exp_060's fifth stop). Anything outside SAFE_GLOBAL_PREFIXES raises before torch.load runs.
    """
    import torch
    names = checkpoint_globals(ckpt)
    other = [n for n in names if not n.startswith(SAFE_GLOBAL_PREFIXES)]
    if other:
        raise ValueError(f'checkpoint pickles classes outside the safe list: {other}')
    for n in names:
        mod, _, attr = n.rpartition('.')
        # The real file was written by `msml`, DreaMS's former package name (exp_060's sixth stop):
        # msml.utils.* resolves to the same classes under dreams.utils.*, with no msml install.
        target = 'dreams.' + mod[len('msml.'):] if mod.startswith('msml.') else mod
        obj = getattr(importlib.import_module(target), attr)
        torch.serialization.add_safe_globals([obj, (obj, n)])
    return names


def load_backbone(api, ckpt, model_cls, n_highest_peaks, max_rounds=20):
    """`PreTrainedModel.from_ckpt` under torch >= 2.6's weights_only loading.

    DreaMS stores its hyperparameters as an `argparse.Namespace`, which torch 2.6+ refuses by
    default (exp_060's third stop). Rather than turning safe loading off, each refused global is
    allow-listed only if it is a plain container type from `SAFE_GLOBAL_PREFIXES`; anything else
    is re-raised. Returns (model, allowed globals).
    """
    import pickle
    import re
    import torch
    allowed = []
    if Path(str(ckpt)).is_file():
        try:
            allowed = list(preallow_checkpoint_globals(ckpt))
        except (OSError, KeyError, StopIteration, __import__('zipfile').BadZipFile):
            allowed = []                          # not a zip checkpoint: fall back to the loop below
    for _ in range(max_rounds):
        try:
            return api.PreTrainedModel.from_ckpt(ckpt, model_cls, n_highest_peaks), allowed
        except pickle.UnpicklingError as exc:
            m = re.search(r'Unsupported global: GLOBAL ([\w\.]+)', str(exc))
            if not m or not m.group(1).startswith(SAFE_GLOBAL_PREFIXES) or m.group(1) in allowed:
                raise
            mod, _, name = m.group(1).rpartition('.')
            obj = getattr(importlib.import_module(mod), name)
            # Register under the EXACT name the file uses as well as the class's own: the real
            # checkpoint was pickled on Python <= 3.12 as `pathlib.PosixPath`, which Python 3.13
            # resolves to `pathlib._local.PosixPath`, so allow-listing the class alone never matches.
            torch.serialization.add_safe_globals([obj, (obj, m.group(1))])
            allowed.append(m.group(1))
    raise RuntimeError(f'checkpoint still refuses to load after allow-listing {allowed}')


def make_embedder(ckpt_path, workdir=None, batch_size=256, api=None, model_cls=None, n_highest_peaks=60):
    """A function `spectra -> (n, d) float32` of DreaMS SSL embeddings, from `ssl_model.ckpt` only.

    Uses `dreams.api.dreams_intermediates` (read from the installed api.py, 2026-11-04): it loads the
    checkpoint as the bare pretrained `DreaMS` backbone and returns the last transformer layer's
    precursor-token output, which is the self-supervised representation. `dreams_embeddings` is
    never used: it goes through `ContrastiveHead`, the fine-tuned `embedding_model.ckpt`. The model
    is loaded once; each call writes an MGF to local scratch (not Drive) and removes it.
    """
    import shutil
    import tempfile
    ckpt = assert_allowed_checkpoint(ckpt_path)
    api = api or importlib.import_module('dreams.api')
    for name in ('dreams_intermediates', 'PreTrainedModel', 'DreaMSModel', 'du'):
        if not hasattr(api, name):
            raise RuntimeError(f'dreams.api has no {name}; describe() lists what it has')
    model, allowed = load_backbone(api, ckpt, model_cls or api.DreaMSModel, n_highest_peaks)
    state = {'chosen': dict(call='dreams_intermediates', layer='last', precursor_only=True,
                            n_highest_peaks=n_highest_peaks, ckpt=str(ckpt), safe_globals=allowed),
             'errors': []}

    def embed(spectra):
        spectra = list(spectra)
        tmp = Path(tempfile.mkdtemp(prefix='dreams_', dir=workdir if workdir and Path(workdir).is_dir() else None))
        try:
            msdata = to_msdata(spectra, tmp / 'batch.hdf5', api.du)
            out = api.dreams_intermediates(model, msdata, precursor_only=True, batch_size=batch_size,
                                           progress_bar=False, n_highest_peaks=n_highest_peaks,
                                           compute_attn_matrices=False, compute_embeddings=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return _as_matrix(out, len(spectra))

    embed.state = state
    return embed


def embed_all(embed, spectra, chunk=4096, progress=lambda it, **kw: it):
    """Embed a long list in chunks (L2-normalised float16 rows, ready for cosine by dot product)."""
    spectra = list(spectra)
    out = None
    for start in progress(range(0, len(spectra), chunk), desc='DreaMS embeddings'):
        block = embed(spectra[start:start + chunk])
        block = block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
        if out is None:
            out = np.zeros((len(spectra), block.shape[1]), dtype=np.float16)
        out[start:start + len(block)] = block.astype(np.float16)
    return out if out is not None else np.zeros((0, 0), dtype=np.float16)


# ---- which library spectra to embed --------------------------------------------------------------

def pick_library_rows(lib, keys, per_key):
    """Up to `per_key` spectra per key, spread over libraries (one per library first, most peaks).

    Spreading matters: a query spectrum can never be scored against its own library, so a key
    whose kept spectra all came from one library would be invisible to every query from it.
    """
    sub = lib[lib.canonical_key.isin(set(keys))].copy()
    if not len(sub):
        return sub
    sub['_peaks'] = pd.to_numeric(sub.num_peaks, errors='coerce').fillna(0)
    sub = sub.sort_values(['canonical_key', 'ingest_lib', '_peaks'], ascending=[True, True, False],
                          kind='stable')
    sub['_lib_rank'] = sub.groupby(['canonical_key', 'ingest_lib'], sort=False).cumcount()
    sub = sub.sort_values(['canonical_key', '_lib_rank', '_peaks'], ascending=[True, True, False],
                          kind='stable')
    return sub.groupby('canonical_key', sort=True).head(per_key).drop(columns=['_peaks', '_lib_rank'])


# ---- features --------------------------------------------------------------------------------------

def group_features(query, scenario, slate_keys, q_vecs, q_libs, lib_index, lib_vecs, lib_libs):
    """DreaMS features for one group: {key: (sim, has)} → frame with FEATURES.

    `lib_index` maps key -> array of row numbers into `lib_vecs` / `lib_libs`. The query's own
    library is excluded per query spectrum, and in the not-in-library scenario the answer's own
    spectra are excluded entirely (the class-2 stand-in), exactly as Layer A does.
    """
    rows = []
    q_vecs = np.asarray(q_vecs, dtype=np.float32)
    for key in slate_keys:
        idx = lib_index.get(key)
        if idx is None or (scenario == 'not_in_library' and key == query) or not len(q_vecs):
            rows.append((key, math.nan, 0.0))
            continue
        sims = q_vecs @ np.asarray(lib_vecs[idx], dtype=np.float32).T          # (n_query, n_lib)
        allowed = np.asarray(lib_libs)[idx][None, :] != np.asarray(q_libs)[:, None]
        if not allowed.any():
            rows.append((key, math.nan, 0.0))
            continue
        rows.append((key, float(sims[allowed].max()), 1.0))
    frame = pd.DataFrame(rows, columns=['key', 'd_sim', 'd_has'])
    top = frame.d_sim.max()
    frame['d_top'] = top if np.isfinite(top) else math.nan
    frame['d_gap'] = frame.d_top - frame.d_sim
    frame['d_rank'] = frame.d_sim.rank(ascending=False, method='first')
    frame.loc[frame.d_has == 0, 'd_rank'] = math.nan
    return frame[['key', *FEATURES]]


def merge_features(stacked, per_group):
    """Left-join {group: feature frame} onto the stacked slates; absent rows get NaN / d_has 0."""
    parts = [f.assign(group=g) for g, f in per_group.items() if len(f)]
    feats = (pd.concat(parts, ignore_index=True) if parts
             else pd.DataFrame(columns=['group', 'key', *FEATURES]))
    out = stacked.merge(feats, on=['group', 'key'], how='left', validate='one_to_one')
    out['d_has'] = out.d_has.fillna(0.0)
    return out


def own_order(per_group_frame):
    """Keys by DreaMS similarity alone (the 'DreaMS-as-Layer-A' arm), ties by key."""
    f = per_group_frame[per_group_frame.d_has > 0]
    return [k for k, _ in sorted(zip(f.key, f.d_sim), key=lambda t: (-t[1], t[0]))]
