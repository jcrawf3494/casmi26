# [cell 02] SETUP — Colab ONLY. Runtime is checked with markers unique to each platform:
#   Colab  = /var/colab/hostname exists (the exact check google.colab.drive.mount makes)
#   Kaggle = KAGGLE_KERNEL_RUN_TYPE is set (the exact check kagglehub makes)
# NOT markers: /kaggle/input (Colab mounts Kaggle datasets there via kagglehub) and
# `import google.colab` (the Kaggle image ships that package).
import os, sys, time, pathlib, importlib, functools
T_START = time.time()
ON_COLAB = os.path.exists('/var/colab/hostname')
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
print(f"  runtime markers: colab={ON_COLAB} · kaggle={ON_KAGGLE} · "
      f"/kaggle/input present={os.path.isdir('/kaggle/input')} (not used)")
assert ON_COLAB and not ON_KAGGLE, (
    f'exp_009 runs on Colab only (matchms + the exp_004 Drive cache); '
    f'markers say colab={ON_COLAB}, kaggle={ON_KAGGLE}')
from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/casmi26')
SRC = str(DRIVE_ROOT / 'src')
assert os.path.isdir(os.path.join(SRC, 'casmi')), f'{SRC}/casmi not found — sync src/ to Drive'
if SRC not in sys.path:
    sys.path.insert(0, SRC)
importlib.invalidate_caches()
get_ipython().system("pip -q install 'rdkit==2026.03.3' matchms pandas pyarrow tqdm")

import casmi, rdkit
from casmi import paths, dupcheck
# The synced casmi/paths.py reads /kaggle/input as "Kaggle", so on a Colab VM that has it, every
# path points at /kaggle/... Pin the Drive paths here so this run is right whichever paths.py is synced.
if paths.ENV != 'colab':
    print(f"  casmi.paths guessed ENV={paths.ENV!r} — overriding to the Colab Drive paths")
    paths.ENV, paths.DRIVE_ROOT, paths.WORK = 'colab', DRIVE_ROOT, DRIVE_ROOT
    paths.COMP = DRIVE_ROOT / 'data' / 'competition'
    paths.TRAIN_PARQUET, paths.TEST_PARQUET = paths.COMP / 'train.parquet', paths.COMP / 'test.parquet'
    paths.CKPTS, paths.CANDIDATES = DRIVE_ROOT / 'ckpts', DRIVE_ROOT / 'candidates'
assert paths.TRAIN_PARQUET.exists() and paths.TEST_PARQUET.exists(), \
    f'competition parquets not found under {paths.COMP}'
assert rdkit.__version__ == '2026.03.3', f'rdkit {rdkit.__version__} != pinned 2026.03.3 (§0.3)'
import pandas as pd
from tqdm.auto import tqdm
import matchms
from matchms import Spectrum
try:                                    # matchms <= 0.31 (docs/ENV.md)
    from matchms.similarity import ModifiedCosine
    MOD_COSINE_NAME = 'ModifiedCosine'
except ImportError:                     # matchms >= 0.32 renamed it
    from matchms.similarity import ModifiedCosineGreedy as ModifiedCosine
    MOD_COSINE_NAME = 'ModifiedCosineGreedy'

OUT = pathlib.Path(paths.CKPTS) / CONFIG['exp_id']
OUT.mkdir(parents=True, exist_ok=True)
UP = pathlib.Path(paths.CKPTS) / CONFIG['upstream_exp']
assert (UP / 'canonical_keys.parquet').exists(), \
    f"missing {UP / 'canonical_keys.parquet'} — run exp_004_cv-harness_v2 at tier=Best first"

def atomic_save(df, name):
    """Write a table to the permanent Drive folder (rules §4)."""
    path = OUT / name
    tmp = str(path) + '.tmp'
    (df.to_parquet(tmp, index=False) if name.endswith('.parquet') else df.to_csv(tmp, index=False))
    os.replace(tmp, str(path)); os.sync()
    return path

print(f"[cell 02 done] {time.time()-T_START:.1f}s · env={paths.ENV} · rdkit={rdkit.__version__} · "
      f"matchms={matchms.__version__} ({MOD_COSINE_NAME}) · casmi={os.path.dirname(casmi.__file__)} · out={OUT}")
