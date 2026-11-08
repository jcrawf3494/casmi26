"""Single source of truth for paths. Works on Colab (Drive), Kaggle, and local.

The platform is identified ONLY by the two markers that exist on exactly one platform
(rules.md §1.3a, docs/ENV.md "Runtime contract"):
  - Kaggle: the KAGGLE_KERNEL_RUN_TYPE env var (the check kagglehub itself uses).
  - Colab:  the file /var/colab/hostname (the check google.colab.drive.mount itself uses).
Never use `/kaggle/input` (Colab mounts Kaggle datasets there) or `import google.colab`
(the Kaggle image ships that package) — each has misrouted a run on the other platform.
"""
import os
from pathlib import Path

ON_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
ON_COLAB = os.path.exists("/var/colab/hostname")

if ON_KAGGLE:
    ENV = "kaggle"
    COMP = Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra")
    WORK = Path("/kaggle/working")
elif ON_COLAB:
    ENV = "colab"
    DRIVE_ROOT = Path("/content/drive/MyDrive/casmi26")
    COMP = DRIVE_ROOT / "data" / "competition"
    WORK = DRIVE_ROOT
else:
    ENV = "local"
    DRIVE_ROOT = Path(__file__).resolve().parents[2] / "data"
    COMP = DRIVE_ROOT / "competition"
    WORK = DRIVE_ROOT

TRAIN_PARQUET = COMP / "train.parquet"
TEST_PARQUET = COMP / "test.parquet"
CKPTS = WORK / "ckpts"
CANDIDATES = WORK / "candidates"   # mass-indexed COCONUT / PubChem parquets

# Fast disposable mirrors for training arrays; durable outputs always use CKPTS.
import tempfile
SCRATCH = Path(tempfile.gettempdir()) / 'casmi26-scratch'
