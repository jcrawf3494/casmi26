"""Single source of truth for paths. Works on Colab (Drive), Kaggle, and local.

Environment detection is POSITIVE, and Kaggle is checked FIRST. The Kaggle image
ALSO ships the `google.colab` package, so `import google.colab` is a false positive
there (it succeeds on Kaggle). Detecting Kaggle first — by /kaggle/input or the
KAGGLE_KERNEL_RUN_TYPE env var — rules Kaggle out before the google.colab import is
ever consulted, so a Kaggle run can never be mistaken for Colab. See docs/ENV.md.
"""
import os
from pathlib import Path

_IN_KAGGLE = os.path.isdir("/kaggle/input") or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))

if _IN_KAGGLE:
    ENV = "kaggle"
    COMP = Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra")
    WORK = Path("/kaggle/working")
else:
    # Not Kaggle — now the google.colab import is a reliable Colab signal.
    try:
        import google.colab  # noqa: F401
        _IN_COLAB = True
    except ImportError:
        _IN_COLAB = False
    if _IN_COLAB:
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