"""Single source of truth for paths. Works on Colab (Drive), Kaggle, and local.

Environment detection is POSITIVE, not inferred from a directory's absence:
some Colab images contain a stray /kaggle/input, so we must detect Colab by the
google.colab module (which exists only on Colab) before falling back to Kaggle.
"""
import os
from pathlib import Path

# --- detect Colab positively: google.colab imports only on Colab ---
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
elif os.path.exists("/kaggle/input"):
    ENV = "kaggle"
    COMP = Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra")
    WORK = Path("/kaggle/working")
else:
    ENV = "local"
    DRIVE_ROOT = Path(__file__).resolve().parents[2] / "data"
    COMP = DRIVE_ROOT / "competition"
    WORK = DRIVE_ROOT

TRAIN_PARQUET = COMP / "train.parquet"
TEST_PARQUET = COMP / "test.parquet"
CKPTS = WORK / "ckpts"
CANDIDATES = WORK / "candidates"   # mass-indexed COCONUT / PubChem parquets