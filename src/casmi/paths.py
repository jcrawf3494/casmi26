"""Single source of truth for paths. Works on Colab (Drive), Kaggle, and local."""
import os
from pathlib import Path

if os.path.exists("/kaggle/input"):
    ENV = "kaggle"
    COMP = Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra")
    WORK = Path("/kaggle/working")
elif os.path.exists("/content"):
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
