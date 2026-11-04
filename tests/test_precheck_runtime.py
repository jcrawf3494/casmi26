"""Tests for the notebook-precheck runtime-contract pass (rules.md §1.3a)."""
import importlib.util
import json
import pathlib

import pytest

from casmi import stamp

_SCRIPT = (pathlib.Path(__file__).resolve().parents[1]
           / ".claude/skills/notebook-precheck/scripts/check_notebook.py")
_spec = importlib.util.spec_from_file_location("check_notebook", _SCRIPT)
check_notebook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_notebook)

CONFIG = "CONFIG = dict(exp_id='exp_X', runs_on='colab')\nprint(CONFIG)\n"
GUARD = """import os
ON_COLAB = os.path.exists('/var/colab/hostname')
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
assert RUNTIME == CONFIG['runs_on']
from google.colab import drive
drive.mount('/content/drive')
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
print(paths.ENV)
"""


def _errors(tmp_path, *cells, stamped=True):
    if stamped:
        cells = (stamp.render_cell(stamp.package_files()),) + cells
    nb = {"cells": [{"cell_type": "code", "source": c} for c in cells],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    p = tmp_path / "nb.ipynb"
    p.write_text(json.dumps(nb))
    return [f["issue"] for f in check_notebook.check(str(p))["findings"] if f["severity"] == "ERROR"]


def test_canonical_guard_is_clean(tmp_path):
    assert _errors(tmp_path, CONFIG, GUARD) == []


def test_missing_runs_on(tmp_path):
    errs = _errors(tmp_path, "CONFIG = dict(exp_id='exp_X')\nprint(CONFIG)\n", GUARD)
    assert any("runs_on" in e for e in errs)


@pytest.mark.parametrize("probe", ["os.path.isdir('/kaggle/input')", "os.path.exists('/kaggle/input')"])
def test_kaggle_input_as_platform_signal(tmp_path, probe):
    errs = _errors(tmp_path, CONFIG, GUARD + f"IN_KAGGLE = {probe}\nprint(IN_KAGGLE)\n")
    assert any("/kaggle/input" in e for e in errs)


def test_google_colab_import_as_platform_signal(tmp_path):
    sniff = "try:\n    import google.colab\n    IN_COLAB = True\nexcept ImportError:\n    IN_COLAB = False\nprint(IN_COLAB)\n"
    errs = _errors(tmp_path, CONFIG, GUARD + sniff)
    assert any("google.colab" in e for e in errs)


def test_missing_marker_and_paths_assert(tmp_path):
    errs = _errors(tmp_path, CONFIG, "import os\nfrom casmi import paths\nprint(paths.ENV, os.sep)\n")
    assert any("/var/colab/hostname" in e for e in errs)
    assert any("KAGGLE_KERNEL_RUN_TYPE" in e for e in errs)
    assert any("paths.ENV" in e for e in errs)


def test_glob_under_kaggle_input_is_allowed(tmp_path):
    # Kaggle notebooks SEARCH /kaggle/input for attached Datasets; that is not a platform signal.
    cfg = CONFIG.replace("'colab'", "'kaggle'")
    errs = _errors(tmp_path, cfg, GUARD.replace("from google.colab import drive\ndrive.mount('/content/drive')\n", "")
                   + "import glob\nprint(glob.glob('/kaggle/input/*casmi26-wheels*'))\n")
    assert errs == []


def test_unstamped_notebook_that_imports_casmi(tmp_path):
    errs = _errors(tmp_path, CONFIG, GUARD, stamped=False)
    assert any("no cell 00 loader" in e for e in errs)


def _loader_cell(platform, modules, attach=()):
    import sys
    sys.path.insert(0, str(_SCRIPT.parents[4] / "tools"))
    import casmi_code
    return casmi_code.render_cell(platform, list(modules), list(attach))


def test_loader_notebook_is_clean_and_its_text_is_not_read_as_the_guard(tmp_path):
    # rules.md §1.3b (2026-11-04): the loader replaces the embedded copy. It mentions both platform
    # markers itself, so it must not satisfy cell 02's guard check on the notebook's behalf.
    assert _errors(tmp_path, _loader_cell("colab", ["paths"]), CONFIG, GUARD, stamped=False) == []
    errs = _errors(tmp_path, _loader_cell("colab", ["paths"]), CONFIG,
                   "from casmi import paths\nassert paths.ENV == CONFIG['runs_on']\n", stamped=False)
    assert any("runtime guard missing" in e for e in errs)


def test_loader_notebook_with_an_unlisted_import_fails(tmp_path):
    errs = _errors(tmp_path, _loader_cell("colab", ["paths"]), CONFIG,
                   GUARD + "from casmi import metric\n", stamped=False)
    assert any("does not check casmi.metric" in e for e in errs)


def test_frozen_stamp_is_judged_on_itself(tmp_path):
    # rules.md §1.3b.8: an old notebook's copy differing from src/casmi/ is fine; a hand edit is not.
    frozen = stamp.render_cell({"paths.py": "ENV = 'old'\n"})
    assert not any("stale code copy" in e for e in _errors(tmp_path, frozen, CONFIG, GUARD, stamped=False))
    edited = frozen.replace("ENV = 'old'", "ENV = 'hand edit'")
    assert any("edited by hand" in e for e in _errors(tmp_path, edited, CONFIG, GUARD, stamped=False))


@pytest.mark.parametrize("loader", ["SRC = '/content/drive/MyDrive/casmi26/src'",
                                    "_r = glob.glob('/kaggle/input/*casmi26-repo*')"])
def test_retired_casmi_loaders(tmp_path, loader):
    errs = _errors(tmp_path, CONFIG, GUARD + "import glob\n" + loader + "\nprint(_r if '_r' in dir() else SRC)\n")
    assert any("retired" in e for e in errs)


def test_legacy_kaggle_credentials_flagged(tmp_path):
    bad = "import os\nos.environ['KAGGLE_KEY'] = 'x'\nprint('ok')\n"
    errs = _errors(tmp_path, CONFIG, GUARD, bad)
    assert any("legacy Kaggle credential" in e for e in errs)


def test_kgat_token_auth_is_clean(tmp_path):
    good = "import os\nos.environ['KAGGLE_API_TOKEN'] = 'x'\nprint('ok')\n"
    errs = _errors(tmp_path, CONFIG, GUARD, good)
    assert not any("Kaggle credential" in e for e in errs)
