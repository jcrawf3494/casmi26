"""Tests for casmi.paths platform detection (rules.md §1.3a)."""
import importlib
import os

import pytest

from casmi import paths

_real_exists = os.path.exists


def _load(monkeypatch, *, kaggle_env, colab_file, kaggle_input=False):
    """Re-import casmi.paths with faked platform markers."""
    if kaggle_env:
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    else:
        monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    def fake_exists(p):
        if str(p) == "/var/colab/hostname":
            return colab_file
        if str(p) == "/kaggle/input":
            return kaggle_input
        return _real_exists(p)

    monkeypatch.setattr(os.path, "exists", fake_exists)
    monkeypatch.setattr(os.path, "isdir", lambda p: fake_exists(p))
    return importlib.reload(paths)


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    yield
    monkeypatch.undo()
    importlib.reload(paths)


def test_colab_with_stray_kaggle_input_is_colab(monkeypatch):
    # exp_009: Colab mounts Kaggle datasets at /kaggle/input; that must not read as Kaggle.
    p = _load(monkeypatch, kaggle_env=False, colab_file=True, kaggle_input=True)
    assert p.ENV == "colab"
    assert p.CKPTS.as_posix().startswith("/content/drive/MyDrive/casmi26")


def test_kaggle_is_kaggle_even_though_it_ships_google_colab(monkeypatch):
    p = _load(monkeypatch, kaggle_env=True, colab_file=False, kaggle_input=True)
    assert p.ENV == "kaggle"
    assert p.WORK.as_posix() == "/kaggle/working"


def test_neither_marker_is_local(monkeypatch):
    p = _load(monkeypatch, kaggle_env=False, colab_file=False, kaggle_input=True)
    assert p.ENV == "local"
