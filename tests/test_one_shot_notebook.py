"""Tests for tools/one_shot_notebook.py and the failure-safe exp_177 overlay cells."""
import json
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import apex_board_notebooks as abn  # noqa: E402
import one_shot_notebook as osn  # noqa: E402


def _code(text):
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": text.splitlines(keepends=True)}


STAGE7 = ("def _apex_extlib_overlay(work, inp):\n"
          "  if True:\n"
          "    try:\n"
          + abn.EXT2_LOAD
          + "      n2 = len(meta2_df)\n"
          + abn.EXT2_LOOP
          + "          mode = 1\n"
          "        except Exception:\n"
          "          continue\n"
          "    except Exception as e:\n"
          "      print(e)\n")


def _base(with_flags=True):
    config = "ENABLE_EXTLIB2 = False\nEXTLIB_CROSS_ADDUCT = False\n" if with_flags else "OTHER = 1\n"
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["# public base\n"]},
             _code(config), _code(STAGE7 if with_flags else "x = 1\n"),
             _code("df.to_csv('/kaggle/working/submission.csv', index=False)\n"),
             _code("# figures only\n")]
    return {"cells": cells, "metadata": {"kaggle": {"dataSources": [{"sourceType": "competition", "sourceId": 1}]}},
            "nbformat": 4, "nbformat_minor": 4}


def _overlay():
    return json.loads(osn.OVERLAY.read_text(encoding="utf-8"))


def _text(nb, marker):
    return "".join(next(c for c in nb["cells"] if marker in "".join(c["source"]))["source"])


def test_assembly_keeps_the_base_through_its_submission_then_appends_our_cells():
    nb = osn.assemble(_base(), _overlay(), 3)
    firsts = ["".join(c["source"]).splitlines()[0] for c in nb["cells"]]
    assert firsts[0].startswith("# exp_177") and firsts[1].startswith("# [cell 01]")
    assert "# figures only" not in firsts
    assert firsts[-4].startswith("# [cell 00] casmi loader") and firsts[-1].startswith("# [cell 04]")
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_insert_point_must_write_the_submission():
    with pytest.raises(ValueError):
        osn.assemble(_base(), _overlay(), 1)


def test_base_edits_switch_flags_and_add_the_nist_screen():
    nb = osn.assemble(_base(), _overlay(), 3)
    report = osn.apply_base_edits(nb, {"extlib2": True, "cross_adduct": True})
    assert report["extlib2"] == "False -> True" and report["cross_adduct"] == "False -> True"
    config = _text(nb, "ENABLE_EXTLIB2 = ")
    assert "ENABLE_EXTLIB2 = True" in config and "EXTLIB_CROSS_ADDUCT = True" in config
    assert abn.EXT2_SKIP in _text(nb, "def _apex_extlib_overlay(")
    assert "".join(nb["cells"][2]["source"]).startswith("# [cell 00c] ExtLib2")


def test_base_without_the_switches_is_left_alone():
    nb = osn.assemble(_base(with_flags=False), _overlay(), 3)
    report = osn.apply_base_edits(nb, {"extlib2": True, "cross_adduct": True})
    assert report == {"extlib2": "absent in base", "cross_adduct": "absent in base"}


def test_overlay_config_names_exp_177_and_base_edits():
    cfg = osn.overlay_config(_overlay())
    assert cfg["exp_id"] == "exp_177" and cfg["overlay"] is True and cfg["runtime_hours"] <= 8.5
    assert set(cfg["base_edits"]) <= osn.BASE_EDIT_KEYS
    assert json.loads((ROOT / "configs" / "exp_177.json").read_text())["base_edits"] == cfg["base_edits"]


def _cell(marker):
    return _text(_overlay(), marker)


@pytest.mark.parametrize("failure,status", [(RuntimeError("boom"), "error_base_list_kept"),
                                            (TimeoutError("late"), "timeout_base_list_kept")])
def test_overlay_failure_keeps_the_base_list(tmp_path, monkeypatch, failure, status):
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")

    def run(*args, **kwargs):
        raise failure

    import os
    import traceback
    scope = {"APEX_BOARD_CONFIG": {"exp_id": "exp_177", "overlay": True, "runtime_hours": 8.6},
             "APEX_BOARD_READY": True, "APEX_BOARD_SETUP_ERROR": None, "APEX_BOARD_STARTED": time.monotonic(),
             "APEX_BOARD_WORK": tmp_path, "APEX_BOARD_COMP": tmp_path, "APEX_BOARD_CATALOGUE": None,
             "APEX_BOARD_LIBRARY": None, "apex_board_os": os, "apex_board_tb": traceback, "apex_board_time": time,
             "apex_board_overlay": types.SimpleNamespace(run=run)}
    exec(_cell("# [cell 03]"), scope)
    assert scope["APEX_BOARD_REPORT"]["status"] == status
    assert failure.args[0] in scope["APEX_BOARD_REPORT"]["error"]


def test_paste_cell_is_one_parseable_cell_with_a_guarded_loader(monkeypatch, tmp_path):
    text = osn.paste_cell(_overlay())
    assert "APEX_BOARD_LOADER_ERROR is None" in text and "except BaseException" in text
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.chdir(tmp_path)
    scope = {"__name__": "__main__"}
    exec(compile(text, "paste", "exec"), scope)
    assert scope["APEX_BOARD_LOADER_ERROR"] and scope["APEX_BOARD_REPORT"]["status"] == "setup_failed_base_list_kept"


def test_setup_failure_skips_the_overlay(monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    scope = {"APEX_BOARD_CONFIG": {"exp_id": "exp_177", "overlay": True, "runtime_hours": 8.6}}
    exec(_cell("# [cell 02]"), scope)
    assert scope["APEX_BOARD_READY"] is False and "Kaggle only" in scope["APEX_BOARD_SETUP_ERROR"]
    exec(_cell("# [cell 03]"), scope)
    assert scope["APEX_BOARD_REPORT"]["status"] == "setup_failed_base_list_kept"
