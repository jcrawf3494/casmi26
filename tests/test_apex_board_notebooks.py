"""Tests for the Apex edits in tools/apex_board_notebooks.py (Exp_174 onward)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import apex_board_notebooks as abn  # noqa: E402


def _code(text):
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": text.splitlines(keepends=True)}


CONFIG = "ENABLE_EXTLIB2 = False        # gate\nEXTLIB_CROSS_ADDUCT = False   # gate\nOTHER = 1\n"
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
LINKED = ("def i1_run(work):\n    open('submission_pre_i1.csv')\n"
          + abn.LINKED_CALL
          + "except Exception:\n    raise\n")


def _notebook():
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# header\n"]},
                      _code("# preflight\n"), _code("# config\n"), _code(CONFIG),
                      _code(STAGE7), _code(LINKED)]}


def _text(nb, marker):
    return "".join(next(c for c in nb["cells"] if marker in "".join(c["source"]))["source"])


def test_linked_analogues_off_keeps_definitions_and_drops_the_call():
    nb = _notebook()
    abn.apply_apex_edits(nb, {"linked_analogues": False})
    text = _text(nb, "def i1_run(")
    assert "submission_pre_i1.csv" in text and "i1_run(_i1_root)" not in text
    assert "switched off" in text
    assert _text(nb, "ENABLE_EXTLIB2 = ") == CONFIG


def test_extlib2_and_cross_adduct_flags_screen_and_check_cell():
    nb = _notebook()
    abn.apply_apex_edits(nb, {"linked_analogues": False, "extlib2": True, "cross_adduct": True})
    config = _text(nb, "ENABLE_EXTLIB2 = ")
    assert "ENABLE_EXTLIB2 = True" in config and "EXTLIB_CROSS_ADDUCT = True" in config
    stage7 = _text(nb, "def _apex_extlib_overlay(")
    assert "rule 750330" in stage7 and abn.EXT2_SKIP in stage7
    assert "".join(nb["cells"][2]["source"]).startswith("# [cell 00c] ExtLib2")


def test_extlib2_without_cross_adduct_leaves_that_flag():
    nb = _notebook()
    abn.apply_apex_edits(nb, {"extlib2": True, "cross_adduct": False})
    assert "EXTLIB_CROSS_ADDUCT = False" in _text(nb, "ENABLE_EXTLIB2 = ")


def test_an_edit_that_does_not_match_stops_assembly():
    nb = _notebook()
    nb["cells"][4]["source"] = ["def _apex_extlib_overlay(work, inp):\n    pass\n"]
    with pytest.raises(ValueError):
        abn.apply_apex_edits(nb, {"extlib2": True})


@pytest.mark.parametrize("name,expected", [
    ("exp_174_apex-linked-off.ipynb", {"linked_analogues": False}),
    ("exp_175_apex-extlib2.ipynb", {"linked_analogues": False, "extlib2": True, "cross_adduct": False}),
    ("exp_176_apex-extlib2-cross-adduct.ipynb", {"linked_analogues": False, "extlib2": True, "cross_adduct": True}),
    ("exp_164_apex-family-catalogue.ipynb", {}),
])
def test_edits_are_read_from_the_overlay_config(name, expected):
    overlay = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    assert abn.apex_edits(overlay) == expected
    exp_id = name[:7]
    config = ROOT / "configs" / f"{exp_id}.json"
    if expected:
        assert json.loads(config.read_text())["apex_edits"] == expected
