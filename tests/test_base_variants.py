"""Tests for tools/base_variants.py (Exp_179–182)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import base_variants as bv  # noqa: E402


def _code(text):
    return {"cell_type": "code", "metadata": {}, "outputs": [{"x": 1}], "execution_count": 3,
            "source": text.splitlines(keepends=True)}


def _base():
    return {"cells": [_code("NLC_ON = True\nNLC_RANK1 = False\n"),
                      _code("AGREE_ON = True\nAGREE_W = 0.5\n"),
                      _code("f([a, b], [0.5, 0.5], top_n=25, min_covered=2)\n")],
            "metadata": {"kaggle": {"dataSources": [1, 2]}}, "nbformat": 4, "nbformat_minor": 4}


@pytest.mark.parametrize("tag", list(bv.VARIANTS))
def test_each_variant_changes_only_its_lines_and_adds_a_j_header(tag):
    nb = bv.build(_base(), tag, bv.VARIANTS[tag])
    head = "".join(nb["cells"][0]["source"])
    assert head.startswith(f"# exp_{tag[3:6]} ") and "**Author** J" in head
    text = "".join("".join(c["source"]) for c in nb["cells"][1:])
    for old, new in bv.VARIANTS[tag]["edits"]:
        assert new in text and old not in text
    untouched = {e for spec in bv.VARIANTS.values() for e in spec["edits"]} - set(bv.VARIANTS[tag]["edits"])
    for old, _ in untouched:
        assert old in text
    assert all(c.get("outputs") == [] for c in nb["cells"] if c["cell_type"] == "code")
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_a_missing_switch_stops_the_build():
    base = _base()
    base["cells"][0]["source"] = ["NLC_ON = True\n"]
    with pytest.raises(ValueError):
        bv.build(base, "exp179_nlc-rank1", bv.VARIANTS["exp179_nlc-rank1"])
