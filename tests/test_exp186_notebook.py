"""Tests for tools/exp186_notebook.py (Exp_186 and Exp_187)."""
import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import exp186_notebook as en  # noqa: E402


def _base(last="df.to_csv('submission.csv')\n"):
    cell = lambda text: {"cell_type": "code", "metadata": {}, "outputs": [{"x": 1}], "execution_count": 2,
                         "source": text.splitlines(keepends=True)}
    return {"cells": [cell("ROOT = '/kaggle/working'\n"), cell(last)],
            "metadata": {"kaggle": {"dataSources": [1]}}, "nbformat": 4, "nbformat_minor": 4}


def _overlay():
    return json.loads(en.OVERLAY.read_text(encoding="utf-8"))


@pytest.mark.parametrize("exp_id", list(en.ARMS))
def test_build_appends_one_guarded_add_on_with_the_arm_config(exp_id):
    cfg = json.loads((ROOT / "configs" / f"{exp_id}.json").read_text())
    nb = en.build(_base(), _overlay(), cfg)
    head, *middle, add_on = nb["cells"]
    assert "**Author** J" in "".join(head["source"]) and "".join(head["source"]).startswith(f"# {exp_id} ")
    assert len(middle) == 2 and all(c["outputs"] == [] for c in middle)
    text = "".join(add_on["source"])
    ast.parse(text)
    assert "exec(compile(r'''" in text and "EXP186_LOADER_ERROR is None" in text
    tree = ast.parse(text)
    assigned = [n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "EXP186_CONFIG" for t in n.targets)]
    assert len(assigned) == 1 and ast.literal_eval(assigned[0]) == cfg
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_build_refuses_a_base_that_does_not_end_with_its_submission():
    with pytest.raises(ValueError):
        en.build(_base(last="print('figures')\n"), _overlay(), json.loads((ROOT / "configs" / "exp_186.json").read_text()))


def test_arms_differ_only_in_mode_margin_and_id():
    a = json.loads((ROOT / "configs" / "exp_186.json").read_text())
    b = json.loads((ROOT / "configs" / "exp_187.json").read_text())
    assert (a["rerank"]["mode"], b["rerank"]["mode"]) == ("rank1", "group")
    a["rerank"].pop("mode"), b["rerank"].pop("mode"), a["rerank"].pop("margin"), b["rerank"].pop("margin")
    a.pop("exp_id"), b.pop("exp_id")
    assert a == b
