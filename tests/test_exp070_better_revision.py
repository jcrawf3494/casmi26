"""Static reproducibility guard for source-controlled exp_070 Better revision."""
import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "notebooks" / "exp_070_combined-real-synthetic-fingerprint_v2.ipynb"


def test_exp070_v2_fixed_better_configuration():
    assert V2.is_file()
    assert not (ROOT / "notebooks" / "exp_070_combined-real-synthetic-fingerprint.ipynb").exists()
    notebook = json.loads(V2.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    header = "".join(notebook["cells"][0]["source"])
    assert "## Changelog" in header and "v2 (2026-11-06)" in header
    code = "".join(notebook["cells"][2]["source"])
    tree = ast.parse(code)
    call = next(n.value for n in tree.body
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in n.targets))
    cfg = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    assert cfg["revision"] == "v2"
    assert cfg["tier"] == "Better"
    assert cfg["exp069_version"] == "v1"
    assert cfg["synthetic_run"] == "20261106-0247"
    assert cfg["min_report_keys"] == 900
    assert "min_synthetic=9000" in code and "steps=1200" in code
    assert "len(REPORT_KEYS)>=CONFIG['min_report_keys']" in "".join(notebook["cells"][5]["source"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("execution_count") is None and not cell.get("outputs")
            ast.parse("".join(cell["source"]))
