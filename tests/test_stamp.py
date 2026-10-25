"""Tests for casmi.stamp — the generated cell 00 that carries src/casmi/ inside a notebook."""
import json
import subprocess
import sys

from casmi import stamp


def _nb(tmp_path, cells):
    p = tmp_path / "nb.ipynb"
    p.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    return p


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _code(text):
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": [text]}


def test_stamp_inserts_before_first_code_cell_and_is_idempotent(tmp_path):
    p = _nb(tmp_path, [_md("# header"), _code("CONFIG = {}")])
    assert stamp.stamp_notebook(p) is True
    cells = json.loads(p.read_text())["cells"]
    assert "".join(cells[1]["source"]).startswith(stamp.MARKER)
    assert "".join(cells[2]["source"]) == "CONFIG = {}"
    assert stamp.stamp_notebook(p) is False                     # second run: nothing to change
    assert stamp.stamped_hash(json.loads(p.read_text())) == stamp.code_hash(stamp.package_files())


def test_restamp_replaces_a_stale_cell(tmp_path):
    p = _nb(tmp_path, [_md("# header"), _code("x = 1")])
    stamp.stamp_notebook(p, {"paths.py": "OLD = 1\n"})
    assert stamp.main(["--check", str(p)]) == 1                 # stale against the real src/casmi/
    stamp.stamp_notebook(p)
    assert stamp.main(["--check", str(p)]) == 0
    assert len(json.loads(p.read_text())["cells"]) == 3         # replaced in place, not duplicated


def test_stamped_cell_makes_casmi_importable_without_the_repo(tmp_path):
    files = stamp.package_files()
    assert "stamp.py" not in files and "paths.py" in files
    script = tmp_path / "run_cell00.py"
    script.write_text(stamp.render_cell(files)
                      + "\nfrom casmi import paths, dupcheck, layer_a, metric, submission\n"
                        "print(paths.__file__)\n")
    out = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp_path,
                         capture_output=True, text=True, check=True).stdout
    assert f"casmi_{stamp.code_hash(files)}" in out


def test_awkward_source_text_round_trips(tmp_path):
    files = {"tricky.py": "S = '''a \"b\" \\\\n c'''\nT = 'é ✓'\n", "__init__.py": ""}
    ns = {}
    # Cell 00 deletes every `casmi*` entry from sys.modules and puts its own copy at sys.path[0]
    # (render_cell), which is right inside a notebook and poison in-process: without this restore
    # every later test imports the two-file package above instead of src/casmi/.
    saved_path, saved_modules = list(sys.path), dict(sys.modules)
    try:
        exec(stamp.render_cell(files), ns)
        assert ns["CASMI_FILES"] == files
    finally:
        sys.path[:] = saved_path
        sys.modules.clear()
        sys.modules.update(saved_modules)
