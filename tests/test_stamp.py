"""Tests for casmi.stamp — the generated cell 00 that carries src/casmi/ inside a notebook."""
import json
import pathlib
import subprocess
import sys

import pytest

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


def test_a_hand_edited_cell_00_is_caught_and_a_restamp_repairs_it(tmp_path):
    p = _nb(tmp_path, [_md("# header"), _code("x = 1")])
    stamp.stamp_notebook(p, {"paths.py": "OLD = 1\n"})
    assert stamp.main(["--check", str(p)]) == 0                 # frozen copy: src drift is fine
    nb = json.loads(p.read_text())
    nb["cells"][1]["source"] = ["".join(nb["cells"][1]["source"]).replace("OLD = 1", "OLD = 2")]
    p.write_text(json.dumps(nb))
    assert stamp.main(["--check", str(p)]) == 1                 # edited by hand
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
    out = subprocess.run([sys.executable, "-X", "utf8", "-I", str(script)], cwd=tmp_path,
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


# ---- the slim stamp: a notebook carries only the modules it imports (J, 2026-10-25) ------------

FILES = {"__init__.py": "", "a.py": "from .b import x\n", "b.py": "x = 1\n",
         "c.py": "import casmi.d\n", "d.py": "y = 2\n", "lonely.py": "z = 3\n"}


def _slim_nb(tmp_path, body):
    p = _nb(tmp_path, [_md("# header"), _code(body)])
    stamp.stamp_notebook(p, FILES, stamp.MINIMAL)
    return p, json.loads(p.read_text())


def test_referenced_modules_catches_every_import_shape_the_repo_uses():
    assert stamp.referenced_modules("from casmi import a, b as bb") == {"a", "b"}
    assert stamp.referenced_modules("import casmi.a") == {"a"}
    assert stamp.referenced_modules("from casmi.a import thing") == {"a"}
    assert stamp.referenced_modules("from . import a") == {"a"}
    assert stamp.referenced_modules("from .a import thing") == {"a"}
    # training_runtime reaches for structure_decoder this way, inside a function
    assert "a" in stamp.referenced_modules("def f():\n    __import__('casmi.a')\n")


def test_closure_follows_imports_transitively_and_keeps_the_package_itself():
    assert set(stamp.closure({"a"}, FILES)) == {"__init__.py", "a.py", "b.py"}
    assert set(stamp.closure({"c"}, FILES)) == {"__init__.py", "c.py", "d.py"}


def test_closure_leaves_out_what_nothing_imports():
    assert "lonely.py" not in stamp.closure({"a", "c"}, FILES)


def test_closure_ignores_a_name_the_package_does_not_have():
    assert set(stamp.closure({"a", "not_a_module"}, FILES)) == {"__init__.py", "a.py", "b.py"}


def test_a_slim_notebook_carries_its_imports_and_nothing_else(tmp_path):
    _, nb = _slim_nb(tmp_path, "from casmi import a\n")
    assert set(stamp.stamped_files(nb)) == {"__init__.py", "a.py", "b.py"}
    assert stamp.stamped_mode(nb) == stamp.MINIMAL


def test_cell_00_is_not_read_as_an_import_of_everything_it_carries(tmp_path):
    """Cell 00 names every module it writes; counting those as imports would defeat the point."""
    p, _ = _slim_nb(tmp_path, "from casmi import a\n")
    stamp.stamp_notebook(p, FILES)                 # no mode: keeps whatever it already is
    assert set(stamp.stamped_files(json.loads(p.read_text()))) == {"__init__.py", "a.py", "b.py"}


def test_restamping_without_a_mode_does_not_convert_a_notebook(tmp_path):
    p = _nb(tmp_path, [_md("# header"), _code("from casmi import a\n")])
    stamp.stamp_notebook(p, FILES)                 # full, the pre-2026-10-25 shape
    stamp.stamp_notebook(p, FILES)
    nb = json.loads(p.read_text())
    assert stamp.stamped_mode(nb) == stamp.FULL
    assert set(stamp.stamped_files(nb)) == set(FILES)


def test_a_slim_notebook_is_judged_against_its_own_modules_not_the_package(tmp_path):
    """Adding an unrelated module to src/casmi/ must not make every slim notebook stale."""
    _, nb = _slim_nb(tmp_path, "from casmi import a\n")
    assert stamp.staleness(nb, FILES) is None
    assert stamp.staleness(nb, dict(FILES, brand_new=("q = 1\n"))) is None


def test_a_frozen_notebook_does_not_go_stale_when_src_changes(tmp_path):
    """rules.md §1.3b.8 (2026-11-04): old notebooks run the code they carry; never re-stamped."""
    _, nb = _slim_nb(tmp_path, "from casmi import a\n")
    assert stamp.staleness(nb, dict(FILES, **{"b.py": "x = 99\n"})) is None


def test_a_new_import_with_no_restamp_is_stale_even_though_the_hash_matches(tmp_path):
    """The one failure this mode could add: a module the cells import and cell 00 never wrote."""
    p, _ = _slim_nb(tmp_path, "from casmi import a\n")
    nb = json.loads(p.read_text())
    nb["cells"].append(_code("from casmi import lonely\n"))
    assert stamp.stamped_hash(nb) == stamp.code_hash(stamp.stamped_files(nb))
    why = stamp.staleness(nb, FILES)
    assert why and "lonely.py" in why and "does not carry" in why


def test_a_module_deleted_from_the_package_does_not_break_a_frozen_notebook(tmp_path):
    _, nb = _slim_nb(tmp_path, "from casmi import a\n")
    shrunk = {k: v for k, v in FILES.items() if k != "b.py"}
    assert stamp.staleness(nb, shrunk) is None                  # it still carries b.py itself


def test_the_real_slim_notebooks_run_their_own_cell_00_and_import_what_they_need(tmp_path):
    """exp_046/047/048 for real: write cell 00 to disk in a fresh interpreter, then import."""
    root = pathlib.Path(__file__).resolve().parents[1]
    slim = [p for p in sorted((root / "notebooks").glob("*.ipynb"))
            if stamp.stamped_mode(json.loads(p.read_text(encoding="utf-8"))) == stamp.MINIMAL]
    if not slim:
        pytest.skip("no notebook is on the slim stamp yet")
    for path in slim:
        nb = json.loads(path.read_text(encoding="utf-8"))
        i = stamp.find_cell(nb)
        needed = sorted(set(stamp.notebook_closure(nb)) - set(stamp.ALWAYS))
        script = tmp_path / f"{path.stem}.py"
        script.write_text("".join(nb["cells"][i]["source"]) + "\n"
                          + "\n".join(f"import casmi.{n[:-3]}" for n in needed) + "\n",
                          encoding="utf-8")
        done = subprocess.run([sys.executable, "-X", "utf8", "-I", str(script)], cwd=tmp_path,
                              capture_output=True, text=True)
        assert done.returncode == 0, f"{path.name}: {done.stderr[-2000:]}"


def test_the_readme_lists_every_module_and_the_slim_notebooks():
    text = stamp.readme_text(FILES, pathlib.Path("does-not-exist"))
    for name in FILES:
        assert name in text or name in stamp.ALWAYS
    assert "`lonely.py`" in text              # the inventory is what exists, not what is carried
    assert "None yet" in text                 # no notebook directory to read
