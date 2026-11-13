"""Tests for tools/casmi_code.py — the casmi26-code bundle and the loader cell 00 (rules.md §1.3b)."""
import json
import os
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import casmi_code as cc  # noqa: E402


def _code(text):
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": [text]}


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _nb(path, cells):
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    return path


def test_build_packs_every_runtime_module_and_code_info(tmp_path):
    info = cc.build(tmp_path)
    names = zipfile.ZipFile(tmp_path / "casmi.zip").namelist()
    assert "casmi/metric.py" in names and "casmi/paths.py" in names
    assert "casmi/stamp.py" not in names                       # old cell-00 tooling stays out
    assert "casmi/code_info.json" in names
    assert "casmi/sprint_assets.py" in names
    assert "casmi/sprint_runtime.py" in names
    assert "casmi/baseline_audit.py" in names
    assert "casmi/baseline_audit_runner.py" in names
    assert "casmi/baseline_diagnostics.py" in names
    assert "casmi/baseline_replay.py" in names
    assert "casmi/resources/public_assets.reviewed.json" in names
    assert "casmi/resources/PUBLIC_ASSET_REVIEW.md" in names
    assert set(info) >= {"commit", "built_utc", "modules"}
    assert json.loads((tmp_path / "code_info.json").read_text())["modules"] == info["modules"]


def test_notebook_imports_reads_every_import_form_and_skips_magics():
    nb = {"cells": [
        _code(cc.MARKER + "\nfrom casmi import stamp_should_be_ignored\n"),
        _code("%pip install x\n!ls\nfrom casmi import paths, metric as m\nimport casmi.layer_a\n"),
        _code("from casmi.ranker_prod import fuse\nfrom casmi import (\n    rank_fusion,\n)\n"),
        _code("import pandas as pd\nfrom . import nothing\n"),
        _md("from casmi import not_code"),
    ]}
    assert cc.notebook_imports(nb) == ["layer_a", "metric", "paths", "rank_fusion", "ranker_prod"]


def _kaggle_nb(tmp_path, attach_line="Attach on Kaggle: `casmi26-code`, `casmi26-ranker-b`"):
    return _nb(tmp_path / "k.ipynb", [
        _md(f"# exp_999\n- **{attach_line}**\n"),
        _code("CONFIG = dict(runs_on='kaggle')"),
        _code("from casmi import paths"),
    ])


def test_write_cell_is_first_code_cell_idempotent_and_keeps_attach(tmp_path):
    p = _kaggle_nb(tmp_path)
    assert cc.write_cell(p, attach=["casmi26-ranker-b"]) is True
    nb = json.loads(p.read_text())
    assert cc.find_cell(nb) == 1
    s = cc.cell_settings(nb)
    assert s["CASMI_LOADER"] == "kaggle"
    assert s["CASMI_ATTACH"] == ["casmi26-code", "casmi26-ranker-b"]
    assert s["CASMI_MODULES"] == ["paths"]
    assert cc.write_cell(p) is False                           # attach list kept, nothing changed
    assert cc.check(json.loads(p.read_text())) == []


def test_check_catches_drift(tmp_path):
    p = _kaggle_nb(tmp_path, attach_line="Attach on Kaggle: `casmi26-code`")
    cc.write_cell(p, attach=["casmi26-ranker-b"])
    nb = json.loads(p.read_text())
    nb["cells"].append(_code("from casmi import metric\nfrom casmi import no_such_module"))
    issues = {i for _, i, _ in cc.check(nb)}
    assert any("does not check casmi.metric, casmi.no_such_module" in i for i in issues)
    assert any("differs from cell 00's CASMI_ATTACH" in i for i in issues)
    nb["cells"][2] = _code("CONFIG = dict(runs_on='colab')")
    assert any("kaggle loader but CONFIG runs_on is 'colab'" in i for _, i, _ in cc.check(nb))


def test_competition_header_and_loader_preserve_case_sensitive_mount(tmp_path):
    import ast,glob
    slug='enveda-CASMI26-molecule-id-mass-spectra'
    p=_kaggle_nb(tmp_path,attach_line=f'Attach on Kaggle: `casmi26-code`, `{slug}`')
    cc.write_cell(p,attach=[slug]);nb=json.loads(p.read_text())
    assert cc.check(nb)==[]
    mounted=tmp_path/'input/competitions'/slug;mounted.mkdir(parents=True)
    escaped=(tmp_path/'input').as_posix().replace('{','{{').replace('}','}}')
    text=''.join(nb['cells'][1]['source']).replace('/kaggle/input',escaped)
    function=next(t for t in ast.parse(text).body if isinstance(t,ast.FunctionDef) and t.name=='_attached')
    ns=dict(glob=glob);exec(compile(ast.Module(body=[function],type_ignores=[]),'loader_fixture','exec'),ns)
    assert [Path(p).resolve() for p in ns['_attached'](slug)]==[mounted.resolve()]


def test_check_requires_attach_line_on_kaggle_only(tmp_path):
    p = _nb(tmp_path / "k.ipynb", [_md("# header"), _code("CONFIG = dict(runs_on='kaggle')")])
    cc.write_cell(p)
    assert any("no `Attach on Kaggle:` line" in i for _, i, _ in cc.check(json.loads(p.read_text())))
    p = _nb(tmp_path / "c.ipynb", [_md("# header"), _code("CONFIG = dict(runs_on='colab')")])
    cc.write_cell(p)
    assert cc.check(json.loads(p.read_text())) == []


def test_cell_is_small():
    for platform in ("colab", "kaggle"):
        assert len(cc.render_cell(platform, ["metric", "paths"])) < 4000   # was ~220-690 KB


def _run_kaggle_cell(tmp_path, attach, modules, unpacked=False):
    inp = tmp_path / "kaggle" / "input"
    code = inp / "casmi26-code"
    cc.build(code)
    if unpacked:                                # Kaggle may unpack an uploaded zip server-side
        zipfile.ZipFile(code / "casmi.zip").extractall(code)
        (code / "casmi.zip").unlink()
    (inp / "casmi26-ranker-b").mkdir()
    escaped = inp.as_posix().replace("{", "{{").replace("}", "}}")
    text = cc.render_cell("kaggle", modules, attach).replace("/kaggle/input", escaped)
    text = text.replace("'/tmp'", repr(tmp_path.as_posix()))
    text += "\nfrom casmi import paths\nprint('loaded', paths.__file__.replace(chr(92), '/'))\n"
    return subprocess.run([sys.executable, "-X", "utf8", "-I", "-c", text], cwd=tmp_path, capture_output=True,
                          text=True, env={**os.environ, "KAGGLE_KERNEL_RUN_TYPE": "Batch"})


@pytest.mark.parametrize("unpacked", [False, True])
def test_kaggle_loader_imports_from_the_attached_dataset(tmp_path, unpacked):
    r = _run_kaggle_cell(tmp_path, ["casmi26-ranker-b"], ["paths"], unpacked)
    assert r.returncode == 0, r.stderr
    assert f"loaded {tmp_path.as_posix()}/casmi_code/casmi/paths.py" in r.stdout


def test_kaggle_loader_names_missing_datasets_and_modules(tmp_path):
    r = _run_kaggle_cell(tmp_path, ["casmi26-not-attached"], ["paths"])
    assert r.returncode != 0 and "casmi26-not-attached" in r.stderr
    (tmp_path / "second").mkdir()
    r = _run_kaggle_cell(tmp_path / "second", [], ["paths", "not_a_module"])
    assert r.returncode != 0 and "casmi.not_a_module not in this code version" in r.stderr


class _FakeApi:
    calls = []

    def __init__(self):
        self.version = 3

    def authenticate(self):
        pass

    def get_config_value(self, key):
        return "someone"

    def dataset_list(self, mine, search):
        if not _FakeApi.exists and not _FakeApi.calls:
            return []
        if _FakeApi.calls and _FakeApi.polls < 1:     # first poll after upload: still processing
            _FakeApi.polls += 1
            raise RuntimeError("403 Client Error: Forbidden")
        return [types.SimpleNamespace(ref="someone/casmi26-code",
                                      current_version_number=self.version)]

    def dataset_status(self, ref, format=None):      # real Kaggle: 403 while a Dataset processes
        raise AssertionError("publish must not depend on dataset_status")

    def _upload(self, kind, folder):
        f = Path(folder)
        meta = json.loads((f / "dataset-metadata.json").read_text())
        _FakeApi.calls.append((kind, meta["id"], sorted(p.name for p in f.iterdir())))
        self.version += 1
        return types.SimpleNamespace(error=None)

    def dataset_create_version(self, folder, notes, **kw):
        return self._upload("version", folder)

    def dataset_create_new(self, folder, public, **kw):
        assert public is False
        return self._upload("new", folder)


@pytest.mark.parametrize("exists,kind", [(True, "version"), (False, "new")])
def test_publish_creates_or_versions_the_private_dataset(monkeypatch, exists, kind):
    _FakeApi.exists, _FakeApi.calls, _FakeApi.polls = exists, [], 0
    monkeypatch.setattr("time.sleep", lambda s: None)
    mod = types.ModuleType("kaggle.api.kaggle_api_extended")
    mod.KaggleApi = _FakeApi
    for name in ("kaggle", "kaggle.api"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", mod)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_test")
    assert cc.publish() == 4
    assert _FakeApi.calls == [(kind, "someone/casmi26-code",
                               ["casmi.zip", "code_info.json", "dataset-metadata.json"])]


def test_publish_refuses_without_token(monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="KAGGLE_API_TOKEN"):
        cc.publish()


def test_template_uses_the_loader_and_passes_check():
    nb = json.loads((ROOT / "notebooks" / "templates" / "exp_template.ipynb").read_text())
    assert cc.check(nb) == []
    assert not any("".join(c["source"]).startswith("# [cell 00] casmi code") for c in nb["cells"])


def test_colab_loader_mounts_drive_before_any_other_prompt_or_work(tmp_path):
    """rules.md §1.3d: Drive auth, then the Secrets grant, before installs or downloads."""
    fake = tmp_path / "fake"
    (fake / "google" / "colab").mkdir(parents=True)
    (fake / "kaggle" / "api").mkdir(parents=True)
    for f in ("google/__init__.py", "kaggle/__init__.py", "kaggle/api/__init__.py"):
        (fake / f).write_text("")
    log = tmp_path / "order.txt"
    (fake / "google" / "colab" / "__init__.py").write_text(
        f"LOG = {str(log)!r}\n"
        "class drive:\n    @staticmethod\n    def mount(p): open(LOG, 'a').write('mount\\n')\n"
        "class userdata:\n    @staticmethod\n    def get(k): open(LOG, 'a').write('secret\\n'); return 'KGAT_x'\n")
    code = tmp_path / "code"
    cc.build(code)
    (fake / "kaggle" / "api" / "kaggle_api_extended.py").write_text(
        "import types, zipfile\n"
        f"LOG, ZIP = {str(log)!r}, {str(code / 'casmi.zip')!r}\n"
        "class KaggleApi:\n"
        "    def authenticate(self): pass\n"
        "    def get_config_value(self, k): return 'someone'\n"
        "    def dataset_list(self, mine, search):\n"
        "        return [types.SimpleNamespace(ref='someone/casmi26-code', current_version_number=5)]\n"
        "    def dataset_download_files(self, ref, path, unzip, force, quiet):\n"
        "        open(LOG, 'a').write('download ' + ref + '\\n'); zipfile.ZipFile(ZIP).extractall(path)\n")
    text = cc.render_cell("colab", ["paths"])
    escaped = tmp_path.as_posix().replace("{", "{{").replace("}", "}}")
    text = text.replace("'/var/colab/hostname'", repr(str(log.parent))).replace("/content/", escaped + "/")
    text = text.replace("'/tmp'", repr(tmp_path.as_posix()))
    text = "\n".join("pass  # pip skipped in test" if ln.startswith("subprocess.run(") else ln
                     for ln in text.split("\n"))
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", text], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(fake)})
    assert r.returncode == 0, r.stderr
    assert log.read_text().splitlines()[:3] == ["mount", "secret", "download someone/casmi26-code/5"]


def test_check_flags_a_colab_loader_that_does_not_mount_first(tmp_path):
    p = _nb(tmp_path / "c.ipynb", [_md("# header"), _code("CONFIG = dict(runs_on='colab')")])
    cc.write_cell(p)
    nb = json.loads(p.read_text())
    src = "".join(nb["cells"][1]["source"]).replace("drive.mount('/content/drive')\n", "")
    nb["cells"][1]["source"] = [src]
    assert any("does not mount Drive before everything else" in i for _, i, _ in cc.check(nb))
