"""casmi code bundle: one versioned Kaggle Dataset instead of code pasted into every notebook.

rules.md §1.3b (revised 2026-11-04). `src/casmi/` is packed into `casmi.zip` and published as a
new version of the private Kaggle Dataset `<owner>/casmi26-code`. The GitHub Action
`.github/workflows/publish-code.yml` does that automatically on every push to `main` (a merged
PR) that touches `src/casmi/`, so nobody uploads anything by hand.

A notebook's cell 00 is a short loader, never a copy of the code:
  - Colab: downloads the pinned (or latest) version with the KAGGLE_API_TOKEN Colab Secret.
  - Kaggle: finds the attached Dataset under /kaggle/input and stops, listing them, if any
    Dataset the notebook needs is not attached. Internet stays off.
Both extract the package to local disk, put it on sys.path, check that every casmi module the
notebook imports is in that version, and leave `CASMI_CODE_INFO` (version, commit, build time)
for the notebook to save into its run folder as code_version.json.

Commands
  python tools/casmi_code.py build [--out DIR]          # write casmi.zip + code_info.json
  python tools/casmi_code.py publish                    # build, then publish a new Dataset version
  python tools/casmi_code.py cell NB.ipynb [--attach SLUG ...] [--pin N]
                                                        # write / refresh the loader cell 00
  python tools/casmi_code.py check NB.ipynb             # what the precheck runs

No hashing (rules.md §0.9): versions are Kaggle's own version integers, plus the git commit and
the build time recorded as references.
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "src" / "casmi"
SLUG = "casmi26-code"
TITLE = "casmi26 code"
EXCLUDE = {"stamp.py"}            # repo tooling for the old embedded cell 00, not runtime code
MARKER = "# [cell 00] casmi loader"


# ---------------------------------------------------------------- build / publish
def package_modules(pkg: Path = PKG) -> list[str]:
    return sorted(p.stem for p in pkg.glob("*.py") if p.name not in EXCLUDE)


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def code_info(pkg: Path = PKG) -> dict:
    return {
        "commit": os.environ.get("GITHUB_SHA") or _git("rev-parse", "HEAD"),
        "branch": os.environ.get("GITHUB_REF_NAME") or _git("rev-parse", "--abbrev-ref", "HEAD"),
        "built_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "modules": package_modules(pkg),
    }


def build(out: Path, pkg: Path = PKG) -> dict:
    """Write out/casmi.zip (the package, as casmi/*.py) and out/code_info.json."""
    out.mkdir(parents=True, exist_ok=True)
    info = code_info(pkg)
    with zipfile.ZipFile(out / "casmi.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in info["modules"]:
            z.write(pkg / f"{name}.py", f"casmi/{name}.py")
        # Attributed upstream reference notebooks are resources, never pasted into cell 00.
        for resource in sorted((pkg / 'resources').rglob('*')):
            if resource.is_file():
                z.write(resource, 'casmi/' + resource.relative_to(pkg).as_posix())
        z.writestr("casmi/code_info.json", json.dumps(info, indent=1))
    (out / "code_info.json").write_text(json.dumps(info, indent=1))
    return info


def publish(version_notes: str | None = None) -> int:
    """Build and publish a new version of <owner>/casmi26-code (private). Returns the version."""
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("KAGGLE_API_TOKEN is not set (the KGAT token; rules.md §1.3c)")
    from kaggle.api.kaggle_api_extended import KaggleApi      # after the env var (rules.md §1.3c)
    api = KaggleApi()
    api.authenticate()
    owner = api.get_config_value("username")
    assert owner, "token rejected: make a new one at kaggle.com > Settings > API"
    ref = f"{owner}/{SLUG}"
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        info = build(folder)
        (folder / "dataset-metadata.json").write_text(json.dumps(
            {"title": TITLE, "id": ref, "licenses": [{"name": "other"}]}))
        notes = version_notes or f"{info['branch']} {info['commit']} {info['built_utc']}"
        before = current_version(api, ref)
        exists = before is not None
        if exists:
            resp = api.dataset_create_version(str(folder), notes, quiet=True, convert_to_csv=False,
                                              dir_mode="skip")
        else:
            resp = api.dataset_create_new(str(folder), public=False, quiet=True,
                                          convert_to_csv=False, dir_mode="skip")
        err = getattr(resp, "error", None)
        if err:
            raise SystemExit(f"Kaggle refused the upload: {err}")
    print(f"uploaded to {ref} ({'new version' if exists else 'new Dataset'}); waiting for Kaggle")
    # Kaggle processes an upload for a little while (and answers 403 for a Dataset still being
    # created), so poll the listing until the new version shows, tolerating errors meanwhile.
    import time
    version, deadline = None, time.time() + 300
    while time.time() < deadline:
        try:
            version = current_version(api, ref)
        except Exception as e:                     # transient while Kaggle processes the upload
            print(f"  still processing ({type(e).__name__})")
            version = None
        if version is not None and (not exists or version != before):
            break
        time.sleep(15)
    else:
        print(f"warning: upload accepted but the new version is not listed after 5 min "
              f"(last read {version}); check kaggle.com/datasets/{ref}")
    print(f"published {ref} version {version} ({len(info['modules'])} modules, "
          f"commit {info['commit']}, {info['built_utc']})")
    return version


def current_version(api, ref: str) -> int | None:
    """Current version number of one of OUR Datasets, from the listing (the status endpoint
    answers 403 for a Dataset still being processed). None if it does not exist yet."""
    owner, slug = ref.split("/")
    for d in api.dataset_list(mine=True, search=slug) or []:
        if getattr(d, "ref", None) == ref:
            return getattr(d, "current_version_number", None) or None
    return None


# ---------------------------------------------------------------- notebook side
def notebook_imports(nb: dict) -> list[str]:
    """casmi modules the notebook's own code cells import (cell 00 excluded)."""
    found: set[str] = set()
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if src.startswith(MARKER):
            continue
        # IPython magics and shell lines are not Python; blank them so the cell still parses
        src = "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in src.split("\n"))
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue                               # the precheck reports syntax errors itself
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(a.name.split(".")[1] for a in node.names
                             if a.name.startswith("casmi."))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module == "casmi":
                    found.update(a.name for a in node.names)
                elif node.module.startswith("casmi."):
                    found.add(node.module.split(".")[1])
    return sorted(found)


def find_cell(nb: dict) -> int | None:
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code" and "".join(cell.get("source", [])).startswith(MARKER):
            return i
    return None


def cell_settings(nb: dict) -> dict | None:
    """The literal settings a loader cell 00 declares, or None if there is no loader cell."""
    i = find_cell(nb)
    if i is None:
        return None
    tree = ast.parse("".join(nb["cells"][i]["source"]))
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.startswith("CASMI_")):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


_COMMON = '''\
def _casmi_install(_src_dir):
    """Extract casmi from the Dataset files into local disk and import it from there."""
    import glob, importlib, importlib.util, shutil, zipfile
    _zips = glob.glob(os.path.join(_src_dir, '**', 'casmi.zip'), recursive=True)
    _pkgs = [p for p in glob.glob(os.path.join(_src_dir, '**', 'casmi', 'metric.py'), recursive=True)]
    _root = os.path.join('/tmp', 'casmi_code')
    shutil.rmtree(_root, ignore_errors=True)
    os.makedirs(_root)
    if _zips:
        zipfile.ZipFile(_zips[0]).extractall(_root)
    elif _pkgs:                                    # Kaggle may have unpacked the zip for us
        shutil.copytree(os.path.dirname(_pkgs[0]), os.path.join(_root, 'casmi'))
    else:
        raise FileNotFoundError(f'no casmi.zip or casmi/ package under {_src_dir}')
    for _m in [m for m in sys.modules if m == 'casmi' or m.startswith('casmi.')]:
        del sys.modules[_m]                        # a re-run picks up this copy, not an older one
    sys.path[:] = [p for p in sys.path if p != _root]
    sys.path.insert(0, _root)
    importlib.invalidate_caches()
    _missing = [m for m in CASMI_MODULES if importlib.util.find_spec(f'casmi.{m}') is None]
    with open(os.path.join(_root, 'casmi', 'code_info.json')) as _f:
        _info = json.load(_f)
    assert not _missing, (
        f'casmi.{", casmi.".join(_missing)} not in this code version (commit {_info["commit"]}). '
        'Merge the PR that adds it, wait ~1 min for the publish Action, then re-run cell 00.')
    return _info
'''

_COLAB = '''\
{marker} — Colab (rules.md §1.3b). GENERATED by `python tools/casmi_code.py cell`.
# Code comes from the private Kaggle Dataset casmi26-code, published automatically when a PR is
# merged to main. Nothing to attach or upload. Needs the KAGGLE_API_TOKEN Colab Secret.
# Mounts Drive FIRST so every prompt appears at the start of Run All (rules.md §1.3d).
CASMI_LOADER = 'colab'
CASMI_CODE_VERSION = {pin!r}          # None = latest published version; an int pins that version
CASMI_MODULES = {modules!r}
import os, sys, json, subprocess
assert os.path.exists('/var/colab/hostname'), 'this cell 00 is the Colab loader; this is not Colab'
# Every prompt first (rules.md §1.3d): Drive authorisation, then the Colab Secrets grant. After
# these two, Run All needs no more clicks.
from google.colab import drive, userdata
drive.mount('/content/drive')
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN').strip()   # never printed
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle>=2,<3', 'six'], check=True)
from kaggle.api.kaggle_api_extended import KaggleApi
_api = KaggleApi(); _api.authenticate()
_ref = f"{{_api.get_config_value('username')}}/casmi26-code"
if CASMI_CODE_VERSION is None:
    CASMI_CODE_VERSION = next((d.current_version_number for d in _api.dataset_list(mine=True, search='casmi26-code') or []
                               if d.ref == _ref), None)
    assert CASMI_CODE_VERSION, f'{{_ref}} not found: has the publish Action run? (GitHub > Actions)'
_dl = f'/content/casmi_code_dl/v{{CASMI_CODE_VERSION}}'
_api.dataset_download_files(f'{{_ref}}/{{CASMI_CODE_VERSION}}', path=_dl, unzip=True, force=True, quiet=True)
{common}
CASMI_CODE_INFO = dict(_casmi_install(_dl), dataset=_ref, version=CASMI_CODE_VERSION)
print(f"[cell 00 done] casmi code v{{CASMI_CODE_VERSION}} · commit {{CASMI_CODE_INFO['commit']}} · "
      f"built {{CASMI_CODE_INFO['built_utc']}} · {{len(CASMI_CODE_INFO['modules'])}} modules")
'''

_KAGGLE = '''\
{marker} — Kaggle (rules.md §1.3b). GENERATED by `python tools/casmi_code.py cell`.
# Internet stays OFF. Attach every Dataset in CASMI_ATTACH (Add Input) before Run All; this
# cell stops and lists any that are missing. casmi26-code is published automatically on merge.
CASMI_LOADER = 'kaggle'
CASMI_ATTACH = {attach!r}
CASMI_MODULES = {modules!r}
import os, sys, json, glob
assert os.environ.get('KAGGLE_KERNEL_RUN_TYPE'), 'this cell 00 is the Kaggle loader; this is not Kaggle'
def _attached(slug):
    return sorted(glob.glob(f'/kaggle/input/{{slug}}') + glob.glob(f'/kaggle/input/*/{{slug}}')
                  + glob.glob(f'/kaggle/input/datasets/*/{{slug}}')
                  + glob.glob(f'/kaggle/input/notebooks/*/{{slug}}'))
_absent = [s for s in CASMI_ATTACH if not _attached(s)]
assert not _absent, 'attach these Datasets (Add Input), then Run All again: ' + ', '.join(_absent)
{common}
CASMI_CODE_INFO = dict(_casmi_install(_attached('casmi26-code')[0]), dataset='casmi26-code (attached)')
print(f"[cell 00 done] casmi code · commit {{CASMI_CODE_INFO['commit']}} · "
      f"built {{CASMI_CODE_INFO['built_utc']}} · attached: {{', '.join(CASMI_ATTACH)}}")
'''


def _runs_on(nb: dict) -> str | None:
    m = re.search(r"""['"]?runs_on['"]?\s*[=:]\s*['"](colab|kaggle)['"]""",
                  "\n".join("".join(c.get("source", [])) for c in nb.get("cells", [])
                            if c.get("cell_type") == "code"))
    return m.group(1) if m else None


def render_cell(platform: str, modules: list[str], attach: list[str] | None = None,
                pin: int | None = None) -> str:
    if platform == "colab":
        return _COLAB.format(marker=MARKER, pin=pin, modules=modules, common=_COMMON)
    if platform == "kaggle":
        attach = list(dict.fromkeys(["casmi26-code", *(attach or [])]))
        return _KAGGLE.format(marker=MARKER, attach=attach, modules=modules, common=_COMMON)
    raise ValueError(f"platform must be 'colab' or 'kaggle', not {platform!r}")


def write_cell(path: Path, attach: list[str] | None = None, pin: int | None = None) -> bool:
    """Insert or refresh the loader cell 00. Keeps an existing CASMI_ATTACH / pin unless given."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    platform = _runs_on(nb)
    if platform is None:
        raise SystemExit(f"{path}: CONFIG has no runs_on='colab'/'kaggle' (rules.md §1.3a)")
    old = cell_settings(nb) or {}
    if attach is None:
        attach = [a for a in old.get("CASMI_ATTACH", []) if a != "casmi26-code"]
    if pin is None:
        pin = old.get("CASMI_CODE_VERSION")
    text = render_cell(platform, notebook_imports(nb), attach, pin)
    cell = {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": text.splitlines(keepends=True)}
    i = find_cell(nb)
    if i is not None:
        if "".join(nb["cells"][i]["source"]) == text:
            return False
        nb["cells"][i] = cell
    else:
        first = next((j for j, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"),
                     len(nb["cells"]))
        nb["cells"].insert(first, cell)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def header_attach(nb: dict) -> list[str] | None:
    """Datasets named on the header's `Attach on Kaggle:` line, or None if there is no line."""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            m = re.search(r"Attach on Kaggle\**:?\**\s*(.+)", "".join(cell.get("source", [])))
            if m:
                line = m.group(1).strip()
                if line.lower().startswith("none"):
                    return []
                return re.findall(r"[a-z0-9][a-z0-9-]*[a-z0-9]", line.replace("`", " "), flags=re.I)
            break                                  # only the header (first markdown cell) counts
    return None


def check(nb: dict, pkg: Path = PKG) -> list[tuple[str, str, str]]:
    """(severity, issue, fix) for a loader notebook. Empty when it is consistent."""
    out = []
    s = cell_settings(nb)
    if s is None:
        return [("ERROR", "no loader cell 00", "run `python tools/casmi_code.py cell <notebook>`")]
    i = find_cell(nb)
    if i != next(j for j, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"):
        out.append(("ERROR", "the loader is not the first code cell",
                    "move it, or re-run `python tools/casmi_code.py cell <notebook>`"))
    platform = _runs_on(nb)
    if s.get("CASMI_LOADER") != platform:
        out.append(("ERROR", f"cell 00 is the {s.get('CASMI_LOADER')} loader but CONFIG runs_on is "
                    f"{platform!r}", "re-run `python tools/casmi_code.py cell <notebook>`"))
    if platform == "colab":
        text = "".join(nb["cells"][i]["source"])
        m, u = text.find("drive.mount("), text.find("userdata.get(")
        p_ = min([x for x in (text.find("'pip'"), text.find("dataset_download")) if x >= 0] or [len(text)])
        if m < 0 or (u >= 0 and u < m) or m > p_:
            out.append(("ERROR", "cell 00 does not mount Drive before everything else (rules.md §1.3d)",
                        "re-run `python tools/casmi_code.py cell <notebook>`"))
    used, listed = set(notebook_imports(nb)), set(s.get("CASMI_MODULES", []))
    if used - listed:
        out.append(("ERROR", f"cell 00 does not check casmi.{', casmi.'.join(sorted(used - listed))}",
                    "re-run `python tools/casmi_code.py cell <notebook>`"))
    if listed - used:
        out.append(("WARNING", f"cell 00 lists unused casmi.{', casmi.'.join(sorted(listed - used))}",
                    "re-run `python tools/casmi_code.py cell <notebook>`"))
    have = set(package_modules(pkg))
    if listed - have:
        out.append(("ERROR", f"casmi.{', casmi.'.join(sorted(listed - have))} does not exist in "
                    "src/casmi/", "add the module in the same PR, or fix the import"))
    if platform == "kaggle":
        attach = s.get("CASMI_ATTACH", [])
        if "casmi26-code" not in attach:
            out.append(("ERROR", "CASMI_ATTACH does not include casmi26-code",
                        "re-run `python tools/casmi_code.py cell <notebook>`"))
        head = header_attach(nb)
        if head is None:
            out.append(("ERROR", "header has no `Attach on Kaggle:` line",
                        f"add `Attach on Kaggle: {', '.join(attach)}` to the header cell"))
        elif set(head) != set(attach):
            out.append(("ERROR", f"header `Attach on Kaggle:` {sorted(head)} differs from cell 00's "
                        f"CASMI_ATTACH {sorted(attach)}", "make the two lists the same"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--out", default="dist/casmi-code")
    p = sub.add_parser("publish"); p.add_argument("--notes")
    c = sub.add_parser("cell"); c.add_argument("notebooks", nargs="+")
    c.add_argument("--attach", nargs="*"); c.add_argument("--pin", type=int)
    k = sub.add_parser("check"); k.add_argument("notebooks", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        info = build(Path(a.out))
        print(f"wrote {a.out}/casmi.zip ({len(info['modules'])} modules, commit {info['commit']})")
    elif a.cmd == "publish":
        publish(a.notes)
    elif a.cmd == "cell":
        for nb in a.notebooks:
            print(("wrote " if write_cell(Path(nb), a.attach, a.pin) else "unchanged ") + nb)
    elif a.cmd == "check":
        bad = 0
        for nb in a.notebooks:
            for sev, issue, fix in check(json.loads(Path(nb).read_text(encoding="utf-8"))):
                bad += sev == "ERROR"
                print(f"{nb}: {sev} {issue} -> {fix}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
