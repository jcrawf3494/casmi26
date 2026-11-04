"""Stamp the casmi package into notebooks as a generated cell 00 (rules.md §1.3b).

Every notebook carries its own copy of src/casmi/ so it needs nothing from Drive or a Kaggle
Dataset to import casmi. The copy is regenerated here, in the repo, whenever src/casmi/ changes;
the precheck fails any notebook whose copy no longer matches.

**Two modes.** `--minimal` carries only the modules a notebook actually imports, plus whatever
those modules import themselves, which is the default for every notebook authored from 2026-10-25
on (J: the whole-package copy had grown to ~740 KB per notebook, most of it modules the notebook
never touches). Without the flag the whole package goes in, which is what every notebook written
before that date carries; those are left exactly as they are. Both modes record their own file
list inside cell 00, so `--check` compares a notebook against the files IT carries and the two
kinds coexist in one repo.

`src/casmi/README.md` is the inventory of what exists and which notebook carries what; regenerate
it with `--readme` after adding a module.

    python -m casmi.stamp --minimal notebooks/exp_046_fingerprint-predictor.ipynb   # new work
    python -m casmi.stamp notebooks/exp_009_test-train-twins_v2.ipynb               # whole package
    python -m casmi.stamp --check notebooks/*.ipynb                 # exit 1 if any is stale
    python -m casmi.stamp --readme                                  # rewrite the inventory
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
MARKER = "# [cell 00] casmi code"
EXCLUDE = {"stamp.py"}   # repo tooling, not needed at runtime
ALWAYS = {"__init__.py"}  # the package itself, even when a notebook imports nothing
FULL, MINIMAL = "full", "minimal"
_CASMI_REF = re.compile(r"casmi\.([A-Za-z_][A-Za-z0-9_]*)")


def package_files(pkg_dir: Path = PKG_DIR) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8")
            for p in sorted(pkg_dir.glob("*.py")) if p.name not in EXCLUDE}


# ---- which modules does this notebook actually need? -----------------------------------------

def referenced_modules(text: str) -> set[str]:
    """Sibling module names this source text imports or names, as bare module names.

    Three shapes have to be caught, because all three appear in the package and the notebooks:
    `from casmi import a, b as c` and `import casmi.a` (what a notebook writes), `from . import a`
    and `from .a import b` (what a module writes, including the lazy imports inside functions),
    and `__import__('casmi.a', ...)` (training_runtime does this once). The regex over the raw text
    is what catches that last one, and it is also the backstop for any `casmi.x` reference an AST
    walk would miss.
    """
    found = {m for m in _CASMI_REF.findall(text)}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:            # from .a import b
                found.add(node.module.split(".")[0])
            elif node.level == 1:                          # from . import a, b
                found.update(alias.name for alias in node.names)
            elif node.module and node.module.split(".")[0] == "casmi":
                parts = node.module.split(".")
                if len(parts) > 1:                         # from casmi.a import b
                    found.add(parts[1])
                else:                                      # from casmi import a, b
                    found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "casmi" and len(parts) > 1:
                    found.add(parts[1])
    return found


def closure(seeds, files: dict[str, str]) -> dict[str, str]:
    """`seeds` plus everything they import, transitively, as a {filename: source} subset.

    A seed naming a module the package does not have is ignored rather than raised: a notebook may
    well mention `casmi.metric` in prose, and a missing real import surfaces as a NameError at
    author time, not as a stamp that refuses to generate.
    """
    pending = [s for s in seeds]
    keep: set[str] = set()
    while pending:
        name = pending.pop()
        filename = name if name.endswith(".py") else f"{name}.py"
        if filename in keep or filename not in files:
            continue
        keep.add(filename)
        pending.extend(referenced_modules(files[filename]))
    keep |= {a for a in ALWAYS if a in files}
    return {name: files[name] for name in sorted(keep)}


def notebook_closure(nb: dict, files: dict[str, str] | None = None) -> dict[str, str]:
    """The modules `nb`'s own cells need. Cell 00 is skipped: it IS the copy being regenerated."""
    files = package_files() if files is None else files
    stamped = find_cell(nb)
    seeds: set[str] = set()
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code" or i == stamped:
            continue
        seeds |= referenced_modules("".join(cell["source"]))
    return closure(seeds, files)


def code_hash(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + files[name].encode("utf-8") + b"\0")
    return h.hexdigest()[:12]


def render_cell(files: dict[str, str], mode: str = FULL) -> str:
    stamp = code_hash(files)
    scope = (f"the {len(files)} modules this notebook imports"
             if mode == MINIMAL else "all of src/casmi/")
    out = [
        f"{MARKER} — GENERATED by `python -m casmi.stamp` from src/casmi/ (version {stamp}).",
        "# Do not edit here: change src/casmi/ in GitHub and re-stamp. The precheck fails a stale copy.",
        "# Writes the package to the VM's local disk and imports it from there, so nothing comes from",
        "# Drive or a Kaggle Dataset (rules.md §1.3b).",
        f"# Carries {scope}. Import another casmi module in a cell below and re-stamp, or it will not",
        "# be here at runtime; src/casmi/README.md is the inventory of what exists.",
        "import os, sys, tempfile, importlib",
        f"CASMI_STAMP = {stamp!r}",
        f"CASMI_MODE = {mode!r}",
        "CASMI_FILES = {",
    ]
    for name, text in files.items():
        out.append(f"    {name!r}: ''.join([")
        out.extend(f"        {line!r}," for line in text.splitlines(keepends=True))
        out.append("    ]),")
    out += [
        "}",
        "_casmi_root = os.path.join(tempfile.gettempdir(), f'casmi_{CASMI_STAMP}')",
        "os.makedirs(os.path.join(_casmi_root, 'casmi'), exist_ok=True)",
        "for _name, _text in CASMI_FILES.items():",
        "    with open(os.path.join(_casmi_root, 'casmi', _name), 'w', encoding='utf-8') as _f:",
        "        _f.write(_text)",
        "for _m in [m for m in sys.modules if m == 'casmi' or m.startswith('casmi.')]:",
        "    del sys.modules[_m]                     # a re-run picks up this copy, not an older import",
        "sys.path[:] = [p for p in sys.path if not p.startswith(os.path.join(tempfile.gettempdir(), 'casmi_'))]",
        "sys.path.insert(0, _casmi_root)",
        "importlib.invalidate_caches()",
        "print(f\"[cell 00 done] casmi version {CASMI_STAMP} · {len(CASMI_FILES)} files -> {_casmi_root}\")",
    ]
    return "\n".join(out)


def _source_lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    return lines


def find_cell(nb: dict) -> int | None:
    for i, c in enumerate(nb.get("cells", [])):
        if c.get("cell_type") == "code" and "".join(c.get("source", [])).startswith(MARKER):
            return i
    return None


def _assigned(nb: dict, name: str):
    """The value assigned to `name` in cell 00, or None.

    Cell 00's `CASMI_FILES` values are `''.join([...])` calls rather than literals, so the generic
    path here is a literal_eval and the join is unwrapped by hand. Reading it instead of exec'ing
    the cell matters: cell 00 clears `casmi` out of `sys.modules` and puts its own copy on the path,
    which is right inside a notebook and wrong in any other process.
    """
    i = find_cell(nb)
    if i is None:
        return None
    try:
        tree = ast.parse("".join(nb["cells"][i]["source"]))
    except SyntaxError:
        return None
    for node in tree.body:
        if not (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name
                        for target in node.targets)):
            continue
        if isinstance(node.value, ast.Dict):
            out = {}
            for key, value in zip(node.value.keys, node.value.values):
                if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                        and value.func.attr == "join"):
                    value = value.args[0]
                out[ast.literal_eval(key)] = "".join(ast.literal_eval(value))
            return out
        try:
            return ast.literal_eval(node.value)
        except ValueError:
            return None
    return None


def stamped_hash(nb: dict) -> str | None:
    i = find_cell(nb)
    if i is None:
        return None
    for line in "".join(nb["cells"][i]["source"]).splitlines():
        if line.startswith("CASMI_STAMP = "):
            return line.split("=", 1)[1].strip().strip("'\"")
    return None


def stamped_mode(nb: dict) -> str:
    """Which mode cell 00 was generated in. A cell with no `CASMI_MODE` predates the flag."""
    mode = _assigned(nb, "CASMI_MODE")
    return mode if mode in (FULL, MINIMAL) else FULL


def stamped_files(nb: dict) -> dict[str, str] | None:
    """The module copies cell 00 carries, read out of the cell itself."""
    files = _assigned(nb, "CASMI_FILES")
    return files if isinstance(files, dict) else None


def staleness(nb: dict, files: dict[str, str] | None = None) -> str | None:
    """Why `nb`'s embedded cell 00 cannot be trusted to run, or None when it can.

    Since 2026-11-04 (rules.md §1.3b.8) a stamped notebook is FROZEN: it runs the copy of the code
    it carries and is never re-stamped, so a later change to src/casmi/ does not make it stale.
    What can still be wrong is the notebook itself: cell 00 edited by hand (its version no longer
    matches the modules it carries), or, on the slim stamp, a cell importing a module cell 00 does
    not carry (a ModuleNotFoundError at run time). `files` is accepted for compatibility and only
    used to resolve import names; the carried copies are what is judged.
    """
    carried = stamped_files(nb)
    if carried is None:
        return "cell 00 is missing or unreadable"
    want = code_hash(carried)
    got = stamped_hash(nb)
    if got != want:
        return (f"cell 00 says version {got or 'unstamped'} but its {len(carried)} modules hash to "
                f"{want}: it was edited by hand")
    if stamped_mode(nb) == MINIMAL:
        known = dict(package_files() if files is None else files)
        known.update(carried)
        needed = set(notebook_closure(nb, known))
        missing = sorted(needed - set(carried))
        if missing:
            return f"cells below import {', '.join(missing)}, which cell 00 does not carry"
    return None


def stamp_notebook(path: Path, files: dict[str, str] | None = None,
                   mode: str | None = None) -> bool:
    """Insert or refresh cell 00. Returns True if the file changed.

    `mode` defaults to whatever the notebook already is, so re-stamping never silently converts a
    slim notebook back to the whole package (or the other way round). `files` overrides the module
    set outright and is what the full mode passes.
    """
    package = package_files() if files is None else files
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    mode = stamped_mode(nb) if mode is None else mode
    carried = notebook_closure(nb, package) if mode == MINIMAL else package
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(render_cell(carried, mode))}
    i = find_cell(nb)
    if i is None:
        first_code = next((k for k, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"),
                          len(nb["cells"]))
        nb["cells"].insert(first_code, cell)
    elif nb["cells"][i]["source"] == cell["source"]:
        return False
    else:
        nb["cells"][i] = {**nb["cells"][i], "source": cell["source"], "outputs": [],
                          "execution_count": None}
    ascii_only = "\\u" in raw          # keep each notebook's existing escaping style
    out = json.dumps(nb, indent=1, ensure_ascii=ascii_only) + ("\n" if raw.endswith("\n") else "")
    path.write_text(out, encoding="utf-8")
    return True


# ---- the inventory ---------------------------------------------------------------------------

README = PKG_DIR / "README.md"


def summary(text: str) -> str:
    """A module's first docstring line, trimmed to one sentence for the inventory table."""
    try:
        doc = ast.get_docstring(ast.parse(text)) or ""
    except SyntaxError:
        doc = ""
    first = doc.strip().splitlines()[0] if doc.strip() else "—"
    return first.split(". ")[0].rstrip(".").replace("|", "/")


def readme_text(files: dict[str, str] | None = None, notebook_dir: Path | None = None) -> str:
    """The generated inventory: every module, and which notebooks carry which.

    This is the "what exists" half of the slim stamp. A notebook now carries only the modules it
    imports, so the question "what else could I have used" no longer has an answer inside the
    notebook, and this file is that answer.
    """
    files = package_files() if files is None else files
    rows = []
    for name in sorted(files):
        if name in ALWAYS:
            continue
        text = files[name]
        rows.append(f"| `{name}` | {len(text.splitlines())} | {summary(text)} |")
    out = [
        "# `src/casmi/` — module inventory",
        "",
        "**Generated by `python -m casmi.stamp --readme`. Do not edit by hand.**",
        "",
        "From 2026-11-04 (rules.md §1.3b) new notebooks load this package from the private Kaggle",
        "Dataset `casmi26-code`, which a GitHub Action publishes when a PR touching `src/casmi/`",
        "merges to main; cell 00 is a short loader (`python tools/casmi_code.py cell <notebook>`).",
        "To use another module, add the import and re-run that command. Notebooks written before",
        "then carry an embedded copy (whole-package, or only their imports from 2026-10-25), are",
        "never re-stamped, and are listed below.",
        "",
        f"{len(files) - len(ALWAYS & set(files))} modules, "
        f"{sum(len(v.splitlines()) for v in files.values()):,} lines.",
        "",
        "| module | lines | what it is for |",
        "|---|---:|---|",
        *rows,
        "",
    ]
    notebook_dir = (PKG_DIR.parents[1] / "notebooks") if notebook_dir is None else notebook_dir
    slim = []
    if notebook_dir.is_dir():
        for path in sorted(notebook_dir.glob("*.ipynb")):
            try:
                nb = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if stamped_mode(nb) != MINIMAL:
                continue
            carried = sorted(n for n in (stamped_files(nb) or {}) if n not in ALWAYS)
            slim.append(f"| `{path.name}` | {len(carried)} | "
                        f"{', '.join(f'`{n[:-3]}`' for n in carried) or '—'} |")
    out += [
        "## Notebooks on the slim stamp",
        "",
        ("Every other notebook in `notebooks/` predates the change and carries the whole package; "
         "those are left as they are." if slim else
         "None yet. The next notebook authored will be the first."),
        "",
    ]
    if slim:
        out += ["| notebook | modules | carries |", "|---|---:|---|", *slim, ""]
    return "\n".join(out)


def write_readme(path: Path | None = None) -> bool:
    path = README if path is None else path
    text = readme_text()
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def main(argv: list[str]) -> int:
    check = "--check" in argv
    minimal = "--minimal" in argv
    paths = [Path(a) for a in argv if not a.startswith("--")]
    if "--readme" in argv and not paths:
        print(f"{'wrote' if write_readme() else 'up to date'} {README}")
        return 0
    if not paths:
        print(__doc__)
        return 2
    files = package_files()
    bad = 0
    for p in paths:
        nb = json.loads(p.read_text(encoding="utf-8"))
        if check:
            why = staleness(nb, files)
            if why:
                bad += 1
                print(f"STALE {p}: {why}")
            continue
        mode = MINIMAL if minimal else None
        changed = stamp_notebook(p, files, mode)
        nb = json.loads(p.read_text(encoding="utf-8"))
        carried = stamped_files(nb) or {}
        print(f"{'stamped' if changed else 'up to date'} {p} "
              f"({stamped_hash(nb)}, {stamped_mode(nb)}, {len(carried)} modules)")
    if not check:
        print(f"{'wrote' if write_readme() else 'up to date'} {README}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
