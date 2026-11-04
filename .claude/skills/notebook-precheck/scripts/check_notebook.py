#!/usr/bin/env python3
"""Static pre-flight checker for Jupyter/Colab notebooks.

Catches, BEFORE running:
  ERROR   - syntax errors; names used but never defined anywhere (missing imports,
            typos); module-level use-before-definition
  ERROR   - runtime-contract violations (rules.md §1.3a): no CONFIG['runs_on'], no runtime
            guard, platform inferred from /kaggle/input or a google.colab import
  ERROR   - casmi not loaded by a consistent cell 00 (loader, or an old stamped copy) (rules.md §1.3b)
  WARNING - names defined only in a LATER cell (works if cells were run out of
            order, breaks "Restart & Run All"); unknowns after a star-import
  NOTE    - shadowed builtins; duplicate imports; imported-but-unused modules

Usage: python check_notebook.py <notebook.ipynb> [--json]
Stdlib only. Known limits (report as "cannot verify", never as clean):
dynamic names (exec/globals()/setattr), names created by magics (%run, %store -r),
attribute typos (np.aray), and use-before-def *within* one statement or function body.
"""
from __future__ import annotations
import ast, builtins, json, re, sys

BUILTINS = set(dir(builtins)) | {
    "display", "get_ipython", "In", "Out", "_", "__", "___", "exit", "quit", "open"
}
ALIAS_HINTS = {
    "np": "import numpy as np", "pd": "import pandas as pd",
    "plt": "import matplotlib.pyplot as plt", "sns": "import seaborn as sns",
    "torch": "import torch", "nn": "import torch.nn as nn",
    "F": "import torch.nn.functional as F", "tf": "import tensorflow as tf",
    "Chem": "from rdkit import Chem", "Path": "from pathlib import Path",
    "tqdm": "from tqdm import tqdm", "px": "import plotly.express as px",
    "go": "import plotly.graph_objects as go", "xr": "import xarray as xr",
    "Papa": "papaparse is JS, not Python", "requests": "import requests",
}
SHELL_ASSIGN = re.compile(r"^(\s*[\w.\[\]'\"]+\s*=\s*)[!%].*$")
MAGIC_LINE = re.compile(r"^\s*[%!]")
HELP_LINE = re.compile(r"^\s*[\w.]+\?{1,2}\s*$")


def sanitize(src: str) -> tuple[str, bool]:
    """Neutralize IPython syntax so ast.parse works. Returns (code, cell_skipped)."""
    lines = src.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return "", True  # cell magic: whole cell is not plain Python
    out = []
    for ln in lines:
        indent = re.match(r"^(\s*)", ln).group(1)
        if SHELL_ASSIGN.match(ln):
            out.append(SHELL_ASSIGN.sub(r"\g<1>[]  # shell/magic output", ln))
        elif MAGIC_LINE.match(ln) or HELP_LINE.match(ln):
            out.append(indent + "pass  # magic: " + ln.strip()[:60])
        else:
            out.append(ln)
    return "\n".join(out), False


class StmtNames(ast.NodeVisitor):
    """Collect, for ONE module-level statement: names it binds at this scope,
    names it loads at this scope, and loads deferred inside function/class bodies."""

    def __init__(self):
        self.defs: set[str] = set()
        self.uses: list[tuple[str, int]] = []          # (name, lineno) at this scope
        self.deferred: list[tuple[str, int, str]] = [] # (name, lineno, container)
        self.star_import = False
        self._comp_targets: list[set[str]] = []

    # -- binding constructs --------------------------------------------------
    def visit_Import(self, n):
        for a in n.names:
            self.defs.add(a.asname or a.name.split(".")[0])

    def visit_ImportFrom(self, n):
        for a in n.names:
            if a.name == "*":
                self.star_import = True
            else:
                self.defs.add(a.asname or a.name)

    def visit_FunctionDef(self, n):
        self.defs.add(n.name)
        for d in n.decorator_list:
            self.visit(d)
        for default in list(n.args.defaults) + [d for d in n.args.kw_defaults if d]:
            self.visit(default)
        self._collect_deferred(n, n.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, n):
        self._collect_deferred(n, "<lambda>")

    def visit_ClassDef(self, n):
        self.defs.add(n.name)
        for d in list(n.decorator_list) + list(n.bases) + [k.value for k in n.keywords]:
            self.visit(d)
        self._collect_deferred(n, n.name)

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Store):
            in_comp = any(n.id in s for s in self._comp_targets)
            if self._comp_targets:
                self._comp_targets[-1].add(n.id)
            if not self._comp_targets and not in_comp:
                self.defs.add(n.id)
        elif isinstance(n.ctx, ast.Load):
            if not any(n.id in s for s in self._comp_targets):
                self.uses.append((n.id, n.lineno))
        self.generic_visit(n)

    def visit_ExceptHandler(self, n):
        if n.name:
            self.defs.add(n.name)
        self.generic_visit(n)

    def visit_Global(self, n):
        self.defs.update(n.names)

    # comprehensions get their own scope in py3
    def _comp(self, n):
        self._comp_targets.append(set())
        for gen in n.generators:
            self.visit(gen.iter)
            self.visit(gen.target)   # targets recorded into comp scope
            for cond in gen.ifs:
                self.visit(cond)
        if isinstance(n, ast.DictComp):
            self.visit(n.key); self.visit(n.value)
        else:
            self.visit(n.elt)
        self._comp_targets.pop()

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comp

    def _collect_deferred(self, node, container: str):
        """Loads inside a function/class body, minus its locals -> deferred checks."""
        local = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local.add(sub.id)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = sub.args
                for arg in (a.posonlyargs + a.args + a.kwonlyargs
                            + ([a.vararg] if a.vararg else [])
                            + ([a.kwarg] if a.kwarg else [])):
                    local.add(arg.arg)
                local.add(sub.name)
            elif isinstance(sub, ast.Lambda):
                a = sub.args
                for arg in (a.posonlyargs + a.args + a.kwonlyargs
                            + ([a.vararg] if a.vararg else [])
                            + ([a.kwarg] if a.kwarg else [])):
                    local.add(arg.arg)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                local.add(sub.name)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for al in sub.names:
                    if al.name != "*":
                        local.add(al.asname or al.name.split(".")[0])
            elif isinstance(sub, ast.Global):
                local.update(sub.names)  # resolved at module scope; deferral covers it
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) \
                    and sub.id not in local:
                self.deferred.append((sub.id, sub.lineno, container))


def check(nb_path: str) -> dict:
    nb = json.load(open(nb_path, encoding="utf-8"))
    cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    findings, skipped_cells = [], []
    defined = set(BUILTINS)
    star_import_from_cell = None
    all_module_defs: dict[str, int] = {}
    import_lines: dict[str, list[int]] = {}
    per_stmt: list[tuple[int, StmtNames]] = []  # (cell_no, visitor) in order
    deferred_all: list[tuple[str, int, int, str]] = []
    used_names_anywhere: set[str] = set()

    # ---- parse every cell, pass 1: collect defs/uses statement by statement ----
    parsed = []
    for i, cell in enumerate(cells, start=1):
        src = "".join(cell.get("source", []))
        code, skip = sanitize(src)
        if skip:
            skipped_cells.append(i)
            parsed.append((i, None))
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            findings.append(("ERROR", i, e.lineno or 0,
                             f"SyntaxError: {e.msg}", "fix syntax before anything else"))
            parsed.append((i, None))
            continue
        parsed.append((i, tree))
        for stmt in tree.body:
            v = StmtNames()
            v.visit(stmt)
            per_stmt.append((i, v))
            for d in v.defs:
                all_module_defs.setdefault(d, i)
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for a in stmt.names:
                    if a.name == "*":
                        continue
                    key = a.asname or a.name.split(".")[0]
                    import_lines.setdefault(key, []).append(i)

    # ---- pass 2: linear use-before-def across cells ----
    for cell_no, v in per_stmt:
        if v.star_import and star_import_from_cell is None:
            star_import_from_cell = cell_no
            findings.append(("WARNING", cell_no, 0,
                             "star import (`from x import *`): undefined-name checks "
                             "after this point are downgraded to WARNING",
                             "prefer explicit imports"))
        for name, line in v.uses:
            used_names_anywhere.add(name)
            if name in defined or name in v.defs:
                continue
            later = all_module_defs.get(name)
            sev = "WARNING" if star_import_from_cell is not None else "ERROR"
            if later is not None and later > cell_no:
                findings.append(("WARNING", cell_no, line,
                                 f"`{name}` is used here but only defined in cell "
                                 f"{later} — works only if cells ran out of order; "
                                 f"breaks Restart & Run All",
                                 f"move the definition of `{name}` before cell {cell_no}"))
            elif later is None:
                hint = ALIAS_HINTS.get(name, "define it or import it first")
                msg = f"`{name}` is never defined anywhere in the notebook"
                if star_import_from_cell is not None:
                    msg += f" (may come from the `*` import in cell {star_import_from_cell} — verify)"
                findings.append((sev, cell_no, line, msg, hint))
        deferred_all.extend((n, ln, cell_no, fn) for n, ln, fn in v.deferred)
        defined |= v.defs

    # ---- pass 3: names referenced inside function/class bodies ----
    seen_deferred = set()
    for name, line, cell_no, container in deferred_all:
        used_names_anywhere.add(name)
        if name in defined or name in BUILTINS:
            continue
        key = (name, container)
        if key in seen_deferred:
            continue
        seen_deferred.add(key)
        sev = "WARNING" if star_import_from_cell is not None else "ERROR"
        hint = ALIAS_HINTS.get(name, "define/import it before this function is called")
        findings.append((sev, cell_no, line,
                         f"`{name}` (used inside `{container}`) is never defined "
                         f"anywhere in the notebook", hint))

    # ---- pass 4: hygiene notes ----
    for name, cs in import_lines.items():
        if len(cs) > 1:
            findings.append(("NOTE", cs[1], 0,
                             f"`{name}` imported in multiple cells: {cs}",
                             "keep all imports in the setup cell"))
        if name not in used_names_anywhere:
            findings.append(("NOTE", cs[0], 0, f"import `{name}` appears unused",
                             "drop it or use it"))
    shadowable = {"list", "dict", "set", "id", "sum", "min", "max", "type",
                  "input", "filter", "map", "str", "len", "next", "vars", "range"}
    for name, first_cell in all_module_defs.items():
        if name in shadowable:
            findings.append(("NOTE", first_cell, 0,
                             f"`{name}` shadows a Python builtin",
                             "rename to avoid confusing later cells"))

    # ---- pass 5: runtime contract (rules.md §1.3a) ----
    # Each notebook runs on exactly ONE platform, declared as CONFIG['runs_on'], and verified
    # only with the two markers unique to a platform: /var/colab/hostname (Colab) and the
    # KAGGLE_KERNEL_RUN_TYPE env var (Kaggle). `/kaggle/input` exists on Colab (kagglehub mounts
    # Kaggle datasets there) and `google.colab` imports on Kaggle (the image ships it), so
    # neither may decide the platform — each has misrouted a real run (exp_006, exp_009).
    findings.extend(check_runtime_contract(parsed, cells))
    findings.extend(check_casmi_stamp(nb, cells))
    findings.extend(check_kaggle_auth(cells))
    findings.extend(check_no_hashing(parsed, cells))

    order = {"ERROR": 0, "WARNING": 1, "NOTE": 2}
    findings.sort(key=lambda f: (order[f[0]], f[1], f[2]))
    return {"n_code_cells": len(cells), "skipped_cells": skipped_cells,
            "findings": [{"severity": s, "cell": c, "line": l, "issue": m, "fix": fx}
                         for s, c, l, m, fx in findings]}


RUNS_ON = re.compile(r"""['"]?runs_on['"]?\s*[=:]\s*['"](colab|kaggle)['"]""")
AMBIGUOUS_DIR = re.compile(r"""(exists|isdir)\(\s*['"]/kaggle/input/?['"]\s*\)""")
ENV_ASSERT = re.compile(r"paths\.ENV\s*==\s*CONFIG\[\s*['\"]runs_on['\"]\s*\]"
                        r"|CONFIG\[\s*['\"]runs_on['\"]\s*\]\s*==\s*paths\.ENV")
GUARD_HINT = "copy the runtime guard from docs/ENV.md \"Runtime contract\" into cell 02"


def _imports_google_colab(node) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Import) and any(a.name.startswith("google.colab") for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("google.colab"):
            return True
    return False


def _catches_import_error(handler) -> bool:
    t = handler.type
    names = [t] if t is not None and not isinstance(t, ast.Tuple) else list(getattr(t, "elts", []))
    return t is None or any(isinstance(x, ast.Name) and x.id in
                            ("ImportError", "ModuleNotFoundError", "Exception") for x in names)


STAMP_MARKER = "# [cell 00] casmi code"       # old: the code itself, embedded (pre-2026-11-04)
LOADER_MARKER = "# [cell 00] casmi loader"    # new: loads the casmi26-code Dataset (rules.md §1.3b)


def _is_stamp(src: str) -> bool:
    """A generated cell 00 (embedded copy or loader) is tooling output, not the notebook's own code;
    the loader is checked on its own by tools/casmi_code.py `check`."""
    return src.startswith((STAMP_MARKER, LOADER_MARKER))


def check_runtime_contract(parsed, cells) -> list:
    """rules.md §1.3a: one declared platform, verified only by platform-unique markers."""
    out = []
    srcs = ["" if _is_stamp(s) else s for s in ("".join(c.get("source", [])) for c in cells)]
    full = "\n".join(srcs)

    def first_cell(pattern):
        return next((i for i, s in enumerate(srcs, 1) if re.search(pattern, s)), 0)

    if not RUNS_ON.search(full):
        out.append(("ERROR", first_cell(r"CONFIG\s*=") or 1, 0,
                    "CONFIG has no `runs_on='colab'` / `runs_on='kaggle'` — every notebook "
                    "declares exactly one platform (rules.md §1.3a)",
                    "add runs_on to CONFIG and name the same platform in the header's Runtime plan"))
    for marker in ("/var/colab/hostname", "KAGGLE_KERNEL_RUN_TYPE"):
        if marker not in full:
            out.append(("ERROR", first_cell(r"SETUP") or 1, 0,
                        f"runtime guard missing: `{marker}` is never checked, so a run on the "
                        "wrong platform is not stopped", GUARD_HINT))
    m = AMBIGUOUS_DIR.search(full)
    if m:
        out.append(("ERROR", first_cell(re.escape(m.group(0))), 0,
                    "platform inferred from /kaggle/input — Colab has it too (kagglehub mounts "
                    "Kaggle datasets there), so a Colab run is read as Kaggle (exp_009)",
                    "use KAGGLE_KERNEL_RUN_TYPE / /var/colab/hostname only; " + GUARD_HINT))
    for cell_no, tree in parsed:
        if tree is None or not srcs[cell_no - 1]:
            continue
        for n in ast.walk(tree):
            if (isinstance(n, ast.Try) and any(_imports_google_colab(b) for b in n.body)
                    and any(_catches_import_error(h) for h in n.handlers)):
                out.append(("ERROR", cell_no, n.lineno,
                            "platform inferred from whether `google.colab` imports — the Kaggle "
                            "image ships it, so a Kaggle run is read as Colab (exp_006)",
                            "import google.colab only AFTER the runtime guard; " + GUARD_HINT))
    if re.search(r"\bpaths\b", full) and "casmi" in full and not ENV_ASSERT.search(full):
        out.append(("ERROR", first_cell(r"from casmi import[^\n]*\bpaths\b|casmi\.paths") or 1, 0,
                    "no `assert paths.ENV == CONFIG['runs_on']` — an out-of-date copy of casmi/paths.py "
                    "would silently pick the wrong paths",
                    "assert it right after `from casmi import paths`"))
    return out


# ---- rules.md §1.3b: casmi comes only from the stamped cell 00, and it must match src/casmi/ ----
_REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[4]
OLD_CASMI_SOURCES = re.compile(r"MyDrive/casmi26/src|casmi26-repo")


def _load_stamp_module():
    path = _REPO_ROOT / "src" / "casmi" / "stamp.py"
    if not path.exists():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("_casmi_stamp", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_loader_tool():
    path = _REPO_ROOT / "tools" / "casmi_code.py"
    if not path.exists():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("_casmi_code", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_casmi_stamp(nb, cells) -> list:
    out = []
    if any("".join(c.get("source", [])).startswith(LOADER_MARKER) for c in cells):
        tool = _load_loader_tool()
        if tool is None:
            return [("WARNING", 1, 0, "cannot verify the loader cell 00 (tools/casmi_code.py not found)",
                     "run the precheck from inside the repo")]
        return [(sev, 1, 0, issue, fix) for sev, issue, fix in tool.check(nb)]
    srcs = ["" if _is_stamp(s) else s for s in ("".join(c.get("source", [])) for c in cells)]
    uses_casmi = any(re.search(r"^\s*(from casmi\b|import casmi\b)", s, re.M) for s in srcs)
    m = next(((i, mm) for i, s in enumerate(srcs, 1) for mm in [OLD_CASMI_SOURCES.search(s)] if mm), None)
    if m:
        out.append(("ERROR", m[0], 0,
                    f"casmi loaded from `{m[1].group(0)}` — notebooks carry their own copy of the "
                    "code in cell 00 now; Drive src/ and the casmi26-repo Dataset are retired",
                    "delete that loader and run `python -m casmi.stamp <notebook>` (rules.md §1.3b)"))
    if not uses_casmi:
        return out
    stamp = _load_stamp_module()
    if stamp is None:
        out.append(("WARNING", 1, 0, "cannot verify cell 00 against src/casmi/ (repo not found)",
                    "run the precheck from inside the repo"))
        return out
    if stamp.stamped_hash(nb) is None:
        out.append(("ERROR", 1, 0, "notebook imports casmi but has no cell 00 loader",
                    "run `python tools/casmi_code.py cell <notebook>` (rules.md §1.3b)"))
        return out
    # `staleness` knows which modules THIS cell 00 carries, so a slim notebook is checked against
    # its own module set and against its own imports, and a whole-package one against the package.
    why = stamp.staleness(nb, stamp.package_files(_REPO_ROOT / "src" / "casmi"))
    if why:
        out.append(("ERROR", 1, 0, f"stale code copy — {why}",
                    "re-run `python -m casmi.stamp <notebook>` (old notebooks are otherwise frozen, "
                    "rules.md §1.3b.8)"))
    return out


# ---- rules.md §0.9: nothing hashes, digests or checksums our own files, runs or artifacts -----
# Added 2026-11-01 (J: "just make sure it is a rule. THAT IS FOLLOWED") after exp_042 wrote a
# digest-named run folder and printed four `hashing input` lines eight days after the rule was
# decided. Cell 00 is the generated package copy and carries the §0.9 carve-outs (the cell-00
# source stamp and external_pool.key_fingerprint), so it is skipped here; `tests/test_no_hashing_rule.py`
# is what holds src/casmi/ to the rule.
HASH_MODULES = {"hashlib", "zlib", "crc32c", "xxhash", "cryptography", "Crypto", "nacl"}
HASH_CALLS = {"sha1", "sha224", "sha256", "sha384", "sha512", "md5", "blake2b", "blake2s",
              "hexdigest", "file_digest", "crc32", "adler32"}
BANNED_STRINGS = (".sha256", ".md5", "hashing input")
_FIX_09 = ("name the run ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM> (casmi.next72.make_run or "
           "experiment_validation.prepare_run) and record input PATHS in run_identity.json; if you "
           "believe a run cannot be identified without a digest, say so in the thread and stop "
           "(rules.md §0.9)")


def _docstrings(tree) -> set:
    """A docstring that describes the rule is not a breach of it, so docstrings are immune."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = (node.body or [None])[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                out.add(id(first.value))
    return out


def check_no_hashing(parsed, cells) -> list:
    out = []
    for (i, tree), cell in zip(parsed, cells):
        if tree is None or _is_stamp("".join(cell.get("source", []))):
            continue
        immune = _docstrings(tree)
        for node in ast.walk(tree):
            what = None
            if isinstance(node, ast.Import):
                hit = [a.name for a in node.names if a.name.split(".")[0] in HASH_MODULES]
                what = f"imports {', '.join(hit)}" if hit else None
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in HASH_MODULES:
                    what = f"imports from {node.module}"
            elif isinstance(node, ast.Call):
                name = (node.func.attr if isinstance(node.func, ast.Attribute)
                        else node.func.id if isinstance(node.func, ast.Name) else None)
                if (isinstance(node.func, ast.Name) and name == "__import__" and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and str(node.args[0].value).split(".")[0] in HASH_MODULES):
                    what = f"imports {node.args[0].value}"
                elif name in HASH_CALLS:
                    what = f"calls {name}()"
            elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                  and id(node) not in immune):
                hit = [b for b in BANNED_STRINGS if b in node.value]
                what = f"writes {hit[0]!r}" if hit else None
            if what:
                out.append(("ERROR", i, getattr(node, "lineno", 0),
                            f"hashing our own files or runs — {what} (rules.md §0.9)", _FIX_09))
    # A run directory sliced out of a stamp is the exact shape that got past review in exp_042.
    for (i, tree), cell in zip(parsed, cells):
        if tree is None or _is_stamp("".join(cell.get("source", []))):
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id in {"digest", "source_stamp", "stamp"}
                    and isinstance(node.slice, ast.Slice)):
                out.append(("ERROR", i, node.lineno,
                            f"run path sliced out of `{node.value.id}` — a digest-named run "
                            "directory (rules.md §0.9)", _FIX_09))
    return out


# ---- rules.md §1.3c: Kaggle API auth is the KGAT token in KAGGLE_API_TOKEN, never legacy creds ----
LEGACY_KAGGLE_AUTH = re.compile(r"kaggle\.json|KAGGLE_KEY|KAGGLE_USERNAME")


def check_kaggle_auth(cells) -> list:
    out = []
    for i, c in enumerate(cells, 1):
        src = "".join(c.get("source", []))
        if _is_stamp(src):
            continue
        m = LEGACY_KAGGLE_AUTH.search(src)
        if m:
            out.append(("ERROR", i, src[:m.start()].count("\n") + 1,
                        f"legacy Kaggle credential `{m.group(0)}` — the KGAT token sent as a key gets "
                        "401 Unauthorized (exp_011)",
                        "set os.environ['KAGGLE_API_TOKEN'] before importing kaggle; owner from "
                        "api.get_config_value('username') (rules.md §1.3c, docs/ENV.md)"))
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    result = check(sys.argv[1])
    if "--json" in sys.argv:
        print(json.dumps(result, indent=2)); return
    f = result["findings"]
    n_err = sum(1 for x in f if x["severity"] == "ERROR")
    n_warn = sum(1 for x in f if x["severity"] == "WARNING")
    print(f"Checked {result['n_code_cells']} code cells"
          + (f" (skipped %%-magic cells: {result['skipped_cells']})"
             if result["skipped_cells"] else ""))
    for x in f:
        loc = f"[cell {x['cell']}" + (f", line {x['line']}]" if x["line"] else "]")
        print(f"{x['severity']:7} {loc:18} {x['issue']}\n{'':26}-> {x['fix']}")
    print(f"\n{n_err} error(s), {n_warn} warning(s), "
          f"{len(f)-n_err-n_warn} note(s)")
    print("VERDICT:", "FIX FIRST" if n_err else
          ("REVIEW WARNINGS" if n_warn else "READY TO RUN (static checks clean)"))
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()