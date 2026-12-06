"""Assemble the exp_177 one-shot Kaggle notebook: a public base pipeline, then our failure-safe overlay.

The base notebook runs verbatim apart from the switches named in CONFIG['base_edits'], applied only
where the base has them. Our loader and overlay cells follow the base cell that finishes its
submission. If any of our cells fails or runs out of time, the base's own submission.csv stands.

    python tools/one_shot_notebook.py BASE.ipynb --list
    python tools/one_shot_notebook.py BASE.ipynb --insert-after N --out DIR [--data-source-id ID ...]
    python tools/one_shot_notebook.py --paste-cell OUT.py    # one cell to paste at the end of a Copy & Edit
"""
import argparse
import ast
import copy
import json
import re
from pathlib import Path

from casmi_code import find_cell
import apex_board_notebooks as abn


ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "notebooks" / "exp_177_one-shot-public-base.ipynb"
BASE_EDIT_KEYS = {"extlib2", "cross_adduct"}
FLAGS = {"extlib2": "ENABLE_EXTLIB2", "cross_adduct": "EXTLIB_CROSS_ADDUCT"}


def source(cell):
    return "".join(cell["source"])


def overlay_config(overlay):
    tree = ast.parse(source(overlay["cells"][2]))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "APEX_BOARD_CONFIG" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("The overlay config cell must assign APEX_BOARD_CONFIG")


def list_cells(base):
    for index, cell in enumerate(base["cells"]):
        text = source(cell)
        first = text.strip().splitlines()[0][:100] if text.strip() else ""
        marks = [m for m in ("submission.csv", "ENABLE_EXTLIB2", "EXTLIB_CROSS_ADDUCT", "def _apex_extlib_overlay(",
                             "IS_RERUN", "PIPELINE_DONE", "COMP =", "ROOT =") if m in text]
        print(f"{index:3d} {cell['cell_type'][:4]} {len(text):7d} | {first} | {', '.join(marks)}")


def apply_base_edits(notebook, edits):
    """Set each named switch where the base defines it once; enabling ExtLib2 also adds the NIST screen."""
    unknown = set(edits) - BASE_EDIT_KEYS
    if unknown:
        raise ValueError(f"Unknown base_edits {sorted(unknown)}")
    cells = notebook["cells"]
    report = {}
    for key, flag in FLAGS.items():
        if key not in edits:
            continue
        pattern = re.compile(rf"^{flag} = (True|False)\b", re.M)
        hits = [cell for cell in cells if cell["cell_type"] == "code" and pattern.search(source(cell))]
        if not hits:
            report[key] = "absent in base"
            continue
        if len(hits) != 1 or len(pattern.findall(source(hits[0]))) != 1:
            raise ValueError(f"{flag} is set more than once in the base")
        before = pattern.search(source(hits[0])).group(1)
        hits[0]["source"] = pattern.sub(f"{flag} = {bool(edits[key])}", source(hits[0]), count=1).splitlines(keepends=True)
        report[key] = f"{before} -> {bool(edits[key])}"
    if edits.get("extlib2") and report.get("extlib2", "").endswith("True"):
        cell = abn.code_cell(cells, "def _apex_extlib_overlay(", "external library")
        text = source(cell)
        if abn.EXT2_SCREEN not in text:
            text = abn.replace_once(text, abn.EXT2_LOAD, abn.EXT2_LOAD + abn.EXT2_SCREEN, "Source C load")
            text = abn.replace_once(text, abn.EXT2_LOOP, abn.EXT2_LOOP + abn.EXT2_SKIP, "Source C row loop")
            cell["source"] = text.splitlines(keepends=True)
        cells.insert(2, {"cell_type": "code", "metadata": {}, "id": "one-shot-extlib2-check",
                         "execution_count": None, "outputs": [],
                         "source": abn.EXTLIB2_CHECK.splitlines(keepends=True)})
        report["nist_screen"] = "added to Source C"
    for cell in cells:
        if cell["cell_type"] == "code":
            ast.parse(source(cell))
    return report


def assemble(base, overlay, insert_after):
    if find_cell(overlay) != 1:
        raise ValueError("The overlay must start with its header, generated loader, and config")
    header, loader_cell, config, *tail = overlay["cells"]
    cells = base["cells"]
    if not 0 <= insert_after < len(cells) or "submission.csv" not in source(cells[insert_after]):
        raise ValueError("--insert-after must name the base cell that finishes submission.csv")
    combined = copy.deepcopy(base)
    combined["cells"] = copy.deepcopy([header, config, *cells[:insert_after + 1], loader_cell, *tail])
    combined["metadata"].pop("papermill", None)
    combined["metadata"].setdefault("kaggle", {}).update(isInternetEnabled=False, isGpuEnabled=True)
    for index, cell in enumerate(combined["cells"]):
        cell["metadata"].pop("papermill", None)
        if "id" not in cell and combined.get("nbformat_minor", 0) >= 5:
            cell["id"] = f"one-shot-{index}"
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    return combined


PASTE_HEAD = """# ════ exp_177 one-shot add-on · Author J · paste this as the LAST cell of your Copy & Edit of the base notebook ════
# Add Input before Save Version: casmi26-code, casmi26-edit-pilot-v1, casmi26-mined-edits-v1 (your own Datasets).
# It runs after the base notebook has written /kaggle/working/submission.csv. On the scoring rerun it applies our
# family and catalogue overlay. If anything here fails or runs out of time, the base notebook's own submission stands.
"""


def paste_cell(overlay):
    """Config, guarded loader, setup, apply and receipt as one cell for the end of any base notebook."""
    cells = [source(cell) for cell in overlay["cells"]]
    loader, config, setup, apply_, receipt = cells[1], cells[2], cells[3], cells[4], cells[5]
    if "\'\'\'" in loader or "\\" in loader:
        raise ValueError("The generated loader cannot be embedded in a raw string")
    guarded = (
        "# [cell 00] casmi loader, guarded so a loader failure can never fail the submission\n"
        "APEX_BOARD_LOADER_ERROR = None\n"
        "try:\n"
        "    exec(compile(r\'\'\'" + loader + "\'\'\', 'casmi_loader', 'exec'), globals())\n"
        "except BaseException as apex_board_loader_failure:\n"
        "    if isinstance(apex_board_loader_failure, KeyboardInterrupt):\n"
        "        raise\n"
        "    APEX_BOARD_LOADER_ERROR = f'{type(apex_board_loader_failure).__name__}: {apex_board_loader_failure}'\n"
        "    print(f'[cell 00] casmi loader failed, overlay will be skipped: {APEX_BOARD_LOADER_ERROR}')\n"
    )
    check = '    assert apex_board_os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "exp_177 runs on Kaggle only"\n'
    if setup.count(check) != 1:
        raise ValueError("The overlay setup cell changed; update paste_cell")
    setup = setup.replace(check, check + "    assert APEX_BOARD_LOADER_ERROR is None, APEX_BOARD_LOADER_ERROR\n", 1)
    cell = "\n".join([PASTE_HEAD, config, guarded, setup, apply_, receipt])
    ast.parse(cell)
    return cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("--paste-cell", type=Path, help="write the single paste-in cell and stop")
    parser.add_argument("--list", action="store_true", help="list the base cells and stop")
    parser.add_argument("--insert-after", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-source-id", type=int, nargs="*", default=[],
                        help="Kaggle datasetVersion IDs to attach (casmi26-code, edit pilot, mined edits)")
    args = parser.parse_args()
    if args.paste_cell:
        overlay = json.loads(OVERLAY.read_text(encoding="utf-8"))
        args.paste_cell.write_text(paste_cell(overlay), encoding="utf-8")
        print(args.paste_cell)
        return
    if args.base is None:
        parser.error("give the base notebook")
    base = json.loads(args.base.read_text(encoding="utf-8"))
    if args.list:
        list_cells(base)
        return
    if args.insert_after is None or args.out is None:
        parser.error("--insert-after and --out are required unless --list is given")
    overlay = json.loads(OVERLAY.read_text(encoding="utf-8"))
    combined = assemble(base, overlay, args.insert_after)
    abn.move_code_preflight(combined)
    report = apply_base_edits(combined, overlay_config(overlay).get("base_edits", {}))
    sources = combined["metadata"]["kaggle"].setdefault("dataSources", [])
    for version_id in args.data_source_id:
        if not any(src.get("sourceId") == version_id for src in sources):
            sources.append({"sourceType": "datasetVersion", "sourceId": version_id})
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "exp177_one-shot.ipynb"
    output.write_text(json.dumps(combined, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"notebook": str(output.resolve()), "base_edits": report}, indent=2))


if __name__ == "__main__":
    main()
