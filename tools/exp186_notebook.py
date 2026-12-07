"""Build the exp_186 / exp_187 Kaggle notebooks: the public 0.520 notebook plus one guarded add-on cell.

The add-on is the exp_186 overlay notebook's loader, config, setup, apply and receipt cells joined into
one cell, with the loader guarded so that nothing in it can fail the submission. The config comes from
configs/<exp_id>.json. The base notebook runs exactly as it scored.

    python tools/exp186_notebook.py BASE.ipynb --out DIR
"""
import argparse
import ast
import copy
import json
import re
from pathlib import Path

from casmi_code import find_cell

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "notebooks" / "exp_186_timstof-ranker-rank1.ipynb"
ARMS = {"exp_186": "exp186_timstof-rank1", "exp_187": "exp187_timstof-group"}


def source(cell):
    return "".join(cell["source"])


def config_cell(text, cfg):
    literal = json.dumps(cfg, indent=1).replace("true", "True").replace("false", "False")
    new, count = re.subn(r"EXP186_CONFIG = \{.*?\n\}\n", lambda _: f"EXP186_CONFIG = {literal}\n", text, flags=re.S)
    if count != 1:
        raise ValueError("the overlay config cell must assign EXP186_CONFIG once")
    return new


def add_on(overlay, cfg):
    """One cell for the end of the base notebook: config, guarded loader, setup, apply and receipt."""
    if find_cell(overlay) != 1:
        raise ValueError("the overlay must be header, generated loader, config, setup, apply, receipt")
    loader, config, setup, apply_, receipt = (source(c) for c in overlay["cells"][1:6])
    if "'''" in loader or "\\" in loader:
        raise ValueError("the generated loader cannot be embedded in a raw string")
    guarded = (
        "# [cell 00] casmi loader, guarded so a loader failure can never fail the submission\n"
        "EXP186_LOADER_ERROR = None\n"
        "try:\n"
        "    exec(compile(r'''" + loader + "''', 'casmi_loader', 'exec'), globals())\n"
        "except BaseException as exp186_loader_failure:\n"
        "    if isinstance(exp186_loader_failure, KeyboardInterrupt):\n"
        "        raise\n"
        "    EXP186_LOADER_ERROR = f'{type(exp186_loader_failure).__name__}: {exp186_loader_failure}'\n"
        "    print(f'[cell 00] casmi loader failed, the base list will be kept: {EXP186_LOADER_ERROR}')\n"
    )
    check = '    assert exp186_os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "exp_186 runs on Kaggle only"\n'
    if setup.count(check) != 1:
        raise ValueError("the overlay setup cell changed; update add_on")
    setup = setup.replace(check, check + "    assert EXP186_LOADER_ERROR is None, EXP186_LOADER_ERROR\n", 1)
    attach = ", ".join(["casmi26-code", cfg["weights_dataset"]])
    head = (f"# ════ {cfg['exp_id']} add-on · Author J · the LAST cell of the public 0.520 notebook ════\n"
            f"# Add Input before Save Version: {attach} (your own Datasets).\n"
            "# Runs after the base notebook has written /kaggle/working/submission.csv. If anything here fails,\n"
            "# runs out of time or the exp_178 gate is not met, the base notebook's own submission stands.\n")
    cell = "\n".join([head, config_cell(config, cfg), guarded, setup, apply_, receipt])
    ast.parse(cell)
    return cell


def header(overlay, cfg):
    text = source(overlay["cells"][0])
    if cfg["exp_id"] != "exp_186":
        mode, margin = cfg["rerank"]["mode"], cfg["rerank"]["margin"]
        text = text.replace("# exp_186 · Our timsTOF isomer ranker decides rank 1 in the public 0.520 pipeline",
                            f"# {cfg['exp_id']} · Our timsTOF isomer ranker reorders same-formula candidates "
                            f"in the public 0.520 pipeline ({mode}, margin {margin})", 1)
    return text


def build(base, overlay, cfg):
    nb = copy.deepcopy(base)
    if "submission.csv" not in source(nb["cells"][-1]):
        raise ValueError("the base's last cell must be the one that finishes submission.csv")
    tag = cfg["exp_id"].replace("_", "")
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "id": f"{tag}-header",
                           "source": header(overlay, cfg).splitlines(keepends=True)})
    nb["cells"].append({"cell_type": "code", "metadata": {}, "id": f"{tag}-add-on", "execution_count": None,
                        "outputs": [], "source": add_on(overlay, cfg).splitlines(keepends=True)})
    nb["metadata"].pop("papermill", None)
    nb["metadata"].setdefault("kaggle", {}).update(isInternetEnabled=False, isGpuEnabled=True)
    for index, cell in enumerate(nb["cells"]):
        cell["metadata"].pop("papermill", None)
        if "id" not in cell and nb.get("nbformat_minor", 0) >= 5:
            cell["id"] = f"{tag}-{index}"
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
            ast.parse(source(cell))
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text(encoding="utf-8"))
    overlay = json.loads(OVERLAY.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for exp_id, name in ARMS.items():
        cfg = json.loads((ROOT / "configs" / f"{exp_id}.json").read_text(encoding="utf-8"))
        path = args.out / f"{name}_kaggle.ipynb"
        path.write_text(json.dumps(build(base, overlay, cfg), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (args.out / f"{name}_add_on_cell.py").write_text(add_on(overlay, cfg), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
