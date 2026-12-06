"""One-change variants of the public 0.520 base notebook, one Kaggle submission each (Exp_179 onward).

Each variant is the base notebook with a header cell and exact text edits that must each match once.
Everything else runs as the base ran when it scored 0.520.

    python tools/base_variants.py BASE.ipynb --out DIR
"""
import argparse
import ast
import copy
import json
from pathlib import Path

NLC = ("NLC_RANK1 = False", "NLC_RANK1 = True")
ICEGL = ("[0.5, 0.5], top_n=25, min_covered=2)", "[1.0, 1.0], top_n=25, min_covered=2)")
AGREE = ("AGREE_W = 0.5\n", "AGREE_W = 1.0\n")

VARIANTS = {
    "exp179_nlc-rank1": dict(
        title="0.520 notebook with its neutral-loss rank-1 rule switched on",
        hypothesis=("When the leader explains at most 10% of the diagnostic neutral-loss intensity and a same-formula "
                    "challenger at rank 2 or 3 explains at least 70%, the challenger is the right isomer (sugar or acyl "
                    "attachment read straight from the spectrum), so allowing that swap lifts the score above 0.520."),
        edits=[NLC]),
    "exp180_icegl-weight1": dict(
        title="0.520 notebook with the ICEBERG/GLACIER re-ranking weights doubled",
        hypothesis=("The forward-simulated spectra are the only physics signal that separates isomers in the last stage. "
                    "At 0.5/0.5 they never moved a leader in the commit preview. At 1.0/1.0 both simulators agreeing "
                    "can move rank 1, which lifts the score above 0.520."),
        edits=[ICEGL]),
    "exp181_agree-w1": dict(
        title="0.520 notebook with a doubled virtual-tier and analog agreement bonus",
        hypothesis=("A virtual-tier candidate that the independent analog channel also proposes is more often right, so "
                    "doubling its bonus from 0.5 to 1.0 lifts the score above 0.520."),
        edits=[AGREE]),
    "exp182_combined": dict(
        title="0.520 notebook with all three changes from Exp_179, Exp_180 and Exp_181",
        hypothesis="If each single change helps, together they help most.",
        edits=[NLC, ICEGL, AGREE]),
}


def source(cell):
    return "".join(cell["source"])


def header(tag, spec):
    exp_id = "exp_" + tag[3:6]
    changes = "; ".join(f"`{old.strip()}` → `{new.strip()}`" for old, new in spec["edits"])
    return (f"# {exp_id} · {spec['title']}\n\n"
            f"- **Author** J · 2026-12-06 · v1\n"
            f"- **Hypothesis** {spec['hypothesis']}\n"
            f"- **Base** kozykappa/casmi26-lb-0-520-v66ag-overlay-ice-gl (0.520 public), unchanged apart from: {changes}\n"
            f"- Runs on: kaggle (T4, internet off). Inputs: the base notebook's own inputs.\n"
            f"- **Board read** Against 0.520. One public molecule moved to rank 1 is worth about 0.008.\n"
            f"- **Outputs** submission.csv (name fixed by the competition) and the base notebook's own files.\n"
            f"- **Verdict** —\n")


def build(base, tag, spec):
    nb = copy.deepcopy(base)
    for old, new in spec["edits"]:
        hits = [cell for cell in nb["cells"] if cell["cell_type"] == "code" and old in source(cell)]
        if len(hits) != 1 or source(hits[0]).count(old) != 1:
            raise ValueError(f"{tag}: expected {old!r} exactly once in the base")
        hits[0]["source"] = source(hits[0]).replace(old, new, 1).splitlines(keepends=True)
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "id": f"{tag}-header",
                           "source": header(tag, spec).splitlines(keepends=True)})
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
    args.out.mkdir(parents=True, exist_ok=True)
    for tag, spec in VARIANTS.items():
        path = args.out / f"{tag}_kaggle.ipynb"
        path.write_text(json.dumps(build(base, tag, spec), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
