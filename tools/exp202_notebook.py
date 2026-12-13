"""exp_202: put the coverage-portfolio cell into a Copy & Edit of the scored 0.526 notebook.

usage: python tools/exp202_notebook.py <scored.ipynb> <out.ipynb> [cell.py]

Every inherited cell is copied byte for byte -- the variants that did not beat the base rewrote
upstream stage cells and wrapped the rest in a helper that swallows exceptions, so their base was
not the scored path. This tool adds exactly one cell and changes nothing else.

The cell goes immediately before the notebook's final-checks cell, so those checks validate the
file this cell wrote rather than the one before it. If no final-checks cell is found the cell goes
last, and the caller is told which happened.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CELL = ROOT / "notebooks" / "exp202_tail_portfolio_cell.py"
FINAL_MARKER = "Final checks:"
CELL_MARKER = "exp_202 ·"


def find_final_checks(cells: list[dict]) -> int | None:
    """Index of the notebook's final-checks cell, or None."""
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        if FINAL_MARKER in "".join(cell.get("source", [])):
            return index
    return None


def build(scored: Path, out: Path, cell_source: str) -> dict:
    """Write `out` and return what was done."""
    notebook = json.loads(scored.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    before = len(cells)
    assert before, "the scored notebook has no cells"
    already = [i for i, c in enumerate(cells)
               if CELL_MARKER in "".join(c.get("source", []))]
    assert not already, f"the exp_202 cell is already at {already}"

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": cell_source.splitlines(keepends=True),
    }
    at = find_final_checks(cells)
    placement = "before the final checks"
    if at is None:
        at = len(cells)
        placement = "last (no final-checks cell found)"
    cells.insert(at, new_cell)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"out": str(out), "cells_before": before, "cells_after": len(cells),
            "inserted_at": at, "placement": placement}


def main(argv: list[str]) -> int:
    if not 2 <= len(argv) <= 3:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    scored, out = Path(argv[0]), Path(argv[1])
    cell = Path(argv[2]) if len(argv) > 2 else DEFAULT_CELL
    report = build(scored, out, cell.read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
