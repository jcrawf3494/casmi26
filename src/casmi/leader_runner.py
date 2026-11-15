"""Frozen-pipeline child process for exp_116: the supplied run, plus a core43 snapshot.

Author: J. This mirrors the supplied runner module of the attributed reference: it executes
every frozen cell unchanged, in order, then calls the reference's own evidence export and
writes its receipt. The single addition is read-only: after the frozen cell that produces the
pre-fusion list (the exp_114 cutoff), the current predictions file is COPIED aside so the
later gate can compare the earlier leader against the final one in the same run. Nothing is
edited, skipped or reordered, and the copy is never read back into the pipeline.
"""
import json
import os
from pathlib import Path
import shutil
import sys

CORE_CELL = 43


def main():
    from IPython.display import display
    source = Path(sys.argv[1])
    supplied_marker = sys.argv[2]           # the reference's own source marker; recorded, unused
    root = Path(sys.argv[3]).resolve()
    snapshot = Path(sys.argv[4]).resolve()
    assert not os.environ.get('INC_PANEL'), 'Replay input is not allowed'
    root.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    assert not (root/'work/spec_meta.parquet').exists(), 'Fresh pipeline directory required'
    assert not (root/'submission.csv').exists(), 'Fresh pipeline directory required'
    assert not snapshot.exists(), 'Fresh core43 snapshot path required'
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    # The frozen cells bring their own package named casmi; release the import name first.
    sys.path.insert(0, str(source.parent))
    for name in [m for m in sys.modules if m == 'casmi' or m.startswith('casmi.')]:
        sys.modules.pop(name, None)
    scope = {'__name__': '__main__', 'display': display}
    for index, cell in enumerate(json.loads(source.read_text(encoding='utf-8'))['cells']):
        if cell['cell_type'] != 'code':
            continue
        print(f'PIPELINE CELL {index} START', flush=True)
        exec(compile(''.join(cell['source']), f'pipeline_cell_{index}', 'exec'), scope)
        if index == CORE_CELL:
            if not (root/'submission.csv').is_file():
                raise RuntimeError(f'Frozen cell {CORE_CELL} wrote no predictions to snapshot')
            shutil.copy2(root/'submission.csv', snapshot)
            print(f'CORE43 SNAPSHOT {snapshot}', flush=True)
        print(f'PIPELINE CELL {index} DONE', flush=True)
    assert 'candidate_promotion_evidence' in scope, 'Candidate-specific promotion fix missing'
    from export_evidence import export
    export(scope, root)
    (root/'execution_receipt.json').write_text(json.dumps(dict(
        source_marker=supplied_marker, mode='submission',
        source_adaptations=['read-only core43 snapshot after frozen cell 43'],
        candidate_promotion_fix=True, core43_snapshot=str(snapshot),
        is_full_run=bool(scope['IS_RERUN']),
        processed_molecules=int(scope['te'].molecule_id.nunique())), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
