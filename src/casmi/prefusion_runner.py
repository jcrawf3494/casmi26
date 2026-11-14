"""Child process for exp114: execute the frozen baseline through core43 only."""
import json
import os
from pathlib import Path
import shutil
import sys
import time


def execute(plan, scope, out, competition, work, expected, coverage, io, complete_tails, validate):
    import numpy as np
    import pandas as pd
    stages = []
    for index, source in plan:
        before = time.monotonic()
        print(f'PIPELINE CELL {index} START', flush=True)
        exec(compile(source, f'original_prefusion_cell_{index}', 'exec'), scope)
        if index == 26:
            scope['COMP'] = str(competition)
        if index == 32:
            coverage.verify(scope, out, competition)
        if index == 34:
            if scope['rr'].returncode != 0 or not (work/'pc_lists.json').exists():
                raise RuntimeError('PubChem subprocess failed; no silent channel fallback')
        if index == 39:
            if int(scope['n_err']) or set(map(str, scope['BASE'])) != set(expected):
                raise RuntimeError('Main engine failed or omitted current molecules')
        if index == 41:
            health = {k: scope.get(k) for k in ['CLAW_ICE_HEALTH', 'CLAW_GL_HEALTH']}
            io.write_json(out/'forward_health.json', health)
            if any('FAILED' in str(value) for value in health.values()):
                raise RuntimeError('Upstream simulator failed; refusing a different pre-fusion algorithm')
        stages.append(dict(cell=index, seconds=time.monotonic()-before, status='ok'))
        io.write_json(out/'stages.json', stages)
        print(f'PIPELINE CELL {index} DONE ({stages[-1]["seconds"]:.1f}s)', flush=True)
    if not stages or stages[-1]['cell'] != 43 or any(s['cell'] > 43 for s in stages):
        raise ValueError('Pre-fusion boundary was not respected')
    if set(scope['te'].molecule_id.astype(str)) != set(expected):
        raise ValueError('Source truncated or changed the current query cohort')
    raw = pd.read_csv(work/'submission.csv', dtype=str, keep_default_na=False)
    shutil.copy2(work/'submission.csv', out/'prefusion_raw.csv')
    # Hide the unvalidated upstream file before doing metric dedupe and tail completion.
    (work/'submission.csv').unlink()
    targets = scope['te'].groupby('molecule_id', sort=False).nm.agg(
        lambda s: float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else float('nan')).to_dict()
    result, changes = complete_tails(raw, expected, scope['P'].smiles, scope['P'].mass, targets)
    target = out/'validated_predictions.csv'
    result.to_csv(target, index=False)
    validate(str(target), set(expected))
    io.write_frame(out/'completion_audit.parquet', changes)
    io.write_json(out/'execution_receipt.json', dict(complete=True, stop_cell=43, input_ids=expected,
        processed_molecules=len(expected), all_prefixes_preserved=bool(changes.prefix_preserved.all()),
        all_leaders_preserved=bool(changes.leader_preserved.all()),
        short_lists_completed=int(changes.appended.gt(0).sum()),
        pubchem_missing_ids=sorted(set(expected)-set(map(str, scope['PC']))),
        engine2_used_for_upstream_simulator_candidates=True,
        engine2_fusion_executed=False, later_overlays_executed=False))


def main():
    import pandas as pd
    from casmi import prefusion, baseline_engine2, sprint_io
    # Capture our callables before the upstream package claims the name casmi.
    from casmi.submission import validate
    own_complete = prefusion.complete_tails
    plan = prefusion.execution_plan()
    out, competition, work = (Path(p).resolve() for p in sys.argv[1:4])
    expected = pd.read_csv(competition/'sample_submission.csv', dtype=str).molecule_id.tolist()
    os.chdir(work)
    if (work/'submission.csv').exists() or (work/'work/spec_meta.parquet').exists():
        raise ValueError('Fresh pipeline directory required')
    for name in list(sys.modules):
        if name == 'casmi' or name.startswith('casmi.'):
            sys.modules.pop(name)
    scope = {'__name__': '__main__'}
    execute(plan, scope, out, competition, work, expected, baseline_engine2, sprint_io, own_complete, validate)


if __name__ == '__main__':
    main()
