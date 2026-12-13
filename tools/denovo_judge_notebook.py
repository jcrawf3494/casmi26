"""Build the exp_203 Kaggle notebook: exp_201's Qwen rescue plus the de novo judge's opinion.

One cell is inserted immediately before exp_201's step-2 admission cell -- so it runs after the
STRAT cell has restored the weak group's pre-overlay lists and before anything is admitted. It
rescores both of the tables ``qwen_rescue.generate`` wrote, blending the judge's
``log p(SMILES | spectrum)`` with the scores already there, and exp_201's own ``admit`` then runs
completely unchanged on the rescored tables.

Every inherited cell -- the scored 0.526 pipeline AND exp_201's own two cells -- is byte-identical.
The new cell contains its own failures: a missing checkpoint Dataset, a code version without
``casmi.denovo_judge``, an out-of-memory GPU or any exception at all leaves exp_201's tables exactly
as they were, so the notebook falls back to the submission it would have produced anyway.

    python tools/denovo_judge_notebook.py notebooks/exp201_qwen-rescue_kaggle.ipynb --out notebooks

Writes ``exp203_denovo-judge-rescue_kaggle.ipynb`` and the cell as ``exp203_judge_cell.py``, so it
can be pasted into a Copy & Edit of the exp_201 notebook by hand instead.
"""
import argparse
import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXP_ID = 'exp_203'
ADMIT_MARKER = 'exp_201 · step 2 of 2'
GENERATE_MARKER = 'exp_201 · step 1 of 2'
CHECKPOINT_DATASET = 'casmi26-denovo-judge-v1'

JUDGE = '''\
# ════ {exp_id} · the de novo judge scores every candidate · Author J ════
# Place this cell immediately BEFORE exp_201's step-2 admission cell, and therefore after the STRAT
# cell: the lists scored here are the ones admission will actually edit.
# Add Input before Save Version, on top of exp_201's own Datasets: {dataset}
#   (the exp_202 checkpoint, J's own private Dataset — trained on competition train spectra only).
# This cell never writes submission.csv. It rewrites only the two tables exp_201's generator wrote,
# and only after every molecule has been scored. A missing Dataset, a code version without
# casmi.denovo_judge, an out-of-memory GPU or any other failure leaves those tables untouched, so
# admission runs on exp_201's own scores and the notebook's own submission stands.
import time as exp203_time
import traceback as exp203_tb
from pathlib import Path as Exp203Path

EXP203_STARTED = exp203_time.monotonic()
EXP203_CONFIG = {config}
EXP203_JUDGE = {{'status': 'not_run'}}
print('[{exp_id}] config:', EXP203_CONFIG, flush=True)
try:
    exp203_generated = globals().get('EXP201_GENERATION', {{'status': 'not_run'}})
    assert exp203_generated.get('status') == 'complete', \\
        f"exp_201 step 1 did not run ({{exp203_generated.get('status')}}), so there is nothing to judge"
    assert EXP203_CONFIG['enabled'], 'the judge is switched off in this run'
    import importlib.util as exp203_importlib
    assert exp203_importlib.find_spec('casmi.denovo_judge') is not None, (
        'this casmi26-code version has no casmi.denovo_judge — merge the exp_202/exp_203 PR, wait '
        '~1 min for the publish Action, then re-run cell 00')
    from casmi import denovo_judge as exp203_judge
    import torch as exp203_torch

    EXP203_CKPT = exp203_judge.locate_checkpoint([Exp203Path('/kaggle/input')])
    assert EXP203_CKPT is not None, (
        f"no {{exp203_judge.CHECKPOINT}} under /kaggle/input — Add Input: {dataset}")
    exp203_weak = sorted(_weak_group())        # the notebook's own helper is the authority
    print(f'[{exp_id}] checkpoint {{EXP203_CKPT}} · weak group {{len(exp203_weak)}}', flush=True)
    EXP203_JUDGE = exp203_judge.rescore(
        EXP201_WORK, EXP203_CONFIG, EXP203_CKPT, EXP201_COMP / 'test.parquet',
        molecule_ids=exp203_weak, source=EXP201_WORK,
        device='cuda' if exp203_torch.cuda.is_available() else 'cpu')
except Exception as exp203_error:
    EXP203_JUDGE = {{'status': 'skipped_tables_kept',
                    'error': f'{{type(exp203_error).__name__}}: {{exp203_error}}'}}
    print(exp203_tb.format_exc()[-2000:], flush=True)
EXP203_JUDGE['seconds'] = round(exp203_time.monotonic() - EXP203_STARTED, 1)
print('[{exp_id} done]', EXP203_JUDGE, flush=True)
'''


def source(cell):
    return ''.join(cell['source'])


def locate(nb, marker, what):
    found = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and marker in source(c)]
    if len(found) != 1:
        raise ValueError(f'expected exactly one {what} cell ({marker!r}), found {found}')
    return found[0]


def literal(cfg):
    return json.dumps(cfg, indent=1).replace('true', 'True').replace('false', 'False').replace('null', 'None')


def cell(cfg):
    text = JUDGE.format(exp_id=EXP_ID, dataset=CHECKPOINT_DATASET, config=literal(cfg))
    ast.parse(text)
    return text


def build(base, cfg):
    nb = copy.deepcopy(base)
    generate = locate(nb, GENERATE_MARKER, "exp_201's generation")
    admit = locate(nb, ADMIT_MARKER, "exp_201's admission")
    if not generate < admit:
        raise ValueError("exp_201's generation cell must come before its admission cell")
    judge = cell(cfg)
    nb['cells'].insert(admit, dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                                   source=judge.splitlines(keepends=True)))
    return nb, judge


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help="exp_201's built notebook")
    parser.add_argument('--out', type=Path, default=ROOT / 'notebooks')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / f'{EXP_ID}.json')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    base = json.loads(args.base.read_text(encoding='utf-8'))
    nb, judge = build(base, cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f'{EXP_ID.replace("_", "")}_denovo-judge-rescue_kaggle'
    (args.out / f'{name}.ipynb').write_text(json.dumps(nb, indent=1) + '\n', encoding='utf-8')
    (args.out / f'{EXP_ID.replace("_", "")}_judge_cell.py').write_text(judge, encoding='utf-8')
    print(f'{args.out / name}.ipynb · {len(nb["cells"])} cells (base {len(base["cells"])})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
