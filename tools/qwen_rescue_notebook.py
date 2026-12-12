"""Build the exp_201 Kaggle notebook: the scored 0.526 notebook plus two guarded add-on cells.

The base notebook is not changed. One cell is inserted just before its pre-overlay snapshot cell
(our generator runs there, so the lists it scores are the ones the STRAT cell hands the weak group
back at the end) and one just after its STRAT cell (admission, so nothing it inserts is erased).
Both cells keep ``submission.csv`` exactly as they found it on any failure or timeout.

    python tools/qwen_rescue_notebook.py BASE.ipynb --out DIR

Writes ``exp201_qwen-rescue_kaggle.ipynb`` and the two cells as ``.py`` files, so either can be
pasted into a Copy & Edit of the base by hand.
"""
import argparse
import ast
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from casmi_code import render_cell                                            # noqa: E402

EXP_ID = 'exp_201'
MODULES = ['edit_pilot', 'qwen_pilot', 'qwen_rescue']
ATTACH = ['casmi26-code', 'casmi26-qwen-generator-v1', 'casmi26-edit-pilot-v1',
          'casmi26-formula-v2', 'casmi26-wheels']
SNAPSHOT_MARKER = 'snapshot of the answer lists right before the overlay'
STRAT_MARKER = 'STRAT_ON = True'
WEAK_MARKER = 'def _weak_group('


def source(cell):
    return ''.join(cell['source'])


def locate(nb, marker, what):
    found = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and marker in source(c)]
    if len(found) != 1:
        raise ValueError(f'expected exactly one {what} cell ({marker!r}), found {found}')
    return found[0]


def guarded_loader():
    loader = render_cell('kaggle', MODULES, ATTACH)
    if "'''" in loader or '\\' in loader:
        raise ValueError('the generated loader cannot be embedded in a raw string')
    return ('# casmi loader, guarded so a loader failure can never fail the submission\n'
            'EXP201_LOADER_ERROR = None\n'
            'try:\n'
            "    exec(compile(r'''" + loader + "''', 'casmi_loader', 'exec'), globals())\n"
            'except BaseException as exp201_loader_failure:\n'
            '    if isinstance(exp201_loader_failure, KeyboardInterrupt):\n'
            '        raise\n'
            "    EXP201_LOADER_ERROR = f'{type(exp201_loader_failure).__name__}: {exp201_loader_failure}'\n"
            "    print('[exp_201] casmi loader failed, the notebook keeps its own result:', EXP201_LOADER_ERROR)\n")


def literal(cfg):
    return json.dumps(cfg, indent=1).replace('true', 'True').replace('false', 'False').replace('null', 'None')


GENERATE = '''\
# ════ {exp_id} · step 1 of 2 · our exp_123 Qwen generator over the weak group · Author J ════
# Place this cell immediately BEFORE the "snapshot of the answer lists right before the overlay"
# cell: the lists scored here are then exactly the ones the STRAT cell restores for the weak group.
# Add Input before Save Version (all J's own private Datasets): {attach}
# This cell never writes submission.csv. A missing Dataset, a failed import, a worker that dies or
# the budget running out leaves the notebook's own run untouched and is recorded.
import time as exp201_time

EXP201_STARTED = exp201_time.monotonic()
EXP201_CONFIG = {config}
print('[{exp_id} step 1] config:', EXP201_CONFIG, flush=True)

{loader}
# Setup and generation, every failure contained
import glob as exp201_glob
import os as exp201_os
import traceback as exp201_tb
from pathlib import Path as Exp201Path

EXP201_GENERATION = {{'status': 'not_run'}}
EXP201_WORK = Exp201Path(str(globals().get('ROOT', '/kaggle/working')))
EXP201_IS_RERUN = bool(globals().get('IS_RERUN', False)) or bool(exp201_os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
try:
    assert exp201_os.environ.get('KAGGLE_KERNEL_RUN_TYPE'), '{exp_id} runs on Kaggle only'
    assert EXP201_LOADER_ERROR is None, EXP201_LOADER_ERROR
    import casmi as exp201_casmi
    from casmi import qwen_rescue as exp201_rescue
    from rdkit import rdBase as exp201_rdbase
    assert exp201_rdbase.rdkitVersion == '2026.03.3', f'RDKit {{exp201_rdbase.rdkitVersion}} is not the metric pin'
    import torch as exp201_torch

    if 'COMP' in globals():
        EXP201_COMP = Exp201Path(str(COMP))
    else:
        exp201_found = sorted(Exp201Path(p).parent for p in exp201_glob.glob('/kaggle/input/**/test.parquet', recursive=True)
                              if (Exp201Path(p).parent / 'train.parquet').is_file())
        assert exp201_found, 'no competition folder with test.parquet and train.parquet'
        EXP201_COMP = exp201_found[0]
    assert (EXP201_WORK / 'submission.csv').is_file(), 'the base pipeline has not written submission.csv yet'

    exp201_inputs = [Exp201Path('/kaggle/input')]
    EXP201_QWEN = exp201_rescue.locate_package(exp201_rescue.MANIFEST, exp201_inputs,
                                               EXP201_WORK / 'exp201_unpack', 'exp201_qwen_pkg')
    EXP201_EDITS = exp201_rescue.locate_package(exp201_rescue.EDIT_MANIFEST, exp201_inputs,
                                                EXP201_WORK / 'exp201_unpack', 'exp201_edit_pkg')
    EXP201_SITE = exp201_rescue.prepare_site([EXP201_QWEN, EXP201_EDITS], EXP201_WORK / 'exp201_site')
    EXP201_CASMI_ROOT = str(Exp201Path(exp201_casmi.__file__).resolve().parents[1])
    print('[{exp_id}] qwen', EXP201_QWEN, '· judge', EXP201_EDITS, '· site', EXP201_SITE, flush=True)

    EXP201_DEVICES = exp201_torch.cuda.device_count() if exp201_torch.cuda.is_available() else 0
    assert EXP201_DEVICES, '{exp_id} needs a GPU'
    EXP201_WEAK = sorted(exp201_rescue.weak_group(EXP201_WORK, EXP201_COMP, EXP201_CONFIG['lib_tau']))
    print(f'[{exp_id}] weak group: {{len(EXP201_WEAK)}} of the notebook lists', flush=True)
    assert EXP201_WEAK, 'no weak-group molecule to generate for'

    # The clock is the kernel's, so the cutoff holds wherever this cell sits.
    exp201_elapsed = exp201_time.monotonic() - EXP201_STARTED
    try:
        import psutil as exp201_psutil
        exp201_elapsed = max(exp201_elapsed, exp201_time.time()
                             - exp201_psutil.Process(exp201_os.getpid()).create_time())
    except Exception:
        pass
    exp201_left = EXP201_CONFIG['runtime_hours'] * 3600 - exp201_elapsed - EXP201_CONFIG['reserve_minutes'] * 60
    exp201_budget = min(EXP201_CONFIG['budget_minutes'] * 60, exp201_left)
    if not EXP201_IS_RERUN:
        # Save Version proves the whole path on a few molecules without spending the commit's clock.
        EXP201_WEAK = EXP201_WEAK[:EXP201_CONFIG['commit_smoke_molecules']]
        exp201_budget = min(exp201_budget, EXP201_CONFIG['commit_smoke_minutes'] * 60)
    print(f'[{exp_id}] elapsed {{exp201_elapsed / 60:.1f}} min · molecules {{len(EXP201_WEAK)}} · '
          f'budget {{exp201_budget / 60:.1f}} min · GPUs {{EXP201_DEVICES}}', flush=True)
    assert exp201_budget >= 180, 'not enough time left for the generator; the notebook runs on unchanged'
    EXP201_GENERATION = exp201_rescue.generate(
        dict(EXP201_CONFIG['generate'], seed=EXP201_CONFIG['seed']), EXP201_WORK,
        EXP201_COMP / 'test.parquet', EXP201_EDITS, EXP201_QWEN, EXP201_WEAK,
        EXP201_CASMI_ROOT, EXP201_SITE['site'], exp201_budget, devices=EXP201_DEVICES)
    EXP201_GENERATION['status'] = 'complete'
    EXP201_GENERATION['weak_group'] = len(EXP201_WEAK)
    EXP201_GENERATION['is_rerun'] = EXP201_IS_RERUN
except Exception as exp201_error:
    EXP201_GENERATION = {{'status': 'skipped_notebook_untouched',
                         'error': f'{{type(exp201_error).__name__}}: {{exp201_error}}'}}
    print(exp201_tb.format_exc()[-2000:], flush=True)
print('[{exp_id} step 1 done]', {{k: v for k, v in EXP201_GENERATION.items()
                                if k not in ('generator', 'policy')}}, flush=True)
'''

ADMIT = '''\
# ════ {exp_id} · step 2 of 2 · admit one generated structure at rank 2 · Author J ════
# Place this cell immediately AFTER the STRAT cell. It MUST run after it: STRAT gives the weak
# group its pre-overlay list back, so anything inserted earlier is erased for exactly these
# molecules. Rank 1 is never touched. submission.csv is replaced atomically only after every
# check passes; on any failure the notebook's own file stands.
import json as exp201_json
import traceback as exp201_admit_tb

EXP201_ADMISSION = {{'status': 'not_run'}}
try:
    exp201_generated = globals().get('EXP201_GENERATION', {{'status': 'not_run'}})
    assert exp201_generated.get('status') == 'complete', f"step 1 did not run: {{exp201_generated.get('status')}}"
    from casmi import qwen_rescue as exp201_rescue
    # The notebook's own helper is the authority on the weak group.
    exp201_weak = sorted(_weak_group())
    EXP201_ADMISSION = exp201_rescue.admit(EXP201_WORK, EXP201_CONFIG['admission'],
                                           molecule_ids=exp201_weak, source=EXP201_WORK)
    EXP201_ADMISSION['weak_group_helper'] = len(exp201_weak)
    EXP201_ADMISSION['weak_group_step1'] = int(exp201_generated.get('weak_group', 0))
except Exception as exp201_admit_error:
    EXP201_ADMISSION = {{'status': 'error_submission_kept',
                        'error': f'{{type(exp201_admit_error).__name__}}: {{exp201_admit_error}}'}}
    print(exp201_admit_tb.format_exc()[-2000:], flush=True)
try:
    (EXP201_WORK / 'exp201_run.json').write_text(exp201_json.dumps(
        dict(config=EXP201_CONFIG, generation=globals().get('EXP201_GENERATION'),
             runtime=globals().get('EXP201_RUNTIME'), admission=EXP201_ADMISSION,
             code=globals().get('CASMI_CODE_INFO'), score=None), indent=2, default=str) + '\\n', encoding='utf-8')
except Exception as exp201_receipt_error:
    print('[{exp_id}] receipt not written:', exp201_receipt_error, flush=True)
print('[{exp_id} step 2 done]', EXP201_ADMISSION, flush=True)
'''


def cells(cfg):
    generate = GENERATE.format(exp_id=EXP_ID, attach=', '.join(ATTACH), config=literal(cfg),
                               loader=guarded_loader())
    admit = ADMIT.format(exp_id=EXP_ID)
    for text in (generate, admit):
        ast.parse(text)
    return generate, admit


def build(base, cfg):
    nb = copy.deepcopy(base)
    snapshot = locate(nb, SNAPSHOT_MARKER, 'pre-overlay snapshot')
    strat = locate(nb, STRAT_MARKER, 'STRAT')
    locate(nb, WEAK_MARKER, 'weak-group helper')
    if not snapshot < strat:
        raise ValueError('the snapshot cell must come before the STRAT cell')
    generate, admit = cells(cfg)
    code = lambda text: dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                             source=text.splitlines(keepends=True))
    nb['cells'].insert(strat + 1, code(admit))
    nb['cells'].insert(snapshot, code(generate))
    return nb, generate, admit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='the scored 0.526 notebook')
    parser.add_argument('--out', type=Path, default=ROOT / 'notebooks', help='output directory')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / f'{EXP_ID}.json')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    base = json.loads(args.base.read_text(encoding='utf-8'))
    nb, generate, admit = build(base, cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f'{EXP_ID.replace("_", "")}_qwen-rescue_kaggle'
    (args.out / f'{name}.ipynb').write_text(json.dumps(nb, indent=1) + '\n', encoding='utf-8')
    (args.out / f'{EXP_ID.replace("_", "")}_step1_generate_cell.py').write_text(generate, encoding='utf-8')
    (args.out / f'{EXP_ID.replace("_", "")}_step2_admit_cell.py').write_text(admit, encoding='utf-8')
    print(f'{args.out / name}.ipynb · {len(nb["cells"])} cells (base {len(base["cells"])})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
