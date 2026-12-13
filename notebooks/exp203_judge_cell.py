# ════ exp_203 · the de novo judge scores every candidate · Author J ════
# Place this cell immediately BEFORE exp_201's step-2 admission cell, and therefore after the STRAT
# cell: the lists scored here are the ones admission will actually edit.
# Add Input before Save Version, on top of exp_201's own Datasets: casmi26-denovo-judge-v1
#   (the exp_202 checkpoint, J's own private Dataset — trained on competition train spectra only).
# This cell never writes submission.csv. It rewrites only the two tables exp_201's generator wrote,
# and only after every molecule has been scored. A missing Dataset, a code version without
# casmi.denovo_judge, an out-of-memory GPU or any other failure leaves those tables untouched, so
# admission runs on exp_201's own scores and the notebook's own submission stands.
import time as exp203_time
import traceback as exp203_tb
from pathlib import Path as Exp203Path

EXP203_STARTED = exp203_time.monotonic()
EXP203_CONFIG = {
 "exp_id": "exp_203",
 "revision": "v1",
 "runs_on": "kaggle",
 "enabled": True,
 "denovo_weight": 0.5,
 "max_spectra": 4,
 "score_batch": 64,
 "checkpoint_dataset": "casmi26-denovo-judge-v1",
 "upstream": [
  "exp_201",
  "exp_202"
 ]
}
EXP203_JUDGE = {'status': 'not_run'}
print('[exp_203] config:', EXP203_CONFIG, flush=True)
try:
    exp203_generated = globals().get('EXP201_GENERATION', {'status': 'not_run'})
    assert exp203_generated.get('status') == 'complete', \
        f"exp_201 step 1 did not run ({exp203_generated.get('status')}), so there is nothing to judge"
    assert EXP203_CONFIG['enabled'], 'the judge is switched off in this run'
    import importlib.util as exp203_importlib
    assert exp203_importlib.find_spec('casmi.denovo_judge') is not None, (
        'this casmi26-code version has no casmi.denovo_judge — merge the exp_202/exp_203 PR, wait '
        '~1 min for the publish Action, then re-run cell 00')
    from casmi import denovo_judge as exp203_judge
    import torch as exp203_torch

    EXP203_CKPT = exp203_judge.locate_checkpoint([Exp203Path('/kaggle/input')])
    assert EXP203_CKPT is not None, (
        f"no {exp203_judge.CHECKPOINT} under /kaggle/input — Add Input: casmi26-denovo-judge-v1")
    exp203_weak = sorted(_weak_group())        # the notebook's own helper is the authority
    print(f'[exp_203] checkpoint {EXP203_CKPT} · weak group {len(exp203_weak)}', flush=True)
    EXP203_JUDGE = exp203_judge.rescore(
        EXP201_WORK, EXP203_CONFIG, EXP203_CKPT, EXP201_COMP / 'test.parquet',
        molecule_ids=exp203_weak, source=EXP201_WORK,
        device='cuda' if exp203_torch.cuda.is_available() else 'cpu')
except Exception as exp203_error:
    EXP203_JUDGE = {'status': 'skipped_tables_kept',
                    'error': f'{type(exp203_error).__name__}: {exp203_error}'}
    print(exp203_tb.format_exc()[-2000:], flush=True)
EXP203_JUDGE['seconds'] = round(exp203_time.monotonic() - EXP203_STARTED, 1)
print('[exp_203 done]', EXP203_JUDGE, flush=True)
