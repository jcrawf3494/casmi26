# ════ exp_201 · step 2 of 2 · admit one generated structure at rank 2 · Author J ════
# Place this cell immediately AFTER the STRAT cell. It MUST run after it: STRAT gives the weak
# group its pre-overlay list back, so anything inserted earlier is erased for exactly these
# molecules. Rank 1 is never touched. submission.csv is replaced atomically only after every
# check passes; on any failure the notebook's own file stands.
import json as exp201_json
import traceback as exp201_admit_tb

EXP201_ADMISSION = {'status': 'not_run'}
try:
    exp201_generated = globals().get('EXP201_GENERATION', {'status': 'not_run'})
    assert exp201_generated.get('status') == 'complete', f"step 1 did not run: {exp201_generated.get('status')}"
    from casmi import qwen_rescue as exp201_rescue
    # The notebook's own helper is the authority on the weak group.
    exp201_weak = sorted(_weak_group())
    EXP201_ADMISSION = exp201_rescue.admit(EXP201_WORK, EXP201_CONFIG['admission'],
                                           molecule_ids=exp201_weak, source=EXP201_WORK)
    EXP201_ADMISSION['weak_group_helper'] = len(exp201_weak)
    EXP201_ADMISSION['weak_group_step1'] = int(exp201_generated.get('weak_group', 0))
except Exception as exp201_admit_error:
    EXP201_ADMISSION = {'status': 'error_submission_kept',
                        'error': f'{type(exp201_admit_error).__name__}: {exp201_admit_error}'}
    print(exp201_admit_tb.format_exc()[-2000:], flush=True)
try:
    (EXP201_WORK / 'exp201_run.json').write_text(exp201_json.dumps(
        dict(config=EXP201_CONFIG, generation=globals().get('EXP201_GENERATION'),
             runtime=globals().get('EXP201_RUNTIME'), admission=EXP201_ADMISSION,
             code=globals().get('CASMI_CODE_INFO'), score=None), indent=2, default=str) + '\n', encoding='utf-8')
except Exception as exp201_receipt_error:
    print('[exp_201] receipt not written:', exp201_receipt_error, flush=True)
print('[exp_201 step 2 done]', EXP201_ADMISSION, flush=True)
