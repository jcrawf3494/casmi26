# [cell 10b — ADD AFTER CELL 10] PUBLISH one arm as /kaggle/working/submission.csv
#
# Why Kaggle said "Submission file not found": exp_028 v4 runs as a dry run. With
# CONFIG['write_submission'] = False, cell 10 writes only
#     /kaggle/working/ckpts/exp_028/v4/submission_baseline.csv   (lambda = 0)
#     /kaggle/working/ckpts/exp_028/v4/submission_prior.csv      (lambda = 1.0)
# and never /kaggle/working/submission.csv, which is the only path Kaggle will submit.
# Nothing failed in the run; the file the competition wants was never meant to be written.
#
# This cell publishes one of the two arms WITHOUT re-running anything, and keeps the v4 guard:
# the scored filename still requires exact dataset versions, a reviewed CV record and a
# predicted LB (rules: no scored candidate without them). Fill the three values below, pick
# the arm, run the cell. For a future full run instead, set the same three in CONFIG at cell 01
# and flip write_submission to True — cell 10 then emits the file itself.
import pathlib, glob, shutil, json

# ---- 1. FILL THESE THREE -------------------------------------------------------------------
# The attached dataset versions, from this notebook's own Kaggle metadata. Label each id with
# the dataset it belongs to (Data panel -> each input -> version) before a scored submission.
DATASET_VERSIONS = {'casmi26-wheels': 'datasetVersion 20444841 — CONFIRM which id is which',
                    'casmi26-exp004-keys': 'datasetVersion 20652793 — CONFIRM',
                    'casmi26-ranker-b': 'datasetVersion 20987674 — CONFIRM'}
# The CV number you reviewed before spending the slot. exp_043 v2 (2026-10-25, run digest
# d88496e5cd6ac9efc6c5) measured, on the same ranker-b package this notebook loads:
#   C2 external-only proxy MRR 0.2120 at lam=0 -> 0.2441 at lam=1.0
#   C1 spectrum-holdout cost   0.6521 -> 0.6146, paired -0.0375 CI [-0.0997, -0.0020], n=26
# Those are proxy diagnostics, not a hidden-test estimate. Edit if you reviewed something else.
REVIEWED_CV_RECORD = ('exp_043 v2 d88496e5cd6ac9efc6c5: C2 proxy 0.2120 -> 0.2441 at lam=1.0; '
                      'C1 retained-answer cost -0.0375 CI [-0.0997, -0.0020], n=26; '
                      'DIAGNOSTIC_ONLY, no hidden-class shares measured')
PREDICTED_LB = None          # <-- YOUR number. The guard refuses to publish while this is None.
ARM = 'prior'                # 'prior' (lambda = 1.0, the hypothesis) or 'baseline' (lambda = 0)
# --------------------------------------------------------------------------------------------

assert ARM in ('prior', 'baseline'), ARM
assert DATASET_VERSIONS and REVIEWED_CV_RECORD, 'record the exact versions and the reviewed CV first'
assert PREDICTED_LB is not None, (
    'set PREDICTED_LB to your own predicted leaderboard score before spending a slot — a scored '
    'candidate without a recorded prediction cannot be read as evidence either way')

try:
    SRC = pathlib.Path(OUT) / f'submission_{ARM}.csv'
except NameError:                      # fresh session over a finished run's output
    _hits = sorted(glob.glob(f'/kaggle/working/**/submission_{ARM}.csv', recursive=True))
    assert len(_hits) == 1, f'expected one submission_{ARM}.csv under /kaggle/working, found {_hits}'
    SRC = pathlib.Path(_hits[0])
assert SRC.exists(), f'{SRC} does not exist — cell 10 has not run to completion yet'

DST = pathlib.Path('/kaggle/working/submission.csv')
shutil.copyfile(SRC, DST)

# Same validation cell 10 applies, re-run against the published file.
try:
    _ids = test.molecule_id
    from casmi import next72 as n72
    FRAME = n72.validate_full(DST, _ids)
    print(f'  validated: {len(FRAME):,} rows, all 25 slots, every molecule_id present')
except NameError:
    import pandas as pd
    FRAME = pd.read_csv(DST)
    assert (FRAME.smiles.str.count(';') + 1 == 25).all(), 'some row does not fill 25 slots'
    print(f'  {len(FRAME):,} rows, all 25 slots (molecule_id coverage unchecked: `test` not in session)')

CONFIG['write_submission'] = True
CONFIG['dataset_versions'] = DATASET_VERSIONS
CONFIG['reviewed_cv_record'] = REVIEWED_CV_RECORD
CONFIG['predicted_lb'] = PREDICTED_LB
(pathlib.Path(SRC).parent / 'published_arm.json').write_text(json.dumps(
    dict(arm=ARM, source=str(SRC), published=str(DST), dataset_versions=DATASET_VERSIONS,
         reviewed_cv_record=REVIEWED_CV_RECORD, predicted_lb=PREDICTED_LB), indent=2), encoding='utf-8')
print(f"[cell 10b done] arm '{ARM}' published to {DST} — Submit from the notebook's Output tab. "
      f'Tag the submission sub-MMDD-N and record the predicted LB against the scored result.')
