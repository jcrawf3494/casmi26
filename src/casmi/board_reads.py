"""exp_125: leaderboard reads of the reproduced 0.481 baseline, one arm per submission (Author: J)

Two kinds of arm, chosen by CONFIG['arm']:

* **Cut arms** (`cut1`, `cut3`, `cut10`) keep the first k guesses of the reproduced 0.481 list and
  fill the remaining slots with sub-100 Da decoys that cannot be any test molecule (every test
  precursor is checked to sit well above them), so all 25 slots are filled and dedupe holds. The
  hidden score of `cut1` is the hidden hit@1 of the baseline; `cut3` and `cut10` are MRR@3 and
  MRR@10. Together with the 0.481 control they split the score into rank 1, ranks 2–3, 4–10 and
  11–25. Recall@25 cannot be read this way and is not claimed.
* **Ablation arms** remove one stage of the supplied pipeline by setting that stage's own switch in
  the supplied configuration cell (`sprint_baseline.run(config_overrides=...)`); no supplied
  source is edited. Each arm's delta against 0.481 is that stage's contribution on the hidden set.

Each arm carries its declared read, written before submission.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pandas as pd

from . import sprint_io as io

REVISION = 1

ARMS = {
    'control': dict(kind='ablation', overrides={}, read='Reproduces 0.481; spend a slot only if a run must be re-anchored.'),
    'cut1': dict(kind='cut', k=1, read='Hidden hit@1 of the 0.481 list. 0.481 minus this is what ranks 2-25 earn.'),
    'cut3': dict(kind='cut', k=3, read='Hidden MRR@3. cut3 minus cut1 is the credit at ranks 2-3.'),
    'cut10': dict(kind='cut', k=10, read='Hidden MRR@10. 0.481 minus this is the credit at ranks 11-25.'),
    'no_fragment_check': dict(kind='ablation', overrides={'PHYSICAL': False},
                              read='Fragment-check leader moves off. Delta = their hidden value.'),
    'no_doc_prior': dict(kind='ablation', overrides={'POP_W': 0.0, 'SPEC_W': 0.0, 'NP_W': 0.0},
                         read='Documentation, spectral-library and NP priors on ranks 2-25 off.'),
    'no_mass_v8': dict(kind='ablation', overrides={'V8': 'BASE', 'MASS_ON': False, 'RR8': False},
                       read='v8 timsTOF mass prior and mass rank-1 rule off (Version 22 rule exactly).'),
    'no_pin_old_leader': dict(kind='ablation', overrides={'PIN_OLD_LEADER': False},
                              read='The rank-2 pin of the pipeline leader after a fragment-check move is off.'),
    'no_neural_fusion': dict(kind='ablation', overrides={'VARIANT': 'V0'},
                             read='Neural reciprocal-rank fusion off (supplied V0). Riskiest arm: run it last.'),
}

# Small molecules (all below 100 Da), each a distinct metric key. No CASMI test molecule is this light.
DECOYS = ['C', 'CC', 'CCC', 'CCCC', 'CC(C)C', 'CO', 'CCO', 'O', 'N', 'S', 'C=O', 'CC=O', 'OC=O', 'CC(=O)O',
          'CN', 'CNC', 'C=C', 'C#C', 'C#N', 'O=C=O', 'CC(C)=O', 'COC', 'C=CC', 'C1CC1', 'NN', 'CS', 'CCN', 'OO']
DECOY_MAX_DA = 100.0


def decoy_keys():
    from .metric import smiles_to_inchikey14
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    keys = {}
    for s in DECOYS:
        mass = ExactMolWt(Chem.MolFromSmiles(s))
        if mass >= DECOY_MAX_DA:
            raise ValueError(f'decoy {s} weighs {mass:.1f} Da')
        key = smiles_to_inchikey14(s)
        if key is None or key in keys.values():
            raise ValueError(f'decoy {s} has no distinct metric key')
        keys[s] = key
    return keys


def check_decoys_impossible(test, margin_da):
    """Every test precursor must exceed the heaviest decoy by margin_da (adducts shift < 60 Da)."""
    lightest = float(pd.to_numeric(test.precursor_mz, errors='coerce').min())
    if not lightest > DECOY_MAX_DA + margin_da:
        raise ValueError(f'lightest test precursor {lightest:.1f} m/z is within {margin_da} Da of the decoys')
    return lightest


def cut(frame, k, keys):
    """First k guesses kept in order, the rest of the 25 slots filled with decoys."""
    from .metric import MAX_GUESSES, smiles_to_inchikey14
    rows = []
    for mid, text in zip(frame.molecule_id, frame.smiles):
        head = [s for s in str(text).split(';') if s][:k]
        taken = {smiles_to_inchikey14(s) for s in head}
        fill = [s for s, key in keys.items() if key not in taken][:MAX_GUESSES - len(head)]
        rows.append(dict(molecule_id=mid, smiles=';'.join(head + fill)))
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles'])


def run(cfg, paths, out):
    """Reproduce the baseline (with the arm's switches), then write submission.csv for the arm."""
    from . import sprint_baseline as baseline, edit_pilot
    from .submission import validate
    out = Path(out); started = time.monotonic(); arm = ARMS[cfg['arm']]
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted_lb for this arm before submitting')
    input_root = Path(paths.WORK).parent / 'input'
    comp = baseline.resolve_competition(input_root)
    test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
    expected = set(test.molecule_id)
    keys = None
    if arm['kind'] == 'cut':
        keys = decoy_keys(); lightest = check_decoys_impossible(test, cfg['decoy_margin_da'])
        print(f'Decoys: {len(keys)} structures under {DECOY_MAX_DA:.0f} Da; lightest test precursor {lightest:.1f} m/z', flush=True)
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1:
        raise ValueError('Attach the completed exp072 baseline source package')
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists():
        submission.unlink()
    bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce',
              force_full_visible=bool(cfg.get('force_full_visible', True)),
              config_overrides=dict(arm.get('overrides') or {}))
    bresult = baseline.run(bc, out / 'exp125_baseline_stage', input_root, paths.WORK)
    if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
        raise RuntimeError(f"Baseline did not complete full inference: {bresult['verdict']}")
    control = out / 'exp125_pipeline_submission.csv'; shutil.copy2(submission, control)
    frame = pd.read_csv(control, dtype=str, keep_default_na=False)
    pipeline_audit = edit_pilot.submittable(frame, expected)
    if arm['kind'] == 'cut':
        final = cut(frame, arm['k'], keys)
        final.to_csv(submission, index=False)
        changed = int((final.smiles != frame.smiles).sum())
    else:
        final, changed = frame, 0
    submission_audit = edit_pilot.submittable(pd.read_csv(submission, dtype=str, keep_default_na=False), expected)
    if submission_audit['unparseable'] == 0 and submission_audit['min_slots'] == 25:
        validate(str(submission), expected)
    shutil.copy2(submission, out / 'exp125_submission.csv')
    result = dict(verdict='BOARD_READ_READY', arm=cfg['arm'], arm_spec=arm, hidden_rerun=bresult['hidden_rerun'],
                  baseline=bresult, pipeline_audit=pipeline_audit, submission_audit=submission_audit,
                  lists_changed_by_cut=changed, predicted_lb=cfg['predicted_lb'], seconds=time.monotonic() - started,
                  validation='Leaderboard read; no CV. Record the public score against this arm in scored_notebooks.md.')
    io.write_json(out / 'exp125_submission_manifest.json', result)
    print(f"ARM {cfg['arm']}: {arm['read']} | lists changed by cut: {changed} | audit {submission_audit}", flush=True)
    return result
