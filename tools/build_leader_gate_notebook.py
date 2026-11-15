"""Author the CPU cached leader-choice experiment from the project template."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(exp_id='exp_115', revision='v1', runs_on='colab', seed=42, tier='Best',
    resume_run=None, external_data=True, external_assets=['public_baseline'],
    evidence='workflow/exp088_baseline_audit_evidence.zip', expected_evidence_exp_id='exp_088',
    bootstrap_draws=2000, library_gate=.9, minimum_source_votes=2,
    margin_gates=[0., .25, .5], spectrum_gates=[.67, .8], minimum_spectra=2,
    minimum_calibration_changes=5, maximum_calibration_leader_losses=0,
    minimum_report_delta=.005, maximum_report_leader_losses=0)


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.splitlines(True))


def main():
    template = json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    tree = ast.parse((ROOT/'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    header = '''# exp_115 — Selectively preserve the earlier first guess
- **exp_id:** exp_115 · **revision:** v1 · **Date:** 2026-11-14 · **Author:** J
- **Hypothesis:** A calibration-selected rule for keeping the core43 leader improves report MRR@25 relative to the full baseline while losing no correct report leaders.
- **Idea link:** idea_180; docs/LEADER_GATE_RUNBOOK.md
- **Inputs / Upstream:** Completed exp088 v4 evidence ZIP, including labels, core43 trace, final lists, public/v80 candidate and per-spectrum scores. Original imported-model exposure remains unknown. This cohort has already been inspected and is development data.
- **Outputs:** ckpts/exp_115/v1/YYYYMMDD-HHMM, selected_rule.json, calibration_rules.parquet, leader_decisions.parquet, disagreement_outcomes.parquet, per_molecule.parquet, selected_predictions.csv and metrics/results. Predictions are diagnostic and may retain inherited short lists; they are not a competition submission.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** CPU ~5–30min for 512 molecules, provisional; T4/L4/A100 same CPU workload and estimate. Good/Better/Best use the same cached rows and fixed rule family; recommend CPU (High-RAM optional). No baseline inference or model training; only small named files are read directly from the ZIP, which is never unpacked. Drive mounts first in the generated loader.
- **Dataset eligibility:** Existing registered public-baseline derived evidence under J's v9 working assumption; competition labels remain private. No new external assets or NIST use. Upstream notices: docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md and the source archive.
- **Verdict:** _(fill after execution)_

## Run instructions
After this PR merges and casmi26-code publishes, open on Colab CPU. Place the COMPLETED exp088 v4 ZIP (the downloaded baseline_audit_evidence (1).zip) at MyDrive/casmi26/workflow/exp088_baseline_audit_evidence.zip. Keep the old exp081 archive separate. Run All; code automatically downloads the latest release and refuses an archive whose config is not exp088. Do not rerun088/114 for this analysis.

## Comparison and limitations
The controls are the full final ranking and always promoting the earlier leader into that same final ranking. All other final candidates retain relative order; an absent earlier leader explicitly consumes one of25 slots. The original full core43 list is context, not the matched leader-only control. A truth-selected oracle is only a diagnostic upper bound.

A fixed small family uses model margins, source agreement, simulator preferences and complete multi-spectrum support. Library_max is molecule-level context, never candidate-specific proof. Missing evidence falls back to the full baseline. Only calibration outcomes select a rule; the saved policy is fixed before report scoring. Calibration/report scaffolds must be disjoint. Report MRR, C1/C2/C3 counts and nulls, scaffold-bootstrap CI, correct leaders gained/lost and disagreement outcomes. Zero-delta ties retain the full baseline. No rules are tuned from report results.

Both the prior report inspection and possible imported training exposure prevent a clean confirmation claim. Even a positive result remains DEVELOPMENT_SIGNAL_ONLY and deployable=false. A fresh held-out run with paired stage evidence is required before a new scored submission. The0.376 and0.481 leaderboard numbers are context, not a prediction for this experiment.

## Credits
Author: J. Uses cached outputs of the attributed Gold Apex / Peaks to Structures lineage and public/v80 scorers; all original authors retain credit as recorded in docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md. The leader-choice analysis is new project code.
'''
    config = '''# [cell 01] CONFIG
import os, sys, random, time
import numpy as np
import torch
CONFIG = ''' + repr(CONFIG) + '''
SEED = CONFIG['seed']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
STARTED=time.monotonic()
print('[cell 01 done]', CONFIG)
'''
    setup = '# [cell 02] Setup and input preflight\n' + guard + '''
from pathlib import Path
import subprocess
subprocess.run([sys.executable,'-m','pip','install','-q','rdkit==2026.03.3','tqdm==4.67.1','nbformat==5.10.4'],check=True)
from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3'
from casmi import external_pool as xp, sprint_io as sio, leader_gate
POLICY=xp.check_external_policy(CONFIG)
assert leader_gate.REVISION == 1, 'Merge/publish the exp115 code PR before running'
EVIDENCE=Path(paths.WORK)/CONFIG['evidence']
assert EVIDENCE.exists(), f'Place the completed exp088 ZIP at {EVIDENCE}'
OUT=sio.start(CONFIG,paths,CASMI_CODE_INFO)
print('[cell 02 done]', 'evidence', EVIDENCE, 'outputs', OUT, 'RDKit', rdBase.rdkitVersion)
'''
    body = '''# [cell 03] Compare paired leaders and freeze the calibration rule
METRICS=leader_gate.run(EVIDENCE,OUT,CONFIG)
print('[cell 03 done]',METRICS['verdict'],'selected:',METRICS['selected_rule'])
'''
    finish = '''# [cell 04] LOG & PERSIST
METRICS['total_elapsed_seconds']=time.monotonic()-STARTED
sio.finish(OUT,CONFIG,METRICS,CASMI_CODE_INFO)
print('[cell 04 done] Download the executed notebook and metrics.json; positive development evidence requires fresh confirmation.')
'''
    notebook = copy.deepcopy(template)
    notebook['cells'] = [dict(cell_type='markdown',metadata={},source=header.splitlines(True)),
                         copy.deepcopy(template['cells'][1]),code(config),code(setup),code(body),code(finish)]
    path = ROOT/'notebooks/exp_115_selective-leader-gate.ipynb'
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    (ROOT/'configs/exp_115.json').write_text(json.dumps(CONFIG,indent=2)+'\n',encoding='utf-8')
    subprocess.run([sys.executable,str(ROOT/'tools/casmi_code.py'),'cell',str(path)],check=True)
    print('Built',path)


if __name__ == '__main__':
    main()
