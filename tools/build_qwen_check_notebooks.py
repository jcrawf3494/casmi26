"""Author exp_117 (package the exp_105 Qwen generator), exp_118 (Qwen check submission on the
0.481 baseline) and exp_119 (idea_189 "nothing fits" detector) from the project template.

Notebooks stay thin: each calls one function in src/casmi (qwen_pilot, nothing_fits).
Run: python tools/build_qwen_check_notebooks.py
"""
import ast
import copy
import json
from pathlib import Path
import pprint
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATE = '2026-11-17'
BASELINE_ATTACH = ['casmi26-wheels', 'casmi26-baseline-source', 'casmi26-attributed-v4g-reproduction-assets',
                   'casmi26-pubchem-popularity-prior', 'casmi26-natural-product-panel-benchmark',
                   'casmi26-natural-product-knowledge-table', 'casmi-spectrum-model-v1', 'casmi26-fold-safe-fpnet',
                   'casmi26-lotus-candidates', 'casmi26-scorer-train-v80']
ATTACH_118 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-qwen-generator-v1'] + BASELINE_ATTACH
QWEN_CREDIT = ('Qwen Team official model https://huggingface.co/Qwen/Qwen3-0.6B (Apache-2.0; its LICENSE ships unmodified '
               'inside the package); Transformers and PEFT authors provide the libraries.')
COMMON = dict(revision='v1', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)

CFG_117 = dict(exp_id='exp_117', runs_on='colab', **COMMON, external_assets=['coconut', 'qwen3_06b'],
    benchmark_run=None, judge_run=None, qwen_run='ckpts/exp_105/v1/20261117-1534',
    formula_floor=-10., bootstrap_draws=2000, qwen_dtype='float32', smoke_molecules=6,
    publish=True, package_dataset='casmi26-qwen-generator-v1', predicted_lb=0.481,
    kaggle_python='3.13', wheel_requirements=['peft==0.17.1', 'accelerate==1.10.1'])
CFG_118 = dict(exp_id='exp_118', runs_on='kaggle', **COMMON, external_assets=['public_baseline', 'coconut', 'qwen3_06b'],
    package_dataset='casmi26-edit-pilot-v1', qwen_dataset='casmi26-qwen-generator-v1', predicted_lb=0.481,
    device='cuda:0', qwen_device='cuda:1', qwen_dtype='float32', pool_batch=16384, maximum_seconds=28800,
    baseline_mode='reproduce', force_full_visible=True, protect_leader=False, min_generated_fraction=0.5)
CFG_119 = dict(exp_id='exp_119', runs_on='colab', **COMMON, external_assets=['coconut', 'qwen3_06b'],
    benchmark_run=None, judge_run=None, edits_run=None, derivatives_run=None, qwen_run='ckpts/exp_105/v1/20261117-1534',
    proposers={'edits': 'edit020', 'derivatives': 'derivative', 'qwen': 'qwen_L3'}, allow_missing_stages=True,
    l2_grid=[0.01, 0.1, 1.0, 10.0], folds=5, thresholds=[0.5, 0.6, 0.7, 0.8, 0.9], slots=[1, 2], bootstrap_draws=2000)

HEADER_117 = f'''# exp_117 — Package the exp_105 Qwen generator for a Kaggle check
- **exp_id:** exp_117 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** The exp_105 L3 generator (stage-2 LoRA plus fingerprint prefix) survives packaging at Kaggle's fp32 precision, and the exp_101 tail rule, with the leader protected or open, keeps exp_105's development gain without losing a correct leader. A check, not a gate.
- **Idea link:** idea_192 (this check); idea_170 / exp_105
- **Inputs / Upstream:** the completed exp_105 run `ckpts/exp_105/v1/20261117-1534` (config, stage2.pt, proposals, evaluation, complete.json) and the Qwen3-0.6B snapshot it trained on (`external/qwen3_06b_snapshot`; its recorded commit must match exp_105's); the exp_099 benchmark and exp_100 judge through their workflow pointers, the same ones exp_105 read. The replay refuses a judge, benchmark or Qwen run that does not reproduce exp_105's recorded report delta.
- **Outputs:** `ckpts/exp_117/v1/<stamp>/package/` published as the private Kaggle Dataset `casmi26-qwen-generator-v1`: `exp117_qwen_pilot.json` (manifest), `exp117_qwen_state.pt`, `exp117_replay.json`, `exp117_smoke.json`, `exp117_offline_target.json`, `model/` and `wheels/`. Run records `exp117_publication.json`, `exp117_metrics.json`, `exp117_results.md`. Fixed-name exceptions (rules.md §1c): `model/*` keeps Hugging Face's file names because `from_pretrained` requires them (unmodified upstream files, LICENSE included); `wheels/*.whl` keep pip's names; `dataset-metadata.json` is the name the Kaggle API requires.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab L4 (or T4), internet ON for two pure-Python wheel downloads and the upload. Replay: CPU table work, about 1–3 min. Smoke test: loads the packaged weights in fp32 (Kaggle's precision) and samples 6 benchmark molecules, about 1–3 min on L4/T4 and 20–60 min on CPU. Copying and uploading ~1.5 GB: 5–20 min. All unmeasured. Good/Better/Best are identical; `smoke_molecules` is the only knob. Recommend L4.
- **Dataset eligibility:** competition data, the registered COCONUT pool through exp_099/100, J's own exp_100 judge and exp_105 adapter, and Qwen3-0.6B (registered `qwen3_06b`, Apache-2.0, which permits redistributing the weights and derivatives with the LICENSE) under J's 2026-11-16 clearance (a working assumption: the pretraining corpus is undisclosed and NIST gradient provenance is open). The Dataset is private. No answers, spectra or benchmark tables are packaged.
- **Prediction:** none for this notebook. The replay re-reads exp_105's report role (already inspected): C2/C3 proxies and overall are printed, C1 is not measured.
- **Verdict:** _(fill after execution)_

## Run instructions
Run after the PR with `casmi.qwen_pilot` merges and `casmi26-code` republishes. Open on Colab (L4), Run All. Cell 03 prints:
1. **The replay table.** `exp105_merge` must reproduce exp_105's report result (+0.0057); the notebook stops if it does not. Then the tail rule with the leader protected (`leader_protected`, exactly exp_101's rule) and open to a proposal that beats the whole list by the calibrated margin (`leader_free`), on calibration and report.
2. **The smoke table.** Per molecule: samples, formula-matched samples, unique structures and how many match exp_105's own proposals for that molecule. Sampling is random, so overlap is partial; zero structures across all molecules stops the run.

Then it publishes the Dataset. Wait until Kaggle finishes processing it, then run exp_118.

## What the replay can and cannot say
The benchmark baseline is the judge's list, not the public 0.481 list, so the replay says whether the rule keeps exp_105's gain and loses no leader, not what the leaderboard will do. exp_118 is that test.

Credits: J's exp_099–105 work. {QWEN_CREDIT}
'''

HEADER_118 = f'''# exp_118 — Qwen check submission on the 0.481 baseline
- **exp_id:** exp_118 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** exp_105 L3 Qwen proposals, inserted into the reproduced 0.481 baseline with the leader open to a proposal that beats every judged baseline candidate by the calibrated margin, raise hidden MRR@25 above 0.481; any gain comes from class 3 molecules, where the baseline scores zero.
- **Idea link:** idea_192; idea_170 / exp_105; docs/EDIT_SUBMISSION_RUNBOOK.md for the shared baseline path
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 run; the processed exp_112 `casmi26-edit-pilot-v1` (exp_100 judge checkpoints, pool, exp_099 formula scorer, the transformers 4.57.3 wheels); the processed exp_117 `casmi26-qwen-generator-v1`. The exp_101 edits are NOT applied: the only difference from the baseline is Qwen.
- **Outputs:** `submission.csv` (Kaggle's required name), `exp118_baseline_submission.csv`, `exp118_qwen_execution.parquet` (status per molecule), `exp118_qwen_proposals.parquet`, `exp118_qwen_participation.json`, `exp118_partial_predictions.parquet`, `exp118_submission_manifest.json`, `exp118_metrics.json`, `exp118_results.md`; `exp118_baseline_stage/` holds the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_118)}
- **Runtime plan:** Kaggle GPU T4 x2, internet OFF. Baseline: 157–162 min on the visible 400 molecules (exp_113 v2/v3), about 150 min to core43 on the hidden set (exp_114). Qwen: exp_105 L3 took 2.3 s/molecule in bf16 on Colab G4; on T4 in fp32 (T4 has no bf16) expect 5–20 s/molecule, so 30–130 min for 400 molecules, plus ~10 min to load the judge, pool embeddings and Qwen. Total about 3.5–6 h, unmeasured. `maximum_seconds` (8 h) is a deadline: molecules not reached keep their baseline list. Judge on GPU 0, Qwen on GPU 1. CPU unsupported. Good/Better/Best identical; recommend 2×T4.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption, registered COCONUT, J's own exp_100/105 weights, and Qwen3-0.6B (registered `qwen3_06b`, Apache-2.0) under J's 2026-11-16 clearance (working assumption; NIST gradient provenance of its pretraining corpus open). Match the integer Dataset versions of the successful exp_113 v3 run.
- **Predicted LB:** 0.481, the baseline control, best case about 0.485. exp_105's report gain was +0.0057 on the judge's list (C3 0 → 0.012); if hidden C3 molecules behave the same and are about a third of the test, that is roughly +0.004. Hidden C1/C2/C3 and overall CV are unavailable.
- **Verdict:** _(fill after execution)_

## What this run does
The supplied pipeline reproduces the 0.481 lists. Then, for each test molecule: the exp_100 judge encodes its spectra into a query vector and a predicted fingerprint; the exp_099 formula scorer gives the top 3 formula hypotheses; the judge's best pool structure within ±150 Da is the relative; Qwen samples per hypothesis exactly as exp_105 L3 did (64 samples split by hypothesis weight, at least 8 each, formula-matched, ranked by count). Every proposal and every baseline candidate gets a judge score, and the exp_101 tail rule inserts a proposal only where its score minus the calibrated margin (δ = 2, λ = 0, read from the package) beats every baseline candidate below it.

`protect_leader` (CONFIG) decides slot one. **False (default):** a proposal that beats the whole list takes slot one. A tail-only insert can earn at most 1/2 per molecule, and exp_113 showed that tail inserts do not move the score. **True:** exactly exp_101's rule, leader kept. exp_117's replay prints both.

## The canary
A per-molecule failure keeps that molecule's baseline list, so a run where Qwen silently failed would score 0.481 and look like "Qwen does nothing". To rule that out, the run **raises** if Qwen sampled for fewer than `min_generated_fraction` (50%) of the molecules, on the visible run and on Kaggle's hidden rerun. If this submission returns a score, Qwen ran on the scored data. If it shows "Notebook Threw Exception", Qwen did not run, so check `exp118_qwen_execution.parquet` from the visible run.

## Run instructions
Select Internet OFF, GPU T4 x2, attach the listed inputs (the exp_113 v3 versions plus the processed exp_117 Dataset), Run All / Save Version. Cell 03 prints how many molecules Qwen sampled for, how many lists and leaders changed, and the fallbacks. Submit `submission.csv` only after a successful Save Version.

Credits: all original baseline notices and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md are preserved. The judge, generator and this wiring are J's work. {QWEN_CREDIT}
'''

HEADER_119 = f'''# exp_119 — "Nothing fits" detector (idea_189)
- **exp_id:** exp_119 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** Label-free evidence (the judge's window scores and margins, predicted-fingerprint agreement with the top candidates, formula agreement, relatives outside the exact mass, and how strongly the generated proposals beat the database leader) separates molecules whose answer is not in the database (C3) from those where it is (C2), well enough that promoting a generated proposal into slot 1 or 2 on flagged molecules raises report MRR@25 without losing a correct leader.
- **Idea link:** idea_189
- **Inputs / Upstream:** the exp_099 benchmark and exp_100 judge (workflow pointers); proposals of exp_101 (`edit020`), exp_102 (`derivative`, used if its run exists) and exp_105 (`qwen_L3`, run pinned in CONFIG). Labels are the benchmark's `novelty_proxy`, used only as the target and for scoring.
- **Outputs:** `ckpts/exp_119/v1/<stamp>/`: `exp119_features.parquet` (no labels), `exp119_detector.json` (coefficients, AUCs), `exp119_policy_grid.parquet` (every calibration rule), `exp119_per_molecule.parquet`, `exp119_evaluation.json`, `exp119_metrics.json`, `exp119_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU, about 5–15 min (RDKit on ~15k top candidates, then small numpy fits). No GPU needed. Good/Better/Best identical. Unmeasured.
- **Dataset eligibility:** competition data, registered COCONUT through exp_099/100, J's own exp_100–105 outputs; reading exp_105's proposals uses Qwen3-0.6B outputs under J's 2026-11-16 clearance (working assumption). No new external asset, no NIST.
- **Prediction:** the detector should beat any single feature (report AUC above ~0.75 would be useful). Whether promotion helps depends on whether any proposer puts the answer first often enough; exp_101 recovers ~10% of absent answers, and exp_105 3.2%. C1 is not measured; C2/C3 and overall are printed.
- **Verdict:** _(fill after execution)_

## Method
Features per molecule use only what a submission run also has. A ridge logistic regression is fit on the calibration role. Its penalty and the promotion rule (threshold τ, proposal source, slot 1 or 2) are chosen on **out-of-fold** calibration predictions, so the rule is not picked on in-sample scores. "Promote nothing" is always an option and wins ties. The report role is scored once, with two diagnostics for the same source and slot: `always_promote` (no detector) and `oracle_c3_only` (a perfect detector, labels used, upper bound only).

## Limits
The baseline is the judge's list, not the public 0.481 list, and the report role was already read by exp_101/105, so this is development evidence. A positive result (paired CI above zero, no leader lost) is the reason to build a Kaggle version on the 0.481 baseline. The benchmark is 50% absent by construction; the hidden test's C3 share differs, so the flagged fraction there will too.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU, Run All. Cell 03 prints the detector AUC with its CI next to single-feature AUCs, the rule chosen on calibration, and the report result for the rule and both diagnostics.

Credits: J's exp_099–105 work. {QWEN_CREDIT}
'''


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.splitlines(True))


def config_cell(cfg):
    return ('# [cell 01] CONFIG\nimport os, sys, random, time\nCONFIG = ' + pprint.pformat(cfg, sort_dicts=False, width=110) + '\n'
            'SEED = CONFIG["seed"]\nrandom.seed(SEED)\nSTARTED = time.monotonic()\n'
            'os.environ["OMP_NUM_THREADS"] = str(CONFIG["cpu_threads"])\nos.environ["MKL_NUM_THREADS"] = str(CONFIG["cpu_threads"])\n'
            'print("[cell 01 done]", CONFIG)\n')


TORCH_SETUP = '''import numpy as np
import torch
from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3'
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(CONFIG['cpu_threads'])
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
'''


def colab_setup(guard, pins, module, revision):
    return ('# [cell 02] Setup and runtime contract\n' + guard +
            'import subprocess\n'
            f'subprocess.run([sys.executable, "-m", "pip", "install", "-q", {", ".join(map(repr, pins))}], check=True)\n'
            'from casmi import external_pool as xp\nPOLICY = xp.check_external_policy(CONFIG, attached=None)\n' + TORCH_SETUP +
            f'from casmi import sprint_io as sio, {module}\n'
            f"assert {module}.REVISION == {revision}, 'Merge the PR and let casmi26-code republish before running'\n"
            'OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)\n'
            "print('[cell 02 done]', sys.version, torch.__version__, rdBase.rdkitVersion, 'CUDA:', torch.cuda.is_available(), 'output:', OUT)\n")


def kaggle_setup(guard):
    return ('# [cell 02] Setup and runtime contract\n' + guard + '''from pathlib import Path
import subprocess, json
from casmi import edit_pilot, qwen_pilot
INPUT = Path(paths.WORK).parent / 'input'
def attached(slug):
    roots = [p for p in INPUT.rglob(slug) if p.is_dir()]
    assert len(roots) == 1, f'Attach exactly one processed {slug} Dataset'
    return roots[0]
EDITS = edit_pilot.unpack_pilot(attached(CONFIG['package_dataset']), Path(paths.WORK) / 'edit_pilot_bootstrap')
QWEN = qwen_pilot.unpack(attached(CONFIG['qwen_dataset']), Path(paths.WORK) / 'exp118_qwen_bootstrap')
PYTHON = f'{sys.version_info.major}.{sys.version_info.minor}'
for folder, record in ((EDITS, 'offline_target.json'), (QWEN, qwen_pilot.OFFLINE)):
    assert json.loads((folder / record).read_text())['target_python'] == PYTHON, f'Rebuild {folder.name} for Kaggle Python {PYTHON}'
WHEEL_DIRS = sorted({str(p.parent) for root in (INPUT, EDITS, QWEN) for p in root.rglob('*.whl')})
assert WHEEL_DIRS, 'Attach offline wheels'
COMMAND = [sys.executable, '-m', 'pip', 'install', '--no-index']
for directory in WHEEL_DIRS:
    COMMAND += ['--find-links', directory]
subprocess.run(COMMAND + ['rdkit==2026.03.3', 'transformers==4.57.3', 'peft==0.17.1', 'tqdm==4.67.1', 'nbformat==5.10.4'], check=True)
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
from casmi import external_pool as xp
POLICY = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached())
''' + TORCH_SETUP + '''from casmi import sprint_io as sio
assert edit_pilot.REVISION == 2 and qwen_pilot.REVISION == 1, 'Attach the casmi26-code version with qwen_pilot'
OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)
print('[cell 02 done]', sys.version, torch.__version__, rdBase.rdkitVersion, 'CUDA:', torch.cuda.is_available(), 'output:', OUT)
edit_pilot.validate_package(EDITS); MANIFEST = qwen_pilot.validate_package(QWEN)
assert torch.cuda.device_count() >= 2, 'Select GPU T4 x2'
print('[cell 02 preflight done] judge package:', EDITS, '| Qwen package:', QWEN, '| policy:', MANIFEST['policy'],
      '| protect_leader:', CONFIG['protect_leader'], '| Qwen model commit:', MANIFEST['model']['commit'])
''')


def build(name, header, cfg, setup, body, finish, attach=None):
    template = json.loads((ROOT / 'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    nb = copy.deepcopy(template)
    nb['cells'] = [dict(cell_type='markdown', metadata={}, source=header.splitlines(True)), copy.deepcopy(template['cells'][1]),
                   code(config_cell(cfg)), code(setup), code(body), code(finish)]
    path = ROOT / 'notebooks' / name
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (ROOT / 'configs' / f'{cfg["exp_id"]}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    command = [sys.executable, str(ROOT / 'tools/casmi_code.py'), 'cell', str(path)]
    if attach:
        command += ['--attach', *attach]
    subprocess.run(command, check=True)
    print('Built', path)


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    hf = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'nbformat==5.10.4', 'transformers==4.57.3', 'peft==0.17.1']
    build('exp_117_qwen-generator-package.ipynb', HEADER_117, CFG_117, colab_setup(guard, hf, 'qwen_pilot', 1),
          "# [cell 03] Replay on the benchmark, package, smoke-test and publish\n"
          "METRICS = qwen_pilot.package(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| policy:', METRICS['policy'], '| smoke:', METRICS['smoke'])\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
          "qwen_pilot.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1))\n"
          "print('Download this executed notebook. When Kaggle finishes processing casmi26-qwen-generator-v1, run exp_118.')\n")
    build('exp_118_qwen-check-submission.ipynb', HEADER_118, CFG_118, kaggle_setup(guard),
          "# [cell 03] Workflow: reproduce the baseline, then Qwen per molecule (raises if Qwen did not run)\n"
          "METRICS = qwen_pilot.infer(CONFIG, paths, OUT, EDITS, QWEN)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['qwen'], indent=2, default=str))\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['total_elapsed_seconds'] = time.monotonic() - STARTED\n"
          "qwen_pilot.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['total_elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
          "print('Download this executed notebook; submit submission.csv only after a successful Save Version.')\n",
          attach=ATTACH_118)
    build('exp_119_nothing-fits-detector.ipynb', HEADER_119, CFG_119,
          colab_setup(guard, ['rdkit==2026.03.3', 'tqdm==4.67.1', 'nbformat==5.10.4'], 'nothing_fits', 1),
          "# [cell 03] Detector, calibration-chosen promotion rule, one report scoring\n"
          "METRICS = nothing_fits.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| rule:', METRICS['selected_rule'])\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
          "sio.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO, prefix='exp119')\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1))\n"
          "print('Download this executed notebook for review; benchmark MRR is not a leaderboard score.')\n")


if __name__ == '__main__':
    main()
