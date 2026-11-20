"""Author exp_124 (vendor catalogue coverage), exp_125 (board reads), exp_126 (union reranker)
and exp_127 (FPNet recipe inventory) from the project template.

These are the notebooks J asked for after the 2026-11-19 discussion of the aggressive plan.
Notebooks stay thin: each calls one function in src/casmi.
Run: python tools/build_board_plan_notebooks.py
"""
import ast
import copy
import json
from pathlib import Path
import pprint
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATE = '2026-11-19'
BASELINE_ATTACH = ['casmi26-wheels', 'casmi26-baseline-source', 'casmi26-attributed-v4g-reproduction-assets',
                   'casmi26-pubchem-popularity-prior', 'casmi26-natural-product-panel-benchmark',
                   'casmi26-natural-product-knowledge-table', 'casmi-spectrum-model-v1', 'casmi26-fold-safe-fpnet',
                   'casmi26-lotus-candidates', 'casmi26-scorer-train-v80']
COMMON = dict(revision='v1', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)

# Written before any submission (rules.md §7). Sources: the supplied notebook's own board history
# (fragment check 0.472 -> 0.477, v8 mass 0.480 -> 0.481, V0 = the 0.465 answers) and the 0.481 control.
PREDICTED_125 = {'control': 0.481, 'cut1': 0.41, 'cut3': 0.455, 'cut10': 0.476, 'no_fragment_check': 0.476,
                 'no_doc_prior': 0.474, 'no_mass_v8': 0.480, 'no_pin_old_leader': 0.480, 'no_neural_fusion': 0.465}

CFG_124 = dict(exp_id='exp_124', runs_on='colab', **COMMON, external_assets=['coconut'],
    coconut_dataset='casmi26-coconut-pool', cohorts=['enveda-np-examples', 'enveda-180'], mechanism_cohort='enveda-180',
    lead_bar=0.10, min_absent=30, vendor_files={})
CFG_125 = dict(exp_id='exp_125', runs_on='kaggle', **COMMON, external_assets=['public_baseline'],
    arm='cut1', predicted_lb_by_arm=PREDICTED_125, decoy_margin_da=60.0, force_full_visible=True, maximum_seconds=28800)
CFG_126 = dict(exp_id='exp_126', runs_on='colab', **COMMON, external_assets=['public_baseline', 'coconut'],
    union_run=None, legacy_run=None, include_legacy=True, arms=['clean', 'public'], seeds=[42, 1337, 2024, 7, 99],
    rounds_grid=[100, 200, 400], tau_grid=[0.0, 0.5, 1.0, 2.0, 'inf'], num_leaves=15, learning_rate=0.03,
    feature_fraction=0.8, bagging_fraction=0.8, bootstrap_draws=2000, bar_delta=0.005, tims_offset_mda=0.707,
    density_fractions=[0.125, 0.25, 0.5, 1.0])
CFG_127 = dict(exp_id='exp_127', runs_on='kaggle', **COMMON, external_assets=['public_baseline'],
    sources=['casmi26-fold-safe-fpnet'], max_text_bytes=5_000_000)
ATTACH_125 = ['casmi26-code'] + BASELINE_ATTACH
ATTACH_127 = ['casmi26-code', 'casmi26-fold-safe-fpnet']

HEADER_124 = f'''# exp_124 — Are the test-like libraries in vendor catalogues and not in our pool?
- **exp_id:** exp_124 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** If the Enveda libraries are purchased standards and the hidden class 3 is standards never deposited publicly, compound-vendor catalogues hold a useful share of the `enveda-180` structures that our pool (train ∪ COCONUT, outside the Enveda libraries) lacks.
- **Idea link:** the plan's part 1a (vendor catalogues), discussed 2026-11-19; exp_042 (COCONUT holds 236/240 of enveda-np-examples)
- **Inputs / Upstream:** competition train; exp_004 `canonical_keys.parquet`; `candidates/casmi26-coconut-pool/coconut_pool.parquet`; optional vendor files that J places on Drive and lists in `vendor_files` (name → path under the Drive root, .sdf/.sdf.gz/.csv/.tsv/.smi). Nothing is downloaded.
- **Outputs:** `ckpts/exp_124/v1/<stamp>/`: `exp124_cohort_structures.parquet` (keys and pool flags, no SMILES), `exp124_coverage.json`, `exp124_metrics.json`, `exp124_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU. Pool coverage alone: 2–5 min (keys are precomputed). Each vendor file: about 1 min per 10k structures for RDKit keying. Unmeasured. Good/Better/Best identical.
- **Dataset eligibility:** competition data and registered COCONUT. Vendor files are read only to count overlaps; nothing from them enters a pool, model or Dataset. Log each vendor file in PROJECT_STATE.md §7 when you add it; redistribution is the open host question.
- **Prediction:** pool coverage reproduces exp_042 (np-examples about 0.98). enveda-180 is the pool-absent cohort, so its absent count is large. Vendor overlap with the absent structures: no prior; below 0.10 is my expectation.
- **Declared read (pre-registered):** on the `enveda-180` structures absent from the pool, the share found in the union of vendor files. CATALOGUE_LEAD if its Wilson lower bound is at least 0.10 (with at least 30 absent structures): catalogues are worth a build. NO_LEAD if the upper bound is below 0.10: part 1a is closed. Otherwise INCONCLUSIVE. With no vendor file the verdict is POOL_COVERAGE_ONLY.
- **Verdict:** _(fill after execution)_

## Run instructions
Run once with `vendor_files` empty to get the pool baseline (minutes). Then put whatever vendor files you can obtain by hand on Drive (e.g. `external/vendors/analyticon_megx.sdf`), list them in `vendor_files`, and run again. Cell 03 prints the coverage table, one line per vendor and the verdict.

Credits: J's exp_004/042 work; COCONUT (CC0 / CC BY 4.0).
'''

HEADER_125 = f'''# exp_125 — Board reads of the 0.481 baseline: top-k cuts and one-stage ablations
- **exp_id:** exp_125 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** The hidden set is the only unexposed measurement we have. Cutting the reproduced 0.481 list to its first k guesses measures where its score sits by rank, and switching off one supplied stage at a time measures what each stage earns on the hidden set.
- **Idea link:** the plan's part 2 (board as instrument), discussed 2026-11-19; exp_114 (core43 replacement 0.376)
- **Inputs / Upstream:** the same baseline attachments and versions as the scored exp_113 v3 run, and `casmi26-code`. No package of ours.
- **Outputs:** `submission.csv` (Kaggle's required name), `exp125_pipeline_submission.csv`, `exp125_submission.csv`, `exp125_submission_manifest.json`, `exp125_metrics.json`, `exp125_results.md`; `exp125_baseline_stage/` keeps the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_125)}
- **Runtime plan:** Kaggle GPU T4 x2, internet OFF. The baseline itself: 157–162 min on the visible 400 (exp_113 v2/v3); the cut is seconds. Total about 2.5–3 h. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption and the Nov 8 scoped reuse. No new asset.
- **Predicted LB (written before submitting, rules.md §7), one per arm:** control 0.481; cut1 0.41; cut3 0.455; cut10 0.476; no_fragment_check 0.476; no_doc_prior 0.474; no_mass_v8 0.480; no_pin_old_leader 0.480; no_neural_fusion 0.465. Sources: the supplied notebook's own board history (fragment check 0.472 → 0.477, v8 mass 0.480 → 0.481, V0 is the 0.465 answers). Hidden C1/C2/C3 CV is unavailable for any arm.
- **Declared reads:** printed per arm by cell 03 and listed in `casmi.board_reads.ARMS`. cut1 is hidden hit@1; cut3 and cut10 are MRR@3 and MRR@10, so the four scores split 0.481 into ranks 1, 2–3, 4–10 and 11–25. Each ablation's delta against 0.481 is that stage's hidden value; a delta inside ±0.003 is one molecule or less and reads as "no measurable effect", not as zero. Recall@25 cannot be read by any arm.
- **Verdict:** _(fill after execution)_

## Arms (set `arm` in cell 01, one Save Version and one submission each)
| arm | what changes |
|---|---|
| `cut1`, `cut3`, `cut10` | first k guesses kept; the other slots hold sub-100 Da decoys (methane, ethanol, water…) that cannot be a test molecule. The run checks every test precursor is at least 60 Da above them. |
| `no_fragment_check` | `PHYSICAL = False` |
| `no_doc_prior` | `POP_W = SPEC_W = NP_W = 0` |
| `no_mass_v8` | `V8 = 'BASE'` (Version 22 rule exactly) |
| `no_pin_old_leader` | `PIN_OLD_LEADER = False` |
| `no_neural_fusion` | `VARIANT = 'V0'`, the riskiest arm (the consensus stage may refuse it); run it last |

Ablations set the supplied configuration cell's own switches right after it runs (`sprint_baseline.run(config_overrides=...)`); no supplied source is edited. Suggested order at two slots a day: cut1 + cut10, cut3 + no_fragment_check, no_doc_prior + no_mass_v8, no_pin_old_leader + no_neural_fusion.

## Run instructions
Internet OFF, GPU T4 x2, attach the listed inputs at the exp_113 v3 versions, set `arm`, Save Version. Submit `submission.csv` only after a successful Save Version, then record the score against the arm in scored_notebooks.md.

Credits: all original baseline notices and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md are preserved; the arms and wiring are J's work.
'''

HEADER_126 = f'''# exp_126 — One calibrated reranker over the candidate union, and its density slope
- **exp_id:** exp_126 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** A seed-bagged LambdaRank model over the exp_089 union, with a calibrated leader rule in place of fixed leader protection, beats the baseline order on report; and its MRR given reach falls more slowly per doubling of the window than exp_048 v2's -0.0493, which is what a denser pool would need.
- **Idea link:** the plan's part 3 (one reranker, no protected leader) and the 1b density condition, discussed 2026-11-19; exp_090 (same union, single-seed control, never run)
- **Inputs / Upstream:** the completed exp_089 union run (`workflow/post079/union.json` or `union_run`) and the exp_098 legacy evidence (`legacy.json` or `legacy_run`; set `include_legacy` False to run without it).
- **Outputs:** `ckpts/exp_126/v1/<stamp>/`: `exp126_calibration_grid.parquet`, `exp126_<arm>_report_scores.parquet`, `exp126_density.parquet`, `exp126_<arm>_model/` (one LightGBM text file per seed plus `exp126_<arm>_model.json`), `exp126_metrics.json`, `exp126_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM. 2 arms × 3 round settings × 5 seeds of LightGBM on the union (exp_090's single 200-round fit was estimated at 5–45 min), plus 4 density refits of features. Expect 30–90 min, unmeasured. Good/Better/Best identical.
- **Dataset eligibility:** as exp_090: competition data, registered COCONUT, the public baseline's features under J's v9 working assumption. The `clean` arm uses only our own identity-disjoint 076 scores and mass features. Deploying the `public` arm in a submission extends the Nov 8 competitor-asset scope, which is J's decision.
- **Prediction:** `public` beats the baseline order on report by +0.01 to +0.03 with leader protection partly kept (tau 1–2); `clean` falls below the baseline. Density slope for the reranker: -0.02 to -0.04 per doubling. C1/C3 may be empty on this cohort; C2 and overall are printed.
- **Declared read (pre-registered, the project's bars):** per arm, SUPPORTED if report delta vs the baseline order is at least +0.005 with the 95% lower bound above zero and fewer correct leaders lost than gained; REJECTED if the upper bound is below zero; otherwise INCONCLUSIVE. Rounds and tau are chosen on calibration only (ties to the more protected leader, then fewer rounds). Density: the pool-expansion build (plan part 1b) is worth pricing only if the reranker's slope is shallower than -0.02 per doubling.
- **Verdict:** _(fill after execution)_

## Limits
The exp_088 cohort is exposed C2 development evidence, and the baseline's own features may have been trained on these identities, so even SUPPORTED is a reason for a board read, not a forecast. The density arm thins real windows (it cannot add structures), so the slope is measured downward from today's window size.

## Run instructions
Run after the PR merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Cell 03 prints per arm the chosen rounds and tau, report MRR against the baseline order with the paired CI and leaders gained/lost, C1/C2/C3, then the density table and slopes.

Credits: J's exp_076/088/089/098 work; supplied Gold Apex lineage as in docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md.
'''

HEADER_127 = f'''# exp_127 — Read the published FPNet recipe before a clean retrain
- **exp_id:** exp_127 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** The attached `casmi26-fold-safe-fpnet` Dataset (scripts Apache-2.0 per its card) holds the training script, arguments, data inputs and checkpoint format a clean FPNet retrain must reproduce, and says whether any restricted data (NIST) is on its training path.
- **Idea link:** the plan's part 5 (clean retrain), discussed 2026-11-19
- **Inputs / Upstream:** the attached `casmi26-fold-safe-fpnet` Dataset at the version the baseline uses (v5); `casmi26-code`.
- **Outputs:** `ckpts/exp_127/v1/<stamp>/`: `exp127_inventory.parquet` (every file: kind, size, copied), `exp127_inventory_detail.json` (per text file: entry point, CLI arguments, model classes, paths, term hits), `exp127_recipe_files/` and `exp127_recipe_files.zip` (text files only, original names inside), `exp127_metrics.json`, `exp127_results.md`.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_127)}
- **Runtime plan:** Kaggle CPU, internet OFF, under 2 min. Good/Better/Best identical.
- **Dataset eligibility:** reads code and text only. Weight files (.pt, .pth, .ckpt, .bin, .safetensors, .npy, .pkl …) are listed by name and size and never opened, copied or loaded (rules.md §0.7).
- **Prediction:** RECIPE_FOUND: one training script with argparse arguments and an nn.Module. The supplied notebook records that its authors' own FPNet retrains lost 0.013–0.038 on the board in all 7 swaps despite better offline Tanimoto, so the retrain should be expected below the public checkpoint.
- **Declared read:** NIST_MENTIONED stops the retrain line until the mention is explained; RECIPE_FOUND unblocks writing the retrain notebook; RECIPE_PARTIAL or NO_RECIPE means the recipe is not in this Dataset and the retrain would be a reimplementation, not a reproduction.
- **Verdict:** _(fill after execution)_

## Run instructions
Kaggle, CPU, internet OFF, attach the two listed Datasets, Run All. Download `exp127_recipe_files.zip` and the executed notebook; the retrain notebook is written from them.

Credits: Dmitrii Gluzdov's fold-safe FPNet scripts (Apache-2.0 per the Dataset card).
'''


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.splitlines(True))


def config_cell(cfg, extra=''):
    return ('# [cell 01] CONFIG\nimport os, sys, random, time\nCONFIG = ' + pprint.pformat(cfg, sort_dicts=False, width=110) + '\n'
            + extra + 'SEED = CONFIG["seed"]\nrandom.seed(SEED)\nSTARTED = time.monotonic()\n'
            'os.environ["OMP_NUM_THREADS"] = str(CONFIG["cpu_threads"])\nos.environ["MKL_NUM_THREADS"] = str(CONFIG["cpu_threads"])\n'
            'print("[cell 01 done]", CONFIG["exp_id"], CONFIG.get("arm", ""))\n')


def colab_setup(guard, pins, module):
    return ('# [cell 02] Setup and runtime contract\n' + guard +
            'import subprocess\n'
            f'subprocess.run([sys.executable, "-m", "pip", "install", "-q", {", ".join(map(repr, pins))}], check=True)\n'
            'from casmi import external_pool as xp\nPOLICY = xp.check_external_policy(CONFIG, attached=None)\n'
            'import numpy as np\nfrom rdkit import rdBase\nassert rdBase.rdkitVersion == "2026.03.3"\nnp.random.seed(SEED)\n'
            f'from casmi import sprint_io as sio, {module}\n'
            f"assert {module}.REVISION == 1, 'Merge the PR and let casmi26-code republish before running'\n"
            'OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)\n'
            "print('[cell 02 done]', sys.version, rdBase.rdkitVersion, 'output:', OUT)\n")


KAGGLE_BASELINE_SETUP = '''from pathlib import Path
import subprocess, zipfile
INPUT = Path(paths.WORK).parent / 'input'
for archive_path in INPUT.rglob('wheels.zip'):
    WHEEL_TARGET = Path(paths.SCRATCH) / 'exp125_wheels'
    WHEEL_TARGET.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.filename.endswith('.whl'):
                (WHEEL_TARGET / Path(member.filename).name).write_bytes(archive.read(member))
WHEEL_DIRS = sorted(set(str(p.parent) for p in INPUT.rglob('*.whl')))
WHEEL_DIRS += sorted(set(str(p.parent) for p in Path(paths.SCRATCH).rglob('*.whl')))
assert WHEEL_DIRS, 'Attach the 072 source wheels'
COMMAND = [sys.executable, '-m', 'pip', 'install', '--no-index']
for directory in WHEEL_DIRS:
    COMMAND += ['--find-links', directory]
subprocess.run(COMMAND + ['rdkit==2026.03.3', 'transformers==4.57.3', 'lightgbm==4.6.0'], check=True)
from casmi import external_pool as xp
POLICY = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached())
import numpy as np
import torch
from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3'
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(CONFIG['cpu_threads'])
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from casmi import sprint_io as sio, board_reads
assert board_reads.REVISION == 1, 'Attach the casmi26-code version with board_reads'
assert CONFIG['arm'] in board_reads.ARMS, f"arm must be one of {sorted(board_reads.ARMS)}"
CONFIG['predicted_lb'] = CONFIG['predicted_lb_by_arm'][CONFIG['arm']]
assert torch.cuda.device_count() >= 2, 'Select GPU T4 x2'
OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)
print('[cell 02 done]', sys.version, torch.__version__, rdBase.rdkitVersion, '| arm:', CONFIG['arm'],
      '| predicted LB:', CONFIG['predicted_lb'], '| read:', board_reads.ARMS[CONFIG['arm']]['read'], '| output:', OUT)
'''

KAGGLE_RECIPE_SETUP = '''from casmi import external_pool as xp
POLICY = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached())
from casmi import sprint_io as sio, fpnet_recipe
assert fpnet_recipe.REVISION == 1, 'Attach the casmi26-code version with fpnet_recipe'
OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)
print('[cell 02 done]', sys.version, '| sources:', CONFIG['sources'], '| output:', OUT)
'''


def finish_cell(prefix, note):
    return ("# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
            f"sio.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO, prefix='{prefix}')\n"
            "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
            f"print({note!r})\n")


def build(name, header, cfg, setup, body, finish, attach=None, extra=''):
    template = json.loads((ROOT / 'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    nb = copy.deepcopy(template)
    nb['cells'] = [dict(cell_type='markdown', metadata={}, source=header.splitlines(True)), copy.deepcopy(template['cells'][1]),
                   code(config_cell(cfg, extra)), code(setup), code(body), code(finish)]
    path = ROOT / 'notebooks' / name
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (ROOT / 'configs' / f'{cfg["exp_id"]}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    command = [sys.executable, str(ROOT / 'tools/casmi_code.py'), 'cell', str(path)]
    if attach:
        command += ['--attach', *[a for a in attach if a != 'casmi26-code']]
    subprocess.run(command, check=True)
    print('Built', path)


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    base = ['rdkit==2026.03.3', 'tqdm==4.67.1']
    build('exp_124_vendor-catalogue-coverage.ipynb', HEADER_124, CFG_124, colab_setup(guard, base, 'catalogue_coverage'),
          "# [cell 03] Pool coverage of the Enveda cohorts, then any vendor files on Drive\n"
          "METRICS = catalogue_coverage.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'])\n",
          finish_cell('exp124', 'Download this executed notebook for review; counts only, no MRR.'))
    build('exp_125_board-reads.ipynb', HEADER_125, CFG_125,
          '# [cell 02] Setup and runtime contract\n' + guard + KAGGLE_BASELINE_SETUP,
          "# [cell 03] Reproduce the baseline with this arm's switches, then write submission.csv\n"
          "METRICS = board_reads.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| arm:', METRICS['arm'], '| audit:', METRICS['submission_audit'])\n",
          finish_cell('exp125', 'Download this executed notebook; submit submission.csv only after a successful Save Version, then record the score against this arm.'),
          attach=ATTACH_125)
    build('exp_126_union-reranker.ipynb', HEADER_126, CFG_126, colab_setup(guard, base + ['lightgbm==4.6.0'], 'union_reranker'),
          "# [cell 03] Calibrated reranker per arm, one report scoring, density slope\n"
          "METRICS = union_reranker.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| per arm:', METRICS['verdicts'], '| selected:', METRICS['selected'])\n",
          finish_cell('exp126', 'Download this executed notebook for review; development MRR is not a leaderboard score.'))
    build('exp_127_fpnet-recipe.ipynb', HEADER_127, CFG_127, '# [cell 02] Setup and runtime contract\n' + guard + KAGGLE_RECIPE_SETUP,
          "# [cell 03] Inventory the attached sources: copy text, list weights by name only\n"
          "METRICS = fpnet_recipe.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'])\n",
          finish_cell('exp127', 'Download exp127_recipe_files.zip and this executed notebook; the retrain notebook is written from them.'),
          attach=ATTACH_127)


if __name__ == '__main__':
    main()
