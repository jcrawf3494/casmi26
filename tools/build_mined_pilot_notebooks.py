"""Author exp_124 (exp_121 analyses and the mined-edits package, Colab) and exp_125 (mined edits on the
0.481 baseline, Kaggle submission) from the project template.

Notebooks stay thin: each calls one function in casmi.mined_pilot.
Run: python tools/build_mined_pilot_notebooks.py
"""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_qwen_check_notebooks import build, colab_setup, TORCH_SETUP, BASELINE_ATTACH  # noqa: E402

DATE = '2026-11-19'
COMMON = dict(revision='v1', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)
CPU_PINS = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'nbformat==5.10.4']
ATTACH_125 = ['casmi26-code', 'casmi26-edit-pilot-v1', 'casmi26-mined-edits-v1'] + BASELINE_ATTACH
PREDICTED = 0.487

CFG_124 = dict(exp_id='exp_124', runs_on='colab', **COMMON, external_assets=['coconut'], benchmark_run=None, judge_run=None,
               edits_run=None, mined_edits_run='ckpts/exp_121/v1/20261118-2121', workers=8, formula_floor=-10.,
               delta_grid=[0., 1., 2., 4., 8.], lambda_grid=[0., .5, 1.], bootstrap_draws=2000, publish=True,
               package_dataset='casmi26-mined-edits-v1', predicted_lb=PREDICTED)
CFG_125 = dict(exp_id='exp_125', runs_on='kaggle', **COMMON, external_assets=['public_baseline', 'coconut'],
               package_dataset='casmi26-edit-pilot-v1', mined_dataset='casmi26-mined-edits-v1', predicted_lb=PREDICTED,
               device='cuda:0', pool_batch=16384, workers=4, maximum_seconds=28800, reserve_seconds=1800,
               baseline_mode='reproduce', force_full_visible=True, protect_leader=False,
               min_proposed_fraction=0.5, min_changed_fraction=0.05)

HEADER_124 = f'''# exp_124 — exp_121 mined edits: three checks, then the Kaggle package
- **exp_id:** exp_124 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** exp_121's mined edits hold up under three read-only checks: (1) a paired bootstrap shows mined_edit beats edit020 per report molecule, not only vs the baseline; (2) a real share of the absent answers it reaches are not simple homologs of their pool seed; (3) the Kaggle insertion rule (exp_101's tail rule, margin chosen on calibration) keeps a positive report delta with at most one leader lost. If (3) holds, the library and rule are published for exp_125.
- **Idea link:** idea_188 / exp_121; idea_199 (Kaggle check)
- **Inputs / Upstream:** the exp_121 run `ckpts/exp_121/v1/20261118-2121` (`proposals.parquet`, `evaluation.json`, `config.json`, `exp121_edit_library.parquet`); the exp_099 benchmark, exp_100 judge and exp_101 edits through their workflow pointers, the same ones exp_121 read. The notebook stops if it cannot reproduce exp_121's recorded report delta (+0.0328).
- **Outputs:** `ckpts/exp_124/v1/<stamp>/`: `exp124_analysis.json`, `exp124_paired_per_molecule.parquet`, `exp124_absent_hits.parquet` (each reached absent answer with its re-derived plan, step classes and scaffold check), `exp124_tail_replay_per_molecule.parquet`, `exp124_publication.json`, `exp124_metrics.json`, `exp124_results.md`; `package/` published as the private Kaggle Dataset `casmi26-mined-edits-v1`: `exp124_mined_pilot.json` (manifest: exp_121 proposer settings, the two calibrated rules) and `exp124_edit_library.parquet` (174,664 rows). Fixed-name exception (rules.md §1c): `dataset-metadata.json`, which the Kaggle API requires.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, internet ON for the upload. Re-deriving the plans of the ~60 reached absent answers is the slow part (exp_121 took 10.6 s per molecule; 8 workers, about 2–5 min); the tail-rule grid on ~600 molecules, 2 × 16 settings, about 2–6 min. Total about 10–20 min, unmeasured. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data and the registered COCONUT pool through exp_099/100; J's own exp_100 judge and exp_121 library. The library is mined from allowed pool structures only, never a benchmark answer. No new asset, no NIST. The Dataset is private and holds no answers, spectra or benchmark tables.
- **Prediction:** (1) the paired difference is positive but its CI may touch zero (the two CIs overlap); (2) most reached answers are homologs, since the top transformations are chain length and methyl/hydroxyl/methoxy swaps; (3) the tail rule keeps roughly half to two thirds of the merge's +0.033. C1 is not measured; C2/C3 proxies and overall are printed.
- **Verdict:** _(fill after execution)_

## What the three checks say
1. **Paired bootstrap.** Per report molecule, the reciprocal rank with mined edits minus the one with edit020, each at its own calibrated margin. A CI above zero means mined edits are better molecule by molecule, not just both better than the baseline.
2. **Homolog split.** For every absent-cohort answer the proposer reached, the plan that made it is re-derived and classed: *homolog* if every step is a chain-length change or a methyl, alkyl, hydroxyl or methoxy in place of an H (or OH ↔ OMe); otherwise *other*. A generic Murcko scaffold check against the seed is printed too. Split by all roles, report, report top 25 and report rank 1.
3. **The Kaggle rule.** The benchmark merge lets a proposal anywhere; exp_125 uses the tail rule, which inserts a proposal only above a tail of baseline candidates it beats entirely. This replays that rule on the judge's lists, chooses the margin on calibration (leaving the baseline alone is an option and wins ties), and scores the report role once, with the leader protected and open. It prints how many report lists the rule changes, which is the number exp_125's canary checks.

## Run instructions
Run after the PR with `casmi.mined_pilot` merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Cell 03 prints the three checks, then publishes the Dataset (unless calibration chose "leave the baseline alone" for both rules, in which case nothing is published and exp_125 is not worth running). Wait for Kaggle to finish processing `casmi26-mined-edits-v1`, then run exp_125.

Credits: J's exp_099–101 and exp_121 work.
'''

HEADER_125 = f'''# exp_125 — Mined edits on the 0.481 baseline (Kaggle submission)
- **exp_id:** exp_125 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** exp_121 mined-edit proposals, inserted into the reproduced 0.481 lists with the tail rule exp_124 chose on calibration (leader open), raise hidden MRR@25 above 0.481; the gain comes from class 3 molecules, where the baseline scores zero.
- **Idea link:** idea_199; idea_188 / exp_121; docs/EDIT_SUBMISSION_RUNBOOK.md for the shared baseline path
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 run; the processed exp_112 `casmi26-edit-pilot-v1` (exp_100 judge checkpoints, pool, exp_099 formula scorer, wheels); the processed exp_124 `casmi26-mined-edits-v1` (library and rule). exp_101 edits and Qwen are NOT applied: the only difference from the baseline is the mined edits.
- **Outputs:** `submission.csv` (Kaggle's required name), `exp125_baseline_submission.csv`, `exp125_mined_execution.parquet` (status, ranks moved and timings per molecule), `exp125_mined_proposals.parquet`, `exp125_mined_participation.json`, `exp125_submission_manifest.json`, `exp125_metrics.json`, `exp125_results.md`; `exp125_baseline_stage/` holds the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_125)}
- **Runtime plan:** Kaggle GPU T4 x2, internet OFF, 4 CPU cores. Baseline about 2.7 h (157–162 min in exp_113 v2/v3). Judge load and pool embeddings about 5–10 min; encode and relatives 2–5 min. Proposals are CPU-bound: exp_121 measured 10.6 s per molecule per worker on Colab High-RAM with 8 workers, so 400 molecules on Kaggle's 4 cores is about 18–35 min (Kaggle cores are slower; unmeasured here). Judge scoring and insertion about 3–10 min. Total about 3.3–4 h of the 9 h limit. `maximum_seconds` (8 h) is the deadline; the proposer stops `reserve_seconds` (30 min) before it, and molecules not reached keep their baseline list. Cell 03 prints every phase next to the remaining budget. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption, registered COCONUT, J's own exp_100 judge and exp_121 library. No new asset, no NIST. Match the integer Dataset versions of the successful exp_113 v3 run.
- **Predicted LB:** {PREDICTED} (range about 0.476–0.500). Anchor: exp_121's +0.033 report delta on a benchmark that is half absent; the hidden test is about one third class 3, so about +0.022 if the hidden lists behave like the judge's; then discounted by half to three quarters because the tail rule is stricter than the benchmark merge, the 0.481 lists are not the judge's lists, and real class 3 answers are likely farther from the pool than benchmark answers (exp_124's homolog split measures how much of the gain is homologs). The downside is leader losses on class 2 molecules with the leader open. Hidden C1/C2/C3 and overall CV are unavailable.
- **Verdict:** _(fill after execution)_

## What this run does
The supplied pipeline reproduces the 0.481 lists. Then: (1) on GPU, the exp_100 judge encodes each molecule's spectra and picks its 20 best pool relatives within ±150 Da, as exp_121 seeded; (2) on 4 spawned CPU workers, the mined library proposes one- and two-step swaps within 10 ppm of the neutral mass, with metric keys and fingerprints; (3) on GPU, every proposal and every baseline candidate gets a judge score, and the tail rule inserts a proposal only above a tail of baseline candidates whose every judge score it beats by the calibrated margin.

`protect_leader` (CONFIG) chooses which of exp_124's two calibrated rules is used. **False (default):** a proposal that beats the whole list takes slot one; tail-only inserts can earn at most 1/2 per molecule, and exp_113 showed they do not move the score. **True:** leader kept.

## Before submission.csv is written
Cell 03 prints, in one block: how many of the lists changed, how many leaders changed, how many proposals went in, how many baseline ranks moved (total shift and how many were pushed out of the 25), and the runtime of every phase next to what remains of the 9 h. **If the changed-list count is near zero, this submission is not worth a slot and the integration needs fixing** (exp_116 spent a slot with 0 changed lists). The run enforces this: it raises, and writes no submission.csv, if fewer than `min_changed_fraction` (5%) of lists changed or the proposer ran for fewer than `min_proposed_fraction` (50%) of molecules. This holds on Kaggle's hidden rerun too, so a returned score means the mined edits really changed the scored lists. Set `min_changed_fraction` below exp_124's report changed fraction if that replay was lower.

## Run instructions
Select Internet OFF, GPU T4 x2, attach the listed inputs (the exp_113 v3 versions plus the processed exp_124 Dataset), Run All / Save Version. Read the block above before submitting; submit `submission.csv` only after a successful Save Version.

Credits: all original baseline notices and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md are preserved. The judge, the mined library and this wiring are J's work.
'''


def kaggle_setup(guard):
    return ('# [cell 02] Setup and runtime contract\n' + guard + '''from pathlib import Path
import subprocess, json
from casmi import edit_pilot, mined_pilot
INPUT = Path(paths.WORK).parent / 'input'
def attached(slug):
    roots = [p for p in INPUT.rglob(slug) if p.is_dir()]
    assert len(roots) == 1, f'Attach exactly one processed {slug} Dataset'
    return roots[0]
EDITS = edit_pilot.unpack_pilot(attached(CONFIG['package_dataset']), Path(paths.WORK) / 'edit_pilot_bootstrap')
MINED = mined_pilot.unpack(attached(CONFIG['mined_dataset']), Path(paths.WORK) / 'exp125_mined_bootstrap')
PYTHON = f'{sys.version_info.major}.{sys.version_info.minor}'
assert json.loads((EDITS / 'offline_target.json').read_text())['target_python'] == PYTHON, f'Rebuild exp112 for Kaggle Python {PYTHON}'
WHEEL_DIRS = sorted({str(p.parent) for root in (INPUT, EDITS) for p in root.rglob('*.whl')})
assert WHEEL_DIRS, 'Attach offline wheels'
COMMAND = [sys.executable, '-m', 'pip', 'install', '--no-index']
for directory in WHEEL_DIRS:
    COMMAND += ['--find-links', directory]
subprocess.run(COMMAND + ['rdkit==2026.03.3', 'transformers==4.57.3', 'tqdm==4.67.1', 'nbformat==5.10.4'], check=True)
from casmi import external_pool as xp
POLICY = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached())
''' + TORCH_SETUP + '''from casmi import sprint_io as sio
assert edit_pilot.REVISION == 2 and mined_pilot.REVISION == 1, 'Attach the casmi26-code version with mined_pilot'
OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)
print('[cell 02 done]', sys.version, torch.__version__, rdBase.rdkitVersion, 'CUDA:', torch.cuda.is_available(), 'output:', OUT)
edit_pilot.validate_package(EDITS); MANIFEST = mined_pilot.validate_package(MINED)
assert torch.cuda.device_count() >= 2, 'Select GPU T4 x2'
RULE = MANIFEST['policy'][f"protect_leader_{CONFIG['protect_leader']}"]
print('[cell 02 preflight done] judge package:', EDITS, '| mined package:', MINED, '| library rows:', MANIFEST['library_rows'],
      '| CPU cores:', os.cpu_count(), '| rule:', RULE)
''')


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    build('exp_124_mined-edits-package.ipynb', HEADER_124, CFG_124, colab_setup(guard, CPU_PINS, 'mined_pilot', 1),
          "# [cell 03] Paired bootstrap, homolog split, Kaggle-rule replay; then package and publish\n"
          "METRICS = mined_pilot.package(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| rules:', METRICS['policy'], '| publication:', METRICS['publication'])\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
          "mined_pilot.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1))\n"
          "print('Download this executed notebook. When Kaggle finishes processing casmi26-mined-edits-v1, run exp_125.')\n")
    build('exp_125_mined-edits-submission.ipynb', HEADER_125, CFG_125, kaggle_setup(guard),
          "# [cell 03] Workflow: reproduce the baseline, then mined edits per molecule (prints changes and budget; raises if near zero)\n"
          "METRICS = mined_pilot.infer(CONFIG, paths, OUT, EDITS, MINED)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['mined'], indent=2, default=str))\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['total_elapsed_seconds'] = time.monotonic() - STARTED\n"
          "mined_pilot.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['total_elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
          "print('Download this executed notebook; submit submission.csv only after a successful Save Version.')\n",
          attach=ATTACH_125)


if __name__ == '__main__':
    main()
