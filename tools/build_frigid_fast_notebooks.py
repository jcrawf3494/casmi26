"""Author exp_130 (gated FRIGID speed/accuracy sweep) and exp_131 (offline FRIGID Kaggle package).

J asked on 2026-11-20 for a sweep of FRIGID settings against recall and time with nothing-fits
gating, then the Kaggle path, and for ways to make FRIGID more accurate. exp_132 (the Kaggle
submission on the 0.481 baseline) is written once exp_130 has chosen an arm.
Run: python tools/build_frigid_fast_notebooks.py
"""
import ast
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_board_plan_notebooks import ROOT, code, config_cell, colab_setup, finish_cell  # noqa: E402

DATE = '2026-11-20'
EXP104_RUN = 'ckpts/exp_104/v1/20261119-0107'
FRIGID = dict(
    frigid_commit='5adba44b643e444b5b28e54645ce8dde11df2437',
    frigid_archive_url='https://github.com/coleygroup/FRIGID/archive/5adba44b643e444b5b28e54645ce8dde11df2437.tar.gz',
    frigid_checkpoints_url='https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz',
    mist_checkpoint_url='https://zenodo.org/records/23303289/files/mist_msg_aug.ckpt',
    checkpoint_dir='external/frigid_checkpoints', frigid_python='3.10', uv_version='0.9.5',
    instrument_map={'tof': 'Q-ToF (LCMS)', 'tims': 'Q-ToF (LCMS)', 'other': 'Unknown (LCMS)'},
    max_spectra=4, subformula_ppm=15.0, mist_max_peaks=10, fp_threshold=0.187, batch_size=16, softmax_temp=1.0,
    randomness=10.0, n_required=10, max_attempts=100, hypotheses=3)
# exp_104's settings are the reference; every other arm changes one or two of them.
ARMS = {
    'ref_exp104': dict(reuse_exp104=True),
    'h1': dict(hypotheses=1, formula_v2=True),
    'h1_a40': dict(hypotheses=1, formula_v2=True, max_attempts=40),
    'h1_s8': dict(hypotheses=1, formula_v2=True, max_spectra=8),
    'h1_n25': dict(hypotheses=1, formula_v2=True, n_required=25, max_attempts=150),
    'h1_t15': dict(hypotheses=1, formula_v2=True, fp_threshold=0.15),
    'h2_a50': dict(hypotheses=2, formula_v2=True, max_attempts=50),
    'h1_f099': dict(hypotheses=1, formula_v2=False),
}
TIER_ARMS = {'Good': ['ref_exp104', 'h1', 'h1_a40'],
             'Better': ['ref_exp104', 'h1', 'h1_a40', 'h1_s8', 'h1_n25'],
             'Best': list(ARMS)}
COMMON = dict(revision='v1', seed=42, resume_run=None, external_data=True, cpu_threads=2)

CFG_130 = dict(exp_id='exp_130', runs_on='colab', tier='Good', **COMMON, external_assets=['coconut', 'frigid', 'mist_encoders'],
    benchmark_run=None, judge_run=None, frigid_adapted_run=EXP104_RUN, formula_v2_run=None, **FRIGID,
    arms=ARMS, tier_arms=TIER_ARMS, gate_share=0.5, molecules_limit=None,
    l2_grid=[0.01, 0.1, 1.0, 10.0], folds=5, thresholds=[0.5, 0.6, 0.7, 0.8, 0.9], slots=[1, 2],
    delta_grid=[0.0, 1.0, 2.0, 4.0, 8.0], lambda_grid=[0.0, 0.5, 1.0], bootstrap_draws=2000,
    hidden_molecules=400, t4_slowdown=2.5, budget_seconds=14400,
    compare={'mined_exp121': dict(run='ckpts/exp_121/v1/20261118-2121', proposer='mined_edit')})
CFG_131 = dict(exp_id='exp_131', runs_on='colab', tier='Best', **COMMON, external_assets=['frigid', 'mist_encoders'],
    benchmark_run=None, frigid_adapted_run=EXP104_RUN, frigid_fast_run=None, **FRIGID,
    pip_version='24.2', smoke_molecules=20, publish=True, package_dataset='casmi26-frigid-v1',
    dataset_title='CASMI26 FRIGID offline package v1')

HEADER_130 = f'''# exp_130 — Faster, gated FRIGID: samples per molecule vs recall vs time, measured as promotion
- **exp_id:** exp_130 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** Generating only for molecules a label-free detector flags as "nothing fits", with one exp_122 formula hypothesis and fewer decoding attempts, keeps most of exp_104's class 3 recall at a third or less of its time; and promoting the best-judged FRIGID structure to slot 1 or 2 on flagged molecules raises report MRR@25 without losing a correct leader, which is the form of gain that can move the 0.481 list.
- **Idea link:** idea_198 (FRIGID speed), idea_189; exp_104 (L3 +0.018 [0.007, 0.031], 75 s/mol), exp_118 (tail insertion moved 1 leader in 400), exp_119 (detector AUC 0.818), exp_122 (formula top-1 +7 points on timsTOF)
- **Inputs / Upstream:** exp_099 benchmark and exp_100 judge (workflow pointers); the exp_104 run `{EXP104_RUN}` (`mist_adapted.pt`, `generated.jsonl`); the exp_122 formula run (workflow pointer, arms with `formula_v2`); the exp_121 run `ckpts/exp_121/v1/20261118-2121` (`proposals.parquet`, `proposers.json`) as a comparison only.
- **Outputs:** `ckpts/exp_130/v1/<stamp>/`: `exp130_gate.json` (gate coefficients, scaler, threshold), per arm `exp130_arm_<arm>/` (`exp130_<arm>_jobs.jsonl`, `exp130_<arm>_generated.jsonl`, `exp130_<arm>_proposals.parquet`, `exp130_<arm>_policy_grid.parquet`, `exp130_<arm>_generate_settings.json`), `exp130_features.parquet`, `exp130_arms.json`, `exp130_selection.json` (the arm exp_131/132 package), `exp130_metrics.json`, `exp130_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab A100 High-RAM, internet ON (FRIGID environment as exp_104, cached on Drive). The gate and the reference arm cost minutes. Each generating arm runs about 276 gated molecules; exp_104 took about 25 s per formula job, so h1 is about 2 h, h1_a40 about 1 h, h1_n25 about 4 h (unmeasured). Good (ref, h1, h1_a40) about 3–4 h; Better (+h1_s8, h1_n25) about 9 h; Best (+h1_t15, h2_a50, h1_f099) about 15 h, so Best needs `resume_run` across sessions (the driver skips finished jobs). GPU required.
- **Dataset eligibility:** competition data plus registered coconut, frigid, mist_encoders (PROJECT_STATE §7), under J's 2026-11-12 working assumption for FRIGID/MIST. No new asset, no NIST.
- **Prediction:** gating at share 0.5 keeps 0.85–0.95 of class 3 molecules (exp_119 AUC 0.82). h1 with exp_122 formulas: recall on gated absent molecules within 0.02 of the reference at a third of its time; h1_a40 loses 0.01–0.03 more. h1_s8 and h1_t15 move recall by under 0.01 either way; h1_n25 adds 0.01–0.02. Promotion: report delta +0.005 to +0.02, possibly with the CI crossing zero (about 140 report C3 molecules). The mined-edits comparison promotes at least as well as the best FRIGID arm (exp_121 recall 0.236 vs FRIGID 0.118); FRIGID earns a slot only if it adds molecules mined edits miss.
- **Declared read (pre-registered):** the chosen arm is the best calibration promotion MRR among arms whose projected Kaggle time (400 × gate share × s/mol × an assumed T4 factor of 2.5) is at most 4 h. SUPPORTED if its report promotion delta has a 95% lower bound above zero and no baseline rank-1 answer is lost: build exp_132 with it. NOT_SUPPORTED: FRIGID stays off the submission path. CALIBRATION_PROMOTES_NOTHING or NO_ARM_FITS_BUDGET are read the same way. The merge delta per arm is printed for comparison with exp_104 only.
- **Verdict:** _(fill after execution)_

## Arms
| arm | change from exp_104 | lever |
|---|---|---|
| `ref_exp104` | none, exp_104's own rows on gated molecules | gating alone, no GPU |
| `h1` | 1 hypothesis, exp_122 formulas | speed + formula accuracy |
| `h1_a40` | as h1, max_attempts 40 | speed |
| `h1_s8` | as h1, average up to 8 spectra | fingerprint accuracy |
| `h1_n25` | as h1, 25 structures per job (150 attempts) | more samples |
| `h1_t15` | as h1, fingerprint threshold 0.15 | denser fingerprint |
| `h2_a50` | 2 hypotheses, max_attempts 50 | formula recall vs time |
| `h1_f099` | 1 hypothesis, exp_099 formulas | isolates exp_122's effect |
| `mined_exp121` (comparison) | exp_121's mined edits on the same gated molecules, read from its run | is FRIGID still worth a slot beside them? never chosen |

## Limits
The baseline here is the judge's list, not the 0.481 list, and the report role was read by exp_101/104/105/119, so SUPPORTED is a reason to build the submission, not a score. The T4 factor is an assumption; exp_132 measures it. Benchmark C2/C3 are present/absent proxies; C1 is not measured.

## Run instructions
Set `tier` in cell 01 (start with Good). Run All on an A100. If the session ends, set `resume_run` to the printed output folder and Run All again. Cell 03 prints the gate, one line per arm as it finishes, then the arm table (s/mol, projected hours, recall, merge delta, promotion rule and delta with CI, better/worse, rank-1 lost, C3-oracle delta) and the verdict.

Credits: J's exp_099–104/119/122 work. FRIGID by the Coley group (coleygroup/FRIGID, Apache-2.0; checkpoints Zenodo 23543494) and MIST (coleygroup/MIST; Zenodo 23303289, MIT).
'''

HEADER_131 = f'''# exp_131 — FRIGID and the adapted MIST encoder as an offline Kaggle Dataset
- **exp_id:** exp_131 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** FRIGID's Python 3.10 stack, its checkpoints and exp_104's adapted encoder can be packaged so that a Kaggle run with internet OFF rebuilds the environment from wheels and generates structures, which a submission (exp_132) needs.
- **Idea link:** exp_130 (chooses the arm); exp_103/104 environment notes in `frigid_bridge.VENV_FIXES`
- **Inputs / Upstream:** the exp_099 benchmark (smoke job), the exp_104 run `{EXP104_RUN}` (`mist_adapted.pt`), optionally the exp_130 run (`frigid_fast_run`, copies `exp130_selection.json`). FRIGID source, wheels and checkpoints are downloaded on Colab exactly as in exp_103/104.
- **Outputs:** `ckpts/exp_131/v1/<stamp>/exp131_package/` (published as the private Dataset `casmi26-frigid-v1`): `exp131_python.tar.gz`, `exp131_wheels.tar`, `exp131_frigid_source.tar.gz`, `exp131_frigid_dlm.ckpt`, `exp131_mist_msg_aug.ckpt`, `exp131_mist_adapted.pt`, `exp131_selection.json` (if exp_130 ran), `exp131_package.json`, plus `dataset-metadata.json` (name required by the Kaggle API). Beside it: `exp131_smoke/`, `exp131_publication.json`, `exp131_metrics.json`, `exp131_results.md`.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab with a GPU (L4 or A100; the smoke job needs CUDA as Kaggle will), internet ON. Wheels about 10–20 min (torch and CUDA libraries are about 3 GB), offline rebuild 5–10 min, smoke job under 2 min, Dataset upload of about 7 GB 20–60 min. Unmeasured. Good/Better/Best identical.
- **Dataset eligibility:** FRIGID code and DLM checkpoint Apache-2.0, MIST encoder MIT, both registered (PROJECT_STATE §7, J's 2026-11-12 working assumption); the adapted state is J's derivative. Both licences permit redistributing derivatives with notices, and the manifest carries them. The Dataset stays private.
- **Prediction:** the offline rebuild reproduces the Colab venv versions exactly and the smoke job returns 1–10 structures.
- **Declared read:** PACKAGE_PUBLICATION_REQUESTED with matching versions and a non-empty smoke job means exp_132 can attach `casmi26-frigid-v1`. Any failure stops before publishing and names the step.
- **Verdict:** _(fill after execution)_

## Run instructions
Best after exp_130 (set `frigid_fast_run` to its output folder so the selection travels with the package); without it the package is still complete and exp_132 reads the selection from the exp_130 run. Run All. Record the Dataset's integer version from Kaggle once it finishes processing.

Credits: FRIGID by the Coley group (coleygroup/FRIGID, Apache-2.0), MIST (coleygroup/MIST, MIT); packaging is J's work.
'''


def build(name, header, cfg, setup, body, finish):
    import subprocess
    template = json.loads((ROOT / 'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    nb = copy.deepcopy(template)
    nb['cells'] = [dict(cell_type='markdown', metadata={}, source=header.splitlines(True)), copy.deepcopy(template['cells'][1]),
                   code(config_cell(cfg)), code(setup), code(body), code(finish)]
    path = ROOT / 'notebooks' / name
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (ROOT / 'configs' / f'{cfg["exp_id"]}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'tools/casmi_code.py'), 'cell', str(path)], check=True)
    print('Built', path)


def gpu_setup(guard, module):
    return colab_setup(guard, ['rdkit==2026.03.3', 'tqdm==4.67.1', 'psutil'], module).replace(
        "OUT = sio.start(", "import torch\ntorch.manual_seed(SEED)\ntorch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False\n"
        "assert torch.cuda.is_available(), 'Select a GPU runtime (A100 for exp_130)'\nOUT = sio.start(", 1)


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    build('exp_130_frigid-gated-sweep.ipynb', HEADER_130, CFG_130, gpu_setup(guard, 'frigid_fast'),
          "# [cell 03] Gate, arms (generate or reuse), merge and promotion per arm, pre-registered choice\n"
          "METRICS = frigid_fast.run(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| chosen arm:', METRICS['chosen_arm'])\n",
          finish_cell('exp130', 'Download this executed notebook for review; benchmark MRR is not a leaderboard score.'))
    build('exp_131_frigid-offline-package.ipynb', HEADER_131, CFG_131, gpu_setup(guard, 'frigid_package'),
          "# [cell 03] Build the package, rebuild it offline, run one job, publish\n"
          "METRICS = frigid_package.build(CONFIG, paths, OUT)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| smoke:', METRICS['smoke'], '| versions:', METRICS['offline_versions'])\n",
          finish_cell('exp131', 'Record the casmi26-frigid-v1 integer version once Kaggle has processed it; exp_132 pins it.'))


if __name__ == '__main__':
    main()
