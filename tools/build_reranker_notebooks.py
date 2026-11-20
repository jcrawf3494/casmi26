"""Author exp_134 (package the exp_126 PUBLIC ARM reranker, Colab) and exp_135 (the public-arm reranker on the
0.481 baseline, Kaggle submission) from the project template.

PUBLIC ARM: the reranker is trained on competitor-model predictions under J's 2026-11-20 waiver of the
no-competitor-weights rule, for this one board read only. Notebooks stay thin: each calls one function in
casmi.reranker_submission.
Run: python tools/build_reranker_notebooks.py
"""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))
from build_board_plan_notebooks import build, colab_setup, BASELINE_ATTACH  # noqa: E402
from casmi.reranker_submission import LABEL  # noqa: E402

DATE = '2026-11-20'
COMMON = dict(revision='v1', seed=42, tier='Best', resume_run=None, external_data=True, cpu_threads=2)
WAIVER = ("J, 2026-11-20, in the project thread: 'Build it but make a note that it is public arm'. Waives the "
          "no-competitor-weights rule for the exp_126 public-arm board read (exp_134/135) only.")
DATASET = 'casmi26-union-reranker-public-v1'
ATTACH_135 = ['casmi26-code', DATASET] + BASELINE_ATTACH
PREDICTED = 0.470

CFG_134 = dict(exp_id='exp_134', runs_on='colab', **COMMON, external_assets=['public_baseline', 'coconut'],
               public_arm=LABEL, public_arm_waiver=WAIVER, union_run='ckpts/exp_089/v1/20261115-2121',
               reranker_run='ckpts/exp_126/v1/20261120-0547', baseline_evidence='workflow/exp088_baseline_audit_evidence.zip',
               candidate_ppm=10.0, publish=True, package_dataset=DATASET, predicted_lb=PREDICTED)
CFG_135 = dict(exp_id='exp_135', runs_on='kaggle', **COMMON, external_assets=['public_baseline', 'coconut'],
               public_arm=LABEL, public_arm_waiver=WAIVER, package_dataset=DATASET, model='refit', tau=None,
               predicted_lb=PREDICTED, maximum_seconds=28800, reserve_seconds=1800, baseline_mode='reproduce',
               force_full_visible=True, coverage_tolerance=0.15, min_reranked_fraction=0.9, min_changed_ratio=0.5,
               max_leader_ratio=3.0, max_leader_floor=0.3)

BANNER = f'> **{LABEL}.** The reranker reads the 0.481 pipeline\'s rank and its ten neural_/outsider_ prediction columns, which come from competitor checkpoints. J waived the no-competitor-weights rule for this board read only (2026-11-20); nothing here feeds another submission without a new waiver. The notebook refuses to run without `public_arm` and `public_arm_waiver` in CONFIG.\n'

HEADER_134 = f'''# exp_134 — PUBLIC ARM: package the exp_126 reranker for one board read
{BANNER}
- **exp_id:** exp_134 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** The feature rebuild the Kaggle notebook will run (baseline 25 ∪ the pool's 10 ppm window, mass error, the baseline's neural exports, exp_126's within-molecule features) reproduces exp_089's stored features and exp_126's report scores exactly, so exp_135 measures the model exp_126 evaluated and not a different feature pipeline.
- **Idea link:** exp_126 public arm (report 0.8008 vs 0.7571, +0.0437 [0.0131, 0.0758] on exposed C2); the plan's part 3
- **Inputs / Upstream:** the exp_089 union run `ckpts/exp_089/v1/20261115-2121` (`queries.parquet`, `features.parquet`, `baseline.csv`, `inputs.json`), its benchmark's 074 pool and cache contract (paths read from the run), the exp_088 evidence it merged (`workflow/exp088_baseline_audit_evidence.zip`, already unpacked), and the exp_126 run `ckpts/exp_126/v1/20261120-0547` (`exp126_public_model/`, `exp126_public_report_scores.parquet`, `config.json`, `exp126_metrics.json`).
- **Outputs:** `ckpts/exp_134/v1/<stamp>/`: `exp134_publication.json`, `exp134_metrics.json`, `exp134_results.md`; `package/` published as the private Kaggle Dataset `{DATASET}`: `exp134_reranker_manifest.json` (label, waiver, columns, rounds, tau, pool rows, spectrum encoding, training coverage and changed shares), `exp134_public_refit_seed0..4.txt`, `exp134_public_evaluated_seed0..4.txt` and `exp134_pool.parquet`. Fixed-name exceptions (rules.md §1c): `dataset-metadata.json` and `publication.json`, which `sprint_io.publish` writes for the Kaggle API.
- **Runs on:** colab
- **Attach on Kaggle:** none
- **Runtime plan:** Colab CPU High-RAM, internet ON for the upload. The union rebuild keys 67,048 rows with RDKit (exp_089's own union step, about 5–15 min); the neural merge keys every exported row (about 5–15 min); the refit (5 seeds × 100 rounds on 512 molecules) takes seconds; the upload carries the 704,174-row pool. About 15–40 min in all, unmeasured. No GPU. Good/Better/Best identical.
- **Dataset eligibility:** competition data, the registered COCONUT pool and the public baseline's rank and neural/outsider columns (competitor-model predictions) under J's 2026-11-20 waiver, for this board read only. No competitor weight file is packaged: the Dataset holds our LightGBM bags trained on those predictions, the pool and the manifest. Private.
- **Prediction:** both reproductions pass exactly; report MRR 0.8008; on report the reranker changes nearly every list below slot 1 and about 10–15% of leaders.
- **Declared read:** PUBLIC_ARM_PACKAGED only if the rebuilt features equal exp_089's on every row and model column and the saved model reproduces exp_126's report scores; any mismatch stops the notebook before anything is published.
- **Verdict:** _(fill after execution)_

## Why two bags
`evaluated` is exp_126's model exactly as scored (fit on the 256 train-role molecules). `refit` is the same columns, rounds (100), seeds and hyperparameters fit on all 512 molecules, which is what exp_135 uses by default (`model` in its CONFIG). Its in-sample changed shares are printed but are not a score. The leader rule stays exp_126's calibrated tau 0.5: the reranker takes slot 1 only where its best candidate beats the baseline leader by more than 0.5 per-molecule z.

## Run instructions
Run after the PR with `casmi.reranker_submission` merges and `casmi26-code` republishes. Colab CPU High-RAM, Run All. Cell 03 prints the two reproductions, the expected changed shares and the publication request. Wait for Kaggle to finish processing `{DATASET}`, then run exp_135.

Credits: J's exp_076/088/089/126 work; supplied Gold Apex lineage as in docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md.
'''

HEADER_135 = f'''# exp_135 — PUBLIC ARM: the exp_126 reranker on the 0.481 baseline (Kaggle board read)
{BANNER}
- **exp_id:** exp_135 · **revision:** v1 · **Date:** {DATE} · **Author:** J
- **Hypothesis:** exp_126's public-arm reranker (refit on all 512 molecules, leader rule tau 0.5), applied to the union of the reproduced 0.481 lists and the pool's 10 ppm window, raises hidden MRR@25 above 0.481. Its +0.0437 was measured on exposed C2 identities, so this board read is the test of whether that gain is real.
- **Idea link:** exp_126; exp_114 (exposed evidence misled: +0.196 exposed became −0.105 on the board)
- **Inputs / Upstream:** the SAME baseline attachments and versions as the scored exp_113 v3 run; the processed exp_134 Dataset `{DATASET}`; `casmi26-code`.
- **Outputs:** `submission.csv` (Kaggle's required name), `exp135_baseline_submission.csv`, `exp135_rerank_execution.parquet` (status, union size, changes per molecule), `exp135_reranked_top25.parquet`, `exp135_rerank_report.json`, `exp135_submission_manifest.json`, `exp135_metrics.json`, `exp135_results.md`; `exp135_baseline_stage/` holds the supplied pipeline's own file names.
- **Runs on:** kaggle
- **Attach on Kaggle:** {', '.join(ATTACH_135)}
- **Runtime plan:** Kaggle GPU T4 x2, internet OFF. Baseline about 2.7 h (157–162 min in exp_113 v2/v3). Then on CPU: the union (RDKit keys for about 50k rows), the neural merge (RDKit keys for every exported row) and LightGBM scoring, about 10–40 min together, unmeasured. Total about 3–3.5 h of the 9 h limit; `maximum_seconds` (8 h) less `reserve_seconds` (30 min) is checked after the baseline. Good/Better/Best identical.
- **Dataset eligibility:** the exp_113 v3 baseline inputs under J's recorded v9 working assumption, registered COCONUT, and the exp_134 Dataset (our LightGBM bags trained on competitor-model predictions) under J's 2026-11-20 waiver, this board read only. No new asset, no NIST.
- **Predicted LB:** {PREDICTED} (range about 0.44–0.50). If the report gain transferred to the classes the union can reach (C1 and C2, about two thirds of the hidden set) it would be about +0.029. But the gain most likely comes from trusting the baseline's neural columns more than the baseline does, and those columns look memorised on the training identities (the public arm's density slope is −0.0008 against −0.0497 for features that are not), so on hidden molecules the reranker over-trusts weaker evidence. exp_114 is the precedent. I centre the prediction slightly below 0.481. Hidden C1/C2/C3 and overall CV are unavailable.
- **Declared read:** LB at least 0.486 (+0.005): the exposed gain transfers, and a clean version (our own features in place of the public columns) is worth building. Within 0.477–0.485: no measurable effect. 0.476 or below: exposed-cohort reranker gains do not transfer and the public arm is closed.
- **Verdict:** _(fill after execution)_

## What this run does
The supplied pipeline reproduces the 0.481 lists and its own neural exports. Then per test molecule: the neutral mass is the median over its test spectra, encoded exactly as the 074 cache encoded training spectra; the union is the baseline's list plus every pool structure within 10 ppm, keyed by InChIKey14; the features are exp_126's 17 (mass error and its timsTOF-corrected form, mass source, window size, formula multiplicity, baseline rank and reciprocal rank, the ten neural/outsider columns); the bag scores them; the leader rule keeps the baseline leader unless beaten by more than tau; the top 25 are written. A molecule without a neutral mass or a parseable baseline list keeps its baseline list.

CONFIG: `model` is `refit` (default) or `evaluated` (exp_126's model as scored); `tau` None uses exp_126's 0.5, `'inf'` keeps every leader.

## Before submission.csv is written
Cell 03 prints, in one block, the PUBLIC ARM label, how many lists and leaders changed next to exp_126's report shares, the fallbacks, the neural coverage of baseline candidates on training against the hidden set, and the runtime of every phase. **The run raises and writes no submission.csv** if a model column was not exported, if neural coverage fell by more than `coverage_tolerance` (15 points), if fewer than `min_reranked_fraction` (90%) of molecules were reranked, if fewer lists changed than half of exp_126's share, or if more leaders changed than `max_leader_ratio` × exp_126's share (at least `max_leader_floor`, 30%), which would mean misaligned features. This holds in Kaggle's hidden rerun too, so a returned score is a read of the reranker, never the baseline under another name.

## Run instructions
Internet OFF, GPU T4 x2, attach the listed inputs (the exp_113 v3 versions plus the processed exp_134 Dataset), Run All / Save Version. Read the block above before submitting; submit `submission.csv` only after a successful Save Version, and record the score in scored_notebooks.md as the PUBLIC ARM board read.

Credits: all original baseline notices and docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md are preserved. The reranker, its features and this wiring are J's work; the neural/outsider columns are the supplied pipeline's.
'''

KAGGLE_SETUP = '''from pathlib import Path
import subprocess, zipfile, json
INPUT = Path(paths.WORK).parent / 'input'
for archive_path in INPUT.rglob('wheels.zip'):
    WHEEL_TARGET = Path(paths.SCRATCH) / 'exp135_wheels'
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
from casmi import sprint_io as sio, reranker_submission as rs
assert rs.REVISION == 1, 'Attach the casmi26-code version with reranker_submission'
rs.require_waiver(CONFIG)
def attached(slug):
    roots = [p for p in INPUT.rglob(slug) if p.is_dir()]
    assert len(roots) == 1, f'Attach exactly one processed {slug} Dataset'
    return roots[0]
PACKAGE = rs.unpack(attached(CONFIG['package_dataset']), Path(paths.WORK) / 'exp135_package_bootstrap')
MANIFEST = rs.validate_package(PACKAGE)
import lightgbm
assert lightgbm.__version__ == MANIFEST['lightgbm'], f"exp_134 fit with LightGBM {MANIFEST['lightgbm']}, this session has {lightgbm.__version__}"
assert torch.cuda.device_count() >= 2, 'Select GPU T4 x2'
OUT = sio.start(CONFIG, paths, CASMI_CODE_INFO)
print(rs.LABEL)
print('[cell 02 done]', sys.version, torch.__version__, rdBase.rdkitVersion, 'LightGBM', lightgbm.__version__, '| package:', PACKAGE,
      '| model:', CONFIG['model'], '| tau:', CONFIG['tau'] if CONFIG['tau'] is not None else MANIFEST['tau'],
      '| expected changes:', MANIFEST['expected'], '| predicted LB:', CONFIG['predicted_lb'], '| output:', OUT)
'''


def main():
    tree = ast.parse((ROOT / 'tools/build_reproduction_workflow.py').read_text(encoding='utf-8'))
    guard = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'GUARD' for t in n.targets))
    pins = ['rdkit==2026.03.3', 'tqdm==4.67.1', 'lightgbm==4.6.0']
    build('exp_134_public-reranker-package.ipynb', HEADER_134, CFG_134, colab_setup(guard, pins, 'reranker_submission'),
          "# [cell 03] PUBLIC ARM: rebuild exp_089's features, reproduce exp_126's report scores, refit on all 512, package and publish\n"
          "reranker_submission.require_waiver(CONFIG)\nprint(reranker_submission.LABEL)\n"
          "METRICS = reranker_submission.package(CONFIG, paths, OUT, CASMI_CODE_INFO)\n"
          "print('[cell 03 done]', METRICS['verdict'], '| report:', METRICS['report'], '| expected changes:', METRICS['expected'],\n"
          "      '| publication:', METRICS['publication'])\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['elapsed_seconds'] = time.monotonic() - STARTED\n"
          "reranker_submission.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
          f"print('Download this executed notebook. When Kaggle finishes processing {DATASET}, run exp_135.')\n")
    build('exp_135_public-reranker-submission.ipynb', HEADER_135, CFG_135, '# [cell 02] Setup and runtime contract\n' + guard + KAGGLE_SETUP,
          "# [cell 03] PUBLIC ARM workflow: reproduce the baseline, rerank each union (prints changes and budget; raises if broken)\n"
          "METRICS = rs.infer(CONFIG, paths, OUT, PACKAGE)\n"
          "print('[cell 03 done]', METRICS['verdict'], json.dumps(METRICS['rerank'], indent=2, default=str))\n",
          "# [cell 04] LOG & PERSIST\nMETRICS['total_elapsed_seconds'] = time.monotonic() - STARTED\n"
          "rs.finish(OUT, CONFIG, METRICS, CASMI_CODE_INFO)\n"
          "print('[cell 04 done] elapsed minutes:', round(METRICS['total_elapsed_seconds'] / 60, 1), '| verdict:', METRICS['verdict'])\n"
          "print(rs.LABEL)\n"
          "print('Download this executed notebook; submit submission.csv only after a successful Save Version.')\n",
          attach=ATTACH_135)


if __name__ == '__main__':
    main()
