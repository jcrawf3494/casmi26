"""Local authoring only. The notebook is the experiment execution entry point."""
import copy
import json
from pathlib import Path
from pprint import pformat
from casmi import stamp

ROOT=Path(__file__).parent
CONFIG=json.loads((ROOT.parent/'wildcard_recovery_20261026/configs/exp_046_v2.yaml').read_text())
CONFIG.update(revision='v3-finishing',precision='fp32',metadata_backend='pandas',max_atoms=200,
    minimum_c2_gain=.02,recovery_relative='exp_046/v2-recovery/16c91d31b29ff96569c0',
    expected_recovery_source='9a79585a7477',compare_final_checkpoints=True,
    finish_library_ppm=20.,finish_library_candidates=25,library_leads=[0,1,3],
    checkpoint_views={'best_42':[1.,0.,0.,0.],'best_1337':[0.,1.,0.,0.],
        'best_ensemble':[.5,.5,0.,0.],'best_75_25':[.75,.25,0.,0.],
        'final_42':[0.,0.,1.,0.],'final_1337':[0.,0.,0.,1.],
        'final_ensemble':[0.,0.,.5,.5],'final_75_25':[0.,0.,.75,.25],
        'all_four':[.25,.25,.25,.25]},
    finishing_generation_grid=['direct','bridge'],replay_atol=1e-10,
    cached_parity_queries=4,cached_parity_candidates=32,cached_parity_atol=.001,
    finish_audit_enabled=True,finish_audit_queries=24,finish_audit_edit_products=128,
    finish_audit_source_products=128,finish_audit_seed=42,networkrequire_cal_edges=1,
    pilot_runs={'049':'','050':'','051':''})

HEADER='''# exp_046 v3 — Wildcard finishing pass: recover the points still on the board

- **Hypothesis:** independent library retrieval, confidence/list-consistent fusion and deployment-matched checkpoint selection can improve the completed recovery without training. A bounded cap audit will measure whether arbitrary pre-scoring truncation hides useful proposals; network-zero remains untested when calibration has no edges.
- **Author:** J · **Date:** 2026-10-26 · **Idea:** existing Molecular Sudoku idea_107; metric-aligned ranking/search ideas 093/095/097. This is a revision of the local wildcard, distinct from GitHub's separately numbered exp_046 fingerprint notebook.
- **Runs on:** Colab only, **A100 + High-RAM recommended**. Fresh runtime, run all. Source is embedded in generated cell 00. No model training, optimizer updates, Git operation, upload or submission occurs here.
- **Inputs:** completed v1 wildcard export/identity/split and final `seed_42/resume.pt`, `seed_1337/resume.pt`; completed v2 recovery run; unchanged competition train, exp_004 keys/metadata/folds and registered COCONUT pool. Optional completed 049–051 run folders support corrected evaluation of existing checkpoints. No new data or weights are downloaded.
- **Outputs:** separate `ckpts/exp_046/v3-finishing/<digest>/` with authenticated input hashes, exact v2 replay, independent library caches, final-checkpoint candidate scores, calibration policy, NP ablations, cap/network diagnostics, optional pilot re-evaluations and archive.
- **Eligibility:** existing competition derivatives and own trained checkpoints; registered COCONUT CC0/CC BY 4.0; RDKit BSD-3/PyTorch BSD-3. No NIST, external learned artifact or inference service. Ground-truth labels only score held-out development predictions and diagnostics; they never construct the operational frontier or library hits.
- **Runtime estimate, provisional:** A100 **45–150 min**, L4 **1.5–4 h**, T4 **2.5–7 h**, CPU-only impractical for the full final-checkpoint/cap scoring pass. Library rebuilds and Drive file reads can dominate. This estimate excludes optional 049–051 re-evaluation, which adds their model inference; v2 actually took 51.9 min on A100 80GB.
- **Good:** replay-only, `compare_final_checkpoints=False`, `finish_audit_enabled=False`, T4: ~45–150 min; explicitly does not answer final-weight or expanded-cap questions. **Better:** complete default workload on L4, `candidate_batch=128`. **Best/default:** A100, batch 256, both final checkpoints, 24-query calibration cap diagnostic and full frozen NP report. No tier silently changes data; make CONFIG edits explicitly.
- **Verdict:** _(fill after execution; all v3 gains remain unmeasured)_

## Changelog
- **v3 (2026-10-26):** separate 20-ppm library path; exact legacy replay; retained-confidence versus independent-list controls; ranker-only and library leads 0/1/3; best/final checkpoint comparisons; bounded truncation and network-identifiability diagnostics; checkpoint-only pilot re-evaluation.
- **v2 (2026-10-26):** inference recovery, gen-off control, per-seed comparison and bounded bridges. Completed, but its retained library list and routing confidence came from different universes.
- **v1 (2026-10-25):** original two-seed training. Its executed record and all original weights remain intact.

## Why the previous result was not the end of this method

V2 selected ensemble/production/direct/offset -2/network 0. NP C1/C2/deleted-C3 MRR was **0.616708 / 0.261913 / 0.002334**; its database control was **0.619089 / 0.262340 / 0**. Those are real measurements of that implementation. They did not establish the best neural ranking, because every printed seed arm inherited production fusion, and library-led ordering can push a correct neural #1 to rank 4.

The concrete inconsistency was that the library searched at 20 ppm, then its hits were clipped to the ranker's 10-ppm graph-supported pool, while the original unfiltered maximum still decided the lead. This pass separates (a) exact legacy behavior, (b) confidence recomputed from the retained list, and (c) the independent library list and its own confidence. Independent library hits are allowed to appear in final predictions without a graph representation; they are **not** inserted into neural scores, normalization or off-mass proposal seeds.

The target remains **0.7 MRR@25**. This is a bounded attempt to recover existing value, not a promised route. The old proposal oracle of 0.636875 was conditional on assumed 16/45/39 shares and that proxy universe. No arithmetic here identifies hidden class shares, predicts the board or adds the v1-to-v2 delta onto the current production score.
'''

INPUTS='''## Existing files to keep on Drive

Under `MyDrive/casmi26/` retain:

```
data/competition/train.parquet
ckpts/exp_004/{canonical_keys.parquet,canonical_keys.meta.json,fold_assignments.parquet}
candidates/casmi26-coconut-pool/coconut_pool.parquet
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/
  run_identity.json
  split_manifest.json
  seed_42/resume.pt
  seed_1337/resume.pt
  casmi26-wildcard-sudoku/
    wildcard_meta.json
    wildcard_pool.parquet
    wildcard_pool_fps.npy
    weights_42.pt
    weights_1337.pt
    vectors_42.npy
    vectors_1337.npy
    graphs/{atoms.bin,edges.bin,offsets.npz,meta.json}
ckpts/exp_046/v2-recovery/16c91d31b29ff96569c0/
  run_identity.json
  split_manifest.json
  selected_policy.json
  recovery_metrics.json
  calibration/{C1,C2,C3}/summary.json
  calibration/{C1,C2,C3}/unary/*.json
  calibration/{C1,C2,C3}/generation/*.json
  np_report/{C1,C2,C3}/summary.json
  np_report/{C1,C2,C3}/unary/*.json
  np_report/{C1,C2,C3}/generation/*.json
```

Brace notation describes files/directories; do not create literal brace names. The final checkpoints are the **existing optimizer/RNG files saved by v1 at step 30,000**, not new training and not the packaged best weights. They must share the original authenticated run/split. Missing finals stop clearly; use the explicitly reduced Good profile only if you intend to skip that comparison.

The finishing identity includes hashes of every loaded v2 state and final checkpoint. Compatible completed per-query work is reused on re-run. New source/config/inputs/software make a new output folder. All original runs are read only. Own trusted `resume.pt` files are loaded with optimizer/RNG metadata; no arbitrary downloaded pickle is accepted.

## Selection and fairness

The same neural candidate universe is retained for all checkpoints. V2's two best-checkpoint columns are reused; only final-checkpoint scores are computed. Final checkpoints **do not** receive new full-pool embeddings in this experiment. If a final wins as a reranker, later retrieval embedding is a separate decision.

The original 96 non-NP identities select checkpoint view, generation offset and fusion. Leads 0/1/3 change the library lead in the existing confidence-gated alternation; **ranker-only is a separate arm**, so lead 0 is not mislabeled as excluding library evidence. The corrected independent-library, best-ensemble, generation-off lead-3 arm supplies C1/C2 regret controls. The default calibration objective is the equal proxy mean, explicitly not the hidden class mix.

Generation off remains selectable. Direct/bridge choices reuse v2 proposals; this does not claim those proposals would be identical if newly restored library hits had been used as parents. No expanded diagnostic proposal is introduced into calibration selection or NP predictions. The report is fixed before looking at NP ablation results; the NP examples already informed development, so this is iterative development rather than a fresh holdout.

## Cap and network diagnostics

Saved source cap/censoring counts are reported. A seeded set of 24 calibration C3 queries replays direct edits with a larger product cap, then compares key-prefix and model-ranked retention on the **same observed replay pool**. It never selects query parents using truth. The source's old parent-level discarded identities were not saved, so this cannot reconstruct every lost original answer. Time-censored replay can enumerate a different universe. Bridge scheduling and exhaustive grammar reach remain outside this bounded diagnostic.

Networking gets an explicit identifiability report: edges, connected/isolated queries and compatibility certificates. Zero calibration edges are marked **UNTESTED**, not a failed model. This notebook fits no network weights on NP labels and makes no claim of resolving the molecular-family bet.

## Carry the fix into completed 049–051 without retraining

Optional CONFIG `pilot_runs` accepts original completed paths such as `exp_049/v1/<digest>`. Leave a value empty to skip that pilot. The replay loads original selected weights or cached assembly products and original saved candidate universes, authenticates the same split, applies corrected independent library fusion, and writes new evaluation outputs under this finishing run. It calls no training or proposal-generation function.

Keep training on an already running notebook if needed; re-evaluate its completed checkpoint here afterward. The original training configuration/optimizer checkpoints stay untouched. Checkpoint, source-candidate and result hashes give each pilot replay its own child namespace. A production-ranker/wildcard blend is **not** included: that needs their shared unseen fold-4 identities, rather than treating all NP examples as unseen by the production ranker.
'''

SETUP='''# [cell 02] SETUP — Colab, pinned chemistry, existing CUDA PyTorch
import sys,time,subprocess
T_START=time.time()
ON_COLAB = os.path.exists('/var/colab/hostname')
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f'Runtime: {RUNTIME}; Colab marker={ON_COLAB}; Kaggle marker={ON_KAGGLE}')
assert RUNTIME == CONFIG['runs_on'], 'Open this finishing notebook in Colab.'
from google.colab import drive
drive.mount('/content/drive')
subprocess.run([sys.executable,'-m','pip','install','-q',*CONFIG['dependency_pins']],check=True)
import casmi,rdkit,pandas as pd
from tqdm.auto import tqdm
from casmi import paths,external_pool as xp,large_gain_common as lg
from casmi import wildcard_finishing as wf,library_fusion as lf,finish_diagnostics as fd,pilot_replay as pr
assert paths.ENV == CONFIG['runs_on']
assert casmi.__file__.startswith(_casmi_root)
assert rdkit.__version__=='2026.03.3'
assert torch.cuda.is_available(), 'Select a CUDA GPU, preferably A100 + High-RAM.'
DEV='cuda'
HARDWARE=dict(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
              gpu_gb=torch.cuda.get_device_properties(0).total_memory/1024**3,cpus=os.cpu_count())
CONFIG['runtime_versions']=dict(python=sys.version.split()[0],torch=torch.__version__,
                                rdkit=rdkit.__version__,pandas=pd.__version__,numpy=np.__version__)
POLICY_CHECK=xp.check_external_policy(CONFIG)
PROGRESS=lambda it,**kw:tqdm(it,miniters=CONFIG['tqdm_miniters'],**kw)
print('[cell 02 done]',HARDWARE,POLICY_CHECK,'source',CASMI_STAMP)
'''

SECTIONS=[
('code','''# [cell 03] AUTHENTICATE — completed v1/v2 only; no training resumes
CTX=wf.open_context(paths,CONFIG,CASMI_STAMP,DEV,PROGRESS)
CALIBRATION=wf.load_cases(CTX,'calibration',PROGRESS)
CACHED_PARITY=wf.check_cached_parity(CTX,CALIBRATION,PROGRESS)
print('[cell 03 done]',CTX['out'],'final checkpoint inventory',CTX['final_checkpoints'])
'''),
('code','''# [cell 04] CALIBRATE — independent library, saved scores and final-weight reranking
CALIBRATION=lf.enrich(CTX,CALIBRATION,'calibration',PROGRESS)
CALIBRATION=wf.score_final(CTX,CALIBRATION,'calibration',PROGRESS)
SELECTED_POLICY,POLICY_GRID=wf.select(CTX,CALIBRATION,PROGRESS)
print('[cell 04 done] frozen policy:',SELECTED_POLICY)
print('Calibration metrics:',POLICY_GRID['selected']['metrics'])
'''),
('markdown','''## Policy frozen before the NP report

Do not select another checkpoint or fusion by reading the upcoming NP table. The exact legacy replay must first reproduce the recorded v2 result; otherwise stop and inspect source/input/cached-state alignment. Alternative arms are descriptive development evidence, not new independent validation.
'''),
('code','''# [cell 05] REPLAY / NP INPUTS — reproduce v2 before adding restored library evidence
NP_CASES=wf.load_cases(CTX,'report',PROGRESS)
V2_REPLAY=wf.replay_v2(CTX,NP_CASES)
NP_CASES=lf.enrich(CTX,NP_CASES,'report',PROGRESS)
NP_CASES=wf.score_final(CTX,NP_CASES,'np_report',PROGRESS)
print('[cell 05 done] exact old scores reproduced; full report inputs ready')
'''),
('code','''# [cell 06] DIAGNOSTICS — bounded calibration cap audit; networking remains untested
CAP_AUDIT=fd.audit_truncation(CTX,CALIBRATION,'calibration',PROGRESS)
NP_CAP_STATS=fd.audit_truncation(CTX,NP_CASES,'np_report',PROGRESS)
NETWORK_AUDIT=fd.network_audit(CTX,CALIBRATION,NP_CASES,SELECTED_POLICY,PROGRESS)
print('[cell 06 done]',NETWORK_AUDIT['status'],'cap diagnostic',CAP_AUDIT['status'])
'''),
('code','''# [cell 07] FIXED REPORT — checkpoint/fusion controls and paired intervals
METRICS=wf.report(CTX,NP_CASES,SELECTED_POLICY,NETWORK_AUDIT,dict(calibration=CAP_AUDIT,np_report=NP_CAP_STATS))
print('[cell 07 done]',METRICS['verdict'])
print('Scenario arithmetic, NOT a leaderboard prediction:',METRICS['scenario_arithmetic'])
'''),
('code','''# [cell 08] OPTIONAL PILOT RE-EVALUATION — completed 049–051 only, original weights read only
PILOT_REPLAY=pr.run(CTX,CALIBRATION,NP_CASES,CONFIG['pilot_runs'],PROGRESS)
METRICS['pilot_replay']=PILOT_REPLAY
print('[cell 08 done]',{k:v['status'] for k,v in PILOT_REPLAY.items()})
'''),
('code','''# [cell 09] LOG / ARCHIVE — measured results and executed record
lg.finish(CTX,METRICS,T_START,HARDWARE)
print('[cell 09 done] Download this executed notebook WITH OUTPUTS for review.')
print('Existing checkpoints remain usable. No Git operation, upload or submission occurred.')
''')]


def cell(source,kind):
    value=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':value.update(execution_count=None,outputs=[])
    return value


def main():
    template=json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    config='# [cell 01] CONFIG — all choices; source identities determine resumable outputs\nCONFIG = '+pformat(CONFIG,sort_dicts=False,width=110)
    config+='''
import os,random,numpy as np,torch
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed']);torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(CONFIG['deterministic'])
torch.set_float32_matmul_precision(CONFIG['float32_matmul_precision'])
print('[cell 01 done]',CONFIG)
'''
    nb=copy.deepcopy(template)
    nb['cells']=[cell(HEADER,'markdown'),cell(config,'code'),cell(SETUP,'code'),cell(INPUTS,'markdown')]+[cell(s,k) for k,s in SECTIONS]
    for i,c in enumerate(nb['cells']):c['id']=f'exp046-finishing-{i}'
    target=ROOT/'notebooks/exp_046_wildcard-molecular-sudoku_v3.ipynb'
    target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    stamp.stamp_notebook(target)
    (ROOT/'configs/exp_046_v3.yaml').write_text(json.dumps(CONFIG,indent=2)+'\n',encoding='utf-8')
    print('Built:',target)


if __name__=='__main__':main()
