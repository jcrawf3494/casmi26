"""Local authoring utility. The generated notebook is the execution entry point."""
import copy
import json
from pathlib import Path
from pprint import pformat
from casmi import stamp

ROOT = Path(__file__).parent
CONFIG = dict(
    exp_id='exp_046', slug='wildcard-molecular-sudoku', revision='v2-recovery', runs_on='colab',
    seed=42, tier='Best', deterministic=True, float32_matmul_precision='highest',
    external_data=True, external_assets=['coconut'], target_mrr=.7,
    parent_relative='exp_046/v1/3ba983f5e4cfe47c2996', expected_seeds=[42,1337],
    dependency_pins=['rdkit==2026.03.3','pyarrow==21.0.0','tqdm==4.67.1'],
    slots=25, candidate_ppm=10., candidate_batch=256, minimum_candidate_batch=32,
    query_cache_size=8, precision='auto_bf16', fp32_parity_atol=.001,
    precision_probe_queries=4, precision_probe_candidates=128, probe_min_candidates=25,
    bf16_top1_agreement=1., bf16_top25_overlap=.98, bf16_score_atol=.05,
    metadata_backend='auto', cudf_probe_rows=100000, cudf_speed_ratio=.9,
    copy_block_bytes=8*1024**2, screen_per_view=128, library_candidates=16,
    wide_mass_da=200., wide_seeds=4, own_seeds=4, neighbor_seeds=4,
    seed_library_threshold=.7, seed_library_count=2, proposal_workers=2,
    edit_seconds=.4, edit_attempts=1500, edit_products=24,
    switch_attempts=600, switch_products=16, parent_seconds=2.,
    bridge_mass_paths=3, bridge_per_mass=2, bridge_intermediates=4,
    bridge_parents_per_source=1, products_per_source_route=32,
    fallback_scan=10000, score_std_floor=.05,
    scorer_variants=['0','1','ensemble'], fusion_variants=['ranker','production'],
    generation_variants=['direct','bridge'], network_weight_grid=[0.,.5],
    generated_offset_grid=[0.,-1.,-2.], max_generation_regret=.005,
    min_generated_calibration_hits=3, min_policy_queries=12,
    fusion_tau=.7, fusion_lead_a=3, fusion_lead_ranker=3,
    message_rounds=8, message_cap=.75, message_damping=.5,
    bootstrap_draws=2000, archive_timeout_s=30, tqdm_miniters=10,
    scenario_shares={'UNVERIFIED_16_45_39':{'C1':.16,'C2':.45,'C3':.39},
                     'sensitivity_20_40_40':{'C1':.2,'C2':.4,'C3':.4},
                     'sensitivity_10_35_55':{'C1':.1,'C2':.35,'C3':.55}})

HEADER = '''# exp_046 v2 — Wildcard Molecular Sudoku: recover the completed run

- **Hypothesis:** incorrect inference and forced generation hid some value in the existing scorer. Separating real candidates from padding, testing both saved seeds, and admitting two-edit mass bridges may recover useful performance without retraining. The decision is whether these weights merit deployment or a targeted training redesign.
- **Date:** 2026-10-26 · **Author:** J · **Idea:** local idea_107 (Molecular Sudoku), recovery of exp_046.
- **Runs on:** Colab only, **A100 + High-RAM recommended**. Run all cells in order in a fresh runtime. This is an evaluation notebook, not a Kaggle submission notebook.
- **Inputs:** completed exp_046 v1 run and its `casmi26-wildcard-sudoku` export; the unchanged competition training parquet; exp_004 key parquet, metadata and folds; the same registered COCONUT pool. No new model or dataset is needed. Source is embedded in generated cell 00.
- **Outputs:** separate `ckpts/exp_046/v2-recovery/<digest>/` query checkpoints, calibration selection, paired NP tables, generation diagnostics and results; executed-notebook archive. Parent weights, vectors and v1 records are read only.
- **Eligibility:** competition data/derivatives; registered COCONUT CC0 / CC BY 4.0; own exp_046 weights; RDKit BSD-3 and PyTorch BSD-3. Optional cuDF is Apache-2.0, verified from its repository license. No NIST, third-party checkpoint, new external database, hidden labels or external inference service.
- **Runtime estimates, provisional:** A100 ~2–6 h; L4 ~3–9 h; T4 ~5–14 h, all High-RAM. CPU-only is unsuitable for the full run. Drive reads, library construction and RDKit chemistry may dominate; these estimates are not measured A100 timings. The previous 147.7-minute notebook was a resumed evaluation session, not total training time.
- **Good:** T4, `candidate_batch=64`, `precision='fp32'`, same full data; slow. **Better:** L4, batch 128, automatic BF16 check. **Best/default:** A100, batch 256, automatic BF16 check, two CPU chemistry workers. Tier is a recorded label; make these CONFIG changes explicitly. No profile silently reduces molecules or candidates. GPU OOM reduces batch size only.
- **Verdict:** _(fill after execution; this version has not run on competition data)_

## Changelog
- **v2 (2026-10-26):** inference-only recovery; tail-only padding; generation-off calibration control; per-seed comparison; library-aware seed reservations; bounded two-edit bridges; checked C1 references; A100 batching/query reuse/GPU index; query-level resume; tolerant notebook archiving.
- **v1 (2026-10-25):** original two-seed training and molecular-network experiment. Its completed record is retained separately.

## What this can and cannot do for 0.7

The goal remains **MRR@25 ≥0.7**, but the completed run did not demonstrate a route there. Its full NP proxy MRRs were C1 **0.23844**, C2 **0.20755**, C3 **0.000537**. Database-only C1/C2 were better: **0.25190 / 0.22133**. Generation reached 17/240 deleted structures but almost never placed an answer early. COCONUT reach was 236/240; reaching a structure and ranking it correctly are separate problems.

This recovery is a relatively cheap decision before spending another training session. It is **not** a promise that inference fixes can turn ~0.2 proxy ranking into 0.7. Under the unverified 16/45/39 share example, `0.16*.95 + 0.45*.92 + 0.39*.36 = .7064`; those are demanding component MRRs. The notebook prints current proposal-oracle arithmetic and the C3 MRR required under multiple assumed shares. These are stress tests, not forecasts of a hidden score. Low measured proposal reach would rule out this bounded search on these proxy molecules even with a perfect scorer; it does not rule out other generators.
'''

WHY = '''## Corrections and controls

1. **Padding comes last.** v1 added up to 2,500 nearby structures into sparse mass windows before scoring. Off-mass fillers could take early ranks and seed chemistry. Here only valid, mass-compatible candidates are scored or used as own-query seeds. Off-mass database relatives are allowed only in the explicitly labelled wide-relative generation branch. Final padding never changes normalization, network messages or parent selection.
2. **Real off switch.** Calibration can select database-only inference. Generation must produce at least three C3 top-25 calibration hits and stay within 0.005 MRR of its matching C1/C2 database controls. This small calibration set still permits selection noise; the guard is not a statistical guarantee.
3. **Both saved seeds, plus their mean.** Evaluate the packaged best checkpoint for seeds 42 and 1337. Screening unions each seed's top 128 with the ensemble's top 128, so the comparison shares a broader candidate universe. No weights are updated. This does not repair v1's checkpoint-selection bias: checkpoints were selected using a small, mass-sorted calibration slate. A future training run needs validation through the actual inference path.
4. **Library fusion and seed protection.** Compare ranker-only with the project's production-style library/ranker ordering. Reserve up to two confident library parents before scorer parents. This fusion style is a control, not a claim to reproduce exp_028's different trained ranker or its leaderboard score.
5. **Two-edit bridges.** v1 required target mass after every edit. The new bounded branch allows an off-target intermediate when two permitted mass deltas add to the observed target difference. Final products still pass sanitization, canonical identity and target-mass checks. Direct and bridge quotas are reserved separately within own, wide and neighbour sources; early wide proposals cannot exhaust every source's allocation.
6. **Honest C1 references.** Split distinct peak arrays, remove exact query duplicates from all references, apply quality filters, then retain only queries whose structure still has a reference. Report exclusions explicitly. C2 keeps permitted external structures while withholding their labelled spectra. Deleted-C3 removes all target identities from database/seed access; proposals may rediscover them through chemistry.
7. **Paired legacy audit.** Replay the recorded v1 policy and filter off-mass candidates within its saved universe. This isolates a narrow padding effect; it cannot undo contaminated seed choices or reconstruct missing candidates. Missing saved preparation files skip this diagnostic only. Broader v2-versus-v1 differences also include candidate screening, fusion and search changes, so do not attribute all change to one fix.

The NP report has already been inspected and used to design this revision. It is **iterative development**, not a new untouched holdout. Policy selection still uses the original 96 non-NP calibration identities only. The final 240-molecule NP report and all ablations are descriptive; do not choose another policy from this report and call it independently validated. Artificial deletion is easier than verified novelty in PubChem/COCONUT.

## A100 and the NVIDIA examples

The main computation is PyTorch, so the useful acceleration is to cache each query's encoded peaks, keep both pool-embedding matrices on the GPU, batch candidate graphs, and use inference mode. The stored pool vectors occupy roughly 1.08 GB in float32 for both seeds; the full train frame requires High-RAM. Screening stays FP32. Default matrix precision is `highest` to avoid silently changing FP32 comparisons.

BF16 autocast is enabled for reranking only if a tiny, label-free check on four calibration inputs preserves every sampled top-1, ≥98% mean top-25 membership, and the configured score tolerance. It also checks optimized FP32 against the original scorer. Failure to meet BF16 tolerances selects FP32; a mismatch in the FP32 implementation stops evaluation. This is a numerical guard, not an exhaustive performance test. No TF32/compile setup is imposed just because the GPU is an A100.

Optional **cuDF** accelerates only the scalar SMILES→canonical-key metadata join if it is already installed and an end-to-end probe, including transfers, is faster with identical results. Otherwise pandas is used. Nested spectra and RDKit graph edits stay on CPU. Two spawned CPU workers can handle independent parent proposals while the GPU handles scoring. **cuML is not used:** this notebook has no sklearn estimator for cuML to accelerate. Installing an entire RAPIDS environment or globally replacing pandas would add compatibility risk without a demonstrated benefit here.

References: [NVIDIA cuDF](https://developer.nvidia.com/topics/ai/data-science/cuda-x-data-science-libraries/cudf), [NVIDIA cuML](https://developer.nvidia.com/topics/ai/data-science/cuda-x-data-science-libraries/cuml), [cuDF pandas Colab demo](https://colab.research.google.com/github/rapidsai-community/showcase/blob/main/getting_started_tutorials/cudf_pandas_colab_demo.ipynb), [cuML sklearn Colab demo](https://colab.research.google.com/github/rapidsai-community/showcase/blob/main/getting_started_tutorials/cuml_sklearn_colab_demo.ipynb), [cuDF FAQ](https://docs.nvidia.com/cudf/latest/cudf_pandas/faq/), [cuDF Apache-2.0 license](https://github.com/rapidsai/cudf/blob/main/LICENSE), [PyTorch AMP](https://docs.pytorch.org/docs/2.11/amp.html). No tutorial datasets or model assets are downloaded.
'''

INPUTS = '''## Files needed and how to run

Use the same Google Drive account as the completed exp_046 run. Under `MyDrive/casmi26/` the notebook expects:

```
data/competition/train.parquet
ckpts/exp_004/canonical_keys.parquet
ckpts/exp_004/canonical_keys.meta.json
ckpts/exp_004/fold_assignments.parquet
candidates/casmi26-coconut-pool/coconut_pool.parquet
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/
  run_identity.json
  split_manifest.json
  casmi26-wildcard-sudoku/
    wildcard_meta.json
    wildcard_pool.parquet
    wildcard_pool_fps.npy
    weights_42.pt
    weights_1337.pt
    vectors_42.npy
    vectors_1337.npy
    graphs/atoms.bin
    graphs/edges.bin
    graphs/offsets.npz
    graphs/meta.json
  calibration/C1_prepared.json ... C3_prepared.json  (optional legacy audit)
  np_report/C1_prepared.json ... C3_prepared.json    (optional legacy audit)
```

The packaged weights are the existing best checkpoints, not the optimizer/resume files. No exp_027 weights or new Kaggle datasets are needed. Keep the full parent directory in place. If its location differs, change `parent_relative`; do not rename a content-addressed digest folder or bypass input checks. Missing weights stop with a clear error instead of starting training.

Select **A100 + High-RAM**, open this notebook and **Run all**. Colab internet is used only for pinned ordinary Python dependencies, not for downloading structures or model assets. The installed CUDA PyTorch build is retained. The future competition submission must remain Kaggle-offline, attached-assets only, and within its runtime budget; this evaluation run does not prove that budget.

**Resume:** rerun this same notebook and CONFIG on the same runtime/software versions. Input hashing and reference construction repeat, but completed per-query database and generation JSONs are reused from Drive. An interrupted query repeats. Changing source, CONFIG, effective precision or software version creates a separate result directory; it does not blend incompatible results. Wall-time-limited chemistry can produce slightly different censored proposal sets on different hardware; saved query proposals are the reproducibility record. Parent time limits are checked between edit calls, so one call can overshoot the nominal limit.

The original graph-parser null check is included in the stamped source. Five previously rejected cached graphs remain rejected; existing embeddings are not silently rebuilt. The parent artifact's v1 stamp does not encode the runtime hotfix, so provenance explicitly acknowledges that limitation.
'''

SETUP = '''# [cell 02] SETUP — guarded Colab runtime, pinned chemistry, existing CUDA PyTorch
import sys, time, subprocess
T_START = time.time()
# Runtime guard from docs/ENV.md: only the platform-specific markers decide.
ON_COLAB = os.path.exists('/var/colab/hostname')
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f'Runtime: {RUNTIME}; Colab marker={ON_COLAB}; Kaggle marker={ON_KAGGLE}')
assert RUNTIME == CONFIG['runs_on'], 'Open this recovery notebook in Colab.'
from google.colab import drive
drive.mount('/content/drive')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependency_pins']], check=True)
import casmi, rdkit, pandas as pd
from tqdm.auto import tqdm
from casmi import paths, external_pool as xp
from casmi import wildcard_accel as wa, wildcard_recovery as wr
assert paths.ENV == CONFIG['runs_on']
assert casmi.__file__.startswith(_casmi_root)
assert rdkit.__version__ == '2026.03.3'
assert torch.cuda.is_available(), 'Full recovery requires a CUDA GPU; select A100 + High-RAM.'
DEV = 'cuda'
HARDWARE = dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                gpu_gb=torch.cuda.get_device_properties(0).total_memory/1024**3,
                cpu_count=os.cpu_count())
CONFIG['runtime_versions'] = dict(python=sys.version.split()[0], torch=torch.__version__,
                                  rdkit=rdkit.__version__, pandas=pd.__version__, numpy=np.__version__)
POLICY_CHECK = xp.check_external_policy(CONFIG)
PROGRESS = lambda it, **kw: tqdm(it, miniters=CONFIG['tqdm_miniters'], **kw)
print('[cell 02 done]', HARDWARE, CONFIG['runtime_versions'], POLICY_CHECK, 'source', CASMI_STAMP)
'''

SECTIONS = [
('markdown', WHY), ('markdown', INPUTS),
('code', '''# [cell 03] AUTHENTICATE / STAGE — hash parent assets, copy to VM SSD
PARENT = wr.parent_run(paths, CONFIG)
PARENT = wr.stage_inputs(PARENT, paths, CONFIG, PROGRESS)
print('[cell 03 done] parent', PARENT['parent'], 'staged', PARENT['stage'])
print('Parent provenance: v1 runtime graph-parser hotfix was not encoded in its original source stamp.')
'''),
('code', '''# [cell 04] LOAD — frozen split, existing selected weights, aligned graph/vector cache
FRAME, METADATA_BACKEND = wr.load_frame(paths, PARENT, CONFIG)
MODELS, POOL, STORE, VECTORS = wr.load_models(PARENT, CONFIG, DEV)
MODEL_CONFIG = PARENT['meta']['config']
SCORER = wa.FrozenScorer(MODELS, MODEL_CONFIG, CONFIG, DEV)
print('[cell 04 done]', len(FRAME), 'spectra;', len(POOL.keys), 'pool rows;', int(STORE.valid.sum()), 'valid graphs')
print('Frozen populations:', {k:len(PARENT['manifest'][k]) for k in ['train_keys','calibration_keys','report_keys']})
print('Metadata backend:', METADATA_BACKEND, 'weights loaded:', CONFIG['expected_seeds'])
'''),
('code', '''# [cell 05] GPU PRECISION — tiny label-free parity check, then durable recovery identity
PROBES = wr.probe_inputs(FRAME, PARENT, POOL, STORE, CONFIG)
PRECISION = wa.precision_probe(SCORER, PROBES, CONFIG)
OUT = wr.open_output(paths, PARENT, CONFIG, CASMI_STAMP, METADATA_BACKEND, PRECISION)
INDEX = wa.DeviceIndex(POOL, VECTORS, STORE.valid, DEV, CONFIG)
ENGINE = wr.RecoveryEngine(SCORER, INDEX, POOL, STORE, MODEL_CONFIG, CONFIG)
print('[cell 05 done]', PRECISION, 'pool index GiB', round(INDEX.bytes/1024**3,2), 'output', OUT)
'''),
('code', '''# [cell 06] CALIBRATION — same frozen non-NP identities; per-query resume
CALIBRATION = wr.prepare_cohort(ENGINE, FRAME, PARENT['manifest']['calibration_keys'],
                               PARENT, OUT, 'calibration', PROGRESS)
SELECTED_POLICY, CALIBRATION_GRID = wr.calibrate(CALIBRATION, CONFIG, OUT, PROGRESS)
LEGACY_CAL = wr.legacy_audit(PARENT, FRAME, PARENT['manifest']['calibration_keys'],
                            CONFIG, OUT, 'calibration', PROGRESS)
print('[cell 06 done] selected policy:', SELECTED_POLICY)
print('Selected calibration metrics:', CALIBRATION_GRID['selected']['metrics'])
print('Generation off is a valid outcome. Policy is now frozen before NP reporting.')
'''),
('markdown', '''## Read the report as a diagnosis

The next cell reports all predeclared arms with the frozen calibration policy. C1/C2 cost and C3 benefit must be examined together. An improved mean with C3 near zero is not evidence of a route to 0.7. The final summary keeps the hidden score empty.

If database ranking improves but generation remains weak, keep the retrieval gain and redesign proposals. If generated reach improves but MRR does not, train the scorer on the actual difficult decoys and select checkpoints through the complete inference path. If same-formula and bridge proposals remain unrankable, revisit architecture/peak–graph supervision instead of simply doubling steps. If the two seeds disagree badly, first investigate calibration and candidate-slate selection; more ensembling can hide the underlying failure.

Existing `exp_047` v1 uses the old inference logic. **Do not use it to deploy this recovery:** a matching offline companion should be built only after these results justify it. This notebook does not upload assets or create a submission.
'''),
('code', '''# [cell 07] NP DEVELOPMENT REPORT — fixed policy, paired ablations, proposal bounds
NP_CASES = wr.prepare_cohort(ENGINE, FRAME, PARENT['manifest']['report_keys'],
                            PARENT, OUT, 'np_report', PROGRESS)
LEGACY_NP = wr.legacy_audit(PARENT, FRAME, PARENT['manifest']['report_keys'],
                           CONFIG, OUT, 'np_report', PROGRESS)
METRICS = wr.report(NP_CASES, SELECTED_POLICY, CONFIG, OUT, LEGACY_NP)
ENGINE.close()
print('[cell 07 done]', METRICS['verdict'])
print(pd.DataFrame({arm:{proxy:values[proxy]['mrr'] for proxy in ['C1','C2','C3']}
                    for arm,values in METRICS['arms'].items()}).T)
print('Paired selected-minus-database:', METRICS['paired']['database_control'])
print('Scenario arithmetic (NOT leaderboard predictions):', METRICS['scenario_arithmetic'])
'''),
('code', '''# [cell 08] LOG / ARCHIVE — save review record; bounded best-effort notebook capture
FINAL_RECORD = wr.finish(METRICS, CONFIG, PARENT, OUT, paths, CASMI_STAMP, T_START, HARDWARE, SCORER)
print('[cell 08 done] Download this executed notebook WITH OUTPUTS, even if automatic capture succeeded.')
print('At review: update experiments.csv, ideas and project state from these actual results. No Git operations here.')
''')]


def cell(text, kind):
    result = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == 'code':result.update(execution_count=None, outputs=[])
    return result


def main():
    nb = copy.deepcopy(json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8')))
    config = '# [cell 01] CONFIG — all recovery choices; parent model configuration is immutable\nCONFIG = '+pformat(CONFIG,sort_dicts=False,width=110)
    config += '''
import os, random, numpy as np, torch
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
random.seed(CONFIG['seed']); np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed']); torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(CONFIG['deterministic'])
torch.set_float32_matmul_precision(CONFIG['float32_matmul_precision'])
print('[cell 01 done]', CONFIG)
'''
    nb['cells']=[cell(HEADER,'markdown'),cell(config,'code'),cell(SETUP,'code')]+[cell(text,kind) for kind,text in SECTIONS]
    for i,c in enumerate(nb['cells']):c['id']=f'exp046-recovery-{i}'
    target=ROOT/'notebooks/exp_046_wildcard-molecular-sudoku_v2.ipynb'
    target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    stamp.stamp_notebook(target)
    (ROOT/'configs/exp_046_v2.yaml').write_text(json.dumps(CONFIG,indent=2)+'\n',encoding='utf-8')
    print('Built:',target)


if __name__ == '__main__':main()
