"""Local authoring utility; every experiment runs through a generated notebook."""
import copy
import json
from pathlib import Path
from pprint import pformat
from casmi import stamp

ROOT=Path(__file__).parent
TEMPLATE=json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))


def cell(text,kind='code'):
    c=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
    if kind=='code':c.update(execution_count=None,outputs=[])
    return c


def write(name,cfg,sections):
    nb=copy.deepcopy(TEMPLATE)
    config='# [cell 01] CONFIG — all choices are recorded before the run\nCONFIG = '+pformat(cfg,sort_dicts=False,width=110)
    config+='''
import os, random, numpy as np, torch
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
random.seed(CONFIG['seed']); np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed']); torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(CONFIG['deterministic'])
torch.set_float32_matmul_precision(CONFIG['float32_matmul_precision'])
print('[cell 01 done]', CONFIG)
'''
    nb['cells']=[cell(sections[0],'markdown'),cell(config)]+[cell(s,k) for k,s in sections[1:]]
    for i,c in enumerate(nb['cells']):c['id']=cfg['exp_id']+'-wildcard-'+str(i)
    target=ROOT/'notebooks'/name
    target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    stamp.stamp_notebook(target)
    (ROOT/'configs'/(cfg['exp_id']+'.yaml')).write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    print(target)


GUARD='''# Runtime guard — rules.md §1.3a, copied verbatim from docs/ENV.md "Runtime contract". Only these two
# markers decide the platform: /kaggle/input exists on Colab too, and google.colab imports on Kaggle.
ON_COLAB = os.path.exists('/var/colab/hostname')            # file only Colab VMs have
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))  # env var only Kaggle sets
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f"  runtime: {RUNTIME} (colab marker={ON_COLAB}, kaggle marker={ON_KAGGLE})")
assert RUNTIME == CONFIG['runs_on'], (
    f"{CONFIG['exp_id']} runs on {CONFIG['runs_on']} only, but this runtime is {RUNTIME} — "
    f"open it on {CONFIG['runs_on']} (rules.md §1.3a)")
'''

CFG=dict(exp_id='exp_046',slug='wildcard-molecular-sudoku',revision='v1',runs_on='colab',
    seed=42,tier='Best',deterministic=True,float32_matmul_precision='high',target_mrr=.7,external_data=True,external_assets=['coconut'],
    pool_dataset='casmi26-ranker-b',external_dataset='casmi26-coconut-pool',np_library='enveda-np-examples',
    training_seeds=[42,1337],train_folds=[0,1,2],calibration_fold=3,
    calibration_libraries=['riken','mona','msdial','gnps'],calibration_per_library=24,
    checkpoint_calibration_queries=36,checkpoint_candidate_cap=256,
    np_training_libraries=['riken','mona','msdial','gnps','massbank','masaryk','spectraverse'],np_training_share=.8,
    dependency_pins=['rdkit==2026.03.3','pyarrow==21.0.0','tqdm==4.67.1'],
    candidate_ppm=10.,fp_bits=2048,fp_radius=2,slots=25,max_atoms=200,
    width=192,heads=6,peak_layers=3,graph_layers=4,dropout=.1,
    peaks_per_spectrum=96,spectra_train=3,spectra_eval=16,
    mass_scale=1200.,ce_scale=100.,fourier_frequencies=[.001,.01,.1,1.,10.,100.],
    adducts=['[M+H]+','[M-H]-','[M+Na]+','[M+K]+','[M+NH4]+','[M+Cl]-',
            '[M+CH2O2-H]-','[M+C2H4O2-H]-','[M-H2O+H]+','[M-H2O-H]-','[M-2H2O+H]+','[M+2H]2+'],
    batch_size=8,negatives=31,steps=30000,lr=.00015,weight_decay=.01,grad_clip=1.,
    contrastive_temperature=.1,dual_score_weight=.2,dual_loss_weight=.2,
    hard_negative_share=.6,hard_negative_pool=128,batch_retry_multiplier=6,
    virtual_start=3000,virtual_negative_share=.3,virtual_attempts=600,virtual_products=4,
    validate_every=2000,checkpoint_minutes=10,timing_steps=50,
    cache_flush_every=5000,embed_batch=256,stage_cache_to_vm=True,
    candidate_batch=64,rerank_candidates=128,generated_candidates=192,
    wide_mass_da=200.,wide_seeds=16,family_seeds=4,generation_rounds=2,
    graft_fragments=['C','O','CC','OC','C(=O)C','C(=O)O',
                     'C1OC(CO)C(O)C(O)C1O','C1OC(C(=O)O)C(O)C(O)C1O'],
    edit_attempts=4000,edit_products=64,edit_seconds=.75,
    switches=True,switch_attempts=1500,switch_products=32,
    network_spectra=2,network_peaks=48,network_min_matches=5,network_similarity=.65,
    network_degree=6,edge_mass_da=.003,fragment_tolerance=.02,
    message_rounds=8,message_cap=.75,message_damping=.5,
    network_weight_grid=[0.,.25,.75,1.5],generated_offset_grid=[0.,-.5,-1.],
    anchor_tau_grid=[.9,.97,1.01],anchor_bonus=4.,max_network_regret=.02,min_policy_queries=12,
    library_candidates=16,library_ppm=20.,library_peaks=128,library_quality_ppm=20.,
    score_std_floor=.05,timing_queries=5,invalid_mass_filler=1000,filler_multiplier=100,
    bootstrap_draws=2000,archive_timeout_s=45,
    scenario_shares={'UNVERIFIED_16_45_39':{'C1':.16,'C2':.45,'C3':.39},
                     'sensitivity_20_40_40':{'C1':.2,'C2':.4,'C3':.4},
                     'sensitivity_10_35_55':{'C1':.1,'C2':.35,'C3':.55}},
    smoke_overrides={'training_seeds':[42],'steps':40,'validate_every':40,'width':64,'heads':4,
                     'peak_layers':1,'graph_layers':2,'batch_size':2,'negatives':7,
                     'virtual_start':10,'checkpoint_calibration_queries':4,
                     'checkpoint_candidate_cap':32,'rerank_candidates':32,'generated_candidates':32,
                     'wide_seeds':2,'family_seeds':1,'generation_rounds':1,'min_policy_queries':1},
    smoke_train_keys=1200,smoke_calibration_keys=8,smoke_report_keys=8)

HEADER='''# exp_046 — WILDCARD: Molecular Sudoku — a one-week shot at 0.7

- **exp_id:** exp_046 · **Date:** 2026-10-25 · **Author:** J.
- **Hypothesis:** a precise-peak, candidate-conditioned graph scorer plus a small virtual chemistry vocabulary can solve retrieval and recover unseen NP relatives; joint inference across related queries supplies enough extra constraints to put those candidates in ranks 1–2. The design target is **MRR@25 ≥0.7 within one week**, not a promised result.
- **Idea:** local idea_107. Extends idea_096 (related test inputs), idea_093 (structure-aware scoring), idea_095 (search objective), and idea_097 (metric-aligned enumeration), as one joint system rather than another tail channel.
- **Inputs:** competition train; exp_004 canonical-key parquet, metadata and fold assignments; exp_027 path-B **pool parquet and packed fingerprints only**; exp_005 v2 COCONUT pool/metadata. Existing ranker checkpoints are **not loaded**. The NP examples are report data, not supervised training or tuning data.
- **Outputs:** content-addressed `ckpts/exp_046/v1/<digest>/`: split manifest, resumable graph cache, two trained seeds, pool vectors, calibration policy, held-out proxy tables, proposal certificates, paired ablations, stretch arithmetic and `casmi26-wildcard-sudoku/` ready for an own Kaggle Dataset. `executed_experiments/exp_046/<digest>/` retains results and the executed notebook. No upload or scored submission occurs here.
- **Eligibility:** competition training data and derivatives under the repository's captured host rulings; registered COCONUT CC0 / CC BY 4.0; RDKit BSD-3 and PyTorch BSD-3; our own code and random-init weights. No new external dataset, competitor checkpoint, third-party candidate list, NIST dataset or external API. The deployed network reads the current test **inputs** only; it never sees hidden answers or optimizes weights on test predictions.
- **Runs on:** **Colab only**, A100 + High-RAM recommended. Source is embedded in generated cell 00; Drive holds data/artifacts only.
- **Runtime plan (provisional, ±100%):** graph preparation/staging ~1–6 h on any tier; paired training+validation ~12–36 h A100, ~30–72 h L4, ~60–144 h T4, CPU several days and unsuitable. Policy/report/export ~2–10 h depending chemistry/search and I/O. Fifty-update timing probes replace these estimates; virtual-negative training can be slower than warm-up. Checkpoints every validation or ten minutes; resume the same CONFIG after interruption.
- **Good:** `tier='Good'` applies the explicit small smoke profile in CONFIG; it cannot assess 0.7. **Better:** set one training seed for a cheaper full-fidelity first pass and record the change. **Best (default):** two full seeds, 30,000 updates each, full untouched NP report. Hardware changes speed; they do not silently shrink data. Recommend the Best profile on A100 High-RAM if this is the one-week wildcard budget.
- **Verdict:** _(fill after execution; all performance is currently unmeasured)_

## The bet, stated critically before spending compute

This is **not a reliable failsafe**. It is a separate, high-variance route whose upside is large enough to justify a bounded attempt. No current project evidence establishes a path from 0.237 to 0.7 in a week. The code aims at the missing capabilities instead of assuming that small prior/fusion gains add up to that jump.

The motivating observation is exp_042: COCONUT holds 236/240 NP-example structures. That is excellent structure coverage on one small, matched library. It does **not** prove hidden class-2 reach, does not identify class shares, and does not help genuine class 3 directly. The proposed scorer therefore attacks ranking, while virtual chemistry supplies structures a database cannot return.

The wildcard's extra bet is **relatives**. Some unknowns may be methylated, oxidized, acylated, glycosylated or rearranged relatives of database compounds, or of another query. A confidently identified member could make a previously impossible neighbour a constrained edit problem. Similar fragmentation motivates molecular networks in the literature; it does not prove that CASMI's hidden molecules form usable families. That hidden-family assumption is unverified and could simply be false.

The name “Sudoku” refers to jointly checking proposed structural relationships. There is **no all-different constraint** across molecules, no assumption of a shared organism, and no rule that every node must join a family. Isolated nodes keep their own scorer and database-relative search.
'''

WHY='''## What would have to work to reach 0.7

For orientation only, use the **unverified** 16/45/39 share scenario. Then:

`0.16 × 0.95 + 0.45 × 0.92 + 0.39 × 0.36 = 0.7064`.

Those are component **MRRs**, not recall targets. They demand excellent class-2 ordering and substantial class-3 recovery near the front. With C1=.95 and C2=.92, the required C3 MRR is about .344. If every generated hit lands at rank 3, even 100% class-3 recall contributes only .333 MRR, below that requirement. A generator that merely fills the tail cannot carry this target. Here generated structures and database structures use the **same candidate scorer** and can take rank 1.

Even perfect retrieval cannot reach .7 under that particular share assumption: C1+C2 sum to .61. The assumption could be wrong; it is a design stress test, not a measured ceiling on the competition. The final cell prints several share scenarios, the MRR required of C3, and a candidate-recall oracle bound. It never labels their arithmetic a predicted leaderboard score.

**Why this could pay quickly:** the model only learns how to distinguish structures supplied to it. It does not train an autoregressive SMILES language model, graph diffusion process or universal reaction system from scratch. A few chemically meaningful graph edits move the search into a small enough space for a learned scorer to inspect. Cross-query evidence can then correct some ambiguous unary rankings. A frozen source prior alone offers none of these capabilities.

**Why this could fail completely:** the scorer may still not distinguish constitutional isomers; its latent peak/atom attention is correlation, not a physical fragmentation explanation. The real novel targets may not lie in the edit vocabulary. Precursor/adduct errors can erase all mass-compatible proposals. The hidden queries may have no useful edges. A wrong anchor can generate a convincing family of wrong structures. One small NP benchmark cannot establish transfer to genuinely unseen chemistry. Compute may be dominated by CPU graph construction rather than the GPU. Every one of these risks has a printed diagnostic or an ablation below; none is solved by optimistic arithmetic.

## The seven-day execution contract

| Day | Work | Decision made from evidence |
|---|---|---|
| 1 | Build canonical graph cache; run Good once for setup, then start Best on A100. | Valid slates, sane loss, actual throughput, complete NP exclusion and reproducible artifacts. |
| 2–3 | Train two seeds with same-window hard negatives; add deterministic virtual isomer negatives after warm-up. | Calibration MRR and candidate-screening losses; resume selected checkpoints, never tune on NP report. |
| 3–4 | Embed the full pool; run held-out calibration with C1/C2/deleted-C3 interventions. | Does search reach the answer? Does graph scoring place it early? Does network coupling hurt C1/C2? |
| 4–5 | Select bounded network/anchor/generated-candidate policy on calibration only; then evaluate NP once. | Paired independent-versus-joint lift, database-only ablation, reach ceilings and actual runtime. |
| 5–6 | Package weights, graph cache, vectors, policy and provenance. Run the separate exp_047 Kaggle notebook offline. | Full 25-slot validity, exact source/input identity, conservative 400-query budget projection. |
| 6–7 | Review a deliberate leaderboard probe; spend remaining compute on the diagnosed bottleneck. | No hidden-share inference from one score. Keep the established submission available. |

This code implements one complete attempt. It cannot guarantee enough time to rescue a failed architecture in the same week. If proposal reach is too low even for the optimistic scenario bound, more scorer training cannot rescue this grammar: the next work is a broader generator/fragment reassembly route. If reach is high but MRR remains low, the unresolved problem is the scorer. If only joint inference fails, the calibrated policy can choose network weight zero and retain the independent virtual-search attempt.
'''

ARCH='''## How the model and search work

1. **Continuous peaks, energy and adduct.** Keep precise fragment and neutral-loss masses, intensities, Fourier mass features, CE summaries and per-spectrum adduct indicators. A transformer combines the spectra of one molecule. Training samples up to three spectra; evaluation can use all sixteen permitted by the observed schema. It retains the top 96 peaks *per spectrum*; this explicit truncation may lose weak diagnostic peaks.
2. **Metric-aligned graphs.** Strip stereo, tautomer-canonicalize, then build atom/bond graphs. A four-layer message-passing encoder supplies both a fast structural embedding and atom states. The cache records unsupported/over-200-atom structures as invalid; no graph is silently truncated. This limitation is counted and can lower coverage.
3. **Candidate-conditioned scoring.** Atom states attend to the observed peak states; a shared readout scores the candidate. Same-window hard negatives discourage solving the task from mass alone. A contrastive term supports fast screening. Virtual formula-preserving negatives train the model to reject close edits, which is important when the generator starts producing plausible decoys. This is our independent implementation; no named third-party model or learned artifact is imported.
4. **Database-relative proposals.** Score each mass window, then inspect top structural relatives within ±200 Da. Graft small groups, remove terminal fragments, change a redox bond unit or perform a formula-preserving switch. Proposed hexosyl/glucuronyl fragments are ordinary hand-written graph fragments; their attachment sites are enumerated, not known. Sanitization is only a validity check, not proof that a product is a natural metabolite.
5. **Cross-query proposals.** Build a sparse input-only network using exact transformation-like neutral-mass deltas and a shifted-fragment cosine. A candidate at one node can seed a graph-edited candidate at a neighbour. The proposal retains its parent structure, operation and path. No path may revisit a query node. Only actual generated transformation certificates supply pairwise compatibility; mass difference alone cannot assert a structural match.
6. **Bounded joint inference.** Eight damped max-sum rounds add capped compatibility messages. Calibration includes network weight zero and restricts C1/C2 loss versus the corresponding independent policy. A strong library match gets a calibrated anchor bonus, never an invented label. The message cap limits a family's ability to overwhelm direct spectral evidence; it does not make wrong propagation impossible.
7. **One ranked list.** Database and generated candidates compete in the same score space, with a calibration-selected generated offset. Deduplicate by metric key and fill 25 slots. Search attempt/time/product caps, unsupported masses, disconnected nodes and budget fallback are recorded.

The vocabulary is intentionally limited so the first implementation fits a week. It cannot invent an arbitrary new scaffold. MPNN symmetries and limited graph depth can also leave isomers indistinguishable. A positive result is evidence to expand this route, not proof that these approximations solve molecular identification.
'''

SPLIT_NOTE='''## Validation and rule boundaries

- All NP-example identities are excluded from supervised query spectra **and from training candidate slates**, including their other-library copies. Calibration comes from non-NP identities in fold 3; training query identities come from folds 0–2. NP report identities are not used for checkpoint, policy or architecture selection during this run.
- The external structure pool may contain a report structure in the C2 arm because retrieval is the task. That is different from training on its labelled spectra. In C3-proxy evaluation, its structure is removed from database and seed access; the generator may recover it by legal operations. No truth structure/formula is inserted into proposal sets.
- C1 really withholds query spectra and retains other reference spectra/structure. Exact peak-array duplicates of C1 queries are removed globally from the reference library, even when CE/provenance differ. Near-duplicate spectra may remain. C1 eligibility is printed rather than silently treating every molecule as eligible.
- C2 uses the external database as it is after training-component exclusion. C3 is **artificial deletion**, not a verified sample of molecules absent from PubChem and COCONUT. Strong deletion-proxy performance can substantially overstate true de novo transfer.
- Calibration requires measured C1, C2 and C3-proxy strata; missing cost-side populations cause a clear failure. Equal proxy weighting is only a development convention. None of the code estimates hidden class proportions.
- The deployment method receives only current test spectra, precursor/adduct information and allowed attached assets. It uses batch relationships for deterministic inference, not hidden labels, manual test annotations, leaderboard-guided per-molecule corrections or test-set gradient updates. No external service is called.

Eligibility authority: the repository's [captured competition-host rulings](https://github.com/jcrawf3494/casmi26/blob/main/docs/COMPLIANCE_HOST_RULINGS.md), especially candidate-derived formula permission, allowed competition training derivatives, and class 3 absent from both databases. The live Kaggle rules page was inaccessible to the research tool; no special permission for a new asset is assumed. This route uses the already accepted project assets and only spectral test inputs.

Method motivation: [Wang et al., GNPS molecular networking, 2016](https://www.nature.com/articles/nbt.3597) and [GNPS reproducible molecular networking protocol, 2020](https://www.nature.com/articles/s41596-020-0317-5). These motivate relationships between spectra; they provide neither weights nor evidence that CASMI's hidden batch has exploitable families. No source code or data from those services is downloaded.
'''

SETUP='''# [cell 02] SETUP — Colab guard, existing inputs and own random-init architecture
import sys, time, pathlib, json, subprocess, hashlib
T_START = time.time()
'''+GUARD+'''from google.colab import drive
drive.mount('/content/drive')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependency_pins']], check=True)
import casmi, rdkit, pandas as pd
from tqdm.auto import tqdm
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
from casmi import next72 as n72, external_pool as xp, ranker_prod as rp
from casmi import wildcard_model as wm, wildcard_search as ws, wildcard_training as wt
assert rdkit.__version__ == '2026.03.3'
assert casmi.__file__.startswith(_casmi_root)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
assert DEV == 'cuda' or CONFIG['tier'] == 'Good', 'Full wildcard training requires A100/High-RAM'
if CONFIG['tier'] == 'Good':
    CONFIG.update(CONFIG['smoke_overrides'])
elif CONFIG['tier'] == 'Better':
    CONFIG['training_seeds'] = CONFIG['training_seeds'][:1]
POLICY_CHECK = xp.check_external_policy(CONFIG)
UP = pathlib.Path(paths.CKPTS) / 'exp_004'
POOL_DIR = pathlib.Path(paths.CANDIDATES) / CONFIG['pool_dataset']
COCONUT_FILE = pathlib.Path(paths.CANDIDATES) / CONFIG['external_dataset'] / 'coconut_pool.parquet'
KEY_FP = xp.key_fingerprint()
assert json.loads((UP / 'canonical_keys.meta.json').read_text())['key_fingerprint'] == KEY_FP
INPUTS = dict(train=paths.TRAIN_PARQUET, pool=POOL_DIR / 'ranker_pool.parquet',
              pool_fingerprints=POOL_DIR / 'ranker_pool_fps.npy',
              pool_metadata=POOL_DIR / 'ranker_meta.json', coconut=COCONUT_FILE)
INPUTS.update({name: UP / name for name in
    ['canonical_keys.parquet','canonical_keys.meta.json','fold_assignments.parquet']})
CONFIG['runtime_versions'] = dict(rdkit=rdkit.__version__,torch=torch.__version__,device=DEV)
OUT = n72.make_run(CONFIG, CASMI_STAMP, paths, INPUTS)
POOL_META = json.loads(INPUTS['pool_metadata'].read_text())
assert POOL_META['key_fingerprint'] == KEY_FP and POOL_META['external_data'] is True
POOL = rp.Pool(pd.read_parquet(INPUTS['pool']), np.load(INPUTS['pool_fingerprints']), CONFIG['fp_bits'])
assert POOL.packed.shape[1]*8 == CONFIG['fp_bits']
COCONUT, EXT_META = xp.load_pool(COCONUT_FILE, KEY_FP)
EXTERNAL_KEYS = set(COCONUT.canonical_key)
PROGRESS = lambda it, **kw: tqdm(it, miniters=CONFIG['tqdm_miniters'], **kw)
print('[cell 02 done]', DEV, POLICY_CHECK, 'source', CASMI_STAMP, 'output', OUT)
print('No existing ranker weight was loaded. Two new models will be trained from random initialization.')
'''

TRAIN_BODY=[HEADER,('markdown',WHY),('code',SETUP),('markdown',ARCH),('markdown',SPLIT_NOTE),
('code','''# [cell 03] LOAD / FREEZE — NP identities withheld before any supervised update
TRAIN = n72.load_train(paths)
MANIFEST = wt.split(TRAIN, CONFIG, OUT)
if CONFIG['tier'] == 'Good':
    MANIFEST['train_keys'] = MANIFEST['train_keys'][:CONFIG['smoke_train_keys']]
    MANIFEST['calibration_keys'] = MANIFEST['calibration_keys'][:CONFIG['smoke_calibration_keys']]
    MANIFEST['report_keys'] = MANIFEST['report_keys'][:CONFIG['smoke_report_keys']]
    MANIFEST['smoke_only'] = True
    n72.atomic_json(MANIFEST, OUT / 'split_manifest.json')
print('[cell 03 done]', {k:len(MANIFEST[k]) for k in ['train_keys','calibration_keys','report_keys']})
print('NP report is sealed until checkpoints and policy are selected. Good is not decision-grade.')
'''),
('code','''# [cell 04] GRAPH CACHE — canonicalize once, record rejected structures, resume interrupted builds
RUN_IDENTITY = json.loads((OUT / 'run_identity.json').read_text())
GRAPH_IDENTITY = dict(pool=RUN_IDENTITY['inputs']['pool'], source=CASMI_STAMP,
                      max_atoms=CONFIG['max_atoms'], rdkit=rdkit.__version__)
GRAPH_DIGEST = hashlib.sha256(json.dumps(GRAPH_IDENTITY, sort_keys=True).encode()).hexdigest()[:20]
GRAPH_FOLDER = pathlib.Path(paths.CKPTS) / CONFIG['exp_id'] / 'graph_caches' / GRAPH_DIGEST
n72.atomic_json(GRAPH_IDENTITY, GRAPH_FOLDER / 'identity.json')
STORE = wm.build_cache(POOL.frame, GRAPH_FOLDER, CONFIG,
    progress=lambda it: PROGRESS(it, desc='cell 04 canonical graph cache'))
if CONFIG['stage_cache_to_vm']:
    STORE = wm.GraphStore(wm.stage_cache(GRAPH_FOLDER))
print('[cell 04 done]', STORE.meta, 'invalid/over-limit structures', int((~STORE.valid).sum()))
'''),
('code','''# [cell 05] TRAIN — same-window hard negatives, virtual isomers, no NP report feedback
HISTORY = wt.train(TRAIN, POOL, STORE, EXTERNAL_KEYS, MANIFEST, CONFIG, OUT, DEV, progress=tqdm)
MODELS = wt.load_models(OUT, CONFIG, DEV)
print('[cell 05 done] selected seed checkpoints', CONFIG['training_seeds'])
'''),
('code','''# [cell 06] EMBED POOL — exact selected weights; cache invalidates if a checkpoint changes
VECTORS = wt.build_vectors(MODELS, STORE, CONFIG, OUT, DEV, progress=tqdm)
ENGINE = ws.Engine(MODELS, VECTORS, POOL, STORE, CONFIG, DEV)
print('[cell 06 done]', [v.shape for v in VECTORS])
'''),
('code','''# [cell 07] CALIBRATE — candidate universes first, policy grid second, NP report still untouched
CALIBRATION = wt.prepare_proxies(ENGINE, TRAIN, MANIFEST['calibration_keys'], EXTERNAL_KEYS,
                                 CONFIG, OUT, 'calibration', progress=tqdm)
SELECTED_POLICY, POLICY_GRID = wt.calibrate(ENGINE, CALIBRATION, CONFIG, OUT)
print('[cell 07 done] policy', SELECTED_POLICY, 'eligible configurations', len(POLICY_GRID))
print('Network zero remains available. Equal proxy weighting is not an estimate of the hidden class mix.')
'''),
('markdown','''## Stop and interpret calibration before the final report

The selected policy is now frozen. The report below must not be used to try more thresholds and then call the same data untouched. A Good run checks execution only. On a full run, retain the first report and mark later attempts as iterative development.

Look separately at (a) screened database reach, (b) generated candidate reach, (c) MRR given that reach, and (d) actual graph connectivity/certificates. A high overall number with an easy C1 arm does not solve C3. A spectacular “oracle reach” with weak early ranking also does not solve 0.7.
'''),
('code','''# [cell 08] REPORT — fixed models and policy, full NP molecules only in the full profile
REPORT_CASES = wt.prepare_proxies(ENGINE, TRAIN, MANIFEST['report_keys'], EXTERNAL_KEYS,
                                  CONFIG, OUT, 'np_report', progress=tqdm)
METRICS = wt.report(ENGINE, REPORT_CASES, SELECTED_POLICY, CONFIG, OUT)
METRICS['tier'] = CONFIG['tier']
METRICS['decision_grade'] = CONFIG['tier'] != 'Good'
print(json.dumps(METRICS, indent=2, default=str))
print('[cell 08 done] paired joint/independent and database-only ablations saved; no hidden-test prediction claimed')
'''),
('code','''# [cell 09] PACKAGE — own Kaggle Dataset folder; no upload or API calls
PACKAGE = wt.export(OUT, POOL, GRAPH_FOLDER, CONFIG, SELECTED_POLICY, CASMI_STAMP)
n72.atomic_json(METRICS, PACKAGE / 'validation_report.json')
print('[cell 09 done] own experimental Dataset folder:', PACKAGE)
print('Upload this folder manually as casmi26-wildcard-sudoku; retain its exact Dataset version.')
print('Then run exp_047_wildcard-offline-inference.ipynb on Kaggle GPU, Internet OFF.')
print('This package is UNPROVEN. A high deleted-C3 proxy score does not certify real novel-molecule performance.')
'''),
('markdown','''## What this attempt can tell us — and what comes next if it misses

- **Class-2 screening misses:** widen the learned screening slate before changing the chemical search; the cross scorer cannot rescue structures it never sees.
- **Good candidate reach, weak MRR:** concentrate the remaining week on the scorer's isomer loss, virtual negatives and seed ensemble. Adding more similar proposals can make ranking worse.
- **Deleted-C3 reach too low:** this edit vocabulary cannot support the goal on the measured cohort. Broaden fragment reassembly or a real graph generator; do not extrapolate success from one hand-picked recovered molecule.
- **Network weight selected as zero:** the family hypothesis did not earn a role on calibration. Keep the independent virtual search ablation; do not force propagation because it sounds biologically plausible.
- **Negative C1/C2 transfer:** preserve the established submission and run a deliberate experiment; no automatic replacement occurs.
- **Runtime fails:** retain all artifacts and use the measured projections to choose a documented smaller search profile. A truncated emergency fallback must not be submitted as though it were the full method.

Reaching .7 requires several extraordinary things to work at once. The notebook is built to pursue them, not to convert that ambition into an unsupported forecast.
'''),
('code','''# [final cell] LOG & ARCHIVE — bounded writes, executed record, no GitHub or Kaggle publication
METRICS['package'] = str(PACKAGE)
n72.atomic_json(METRICS, OUT / 'metrics.json')
n72.finish(CONFIG, CASMI_STAMP, METRICS, OUT, paths, T_START)
print('[final cell done] download the executed notebook WITH OUTPUTS; review adds experiment/idea ledger rows')
''')]


OFF_CFG=dict(exp_id='exp_047',slug='wildcard-offline-inference',revision='v1',runs_on='kaggle',
    seed=42,tier='Full',deterministic=True,float32_matmul_precision='high',external_data=True,external_assets=['coconut'],
    dataset='casmi26-wildcard-sudoku',rdkit_pin='rdkit==2026.03.3',expected_rdkit='2026.03.3',
    budget_target_h=6.,budget_limit_h=9.,full_test_molecules=400,tqdm_miniters=10,
    write_submission=False,dataset_versions={},predicted_lb=None,reviewed_cv_record=None)

OFF_HEADER='''# exp_047 — WILDCARD Molecular Sudoku: offline Kaggle inference

- **exp_id:** exp_047 · **Date:** 2026-10-25 · **Author:** J.
- **Hypothesis:** the frozen exp_046 wildcard candidate scorer/search/policy transfers to hidden spectra within the code-competition runtime. This notebook does not train or retune the method.
- **Idea:** idea_107 deployment; infrastructure companion to the one wildcard experiment.
- **Inputs:** competition train/test; casmi26-wheels (RDKit 2026.03.3); casmi26-exp004-keys including metadata; **casmi26-wildcard-sudoku** exported by exp_046. No casmi26-ranker-b attachment or third-party weights are needed here.
- **Outputs:** validated `wildcard_draft.csv`, proposal/runtime diagnostics and results.md. Default `write_submission=False`; a reviewed full run can emit `submission.csv` after exact Dataset versions, reviewed CV and a predicted score are recorded in CONFIG. No automatic API submission.
- **Eligibility:** competition data, registered COCONUT structures embedded in our own package, our own reproducible random-init weights and code; no new external asset, hidden formula, test label or gradient update. RDKit BSD-3 / PyTorch BSD-3.
- **Runs on:** Kaggle only, **Internet OFF**. GPU strongly recommended. CPU ~6–20 h (may exceed 9 h and unsuitable for the full profile); T4 ~1–6 h, L4 ~0.5–4 h, A100 ~0.5–3 h if available (±100%, CPU chemistry/IO may dominate). Good: dry-run full-25 output. Better/Best: same frozen package fidelity; tier labels do not change its search. Timings and search censoring are printed. Source/model/input hashes must agree.
- **Scope:** visible test is copied from train and is a smoke test only; neither its accuracy nor its graph connectivity forecasts hidden performance. If the runtime budget forces an emergency unary fallback, `submission.csv` is blocked. Edit-level limits are part of the declared method and logged separately.
- **Verdict:** _(fill after offline run and any later authorized scoring)_
'''

OFF_BODY=[OFF_HEADER,('code','''# [cell 02] SETUP — offline wheels, current inputs and the exact own-model package
import sys, time, pathlib, glob, json, subprocess
T_START = time.time()
'''+GUARD+'''WHEEL_DIRS = sorted({str(pathlib.Path(p).parent) for p in
    glob.glob('/kaggle/input/**/*casmi26-wheels*/**/*.whl', recursive=True)})
assert WHEEL_DIRS, 'Attach casmi26-wheels'
CMD = [sys.executable, '-m', 'pip', 'install', CONFIG['rdkit_pin'], '--no-index', '--no-deps', '-q']
for DIRECTORY in WHEEL_DIRS:
    CMD += ['--find-links', DIRECTORY]
subprocess.run(CMD, check=True)
import casmi, rdkit, pandas as pd
from tqdm.auto import tqdm
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
from casmi import next72 as n72, external_pool as xp, ranker_prod as rp, experiment_validation as ev
from casmi import wildcard_model as wm, wildcard_search as ws, wildcard_training as wt
from casmi.submission import build
assert rdkit.__version__ == CONFIG['expected_rdkit']
assert casmi.__file__.startswith(_casmi_root)
POLICY_CHECK = xp.check_external_policy(CONFIG, attached=xp.kaggle_attached())
METAS = sorted(glob.glob('/kaggle/input/**/wildcard_meta.json', recursive=True))
assert len(METAS) == 1, 'Attach exactly one casmi26-wildcard-sudoku package'
PACKAGE = pathlib.Path(METAS[0]).parent
META = json.loads(pathlib.Path(METAS[0]).read_text())
assert META['casmi_stamp'] == CASMI_STAMP, 'Code differs from training; use matching source/package'
assert META['key_fingerprint'] == xp.key_fingerprint()
assert META['external_data'] is True
SCFG = dict(META['config'])
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = paths.WORK / 'ckpts' / CONFIG['exp_id'] / CONFIG['revision']
OUT.mkdir(parents=True, exist_ok=True)
if CONFIG['write_submission']:
    assert CONFIG['dataset_versions'] and CONFIG['reviewed_cv_record'] and CONFIG['predicted_lb'] is not None, \
        'Record exact versions, reviewed per-proxy CV and predicted LB before emitting submission.csv'
print('[cell 02 done]', DEV, 'package', PACKAGE, 'Internet must be OFF in Kaggle Settings')
'''),
('code','''# [cell 03] VERIFY / LOAD — no external service, download or test-label access
for NAME, EXPECTED in tqdm(sorted(META['files'].items()), desc='cell 03 input hashes',
                           miniters=CONFIG['tqdm_miniters']):
    assert ev.file_digest(PACKAGE / NAME) == EXPECTED, NAME
MODELS = []
VECTORS = []
for SEED in SCFG['training_seeds']:
    MODEL = wm.make_model(SCFG)
    MODEL.load_state_dict(torch.load(PACKAGE / f'weights_{SEED}.pt', map_location='cpu', weights_only=True))
    MODELS.append(MODEL.to(DEV).eval())
    VECTORS.append(np.load(PACKAGE / f'vectors_{SEED}.npy', mmap_mode='r'))
POOL = rp.Pool(pd.read_parquet(PACKAGE / 'wildcard_pool.parquet'),
               np.load(PACKAGE / 'wildcard_pool_fps.npy'), META['pool_bits'])
STORE = wm.GraphStore(PACKAGE / 'graphs')
ENGINE = ws.Engine(MODELS, VECTORS, POOL, STORE, SCFG, DEV)
TP = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True))
TE = sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True))
KP = sorted(glob.glob('/kaggle/input/**/canonical_keys.parquet', recursive=True))
KM = sorted(glob.glob('/kaggle/input/**/canonical_keys.meta.json', recursive=True))
assert len(TP) == len(TE) == len(KP) == len(KM) == 1, 'Missing or ambiguous competition/key inputs'
assert json.loads(pathlib.Path(KM[0]).read_text())['key_fingerprint'] == xp.key_fingerprint()
TRAIN_COLUMNS = ['normalized_smiles','ingest_lib','precursor_mz','adduct','ionization_mode',
                 'precursor_error_ppm','ms2_mzs','ms2_normalized_intensities']
TRAIN = pd.read_parquet(TP[0], columns=TRAIN_COLUMNS)
KEYS = pd.read_parquet(KP[0], columns=['normalized_smiles','canonical_key']).drop_duplicates('normalized_smiles')
TRAIN = TRAIN.merge(KEYS, on='normalized_smiles', how='left', validate='many_to_one').dropna(subset=['canonical_key'])
TEST_COLUMNS = ['molecule_id','spectrum_id','precursor_mz','adduct','ionization_mode',
                'collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
TEST = pd.read_parquet(TE[0], columns=TEST_COLUMNS)
assert 'normalized_smiles' not in TEST.columns
INPUT_RECORD = dict(config=CONFIG, package_metadata=ev.file_digest(METAS[0]),
    files={str(p):ev.file_digest(p) for p in TP+TE+KP+KM}, source=CASMI_STAMP)
n72.atomic_json(INPUT_RECORD, OUT / 'input_identity.json')
print('[cell 03 done]', len(TEST), 'spectra;', TEST.molecule_id.nunique(), 'molecules')
'''),
('code','''# [cell 04] INFER — shared learned score, virtual structures and bounded input-only network
LIBRARY = wt.reference_library(TRAIN, set(), [], SCFG)
QUERIES = {key:list(group.head(SCFG['spectra_eval']).itertuples(index=False))
           for key,group in TEST.groupby('molecule_id', sort=True)}
REMAINING = max(0., CONFIG['budget_target_h']*3600 - (time.time()-T_START))
DEADLINE = time.perf_counter()+REMAINING
PREPARED = ENGINE.prepare(QUERIES, LIBRARY, exclude=set(), deadline=DEADLINE,
    progress=lambda it:tqdm(it, desc='cell 04 wildcard', miniters=CONFIG['tqdm_miniters']))
PREDICTIONS = ENGINE.predict(PREPARED, META['policy'])
n72.atomic_json(PREPARED, OUT / 'prediction_provenance.json')
print('[cell 04 done]', len(PREDICTIONS), 'molecules;', len(PREPARED['edges']), 'input-only edges')
'''),
('code','''# [cell 05] VALIDATE — full 25 slots, no claims from visible-test twins
DRAFT = paths.WORK / 'wildcard_draft.csv'
build(PREDICTIONS, str(DRAFT))
n72.validate_full(DRAFT, TEST.molecule_id)
ELAPSED_H = (time.time()-T_START)/3600
PROJECTED_H = ELAPSED_H*CONFIG['full_test_molecules']/max(len(QUERIES),1)
FALLBACKS = sum(s['budget_fallback'] for s in PREPARED['stats'].values())
SEARCH_SKIPS = sum(bool(s.get('search_skipped_on_budget')) for s in PREPARED['stats'].values())
METRICS = dict(verdict='OFFLINE_DRY_RUN_ONLY', C1=None, C2=None, C3=None, all=None,
    molecules=len(QUERIES), elapsed_hours=ELAPSED_H, projected_400_query_hours=PROJECTED_H,
    edges=len(PREPARED['edges']), unary_budget_fallbacks=FALLBACKS, search_budget_skips=SEARCH_SKIPS,
    edit_censored=sum(s['edit_censored'] for s in PREPARED['stats'].values()),
    generated_candidates=sum(s['generated_unique'] for s in PREPARED['stats'].values()),
    note='Visible test is smoke-only; no measured hidden performance or inferred hidden classes.')
if CONFIG['write_submission']:
    assert PROJECTED_H < CONFIG['budget_limit_h'] and FALLBACKS == 0 and SEARCH_SKIPS == 0, \
        'Budget fallback/overrun: review the profile and rerun before a scored candidate'
    import shutil
    shutil.copyfile(DRAFT, paths.WORK / 'submission.csv')
n72.atomic_json(METRICS, OUT / 'metrics.json')
print(json.dumps(METRICS, indent=2))
print('[cell 05 done] draft validated; nothing submitted automatically')
'''),
('code','''# [final cell] LOG & ARCHIVE — Kaggle output record, retain the executed notebook manually
REPORT = dict(author='J', notebook='exp_047_wildcard-offline-inference.ipynb',
              source=CASMI_STAMP, config=CONFIG, metrics=METRICS, package=INPUT_RECORD)
(OUT / 'results.md').write_text('# exp_047 wildcard\\n\\n'+json.dumps(REPORT,indent=2,default=str), encoding='utf-8')
print(json.dumps(REPORT,indent=2,default=str))
print('[final cell done] download executed .ipynb WITH OUTPUTS and output bundle; no upload or API submission')
''')]

if __name__=='__main__':
    CFG['tqdm_miniters']=10
    write('exp_046_wildcard-molecular-sudoku.ipynb',CFG,TRAIN_BODY)
    write('exp_047_wildcard-offline-inference.ipynb',OFF_CFG,OFF_BODY)
