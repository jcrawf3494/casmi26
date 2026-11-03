"""Local authoring tool; execution deliverables are the two generated notebooks."""
import copy
import json
from pathlib import Path
from pprint import pformat
from casmi import stamp

ROOT = Path(__file__).parent
TEMPLATE = json.loads((ROOT.parent / 'notebooks/templates/exp_template.ipynb').read_text(encoding='utf8'))


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.strip().splitlines(True))


def markdown(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip().splitlines(True))


COMMON = dict(seed=42, timezone='America/New_York', external_data=True, external_assets=['coconut'],
              read_batch_rows=32768, tqdm_miniters=10, archive_timeout_s=30)
EXPORT = dict(**COMMON, exp_id='exp_052', revision='v1-comparison-export', runs_on='colab',
    parent_relative='exp_046/v1/3ba983f5e4cfe47c2996', source_relative='exp_050/v1/af4c7e22cf2a87c59957',
    replay_relative='exp_050/v2-evidence-replay/20261027-2213', expected_source_version='8f6128791aec',
    final_seeds=[42, 1337], dataset_slug='casmi26-forward-comparison-v1', parity_candidates=2,
    parity_atol=.002, parity_rtol=.0002, fragment_read_workers=32, fragment_read_batch=1024, fragment_keep_mtime=False,
    fragment_staging_dir='/content/exp_052_fragment_bank', fragment_probe=200,
    fragment_minimum=81048, listing_attempts=24, listing_confirmations=2, listing_retry_seconds=5,
    dependency_pins=['rdkit==2026.03.3', 'pyarrow==21.0.0', 'tqdm==4.67.1'])
INFER = dict(**COMMON, exp_id='exp_053', revision='v1-forward-comparison', runs_on='kaggle',
    input_root='/kaggle/input', own_datasets=['casmi26-forward-comparison-v1', 'casmi26-wheels'],
    dataset_versions={}, write_submission=False, require_gpu=True, inverse_batch=64, forward_batch=8,
    library_ppm=20., library_candidates=25, library_cache_size=30000,
    fusion_tau=.7, fusion_lead_ranker=3, score_std_floor=.05, uniform_background_probability=.5,
    stop_after_hours=7.5, timing_every=10, slots=25, predicted_lb=.27,
    forecast_note='Subjective planning guess only; broad 0.20-0.35 range, not a calibrated interval. Champion .244; no matched superiority established.')

GUARD = '''# Runtime guard — rules.md §1.3a, copied verbatim from docs/ENV.md "Runtime contract". Only these two
# markers decide the platform: /kaggle/input exists on Colab too, and google.colab imports on Kaggle.
ON_COLAB = os.path.exists('/var/colab/hostname')            # file only Colab VMs have
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))  # env var only Kaggle sets
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f"  runtime: {RUNTIME} (colab marker={ON_COLAB}, kaggle marker={ON_KAGGLE})")
assert RUNTIME == CONFIG['runs_on'], (
    f"{CONFIG['exp_id']} runs on {CONFIG['runs_on']} only, but this runtime is {RUNTIME} — "
    f"open it on {CONFIG['runs_on']} (rules.md §1.3a)")
'''


def config_cell(cfg):
    return code('# [cell 01] CONFIG — fixed before any scoring\nimport os, random, time\nCONFIG = ' + pformat(cfg, sort_dicts=False) + '''
SEED = CONFIG['seed']
random.seed(SEED)
print('[cell 01 done] configuration loaded; numpy/torch seeds set immediately after dependency setup')
''')


EXPORT_HEADER = '''# exp_052 — Export our completed research for a leaderboard comparison

**Author:** J · **Date:** 2026-10-28 · **Idea:** idea_062 and idea_116.

**Hypothesis:** the completed 046-final + 050 evidence method can be deployed without retraining and measured against our actual **0.244** champion. This notebook packages it; exp_053 performs offline inference.

**Runs on:** Colab. **Good/recommended:** CPU + High-RAM, roughly 20–90 minutes for Drive copies, ZIP packaging and a two-candidate CPU parity check. **Better:** L4 High-RAM, same CPU-bound work, 20–90 minutes. **Best:** A100 High-RAM, same work, 20–90 minutes; paying for a GPU brings little benefit. T4 also works, 20–90 minutes. Estimates are unmeasured and depend on Drive I/O and saved bank size; no training.

**Inputs:** original completed local wildcard046 export, both final resumes, completed050 training and fragment caches, completed050v2 replay, competition train.parquet and exp004 canonical_keys.parquet. Keep entire source directories. CONFIG points at the reviewed runs.

**Outputs:** private-upload ZIP `casmi26-forward-comparison-v1.zip`, minimal final state dictionaries, original screening weights/vectors, complete mass-sorted pool, graph-valid mask, original fragments, frozen calibrated settings, provenance, export parity and results. Original weights are read only. No automatic upload or Kaggle submission.

**Eligibility:** own competition-trained models and existing registered COCONUT structures (CC0/CC BY 4.0, host clearance743234). No competitor assets or NIST. Keep the export PRIVATE; includes our existing structure/key tables. Code/weights provenance is recorded in the repo. RDKit2026.03.3.

**Verdict:** _(fill after execution)_

## Run this first

1. Open in Colab CPU + High-RAM; Run all. No new training or source-folder edits.
2. Download the final ZIP from the printed Drive path and create your private Kaggle Dataset named **casmi26-forward-comparison-v1**. Keep the package contents intact.
3. Open exp_053 on Kaggle, attach this Dataset, your existing **casmi26-wheels**, and the competition. Record the attached version numbers in CONFIG. Run the full dry run; then switch `write_submission=True` for the scored version.

The selected method is **50% standardized final046 score +50% standardized learned050 likelihood**, corrected20ppm library lead1, generation/network OFF. The independently calibrated uniform control uses25% uniform evidence. Do not choose25% learned because its NP number happened to look better.

## What transfers, and what remains uncertain

Reviewed NP development: C1/C2/C3 **.684757/.365876/0**, equal-proxy mean about.350211; frozen046 **.659036/.311452/0**. C2 gain+.054424 CI[.013952,.095231]. These are not a measured gain over the submitted028 champion or a hidden-score forecast. Original96 calibration identities and NP240 are development sets.

Screening still uses the original packaged046 models/vectors, preserving the candidate-selection lineage of050. Final046 states only rerank. Original saved fragment arrays remain authoritative. For a candidate absent from that bank, deployment uses the same bounded one-nonring/two-ring-cut feature grammar with a fixed seed42 ring-pair order instead of the historical SMILES-digest seed, to obey the current no-hashing rule. This can change capped fragments on unseen structures; it is an explicit, unmeasured transfer limitation, not a claim of exact full-domain CV parity. The export check compares cached raw scores against the executed050v2 replay.

No generated structures are proposed. Deleted-C3 remains structurally zero in the reviewed experiments. This comparison measures where completed research stands; it is not an established route to0.7.
'''

INFER_HEADER = '''# exp_053 — Own 046-final + 050 offline comparison submission

**Author:** J · **Date:** 2026-10-28 · **Idea:** idea_062 and idea_116.

**Hypothesis:** the frozen calibration-selected learned-forward blend may transfer better than our submitted exp028v4 **0.244** champion. We need one actual leaderboard comparison before replacing it. No new competitor concepts or artifacts are implemented here.

**Runs on:** Kaggle only, **Internet OFF**. **Good/recommended:** one T4 from T4×2, provisional2–6h for400 molecules; second GPU is not used. **Better:** L4 if available,1–4h. **Best:** A100 if available,0.7–3h; these are orientation estimates, not a measured hidden run. **CPU:**10–30h, not suitable and blocked by default. All tiers use identical candidates and FP32 scores; smaller batches control memory. No RAPIDS install. Target<6h, hard stop7.5h without emitting a scored file on incomplete work.

**Inputs:** competition data; our **casmi26-forward-comparison-v1** exported by exp052; own **casmi26-wheels** with the RDKit2026.03.3 wheel for Kaggle Python. Nothing else needs attaching. No separate original046/050/ranker-b/COCONUT dataset is needed: the exporter includes the required own assets.

**Outputs:** full-molecule learned, inverse-only and uniform CSVs; per-molecule scores, library hits, candidate counts and fragment-cache coverage; run manifest/results. By default `comparison_draft.csv`; after the full dry run, `write_submission=True` writes the learned arm to `submission.csv`. No automatic Kaggle submit.

**Eligibility:** own competition-derived weights and registered COCONUT structures only; no NIST or competitor assets. Generation and networking OFF. RDKit pinned2026.03.3; only attached offline wheels may be installed.

**Verdict:** _(fill after execution)_

## What to do

1. Run exp052 in Colab and upload its ZIP as your private **casmi26-forward-comparison-v1** Dataset.
2. Attach the package, **casmi26-wheels**, and competition here. Enable GPU, disable Internet.
3. Set `dataset_versions` to the **actual version integers shown by Kaggle**, for both own Dataset slugs. These are declared pins: the script cannot independently resolve Kaggle version numbers with Internet off. Pin the same versions in the notebook attachments.
4. Run all with `write_submission=False`. It runs **every molecule**; no twelve-row shortcut or placeholder hidden predictions.
5. If validation and timing pass, set `write_submission=True`, Save Version/Run all, and submit that version's `submission.csv`. Retain the0.244 version. Bring back the executed notebook and score.

The draft does not require version numbers, but a scored filename does. If RDKit was already imported with a different version, restart the kernel before Run all. If the offline wheel is missing, attach the correct wheel dataset; do not enable Internet.

## Frozen comparison and interpretation

50% inverse +50% learned forward after per-slate standardization; final046 seeds42/1337; original packaged046 models/vectors for screening. Match050's union of top128 from each seed and their average inside10ppm, plus the top16 library identities that also fall in that window. Mass-nearest padding remains a tail and is not promoted into the scored slate. The independent20ppm library keeps its own full list, with confidence computed from that list; lead1 above.7, ranker lead3 below.7. All candidates are deduplicated by the pinned metric and all25 slots are filled.

Controls are exported at no retraining cost: inverse-only, and calibration-selected25% uniform fragment likelihood. Only the learned arm is selected for this initial comparison. There is no test-score-driven choice between arms. Library uses all molecule spectra; neural features and forward scores use the source model's first16 limit (the advertised competition range). Per-molecule input remains aggregated.

Reviewed development C1/C2/C3=.684757/.365876/0, macro≈.350211. This is not matched against the0.244 champion. The planning guess **.27**, broad subjective range **.20–.35**, is deliberately low-confidence and is not an interval inferred from CV. The purpose is measurement, not claiming a likely jump to.7.

**Fragment portability limitation:** saved050 vocabularies are reused exactly. Previously unseen structures use the same feature grammar with fixed-seed ring-pair selection instead of the old digest-seeded sampling. Coverage counts are logged. Capped vocabularies can differ, so completed CV is not exact full-domain deployment validation. This change is required by our current run policy and must be interpreted when the score returns.

Kaggle saves the executed notebook when you Save Version; download it with outputs after scoring. No training, ground-truth test formulas, hidden labels, ID lookups or online services are used.
'''

export_cells = [markdown(EXPORT_HEADER), config_cell(EXPORT), code('''# [cell 02] SETUP — Colab CPU packaging
''' + GUARD + '''
from google.colab import drive
from google.colab import _message
drive.mount('/content/drive')
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependency_pins']], check=True)
import numpy as np, torch, rdkit
from tqdm.auto import tqdm
from casmi import paths, external_pool as xp, comparison_export as ce
assert paths.ENV == CONFIG['runs_on']
assert rdkit.__version__ == '2026.03.3'
np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('highest')
POLICY = xp.check_external_policy(CONFIG)
PROGRESS = lambda it, **kw: tqdm(it, miniters=CONFIG['tqdm_miniters'], **kw)
print('[cell 02 done]', sys.version, 'torch', torch.__version__, 'RDKit', rdkit.__version__, POLICY)
'''), code('''# [cell 03] VERIFY LINEAGE — read existing completed runs
CTX = ce.open_export(paths, CONFIG, CASMI_STAMP)
print('[cell 03 done] export folder:', CTX['folder'])
'''), code('''# [cell 04] PACKAGE — preserve original screening, extract final weights
ce.package(CTX, PROGRESS)
print('[cell 04 done] existing assets packaged; no training')
'''), code('''# [cell 05] SCORE PARITY — tiny check against completed cached raw scores
PARITY = ce.verify_saved_scores(CTX, PROGRESS)
print('[cell 05 done]', PARITY)
'''), code('''# [cell 06] LOG & ARCHIVE — package and executed Colab notebook
REPORT = ce.finish_export(CTX)
try:
    snapshot = _message.blocking_request('get_ipynb', timeout_sec=CONFIG['archive_timeout_s'])
    import json
    assert isinstance(snapshot, dict) and isinstance(snapshot.get('ipynb'), dict)
    (CTX['out'] / 'exp_052_forward-comparison-export_executed.ipynb').write_text(json.dumps(snapshot['ipynb']), encoding='utf8')
    print('Executed notebook archived to', CTX['out'])
except Exception as error:
    print('Notebook-copy unavailable:', type(error).__name__, str(error), '; download .ipynb WITH OUTPUTS manually. Package/results are saved.')
print('[cell 06 done] upload ZIP:', REPORT['upload_zip'])
''')]

infer_cells = [markdown(INFER_HEADER), config_cell(INFER), code('''# [cell 02] SETUP — Kaggle offline wheel installation only
''' + GUARD + '''
import subprocess, sys, pathlib
from casmi import paths
assert paths.ENV == CONFIG['runs_on']
WHEELS = sorted(pathlib.Path(CONFIG['input_root']).rglob('rdkit-2026.3.3-*.whl'))
assert WHEELS, 'Attach your own casmi26-wheels containing RDKit 2026.03.3 for this Python runtime'
WHEEL_DIRS = sorted({str(p.parent) for p in WHEELS})
PIP_ARGS = [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps']
for directory in WHEEL_DIRS:
    PIP_ARGS += ['--find-links', directory]
subprocess.run(PIP_ARGS + ['rdkit==2026.03.3'], check=True)
import numpy as np, torch, rdkit
from tqdm.auto import tqdm
from casmi import comparison_submission as cs, external_pool as xp
assert rdkit.__version__ == '2026.03.3', 'Restart kernel after RDKit install'
np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision('highest')
ATTACHED = cs.check_inputs(CONFIG, CONFIG['input_root'])
POLICY = xp.check_external_policy(CONFIG, attached=ATTACHED)
PROGRESS = lambda it, **kw: tqdm(it, miniters=CONFIG['tqdm_miniters'], **kw)
STALE_OUTPUT = paths.WORK / 'submission.csv'
if STALE_OUTPUT.exists():
    STALE_OUTPUT.rename(paths.WORK / ('previous_submission_' + str(time.time_ns()) + '.csv'))
print('[cell 02 done]', sys.version, torch.__version__, rdkit.__version__, POLICY)
'''), code('''# [cell 03] LOAD — own models, original screening vectors, frozen policy
CTX = cs.load_context(paths, CONFIG, CASMI_STAMP, PROGRESS)
QUERIES = cs.read_queries(CTX)
print('[cell 03 done] molecules:', len(QUERIES), 'device:', CTX['device'], 'output:', CTX['out'])
'''), code('''# [cell 04] LIBRARY — independent 20-ppm references from competition training data
cs.build_library(CTX, PROGRESS)
print('[cell 04 done] reference library ready')
'''), code('''# [cell 05] INFERENCE — all molecules, learned and matched controls
PREDICTIONS = cs.predict(CTX, PROGRESS)
print('[cell 05 done]', {name: len(rows) for name, rows in PREDICTIONS.items()})
'''), code('''# [cell 06] VALIDATE, LOG & ARCHIVE — selected output only after complete success
REPORT = cs.finish(CTX, paths)
print('[cell 06 done]', REPORT)
print('Save Version to archive this executed notebook; download with outputs and report the leaderboard score.')
''')]

for slug, cfg, cells in [('exp_052_forward-comparison-export', EXPORT, export_cells),
                         ('exp_053_forward-comparison-submission', INFER, infer_cells)]:
    notebook = copy.deepcopy(TEMPLATE)
    notebook['cells'] = cells
    notebook['metadata'] = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                language_info=dict(name='python'))
    if cfg['runs_on'] == 'kaggle':
        notebook['metadata']['kaggle'] = dict(isInternetEnabled=False, isGpuEnabled=True, accelerator='nvidiaTeslaT4',
                                            dataSources=[], sourceType='notebook', language='python')
    path = ROOT / 'notebooks' / (slug + '.ipynb')
    path.write_text(json.dumps(notebook, indent=1), encoding='utf8')
    (ROOT / 'configs' / (cfg['exp_id'] + '.yaml')).write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
    stamp.stamp_notebook(path, mode='minimal')
    print(path)
