"""Author the three local notebook deliverables from the project template."""
import copy
import json
from pathlib import Path
from pprint import pformat
import runpy
from casmi import stamp

ROOT=Path(__file__).parent
BASE=json.loads((ROOT.parent/'wildcard_recovery_20261026/configs/exp_046_v2.yaml').read_text())
BASE.update(revision='v1',precision='fp32',metadata_backend='pandas',minimum_c2_gain=.02,
            own_seeds=0,wide_seeds=0,neighbor_seeds=0,proposal_workers=1,max_atoms=200)

SETUP='''# [cell 02] SETUP — guarded Colab, pinned chemistry, current CUDA PyTorch
import sys, time, subprocess
T_START=time.time()
ON_COLAB = os.path.exists('/var/colab/hostname')
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
RUNTIME = 'kaggle' if ON_KAGGLE else 'colab' if ON_COLAB else 'local'
print(f'Runtime: {RUNTIME}; Colab marker={ON_COLAB}; Kaggle marker={ON_KAGGLE}')
assert RUNTIME == CONFIG['runs_on'], 'Open this notebook in Colab.'
from google.colab import drive
drive.mount('/content/drive')
subprocess.run([sys.executable,'-m','pip','install','-q',*CONFIG['dependency_pins']],check=True)
import casmi, rdkit, pandas as pd
from tqdm.auto import tqdm
from casmi import paths, external_pool as xp, large_gain_common as lg
assert paths.ENV == CONFIG['runs_on']
assert casmi.__file__.startswith(_casmi_root)
assert rdkit.__version__ == '2026.03.3'
assert torch.cuda.is_available(), 'Select a CUDA GPU. A100 + High-RAM recommended.'
DEV='cuda'
HARDWARE=dict(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
              gpu_gb=torch.cuda.get_device_properties(0).total_memory/1024**3,
              cpus=os.cpu_count())
CONFIG['runtime_versions']=dict(python=sys.version.split()[0],torch=torch.__version__,
                                rdkit=rdkit.__version__,pandas=pd.__version__,numpy=np.__version__)
POLICY_CHECK=xp.check_external_policy(CONFIG)
PROGRESS=lambda it,**kw:tqdm(it,miniters=CONFIG['tqdm_miniters'],**kw)
print('[cell 02 done]',HARDWARE,CONFIG['runtime_versions'],POLICY_CHECK,'source',CASMI_STAMP)
'''

INPUTS='''## Existing inputs and run contract

All three notebooks use the **completed local wildcard exp_046 v1** export. This is distinct from GitHub's separately numbered fingerprint/formula experiments. No recovery-v2 result or new weights are needed before starting.

Keep these existing files under `MyDrive/casmi26/`:

```
data/competition/train.parquet
ckpts/exp_004/canonical_keys.parquet
ckpts/exp_004/canonical_keys.meta.json
ckpts/exp_004/fold_assignments.parquet
candidates/casmi26-coconut-pool/coconut_pool.parquet
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/run_identity.json
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/split_manifest.json
ckpts/exp_046/v1/3ba983f5e4cfe47c2996/casmi26-wildcard-sudoku/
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
```

The source is embedded in generated cell 00. Upload this individual notebook to Colab, select A100 + High-RAM, and run all cells. Setup retains the installed CUDA PyTorch build and installs only the listed ordinary Python dependencies. It never clones GitHub or downloads model/data assets. Input hashes and original key convention are checked before use. The old run's graph-parser runtime hotfix was not captured in its stamp; the corrected null guard is included here and existing rejected cache entries stay rejected.

Each notebook writes into its own `ckpts/exp_NNN/v1/<digest>/` and archives under `executed_experiments/exp_NNN/`. Same source, CONFIG, software and inputs reuse checkpoints; changed identities create another folder. Keep the parent directory intact. Download the executed notebook with outputs even if automatic archiving succeeds. No notebook uploads, submits or modifies Git.

## Evaluation boundaries and the 0.7 target

Training uses the original non-NP training identities; calibration uses the original 96 non-NP molecules. Every NP-example identity, including cross-library copies, stays out of supervised training. The 240 NP identities have already informed this research direction, so the NP report is **iterative development**, not a fresh holdout.

C1 withholds distinct peak-array spectra and verifies a reference survives quality/deduplication filters. C2 withholds target labelled spectra and keeps COCONUT structures as they are. Deleted-C3 additionally excludes all target identities from database/seed access. Deletion is not proof of PubChem novelty. Candidate screening is frozen: a union of the two existing seed shortlists and their mean, plus legitimate library candidates. Missing truths are never inserted into evaluation slates. Scored candidates must satisfy precursor/adduct mass constraints; off-mass padding is appended after scoring and never seeds chemistry.

Report MRR@25, top-1/top-3, reach, paired controls and cost on library-present answers. Calibration selects policies before NP reporting. The assumed 16/45/39 class mix and alternatives are only scenario arithmetic. None is an identified hidden mix or a leaderboard forecast. These experiments are aggressive probes toward **0.7**, with no demonstrated feasibility yet. Training and inference speed here also do not certify the future Kaggle ≤9-hour/offline submission budget; packaging is a later reviewed step.
'''


def cell(source,kind):
    value=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':value.update(execution_count=None,outputs=[])
    return value


def main():
    template=json.loads((ROOT/'notebooks/templates/exp_template.ipynb').read_text(encoding='utf-8'))
    for path in sorted((ROOT/'specs').glob('exp_*.py')):
        spec=runpy.run_path(str(path))
        cfg=dict(BASE,**spec['EXTRA_CONFIG'])
        config='# [cell 01] CONFIG — all tunables, immutable parent model configuration loaded separately\nCONFIG = '+pformat(cfg,sort_dicts=False,width=110)
        config+='''
import os, random, numpy as np, torch
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed']);torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(CONFIG['deterministic'])
torch.set_float32_matmul_precision(CONFIG['float32_matmul_precision'])
print('[cell 01 done]',CONFIG)
'''
        context='''# [cell 03] AUTHENTICATED CONTEXT — own saved models, fixed split, shared evaluation contract
CTX=lg.open_context(paths,CONFIG,CASMI_STAMP,DEV,PROGRESS)
print('[cell 03 done]',CTX['out'],'training keys',len(CTX['train_keys']))
'''
        sections=spec['SECTIONS']
        code_count=4+sum(kind=='code' for kind,_ in sections)
        final=f'''# [cell {code_count:02d}] LOG / ARCHIVE — preserve measured results and executed record
lg.finish(CTX,METRICS,T_START,HARDWARE)
print('[cell {code_count:02d} done] Download the executed notebook WITH OUTPUTS for review.')
'''
        nb=copy.deepcopy(template)
        nb['cells']=[cell(spec['HEADER'],'markdown'),cell(config,'code'),cell(SETUP,'code'),
                     cell(INPUTS,'markdown'),cell(context,'code')]+[cell(text,kind) for kind,text in sections]+[cell(final,'code')]
        for i,c in enumerate(nb['cells']):c['id']=f'{cfg["exp_id"]}-large-gain-{i}'
        target=ROOT/'notebooks'/f'{cfg["exp_id"]}_{cfg["slug"]}.ipynb'
        target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
        stamp.stamp_notebook(target)
        (ROOT/'configs'/f'{cfg["exp_id"]}.yaml').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
        print('Built',target)


if __name__=='__main__':main()
