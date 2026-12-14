"""Offline notebook materialization. Only source, configuration and attribution are embedded."""
import ast
import hashlib
import json
from pathlib import Path
from .locked_fusion_build import _cell, _encode, _replace, PINS_QWEN
from .acd_pack import qwen_files, prepare_search
from .open_pack import _package

TITLE = {"F":"Conditional Qwen scoring on a fixed list",
         "G":"Open retrieval with trained and generated candidates",
         "H":"Open retrieval with Qwen likelihood and diagnostic fragments"}
HYP = {"F":"The change in conditional likelihood under matched fingerprint controls can separate isomers on an independently retrieved list of 25.",
       "G":"Scoring measured references, the Exp_076 pool, Exp_202 PubChem retrieval and Exp_123 proposals together can recover correct leaders before truncation.",
       "H":"Combining G with conditional likelihood and multi-acquisition fragment evidence can correct uncertain leaders, including candidates beyond rank 25."}

BOOT = '''
import json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3"
import driver
root = Path(__file__).parent
cfg = json.loads((root/"worker_config.json").read_text())
driver.prepare()
from casmi.fgh_rank import references
import pandas as pd
test = pd.read_parquet(cfg["test_parquet"])
test["molecule_id"] = test.molecule_id.astype(str)
refs = references(Path(cfg["test_parquet"]).with_name("train.parquet"),
                  dict(list(test.groupby("molecule_id",sort=True))),cfg)
(root/"references.json").write_text(json.dumps(refs))
print("Measured reference coverage",len(refs),"/",test.molecule_id.nunique(),flush=True)
if cfg["arm"]!="F":
    report = Path(cfg["catalogue"])/"search_report.json"
    while not report.is_file():
        if time.monotonic() >= cfg["search_deadline"]:
            raise TimeoutError("Catalogue worker deadline")
        time.sleep(2)
    print("Search receipt",report.read_text(),flush=True)
cfg.update(qwen_pkg=json.loads((root/"packages.json").read_text())["qwen"],
           edit_pkg=json.loads((root/"packages.json").read_text())["edit"])
(root/"worker_config.json").write_text(json.dumps(cfg))
os.execv(sys.executable,[sys.executable,str(root/"generator.py"),str(root/"worker_config.json")])
'''

MAIN = '''
    from casmi.fgh_run import run
    path = Path(cfg["casmi_root"])
    refs = json.loads((path/"references.json").read_text())
    print("Loaded",len(judge.models),"retrievers and generator in",load_s,"s",flush=True)
    run(cfg,judge,gen,f_model,f_cfg,test_df,refs,Path(cfg["catalogue"])/"proposals",Path(cfg["output"]))


if __name__=="__main__":
    import random
    from rdkit import rdBase
    assert rdBase.rdkitVersion == "2026.03.3"
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    main()
'''

SETUP = '''
import base64, hashlib, json, lzma, os, random, subprocess, sys, tempfile, time
from pathlib import Path
START = time.monotonic()
assert os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "Run offline on Kaggle"
os.environ.update(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import numpy as np, torch
random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
required = 1 if CONFIG["arm"]=="F" else 2
if torch.cuda.device_count()<required:
    raise RuntimeError("Select two T4 GPUs for G/H or at least one GPU for F")
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
OUT = WORK/CONFIG["exp_id"]
OUT.mkdir(exist_ok=True)
RUN = Path(tempfile.mkdtemp(prefix=CONFIG["exp_id"]+"_"))
EXP193_RUN = RUN
PC, Q = RUN/"catalogue", RUN/"qwen"
(PC/"proposals").mkdir(parents=True)
competition = [p.parent for p in INPUT.rglob("test.parquet") if
               "enveda-casmi26" in str(p.parent).lower() and (p.parent/"train.parquet").exists()]
if len(competition)!=1:
    raise FileNotFoundError(f"Attach the CASMI competition. Found {competition}")
COMP = competition[0]
print("Device",torch.cuda.get_device_name(0),"source",CONFIG["commit"],"competition",COMP)
'''

EXECUTE = '''
# Keep the public FPNet package in a different process and import path.
import pyarrow.parquet as pq
ids = sorted(set(map(str,pq.read_table(COMP/"test.parquet",columns=["molecule_id"]).column(0).to_pylist())))
job = dict(CONFIG, test_parquet=str(COMP/"test.parquet"), casmi_root=str(Q), qwen_site=str(Q/"wheels"),
           output=str(OUT), catalogue=str(PC), mids=ids, deadline=START+3600*CONFIG["end_hours"],
           search_deadline=START+3600*CONFIG["search_hours"])
(Q/"worker_config.json").write_text(json.dumps(job))
workers = {}
def launch(name, cmd, gpu):
    with (OUT/(name+".log")).open("w") as log:
        workers[name]=subprocess.Popen([sys.executable,"-u",*map(str,cmd)],stdout=log,stderr=subprocess.STDOUT,
                                  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED="1"))
try:
    if job["arm"]!="F":
        search = dict(paths={k:str(v) for k,v in dict(exp193_assets,comp=COMP).items()},
                      targets=ids,rule=CONFIG,deadline=job["search_deadline"],live=True,work=str(PC))
        (PC/"job.json").write_text(json.dumps(search))
        launch("pubchem",[PC/"search.py",PC/"job.json"],1)
    launch("ranking",[Q/"worker_boot.py"],0)
    while True:
        codes = {k:p.poll() for k,p in workers.items()}
        for name,rc in codes.items():
            if rc not in (None,0):
                tail=(OUT/(name+".log")).read_text(errors="replace")[-3400:]
                raise RuntimeError(f"{name} exited {rc}\\n{tail}")
        if all(rc==0 for rc in codes.values()):
            break
        if time.monotonic()>=job["deadline"]+120:
            raise TimeoutError("Hard deadline. No incomplete submission.")
        for name,rc in codes.items():
            if rc is None:
                with (OUT/(name+".log")).open("rb") as f:
                    f.seek(max(0,f.seek(0,2)-260))
                    print(name,round(time.monotonic()-START),"s",f.read().decode(errors="replace").strip()[-180:],flush=True)
        time.sleep(20)
finally:
    for process in workers.values():
        if process.poll() is None:
            process.kill()
            process.wait()
print("Ranking complete",json.loads((OUT/"receipt.json").read_text()))
'''

FINISH = '''
import csv
report=json.loads((OUT/"receipt.json").read_text())
if report["rows"]!=len(ids):
    raise ValueError("Coverage mismatch")
with (OUT/"pending.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(ids) and sorted(r["molecule_id"] for r in rows)==ids
assert all(len(r["smiles"].split(";"))==25 for r in rows)
if CONFIG["arm"]!="F":
    report["catalogue"]=json.loads((PC/"search_report.json").read_text())
report.update(elapsed=round(time.monotonic()-START,1),gpu=torch.cuda.get_device_name(0),config=CONFIG,
              sha256=hashlib.sha256((OUT/"pending.csv").read_bytes()).hexdigest())
(OUT/"run.json").write_text(json.dumps(report,indent=2))
(OUT/"results.md").write_text(f'# {CONFIG["exp_id"]}\\n\\n{report["rows"]} molecules in {report["elapsed"]} seconds on {report["gpu"]}. C1, C2, C3, overall and leaderboard scores unavailable. See run.json and evidence.jsonl.\\n')
(OUT/"experiments.csv").write_text("exp_id,rows,seconds,c1,c2,c3,overall\\n"+f'{CONFIG["exp_id"]},{report["rows"]},{report["elapsed"]},,,,\\n')
(OUT/"pending.csv").replace(WORK/"submission.csv")
print("Archived",OUT,"submission.csv",report["sha256"],report["gpu"],report["elapsed"],"seconds")
'''


def bundle(root, arm):
    q = qwen_files(root)
    gen = q["generator.py"].split('    base_lists = cfg["base_lists"]')[0]
    assert "gen.base.eval()" in gen and "def main():" in gen
    q["generator.py"] = gen + MAIN
    q["worker_boot.py"] = BOOT
    # No inherited proposal or insertion policy is used.
    q["driver.py"] = q["driver.py"].split('    for field in ("generator", "policy"):')[0]+'''
    _exp192_prepare_qwen_site(qwen, edit, run/"wheels", state_file)
    (run/"packages.json").write_text(json.dumps(dict(qwen=str(qwen), edit=str(edit))))

run=Path(__file__).parent
'''
    q["generator.py"] = q["generator.py"].replace('    policy = dict(manifest["policy"])','')
    for module in ["fgh_rank","fgh_run","duel_rank"]:
        q[f"casmi/{module}.py"]=(root/f"src/casmi/{module}.py").read_text("utf8")
    prior, setup, _, _, worker = _package(root)
    wheel = setup[setup.index("# Install the competition"):].split("verified in the kernel and a fresh Python process")[0]+'verified in the kernel and a fresh Python process")\n'
    assets, pc = "",{}
    if arm!="F":
        assets = setup[setup.index("def exp193_asset"):setup.index("# The inherited formula")]
        assets = assets.replace('"pc_lpmid.npy", "pc_lpatent.npy",','"pc_lpmid.npy",')
        search = prepare_search(worker["exp193_search.py"])
        search = _replace(search,'self.patents = np.load(directory / "pc_lpatent.npy", mmap_mode="r")',
                          '''patent_file = directory / "pc_lpatent.npy"
        print("Patent count feature present",patent_file.is_file(),flush=True)
        self.patents = (np.load(patent_file,mmap_mode="r") if patent_file.exists()
                        else np.broadcast_to(np.array(0.), self.mass.shape))''')
        search = _replace(search,'            if time.monotonic() >= deadline:\n                break',
                          '            if time.monotonic() >= deadline:\n                raise TimeoutError("Incomplete PubChem search")')
        pc={"search.py":search,"metric.py":q["casmi/metric.py"],"challenge.py":worker["exp193_policy.py"],
            "frontier_search.py":(root/"src/casmi/frontier_search.py").read_text("utf8")}
    for k,s in {**pc,**q}.items():
        ast.parse(s,filename=k)
    return {"catalogue":pc,"qwen":q},wheel+assets


def header(cfg):
    arm=cfg["arm"]
    more="" if arm=="F" else """
Also attach Ahmed Berat Özer's casmi26-v4b-models v4 and casmi26-v2-pool v1, plus Dmitrii Gluzdov's casmi26-fold-safe-fpnet v5 and casmi26-pubchem-popularity-prior v13. Uses Özer MIT inference code, fold-0 competition weights, PubChem structure and documentation data credited to the U.S. National Library of Medicine, and Exp_202 retrieval weights. No V4B prediction file is read.
"""
    plan=("Good T4 ~1–3 h, Better L4 ~0.7–2 h, Best A100 ~0.4–1 h. Recommend T4." if arm=="F"
          else "Good 2×T4 ~3–8 h recommended, Better 2×L4 ~2–5 h, Best 2×A100 ~1–3 h. One GPU unsupported for the parallel worker.")
    return f"""# {cfg['exp_id']} · {arm} · {TITLE[arm]}

J · 2026-12-13 · idea_{cfg['idea']}

**Hypothesis.** {HYP[arm]} Use the records to check coverage and candidate changes before interpreting a leaderboard result.

**Attach.** Enveda CASMI 2026 competition, metric/rdkit-2026-3-3-wheel, casmi26-edit-pilot-v1 and casmi26-exp123-qwen-v2. Exp_076 models and the structure pool are in edit-pilot. Exp_122 formula and Exp_123 LoRA weights are in the Qwen package.
{more}
**Eligibility.** Competition spectra and our trained models, COCONUT CC BY 4.0, Qwen3-0.6B Apache 2.0 under the project's existing upstream provenance assumption, RDKit 2026.03.3 BSD. See PROJECT_STATE.md. No new downloads. Qwen pretraining data is undisclosed.

**Runtime.** Kaggle internet off. CPU infeasible for a full run. {plan} Planning estimates only. Check ranking.log for the timed projection. Run every cell in order in a fresh session.

**Outputs.** submission.csv, {cfg['exp_id']}/run.json, evidence.jsonl, worker logs and run records. Kaggle Save Version archives the executed notebook. No labeled CV or leaderboard prediction.

Verdict:
"""


def build(root,cfg,commit):
    cfg = dict(cfg,commit=commit)
    arm=cfg["arm"]
    if arm!="F":
        cfg["weights"]=json.loads((root/"experiments/exp_202.json").read_text())["weights"]
    files,setup=bundle(root,arm)
    payload=json.dumps(files,sort_keys=True)
    digest=hashlib.sha256(payload.encode()).hexdigest()
    setup = SETUP+setup+f'''
data=lzma.decompress(base64.b85decode({_encode(payload)!r}))
assert hashlib.sha256(data).hexdigest()=={digest!r}
for folder,files in json.loads(data).items():
    for filename,source in files.items():
        path=RUN/folder/filename
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source,encoding="utf8")
print("Verified offline source",len(data),"bytes")
'''
    sources = [143318,19518628,*PINS_QWEN]
    if arm!="F":
        sources.extend([19845497,21057797,21320784,20021505])
    kg=dict(accelerator="nvidiaTeslaT4",isInternetEnabled=False,isGpuEnabled=True,
            language="python",sourceType="notebook",dataSources=[
            dict(sourceType="competition" if s==143318 else "datasetVersion",sourceId=s) for s in sources])
    cells=[_cell("markdown",header(cfg),"overview"),_cell("code","CONFIG = "+repr(cfg)+'\nprint(CONFIG)',"config"),
           _cell("code",setup,"setup"),_cell("code",EXECUTE,"predict"),_cell("code",FINISH,"archive")]
    book=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kaggle=kg,
               kernelspec=dict(name="python3",display_name="Python 3",language="python")))
    import nbformat
    nbformat.validate(nbformat.from_dict(book))
    path=root/"notebooks"/f'{cfg["exp_id"]}_{arm}.ipynb'
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False)+"\n",encoding="utf8")
    assert path.stat().st_size<1_000_000
    print("Built",path.name,path.stat().st_size,"bytes",len(sources),"sources",digest[:12])
    return path
