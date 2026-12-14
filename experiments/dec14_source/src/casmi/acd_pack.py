"""Build the three local CASMI notebooks from the same user-provided control."""
import ast
import base64
import hashlib
import json
from pathlib import Path

from .locked_fusion_build import _cell, _encode, _unpack, _source, _replace, _qwen_code, PINS_QWEN
from .open_pack import _package

TITLES = {"A":"Acquisition-level fragment duels", "C":"Open retrieval and fragment duels",
          "D":"Public FPNet and DreaMS rank fusion"}
HYPOTHESES = {
    "A":"Evidence unique to one contender across acquisition conditions can correct a wrong leader in the first eight.",
    "C":"Recovering discarded structures, searching multiple adduct windows and generating new structures before a fragment duel can recover missing answers.",
    "D":"Agreement between two public searches with different training and retrieval pools can promote a correct answer missed by the incumbent.",
}


def prepare_search(code):
    code = _replace(code, "if len(candidates) == 25:", 'if len(candidates) == rule["window_depth"]:')
    code = _replace(code, '    catalogue = PubChemSearch(paths["prior"], bits)', '''    from frontier_search import PoolModel, retrieve
    catalogue = PubChemSearch(paths["prior"], bits)
    other = PoolModel(paths,device,bits) if job["rule"]["arm"]=="D" else None''')
    a,b = code.index("            logits = molecular_logits("),code.index("            searched += 1")
    return code[:a]+'''            evidence = retrieve(catalogue,model,other,frame,chem,v1engine,make_spectra,
                                molecular_logits,smiles_to_inchikey14,job["rule"])
            write_json(work/"proposals"/f"{mid}.json",evidence)
'''+code[b:]


def add_export(source):
    """Export earlier rankings without changing the pinned runner or any ranking."""
    line = next(s for s in source.splitlines() if s.startswith("MODULES['export_evidence.py'] ="))
    old = ast.literal_eval(line.split(" = ",1)[1])
    new = old.rstrip()+'''
    from itertools import zip_longest
    frontier = {}
    for mid in sorted(processed):
        lists = [scope["BASE"].get(mid,([],))[0], scope.get("PREFUSION_LISTS",{}).get(mid,[]),
                 scope.get("ENG",{}).get(mid,{}).get("smiles",[]),
                 scope.get("PC",{}).get(mid,{}).get("pc",[])]
        values = dict.fromkeys(str(s) for row in zip_longest(*(seq[:200] for seq in lists))
                               for s in row if isinstance(s,str) and s)
        frontier[mid] = list(values)[:200]
    (root/"exp205_frontier.json").write_text(json.dumps(frontier))
'''
    ast.parse(new)
    source = _replace(source, line, "MODULES['export_evidence.py'] = "+repr(new))
    sha = lambda t:hashlib.sha256(t.encode()).hexdigest()
    return _replace(source,sha(old),sha(new))


def base_code(cells,arm):
    code = {}
    for i,c in enumerate(cells):
        if c["cell_type"]!="code" or i in {7,8,9,37,39,40,41,42,43,45}:
            continue
        body = _source(c)
        if "b85decode" in body[:360]:
            body = _unpack(body,"b85decode")
            if hashlib.sha256(body.encode()).hexdigest() not in _source(c):
                raise ValueError(f"Source check failed at {i}")
        if i==11:
            if arm=="C":
                body=add_export(body)
            # Store the original notebook as UTF-8 bytes to avoid compressing base64 twice.
            line=next(t for t in body.splitlines() if t.startswith("FROZEN_B64 = "))
            raw=base64.b64decode(ast.literal_eval(line.split(" = ",1)[1]))
            code["frozen"]=raw.decode("utf8")
            body=_replace(body,line,"FROZEN_B64 = __import__('base64').b64encode(_acd['frozen'].encode()).decode()")
        if i==27:
            body=_replace(body,"            hits_count += 1\n",
                          "            hits_count += 1\n            if match_k14 and cand_mw is not None and best_q_nm > 0:\n              _acd_measured.add(str(mid))\n")
        if i==54:
            body=_unpack(body,"b64decode")
            if arm!="A":
                a=body.index("        _pool_p, = ")
                b=body.index("        _spec = _ig_ilu.spec_from_file_location('casmi_mass_conv_e143'")
                body=body[:a]+'''        _pool_p = exp193_control_assets["pool"] / "pool_meta.parquet"
        _annot_p = exp193_control_assets["prior"] / "pubchemlite_annotations.parquet"
        _chem_p = exp193_control_assets["models"] / "code/casmi/chem.py"
'''+body[b:]
        ast.parse(body,filename=f"base-{i}")
        code[str(i)]=body
    return code


def qwen_files(root):
    q = _qwen_code(json.loads((root/"notebooks/exp_192_exact0520-qwen123-exp164-icegl_v3.ipynb").read_bytes()))
    # Driver only prepares the mounted packages. No legacy overlay is invoked.
    driver=q["driver.py"].split("def generate():")[0]
    q["driver.py"]="\n".join(s for s in driver.splitlines() if not s.startswith(
        ("from casmi import apex_board","from casmi.exp192_overlay")))+"\nrun=Path(__file__).parent\n"
    for k in list(q):
        if k.startswith(("casmi/apex_","casmi/exp192_overlay","casmi/exp192_challenger")):
            del q[k]
    q["worker_boot.py"]=_replace(q["worker_boot.py"],'config.update(qwen_pkg=', '''import time
config["deadline"]=min(config["deadline"],time.monotonic()+config["budget"])
config.update(qwen_pkg=''')
    return q


START_QWEN = '''
# Keep both optional workers off the primary GPU. Queue generation after catalogue search.
_acd_qproc=None
_acd_qroot=EXP193_RUN/"qwen"
_acd_qroot.mkdir(exist_ok=True)
for _name,_body in _acd["qfiles"].items():
    _dest=_acd_qroot/_name
    _dest.parent.mkdir(exist_ok=True,parents=True)
    _dest.write_text(_body, encoding="utf8")
_ev=pd.read_parquet(ROOT/"frozen_candidate_evidence.parquet",columns=["molecule_id","processed","library_max"])
_ev=_ev[_ev.processed.eq(True)]
_maxima=_ev.groupby(_ev.molecule_id.astype(str)).library_max.max().to_dict()
_frame=pd.read_csv(ROOT/"submission.csv",dtype=str,keep_default_na=False)
_eligible=sorted((m for m,v in _maxima.items() if 0<=v<_acd_cfg["library_cutoff"] and m not in _locks),
                 key=lambda m:(_maxima[m],m))
if not IS_RERUN:
    _eligible=(_eligible or sorted(_maxima))[:_acd_cfg["qwen_smoke"]]
if _eligible:
    _final=_acd_qroot/"empty.csv"
    _final.write_text("molecule_id,smiles\\n")
    _job=dict(casmi_root=str(_acd_qroot),qwen_site=str(_acd_qroot/"wheels"),test_parquet=str(COMP/"test.parquet"),
              mids=_eligible,library_max={m:float(_maxima[m]) for m in _eligible},
              final_lists=str(_final),base_lists={m:s.split(";") for m,s in zip(_frame.molecule_id,_frame.smiles) if m in _eligible},
              worker_id=0,out_json=str(_acd_qroot/"out.json"),budget=_acd_cfg["qwen_seconds"],
              deadline=EXP193_START+8.38*3600,**_acd_cfg["qwen"])
    (_acd_qroot/"worker_config.json").write_text(json.dumps(_job))
    _queue="""import time,os,sys
from pathlib import Path
while not Path(sys.argv[1]).is_file() and time.monotonic()<float(sys.argv[2]):
    time.sleep(1)
if not Path(sys.argv[1]).is_file(): raise TimeoutError("Catalogue still running")
os.execv(sys.executable,[sys.executable,sys.argv[3]])"""
    with (_acd_qroot/"worker.log").open("w") as _log:
        _acd_qproc=subprocess.Popen([sys.executable,"-c",_queue,str(EXP193_RUN/"search_report.json"),
                    str(exp193_deadline),str(_acd_qroot/"worker_boot.py")],
                    env={**os.environ,"CUDA_VISIBLE_DEVICES":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"},
                    stdout=_log,stderr=subprocess.STDOUT)
print("Qwen targets",len(_eligible))
'''
END_QWEN = '''
_qstatus={"targets":len(_eligible),"status":"no_targets"}
if _acd_qproc is not None:
    try:
        _rc=_acd_qproc.wait(timeout=max(1,min(end-180,EXP193_START+8.42*3600)-time.monotonic()))
        _qstatus.update(status="finished" if _rc==0 else "worker_error",exit_code=_rc)
    except subprocess.TimeoutExpired:
        _acd_qproc.kill()
        _acd_qproc.wait()
        _qstatus.update(status="timeout")
    if (_acd_qroot/"out.json").is_file() and _qstatus["status"]=="finished":
        from collections import Counter
        _qsummary=json.loads((_acd_qroot/"out.json").read_text())
        _qstatus.update(completed=len(_qsummary["per_mol"]), outcomes=dict(Counter(r["status"] for r in _qsummary["records"])))
    else:
        _qstatus["detail"]=(_acd_qroot/"worker.log").read_text(errors="replace")[-1200:]
(ROOT/"exp205_generator.json").write_text(json.dumps(_qstatus,indent=2))
print("Qwen receipts",_qstatus)
'''


def prepare(root,cfg,source):
    arm=cfg["arm"]
    notebook=json.loads(source.read_bytes())
    base=notebook["cells"]
    reference=json.loads((root/"configs/exp_203.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=reference["sha256"]:
        raise ValueError("Wrong source revision")
    code=base_code(base,arm)
    prior,setup,start,end,worker=_package(root)
    kg=notebook["metadata"]["kaggle"]
    kg.update(isInternetEnabled=False,isGpuEnabled=True)
    src=root/"src/casmi"
    worker["exp193_merge.py"]=(src/"contender.py").read_text("utf8")
    worker["duel"]=(src/"duel_rank.py").read_text("utf8")
    setup=setup.splitlines()[3:]
    preamble="\n".join(setup).split("for filename, key in {")[0]
    files={"metric.py":worker["exp193_metric.py"],"merge.py":worker["exp193_merge.py"],
           "duel_rank.py":worker["duel"],"validator.py":worker["validator"]}
    if arm=="A":
        preamble=preamble[:preamble.index("if torch.cuda.device_count()")]+preamble[preamble.index("EXP193_RUN ="):]
        start='''import pandas as pd
exp193_job=dict(paths={"comp":str(COMP)},rule=_acd_cfg,live=bool(IS_RERUN),work=str(ROOT))
(EXP193_RUN/"job.json").write_text(json.dumps(exp193_job))
print("Fragment-only challenge ready")'''
        end=end.split("try:\n")[0]+end[end.rindex("subprocess.run("):]
    else:
        files.update({"search.py":prepare_search(worker["exp193_search.py"]),
                      "frontier_search.py":(src/"frontier_search.py").read_text("utf8"),
                      "challenge.py":worker["exp193_policy.py"]})
        cfg["weights"]=json.loads((root/"experiments/exp_202.json").read_text())["weights"]
        for d in prior["metadata"]["kaggle"]["dataSources"]:
            if d not in kg["dataSources"]:
                kg["dataSources"].append(d)
        preamble+="\ndef exp193_asset"+"\n".join(setup).split("def exp193_asset",1)[1]
        if arm=="D":
            preamble=_replace(preamble,'"pool_meta.parquet", "fp_bits.npy"', '"pool_meta.parquet", "pool_fp.npy", "fp_bits.npy"')
            preamble=_replace(preamble,'"code/casmi/chem.py", "code/casmi/fpnet.py"',
                              '"fe_D.pt", "code/casmi/dreams_model.py", "code/casmi/fpnet6.py", "code/casmi/chem.py", "code/casmi/fpnet.py"')
    if arm=="C":
        code["qfiles"]=qwen_files(root)
        for pin in PINS_QWEN:
            if not any(d["sourceId"]==pin for d in kg["dataSources"]):
                kg["dataSources"].append(dict(sourceType="datasetVersion",sourceId=pin))
        end=end[:end.rindex("subprocess.run(")]+END_QWEN+end[end.rindex("subprocess.run("):]
    code["workers"]=files
    for k,v in {**files,**code.get("qfiles",{})}.items():
        ast.parse(v,filename=k)
    code["setup"]=preamble.replace("Exp_203",cfg["exp_id"])+'''
(EXP193_RUN/"proposals").mkdir()
for _name,_body in _acd["workers"].items():
    (EXP193_RUN/_name).write_text(_body,encoding="utf8")
torch.manual_seed(_acd_cfg["seed"])
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
print("Offline worker files ready")'''
    code["start"]=start
    code["before"]=_source(prior["cells"][19])+"\n_acd_measured=set()"
    code["locks"]=_source(prior["cells"][21])+'''
_locks=sorted(_acd_measured|set(exp193_locks))
(EXP193_RUN/"extlib_locks.json").write_text(json.dumps(_locks))
print("Confirmed or changed reference leaders protected",len(_locks))
'''+(START_QWEN if arm=="C" else "")
    code["end"]=end+'''
print("Comparison archived",_acd_cfg["exp_id"],"elapsed seconds",round(time.monotonic()-EXP193_START))'''
    for k in ("setup","start","before","locks","end"):
        ast.parse(code[k],filename=k)
    return notebook,code


def build(root, config, source, dest, commit):
    import nbformat
    cfg = config.copy()
    notebook, code = prepare(root,cfg,source)
    arm, eid = cfg["arm"], cfg["exp_id"]
    src = notebook["cells"]
    cells=[]
    def add(name,body,kind="code"):
        cells.append(_cell(kind,body,eid+"-"+name))
    def run(k):
        return f"exec(compile(_acd[{k!r}], 'stage-{k}.py', 'exec'),globals())\nprint('Completed {k}', round(time.monotonic()-EXP193_START), 's')"
    resources = {
        "A":"The top eight are tested directly. The only possible ranking operation is a promotion within the original 25.",
        "C":"Gluzdov's fold-safe FPNet and PubChem search run alongside the base. The earlier candidate export and Exp_123 v2 Qwen worker join after the reference stage. Check exp205_generator.json for participation or fallback.",
        "D":"Gluzdov's fold-safe FPNet scores PubChem. Özer's DreaMS fine-tune scores the training and COCONUT pool. Both public searches must support an override. They may share information with the control."
    }[arm]
    add("intro", f"""# {eid} · {arm} · {TITLES[arm]}
J and Codex · 2026-12-13 · idea_23{int(eid[-1])+1}

**Hypothesis** {HYPOTHESES[arm]} {resources}

**Comparison** The supplied 0.526 pipeline runs before the decision step. Preserve measured hits and strong library support. See {eid}/control.csv, challenger.csv and comparison.json. The preview compares processed rows only and leaves the original file in place. Preview-only decisions on protected rows never change the predictions. A scoring rerun writes the challenger only after 25-slot metric validation. This is an experimental draft. No hidden accuracy estimate is available.

**Inputs and eligibility** See original credits below. Competition inputs, offline RDKit 2026.03.3 for metric identities. Original isolated forward workers use 2025.03.6. Inherited checkpoint provenance and reproduction records still require review before prize use. No NIST spectral data added.

**Runtime** Internet off. Good and recommended preview on two T4s, allow 1–3 hours. Better and Best full run on two T4s, target 6–8.85 hours including the control. Estimates only. Single-device L4, A100 and CPU are untested for the control and unsuitable for the dual-worker schedule.

Verdict pending.""","markdown")
    add("config",f'''import random, time, numpy as np
EXP193_START=time.monotonic()
CONFIG={cfg!r}
_acd_cfg=CONFIG
EXP193_CONFIG=dict(rule=CONFIG,search_end_hours=CONFIG["search_hours"], final_end_hours=CONFIG["end_hours"])
random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
print("Source commit", {commit!r}, CONFIG)''')
    add("setup",f"""import json as _cj, base64 as _cb, lzma as _cl
_acd=_cj.loads(_cl.decompress(_cb.b85decode({_encode(json.dumps(code))!r})))
"""+run("setup"))
    for i,c in enumerate(src):
        if i==45:
            add("analog",_source(c)+"\nprint('Original analog files verified')")
        if str(i) not in code:
            continue
        if i==27:
            add("capture",run("before"))
        add("stage-"+str(i),run(str(i)))
        if i==5:
            add("start",run("start"))
        if i==27:
            add("protect",run("locks"))
    add("attribution",_source(src[60]).replace("All code is unchanged from the public notebooks it comes from.",
        "Original control credits follow. This build adds a comparison stage and instrumentation."),"markdown")
    add("archive",run("end"))
    notebook.update(cells=cells,nbformat=4,nbformat_minor=5)
    nbformat.validate(nbformat.from_dict(notebook))
    encoded=json.dumps(notebook,ensure_ascii=False,separators=(",",":")).encode()
    if len(encoded)>=1_000_000:
        raise ValueError(f"Oversize Kaggle source {len(encoded)}")
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f"{eid}_{arm}.ipynb"
    path.write_bytes(encoded)
    return path,code


def smoke(root,cfg,code,archive):
    """Run the actual packaged CPU search over one visible query and a reduced index."""
    from tempfile import TemporaryDirectory
    import numpy as np
    import pandas as pd
    import subprocess
    import sys
    import shutil
    import time
    with TemporaryDirectory() as td:
        run=Path(td)
        prior=shutil.copytree(archive/"fixture",run/"fixture")
        np.save(prior/"pc_lpatent.npy",np.zeros_like(np.load(prior/"pc_lsid.npy")))
        for f,s in code["workers"].items():
            (run/f).write_text(s,encoding="utf8")
        (run/"proposals").mkdir()
        inputs=dict(prior=prior,comp=prior,pool=archive/"casmi26-v2-pool",
                    models=archive/"casmi26-v4b-models",fold=archive)
        target=str(pd.read_csv(prior/"sample_submission.csv",dtype=str).molecule_id.iloc[0])
        cfg=dict(cfg,weights=json.loads((root/"experiments/exp_202.json").read_text())["weights"])
        job=dict(paths={k:str(v.resolve()) for k,v in inputs.items()},targets=[target],work=str(run),live=True,
                 deadline=time.monotonic()+240,rule=cfg)
        (run/"job.json").write_text(json.dumps(job))
        def execute(cmd):
            proc=subprocess.run([sys.executable,*cmd],cwd=run,capture_output=True,text=True,timeout=270)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2200:])
            print(proc.stdout[-450:])
        stats={}
        if cfg["arm"]!="A":
            execute(["-c","import json,search; search.run_search(json.load(open('job.json')),device='cpu')"])
            info=json.loads((run/"proposals"/(target+".json")).read_text())
            stats.update(pc=[len(g) for g in info["pubchem"]],dreams=len(info["dreams"]))
            if not sum(stats["pc"]) or (cfg["arm"]=="D" and not stats["dreams"]):
                raise AssertionError(stats)
        if cfg["arm"]=="C":
            (run/"exp205_frontier.json").write_text(json.dumps({target:["CCO","CCN"]}))
        (run/"extlib_locks.json").write_text("[]")
        original=pd.DataFrame(dict(molecule_id=[target],smiles=[";".join("C"*i for i in range(1,26))]))
        original.to_csv(run/"submission.csv",index=False)
        original.assign(processed=True,library_max=.1).to_parquet(run/"frozen_candidate_evidence.parquet")
        execute(["merge.py"])
        report=json.loads((run/cfg["exp_id"]/"comparison.json").read_text())
        if report["counts"].get("evaluated")!=1 or not report["scored_rerun"]:
            raise AssertionError(report)
        stats.update(report["counts"])
        return stats


def record(root,work,cfg,path,commit,elapsed,stats):
    from datetime import datetime
    exp=cfg["exp_id"]
    arm=cfg["arm"]
    dest=root/"executed_experiments"/exp
    dest.mkdir(parents=True,exist_ok=True)
    archive=work/"executed_experiments"/exp
    archive.mkdir(exist_ok=True,parents=True)
    name=f"{exp}_build_{arm}__{datetime.now():%Y%m%d-%H%M%S}.ipynb"
    kg=json.loads(path.read_bytes())["metadata"]["kaggle"]
    if kg["isInternetEnabled"] or not kg["isGpuEnabled"]:
        raise ValueError("Incorrect offline GPU settings")
    receipt=dict(config=cfg,version=commit,elapsed_cpu_seconds=round(elapsed,2),fixture=stats,
                 file=path.name,archive=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 bytes=path.stat().st_size,sources=kg["dataSources"])
    report=root/"experiments"/(exp+"_build.json")
    report.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    note = {"A":"The fixture used artificial candidates. Synthetic ion tests separately verify a successful promotion and rejection of repeated conditions.",
            "C":"Fold-safe FPNet ran against the reduced catalogue. The Qwen worker was packaged but its GPU dependencies and weights were unavailable locally. Synthetic proposals exercise admission. Check exp205_generator.json for errors and actual coverage.",
            "D":"The FPNet and DreaMS public checkpoints ran on CPU against a reduced PubChem index and the local training/COCONUT pool. The two searches may share evidence with the control."}[arm]
    doc=f"""# {exp} · {TITLES[arm]}

J and Codex · 2026-12-13 · base {commit} · idea_23{int(exp[-1])+1} · CPU {elapsed:.1f} s against a 5–180 s estimate.

Hypothesis. {HYPOTHESES[arm]}

[Executed builder](../../notebooks/build_{exp}_{arm}.ipynb) · [Configuration](../../configs/{exp}.json) · [Build receipt and pins](../../experiments/{exp}_build.json). Frozen local copy at `data/executed_experiments/{exp}/{name}`. The generated Kaggle notebook stays local under `kaggle_drafts_acd/{path.name}` because it embeds upstream code and weights.

Local fixture. One visible demonstration molecule, a synthetic 25-entry starting list, plus a reduced index with zeroed patent counts where needed. {note} The final CSV passed metric-key validation. Changes on a synthetic starting list carry no accuracy information. C1, C2, C3, overall and leaderboard scores remain unknown.

Eligibility review, December 13. Inputs follow the project's Exp_189, Exp_192 and Exp_203 records and the host rulings. The builder reads the supplied upstream pipeline as source. No new external download. The actual scored pipeline still requires proof of inherited analog/scorer training provenance. The pinned metric uses RDKit 2026.03.3. Original isolated simulator workers use 2025.03.6. No score or prize clearance implied.

Verdict. Local package and fixture passed. Compare full runtime and actual candidate changes against the saved control before selecting a submission. Full Kaggle run pending.
"""
    (dest/"results.md").write_text(doc,encoding="utf8")
    log=root/"experiments/experiments.csv"
    if not any(line.startswith(exp+",") for line in log.read_text("utf8").splitlines()):
        with log.open("a",encoding="utf8",newline="") as f:
            f.write(f"{exp},2026-12-13,{commit},{TITLES[arm]},,,,,,,Local CPU fixture passed. No matched validation or leaderboard score.\n")
        with (root/"results.md").open("a",encoding="utf8",newline="") as f:
            f.write(f"- [{exp}](executed_experiments/{exp}/results.md) · {name} · {TITLES[arm]}. CPU package check only.\n")
    print("CPU package validated",stats,"\nSeconds",round(elapsed,1),"\nArchive",name)
    return archive/name
