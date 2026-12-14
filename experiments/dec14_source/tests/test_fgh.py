"""Structural, numerical and reduced CPU checks. No leaderboard accuracy estimates."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time

import pytest
import numpy as np
import pandas as pd

from casmi import fgh_pack, fgh_rank as fr

ROOT = Path(__file__).resolve().parents[1]


def config(i):
    return json.loads((ROOT/f"configs/exp_{i}.json").read_text())


def test_reference_and_controls():
    grid = np.arange(2048,dtype=float)
    negatives = list(fr.controls(grid,grid,2,42))
    assert all(np.array_equal(np.sort(x),grid) and not np.array_equal(grid,x) for x in negatives)
    assert not np.array_equal(*negatives)
    cfg = config(207)
    norm = fr.peaks(np.arange(40,50),np.ones(10),55,40)
    assert fr.cosine(norm,norm,cfg)==pytest.approx(1.)
    sparse = fr.peaks([40,41],[1,1],55,40)
    assert fr.cosine(sparse,sparse,cfg)<.5


def test_fixed_slots_shield_and_corroboration():
    def choice(shield,support=True):
        rows = [dict(key=k,score=1.-i*.1,formula="B" if i==1 else "A",ref=0.,compact=0.,
                     scratch=i,bits=i if support else 0.) for i,k in enumerate("abcd")]
        fr.challenge(rows,{0:0.,2:.15,3:.2},None,shield,config(207))
        return "".join(r["key"] for r in rows)
    assert choice(False)=="dbca"
    assert choice(True)=="abdc"
    assert choice(False,False)=="abdc"


def unpack(root, files):
    for name,body in files.items():
        p=root/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(body,encoding="utf8")


def execute_in(work,script):
    proc=subprocess.run([sys.executable,"-c",script],cwd=work,capture_output=True,text=True,timeout=300)
    assert proc.returncode==0,proc.stdout[-900:]+proc.stderr[-3000:]
    print(proc.stdout[-720:])


def test_actual_search(tmp_path):
    archive = ROOT/json.loads((ROOT/"configs/exp_202.json").read_text())["panel"]
    if not (archive/"fpnet_fold0.pt").exists():
        pytest.skip("local reduced catalogue needed")
    files,_=fgh_pack.bundle(ROOT,"H")
    work = tmp_path/"pc"
    unpack(work,files["catalogue"])
    prior=shutil.copytree(archive/"fixture",work/"fixture")
    (work/"proposals").mkdir()
    target=str(pd.read_parquet(prior/"test.parquet").molecule_id.iloc[0])
    inputs=dict(prior=prior,comp=prior,pool=archive/"casmi26-v2-pool",
                models=archive/"casmi26-v4b-models",fold=archive)
    cfg=dict(config(209),weights=json.loads((ROOT/"experiments/exp_202.json").read_text())["weights"])
    job=dict(paths={k:str(v.resolve()) for k,v in inputs.items()},targets=[target],
             work=str(work),live=True,deadline=time.monotonic()+280,rule=cfg)
    (work/"job.json").write_text(json.dumps(job))
    execute_in(work,"import json,search;search.run_search(json.load(open('job.json')),device='cpu')")
    record=json.loads((work/"proposals"/f"{target}.json").read_text())
    assert len(record["structures"])>=25
    print("Fold-0 public search",len(record["structures"]))


def test_packaged_worker(tmp_path):
    files,_=fgh_pack.bundle(ROOT,"H")
    work = tmp_path/"q"
    unpack(work,files["qwen"])
    for i in (207,208,209):
        (work/f"{i}.json").write_text(json.dumps(config(i)))
    execute_in(work,(ROOT/"tests/fgh_fixture.py").read_text("utf8"))


def test_offline_contract():
    for i,arm in enumerate("FGH",207):
        files,setup=fgh_pack.bundle(ROOT,arm)
        assert bool(files["catalogue"])==(arm!="F")
        assert "2026.03.3" in setup
        assert "base_lists" not in files["qwen"]["generator.py"]
        assert "driver.prepare()" in files["qwen"]["worker_boot.py"]
        assert set(config(i)["draws"])=={24,16,8}
