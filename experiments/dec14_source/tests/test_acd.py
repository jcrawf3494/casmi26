"""A, C and D decisions using synthetic ions and identities. No leaderboard data."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd

from casmi import duel_rank as duel
from casmi.contender import check, decide, ensemble, key
from casmi.acd_pack import add_export

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "COc1ccccc1OC(=O)CCO"
BASE = ["C"*n for n in range(10,35)]


def config(i):
    return json.loads((ROOT/f"configs/exp_{i}.json").read_text())


def measurements():
    m = Chem.MolFromSmiles(CANDIDATE)
    masses = duel.fragments(m,0)[:,0]
    exact = rd.CalcExactMolWt(m)
    ions = masses[(masses>40)&(masses<exact-5)] + duel.H
    assert len(ions)>=2
    return pd.DataFrame([dict(adduct="[M+H]+",precursor_mz=exact+duel.H,
        collision_energy_ev=[ce],ms2_mzs=ions,ms2_normalized_intensities=np.ones(len(ions)))
        for ce in [10,25]])


def test_a_reorders_only_existing_and_uses_unique_acquisitions():
    cfg = config(204)
    frame = measurements()
    slate = BASE[:4]+[CANDIDATE]+BASE[5:]
    base = check(";".join(slate))
    out, row = decide(base,frame,{},[],{},cfg)
    assert out[0]==CANDIDATE and set(out)==set(slate)
    assert row["direct"][4]["views"]==2
    repeat = frame.iloc[[0,0,0]]
    assert decide(base,repeat,{},[],{},cfg)[0]==slate
    with pytest.raises(ValueError):
        check(";".join(BASE[:-1]+[BASE[0]]))


def test_shared_ions_and_unknown_energy_cannot_vote():
    frame = measurements()
    cfg = config(204)
    p = duel.fragments(Chem.MolFromSmiles(CANDIDATE),96)
    assert duel.score_pair(p,p,duel.views(frame,cfg)[0],cfg)==(0.,0,0)
    frame["collision_energy_ev"] = [None,None]
    assert duel.score_pair(np.empty((0,2)),p,duel.views(frame,cfg)[0],cfg)[1]==0


@pytest.mark.parametrize("source",["qwen","upstream","pc1"])
def test_c_can_recover_an_outsider(source):
    frame = measurements()
    cfg = config(205)
    base = check(";".join(BASE))
    record, upstream = {}, []
    cand = key(CANDIDATE)
    info = dict(centers=[frame.iloc[0].precursor_mz-duel.H],pubchem=[[],[]],structures={})
    if source=="qwen":
        record["proposals"]=[dict(candidate_key=cand,smiles=CANDIDATE,ppm_error=.1,judge_score=3.,count=2)]
    if source=="upstream":
        upstream.append(CANDIDATE)
    if source=="pc1":
        info["pubchem"][1]=[dict(key=cand)]
        info["structures"][cand]=CANDIDATE
    result, audit = decide(base,frame,info,upstream,record,cfg)
    assert result==[CANDIDATE]+BASE[:-1]
    assert source in audit["extra_sources"][0]
    assert len(check(";".join(result)))==25
    info["centers"]=[]
    frame["precursor_mz"]+=2
    assert decide(base,frame,info,upstream,record,cfg)[0]==BASE


def test_d_requires_joint_support_to_override_leader():
    base = check(";".join(BASE))
    k = key(CANDIDATE)
    info = dict(pubchem=[[dict(key=k)]],structures={k:CANDIDATE},dreams=[])
    cfg = config(206)
    revised,_=ensemble(base,info,cfg)
    assert revised[0]==BASE[0]
    info["dreams"]=[dict(key=k,smiles=CANDIDATE)]
    revised,receipt=ensemble(base,info,cfg)
    assert receipt["promoted"] and receipt["winner_ranks"]==[None,1,1]
    assert revised[0]==CANDIDATE and len(set(revised))==25
    info["structures"][k]="N"
    info["dreams"]=[]
    with pytest.raises(ValueError):
        ensemble(base,info,cfg)


def test_extra_export_preserves_hash_and_interleaves_sources(tmp_path):
    src="import json\ndef export(scope,root):\n    processed={'x'}\n"
    digest=hashlib.sha256(src.encode()).hexdigest()
    code=add_export(f"MODULES['export_evidence.py'] = {src!r}\nSHA='{digest}'")
    module=ast.literal_eval(ast.parse(code).body[0].value)
    assert hashlib.sha256(module.encode()).hexdigest() in code
    space={}
    exec(module,space)
    space["export"](dict(BASE={"x":(["C","CC"],)},PC={"x":{"pc":["CO","CC"]}}),tmp_path)
    assert json.loads((tmp_path/"exp205_frontier.json").read_text())["x"]==["C","CO","CC"]


def test_preview_receipt_cannot_change_protected_rows(tmp_path):
    from casmi.contender import merge
    cfg=config(204)
    mid="demo"
    frame=measurements().assign(molecule_id=mid)
    frame.to_parquet(tmp_path/"test.parquet")
    text=";".join(BASE[:4]+[CANDIDATE]+BASE[5:])
    control=pd.DataFrame(dict(molecule_id=[mid],smiles=[text]))
    control.to_csv(tmp_path/"submission.csv",index=False)
    control.to_csv(tmp_path/"sample_submission.csv",index=False)
    control.assign(processed=True,library_max=.97).to_parquet(tmp_path/"frozen_candidate_evidence.parquet")
    (tmp_path/"extlib_locks.json").write_text("[]")
    merge(tmp_path,dict(rule=cfg,work=str(tmp_path),live=False,paths=dict(comp=str(tmp_path))))
    dest=tmp_path/"exp_204"
    receipt=json.loads((dest/"comparison.json").read_text())
    assert receipt["counts"]["preview_only_would_change"]==1
    assert not receipt["molecules"][0]["changed"]
    for p in [dest/"control.csv",dest/"challenger.csv",tmp_path/"submission.csv"]:
        assert pd.read_csv(p).smiles.iloc[0]==text


def test_alternative_centers_preserve_measured_adduct():
    from casmi.frontier_search import mass_windows
    class ChemStub:
        @staticmethod
        def neutral_mass(mz,adducts):
            return np.asarray(mz)-np.array([duel.ADDUCT[a][1] for a in adducts])
    test = measurements().assign(ionization_mode="positive")
    neutral=test.precursor_mz.iloc[0]-duel.H
    assert len(mass_windows(neutral,test,ChemStub,config(205)))==3
    assert mass_windows(neutral,test,ChemStub,config(206))==[neutral]
