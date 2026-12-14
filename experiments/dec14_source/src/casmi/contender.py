"""Post-rollback decisions for three independent Kaggle experiments."""
from collections import Counter
import math
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from rdkit import rdBase, Chem
from rdkit.Chem import rdMolDescriptors as rd

if __package__:
    from . import duel_rank as duel
    from .metric import smiles_to_inchikey14 as key
else:
    import duel_rank as duel
    from metric import smiles_to_inchikey14 as key


def check(raw):
    values = raw.split(";")
    keys = [key(s) for s in values]
    if len(keys)!=25 or not all(keys) or len(set(keys))!=25:
        raise ValueError("Control must contain 25 valid distinct metric identities")
    return dict(zip(keys,values))


def ensemble(base, info, cfg):
    pc = {row["key"]:info["structures"][row["key"]] for row in info["pubchem"][0]}
    dream = {row["key"]:row["smiles"] for row in info["dreams"]}
    sources = [base,pc,dream]
    ranks = [{k:i for i,k in enumerate(src,1)} for src in sources]
    scores = Counter()
    for rank, weight in zip(ranks,cfg["mix_weights"]):
        for k,r in rank.items():
            scores[k] += weight/(cfg["rrf_offset"]+r)
    order = sorted(scores,key=lambda k:(-scores[k],ranks[0].get(k,999),k))
    lead = next(iter(base))
    top = order[0]
    agrees = all(rank.get(top,999)<=cfg["leader_depth"] for rank in ranks[1:])
    promote = top!=lead and agrees and scores[top]>=cfg["leader_ratio"]*scores[lead]
    head = top if promote else lead
    values = {**pc,**dream,**base}
    selected = [head]
    for k in order:
        if k == head:
            continue
        if k not in base and scores[k] < cfg["tail_floor"]:
            continue
        selected.append(k)
        if len(selected)==25:
            break
    audit = dict(pubchem=len(pc),dreams=len(dream),shared=len(pc.keys() & dream.keys()),
                 promoted=promote, winner_ranks=[r.get(head) for r in ranks],
                 candidate_ranks=[r.get(top) for r in ranks], top_score=scores[top],base_score=scores[lead])
    if any(key(values[k]) != k for k in selected):
        raise ValueError("Identity mismatch in public predictions")
    return [values[k] for k in selected],audit


def expand(base, info, raw, record, groups, observed, cfg):
    """Reserve source coverage before applying the cheap fragment filter to the union."""
    candidates = {}
    def include(s,source,rank,ident=None):
        k = key(s)
        if not k or k in base or (ident and ident != k):
            return
        if k not in candidates:
            candidates[k] = [s,{}]
        candidates[k][1].setdefault(source,rank)
    proposals = [p for p in record.get("proposals",[]) if 0<=p["ppm_error"]<=cfg["ppm"]
                 and math.isfinite(p["judge_score"])]
    proposals.sort(key=lambda p:(-p["judge_score"],-p["count"],p["candidate_key"]))
    for i,p in enumerate(proposals[:cfg["frontier"]],1):
        include(p["smiles"],"qwen",i,p["candidate_key"])
    for i,s in enumerate(raw[:cfg["frontier"]],1):
        include(s,"upstream",i)
    for j,rows in enumerate(info["pubchem"]):
        for i,row in enumerate(rows,1):
            include(info["structures"][row["key"]],"pc"+str(j),i,row["key"])
    def prior(k):
        return sum((.5 if src in ("pc1","pc2") else 1.)/(4+r) for src,r in candidates[k][1].items())
    ranked = sorted(candidates,key=lambda k:(-prior(k),k))[:cfg["frontier"]]
    screened = []
    for k in ranked:
        s, sources = candidates[k]
        value = duel.screen(s,groups,observed+info["centers"],cfg)
        if value is not None:
            formula = rd.CalcMolFormula(Chem.MolFromSmiles(s))
            screened.append((value+.35*prior(k),k,formula,sources))
    screened.sort(key=lambda row:(-row[0],row[1]))
    # Include best generator, catalogue and upstream hypotheses, plus formula diversity.
    shortlist = {}
    for source in ["qwen","pc0","upstream"]:
        for row in screened:
            if source in row[3]:
                shortlist[row[1]]=row
                break
    for row in screened:
        if len(shortlist)>=cfg["extra"]:
            break
        if row[2] not in {x[2] for x in shortlist.values()} and len(shortlist)<4:
            shortlist[row[1]]=row
    for row in screened:
        if len(shortlist)>=cfg["extra"]:
            break
        shortlist[row[1]]=row
    picked = sorted(shortlist.values(),key=lambda row:(-row[0],row[1]))
    audit = dict(union=len(candidates), screened=len(ranked), mass_valid=len(screened),
                 generated=len(proposals), formula_count=len({x[2] for x in screened}),
                 windows=len(info["centers"]), extra_sources=[x[3] for x in picked])
    return [candidates[row[1]][0] for row in picked],audit


def decide(base, frame, info, raw, record, cfg):
    if cfg["arm"] == "D":
        return ensemble(base, info, cfg)
    groups,masses = duel.views(frame,cfg)
    original = list(base.values())
    audit = dict(acquisitions=len(groups))
    if sum(bool(energy) for _,energy in groups) < cfg["min_views"]:
        return original, dict(audit, reason="insufficient_acquisitions")
    pool = original[:cfg["depth"]]
    if cfg["arm"]=="C":
        extra,receipt = expand(base,info,raw,record,groups,masses,cfg)
        audit.update(receipt)
        pool += extra
    winner, pairs = duel.tournament(pool,groups,cfg)
    audit.update(direct=pairs, winner_index=winner, candidates=len(pool))
    if winner:
        s = pool[winner]
        return [s]+[a for a in original if key(a)!=key(s)][:24],audit
    if cfg["arm"]=="C" and extra:
        # An unseen challenger can enter second only by beating the actual runner-up.
        second, data = duel.tournament([original[1],*extra],groups,cfg)
        audit.update(second_index=second,second_direct=data)
        if second:
            return [original[0],extra[second-1],*original[1:24]],audit
    return original,audit


def merge(run, job):
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(rdBase.rdkitVersion)
    cfg = job["rule"]
    arm = cfg["arm"]
    root = Path(job["work"])
    out = root/cfg["exp_id"]
    out.mkdir(exist_ok=True)
    comp = Path(job["paths"]["comp"])
    ids = pd.read_csv(comp/"sample_submission.csv",dtype=str).molecule_id
    control = root/"submission.csv"
    shutil.copyfile(control,out/"control.csv")
    frame = pd.read_csv(control,dtype=str,keep_default_na=False)
    if (list(frame.columns)!=["molecule_id","smiles"] or not frame.molecule_id.is_unique
            or set(frame.molecule_id)!=set(ids)):
        raise ValueError("Unexpected prediction schema or molecule set")
    test = pd.read_parquet(comp/"test.parquet")
    scans = dict(tuple(test.groupby(test.molecule_id.astype(str),sort=True)))
    if set(scans)!=set(ids):
        raise ValueError("Spectra and sample IDs differ")
    ev = pd.read_parquet(root/"frozen_candidate_evidence.parquet",columns=["molecule_id","processed","library_max"])
    ev = ev[ev.processed.eq(True)]
    lib = ev.groupby(ev.molecule_id.astype(str)).library_max.max().to_dict()
    locks = set(json.loads((run/"extlib_locks.json").read_text()))
    upstream, qwen = {}, {}
    if arm=="C":
        upstream = json.loads((root/"exp205_frontier.json").read_text())
        qfile = run/"qwen"/"out.json"
        if qfile.is_file():
            qwen = json.loads(qfile.read_text())["per_mol"]
    rows, counts = [], Counter()
    for i,(mid,raw) in enumerate(frame.itertuples(index=False,name=None)):
        if i%20 == 0:
            print(arm, i, "/", len(ids), dict(counts), flush=True)
        if not job["live"] and mid not in lib:
            counts["preview_placeholder"]+=1
            continue
        base = check(raw)
        path = run/"proposals"/(mid+".json")
        similarity = float(lib.get(mid,np.nan))
        protected = mid in locks or not 0<=similarity<cfg["library_cutoff"]
        if protected:
            counts["protected"]+=1
            if job["live"]:
                continue
        if arm!="A" and not path.is_file():
            if not protected:
                counts["unsupported_mass"]+=1
            continue
        info = json.loads(path.read_text()) if arm!="A" else {}
        revised,audit = decide(base,scans[mid],info,upstream.get(mid,[]),qwen.get(mid,{}),cfg)
        text = ";".join(revised)
        new = check(text)
        changed = text!=raw
        lead_change = next(iter(new)) != next(iter(base))
        if protected:
            # Keep preview diagnostics separate from actual changes. This tests
            # the scorer even if all 12 preview controls have strong references.
            counts["preview_only_evaluated"]+=1
            counts["preview_only_would_change"]+=int(changed)
            rows.append(dict(molecule_id=mid,preview_only=True,changed=False,
                             would_change=changed,would_change_leader=lead_change,**audit))
            continue
        counts["evaluated"]+=1
        counts["changed"]+=int(changed)
        counts["leader_changes"]+=int(lead_change)
        counts["new_identities"]+=len(new.keys()-base.keys())
        frame.at[i,"smiles"] = text
        rows.append(dict(molecule_id=mid, changed=changed, leader_changed=lead_change, **audit))
    if sum(counts[k] for k in ["protected","evaluated","unsupported_mass","preview_placeholder"])!=len(ids):
        raise AssertionError("Unaccounted output rows")
    target = out/"challenger.csv"
    frame.to_csv(target,index=False)
    if job["live"]:
        from validator import validate
        validate(target,set(ids))
        if not frame.smiles.str.count(";").eq(24).all():
            raise ValueError("Incomplete candidates")
    result = dict(arm=arm,counts=dict(counts),molecules=rows,scored_rerun=job["live"],
                  qwen_records=len(qwen), config=cfg)
    (out/"comparison.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print("Decisions",dict(counts),"Qwen records",len(qwen),flush=True)
    if job["live"]:
        tmp = out/"verified.tmp"
        shutil.copyfile(target,tmp)
        tmp.replace(control)


if __name__=="__main__":
    run=Path(__file__).parent
    merge(run,json.loads((run/"job.json").read_text()))
