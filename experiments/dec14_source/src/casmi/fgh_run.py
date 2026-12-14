"""Offline independent ranking from competition spectra. No inherited candidate CSV."""
from collections import Counter
import json
import math
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import fgh_rank as ranker, sprint_data as sd, duel_rank
from .class3_judge import encode
from .class3_bench import formula_hypotheses
from .formula_v2 import corrected_mass
from .metric import smiles_to_inchikey14 as key
from .submission import validate


def retrieve(judge, z, mass, cfg):
    """Prescreen the pool, then rescore the entire union in full precision."""
    pool, device = judge.pool, judge.device
    idx = pool.window(mass, cfg["ppm"])
    if not len(idx) or z is None:
        return []
    with torch.inference_mode():
        scores = torch.stack([e[int(idx[0]):int(idx[-1])+1].float() @
                              torch.as_tensor(z[j],device=device) / c["temperature"]
                              for j,(e,(_,_,c)) in enumerate(zip(judge.emb,judge.models))])
        agg = scores.mean(0).cpu().numpy()
    return pool.frame.smiles.iloc[idx[np.argsort(-agg,kind="stable")[:cfg["shortlist"]]]].tolist()


def neural(judge, z, fp, rows, cfg):
    packed = np.stack([sd.chemistry(r["smiles"])[-1] for r in rows])
    bits = np.unpackbits(packed,axis=1).astype(np.float32)
    if z is None:
        for r in rows:
            r.update(scratch=0.,compact=0.,neural=0.,bits=0.)
        return
    tensors = torch.as_tensor(bits, device=judge.device)
    scores = {"compact":[],"qwen":[]}
    with torch.inference_mode():
        for j,(name,model,c) in enumerate(judge.models):
            value = model.candidates(tensors) @ torch.as_tensor(z[j],device=judge.device)
            scores[name.split("_")[0]].append(value.cpu().numpy()/c["temperature"])
    if any(len(x)!=2 for x in scores.values()):
        raise ValueError("Expected two compact and two scratch Qwen checkpoints")
    scratch, compact = (np.mean(scores[k], axis=0) for k in ("qwen","compact"))
    prob = np.clip(fp,1e-5,1.-1e-5)
    raw = bits @ np.log(prob/(1.-prob))
    if not np.isfinite([scratch,compact,raw]).all():
        raise ValueError("Non-finite neural evidence")
    a = cfg["scratch_weight"]
    for r,q,c,b in zip(rows,scratch,compact,raw):
        r.update(scratch=float(q),compact=float(c),neural=float(a*q+(1.-a)*c),bits=float(b))


def generate(gen, fp, hypotheses, relative, mass, cfg, until):
    made = {}
    samples = 0
    for j, formula in enumerate(hypotheses):
        remaining = cfg["draws"][j]
        while remaining and time.monotonic()<until:
            size = min(remaining,cfg["sample_batch"])
            strings = gen.sample(fp,formula,relative,size)
            remaining -= size
            samples += len(strings)
            for s in strings:
                if not s or len(s)>cfg["max_chars"] or "." in s or ";" in s or any(x.isspace() for x in s):
                    continue
                try:
                    k,t,m,f,*_ = sd.chemistry(s)
                except (ValueError,RuntimeError,OverflowError):
                    continue
                if k and f==formula and abs(m/mass-1)*1e6<=cfg["ppm"]:
                    made[k] = t
    return list(made.values()), samples


def assemble(pool, mass, local, references, pc, generated, formulas, cfg):
    """Join by official identity before ranking, preserving every source."""
    rows = {}
    def add(s,src,ref=0.,pc_score=0.,alternate=False,center=None):
        if not isinstance(s,str) or not s or ";" in s:
            return
        try:
            k,t,m,f,*_ = sd.chemistry(s)
        except (ValueError,RuntimeError,OverflowError):
            return
        if not k or key(t)!=k:
            return
        ppm = abs(m/(center or mass)-1.)*1e6
        filler = src=="nearest"
        if not filler and ppm>cfg["ppm"]:
            return
        if k not in rows:
            rows[k] = dict(key=k,smiles=t,formula=f,formula_rank=formulas.get(f,0),
                           sources=[],ref=0.,pc=0.,alternate=alternate,ppm=ppm,filler=filler)
        r = rows[k]
        if src not in r["sources"]:
            r["sources"].append(src)
        r["ref"] = max(r["ref"],float(ref))
        r["pc"] = max(r["pc"],float(pc_score))
        if not alternate:
            r["alternate"] = False
            r["ppm"] = abs(m/mass-1.)*1e6
    for s in local:
        add(s,"pool")
    for s,v in sorted(references.items(),key=lambda kv:-kv[1])[:cfg["ref_limit"]]:
        add(s,"measured",ref=v)
    for i,(center,window) in enumerate(zip(pc.get("centers",[]),pc.get("pubchem",[]))):
        for j,entry in enumerate(window[:cfg["window_depth"] if i==0 else cfg["alt_depth"]]):
            score = (1./(1.+j/cfg["pc_scale"])+float(entry["prob"]))/2
            add(pc["structures"][entry["key"]],"pubchem",pc_score=score,alternate=i>0,center=center)
    for s in generated:
        add(s,"generated")
    if len(rows)<25:
        pos = int(np.searchsorted(pool.mass,mass))
        section = np.arange(max(0,pos-150),min(len(pool.mass),pos+150))
        for j in section[np.argsort(abs(pool.mass[section]-mass),kind="stable")]:
            add(pool.frame.smiles.iloc[j],"nearest")
            if len(rows)>=25:
                break
    if len(rows)<25:
        raise ValueError("Pool could not supply 25 different valid metric identities")
    return list(rows.values())


def relatives(judge,z,mass,cfg):
    if z is None:
        return []
    return judge.relatives(z,mass,dict(seeds=cfg["relative_count"],relative_band_da=cfg["relative_da"]))


def compare(gen, rows, fp, background, rels, frame, shield, cfg):
    limit = 25 if cfg["arm"]=="F" else cfg["comparison_pool"]
    first = rows[0]
    positions = [i for i,r in enumerate(rows[:limit])
                 if r["formula"]==first["formula"] and not r["filler"]
                 and len(r["smiles"])<=cfg["max_chars"]][:cfg["duel_size"]]
    if len(positions)<2 or positions[0]!=0:
        return dict(reason="no_comparable_isomer")
    selection = [rows[i] for i in positions]
    blocked = {r["key"] for r in selection}
    relative = next((s for s in rels if key(s) not in blocked and len(s)<=cfg["max_chars"]),None)
    values = ranker.specificity(gen,selection,fp,background,relative,cfg)
    return ranker.challenge(rows,dict(zip(positions,values)),frame,shield,cfg)


def query(mid,frame,refs,pc,judge,gen,model,fcfg,background,cfg,until):
    torch.manual_seed(cfg["seed"]+zlib.crc32(mid.encode()))
    ids = judge.view.groups.get(mid)
    z,fp,mass = None,None,np.nan
    if ids is not None:
        z,fp = encode(judge.models,judge.view,ids,judge.device)
        mass = corrected_mass(judge.view,ids,fcfg)
    if not math.isfinite(mass) or mass<=0:
        _,observed = duel_rank.views(frame,cfg)
        mass = float(np.median(observed if observed else frame.precursor_mz))
    if not math.isfinite(mass) or mass<=0:
        raise ValueError(f"No usable precursor for {mid}")
    formulas = {}
    if z is not None:
        h = formula_hypotheses(model,judge.view,{mid:ids},{mid:mass},fcfg,judge.device)
        formulas = {r.formula:int(r.rank) for r in h.sort_values("rank").head(cfg["hypotheses"]).itertuples()}
    local = retrieve(judge,z,mass,cfg)
    rels = relatives(judge,z,mass,cfg)
    generated, samples = [],0
    if cfg["arm"]!="F" and fp is not None and formulas:
        generated,samples = generate(gen,fp,formulas,rels[0] if rels else None,mass,cfg,until)
    rows = assemble(judge.pool,mass,local,refs,pc,generated,formulas,cfg)
    neural(judge,z,fp,rows,cfg)
    shield = ranker.rank(rows,cfg)
    original = [r["key"] for r in rows[:25]]
    detail = {}
    if cfg["arm"]!="G" and fp is not None and time.monotonic()<cfg["deadline"]:
        detail = compare(gen,rows,fp,background,rels,frame,shield,cfg)
    final = rows[:25]
    if shield and final[0]["key"]!=original[0]:
        raise AssertionError("Lost protected leader")
    after = [r["key"] for r in final]
    if cfg["arm"]=="F" and set(original)!=set(after):
        raise AssertionError("F must preserve candidate membership")
    unique = [r for r in rows if r["sources"]==["generated"]]
    record = dict(molecule_id=mid,neutral_mass=mass,encoded=z is not None,formulas=formulas,
                  protected=shield,samples=samples,generated=len(generated),novel=len(unique),
                  generated_in_25=sum(r["sources"]==["generated"] for r in final),
                  generated_first=final[0]["sources"]==["generated"],pool_size=len(rows),
                  changed=original!=after,leader_change=original[0]!=after[0],before=original,
                  after=after,decision=detail,ranked=final,
                  budget_stop=bool(samples<sum(cfg["draws"][:len(formulas)]) and
                                   cfg["arm"]!="F" and time.monotonic()>=until))
    return [r["smiles"] for r in final],record


def run(cfg,judge,gen,model,fcfg,test,refs,pc_dir,output):
    groups = {str(mid):g for mid,g in test.groupby("molecule_id",sort=True)}
    population = judge.pool
    indices = np.linspace(0,len(population.mass)-1,min(len(population.mass),4096),dtype=int)
    background = population.fps(indices).mean(axis=0)
    stats, results = Counter(),{}
    start = time.monotonic()
    sample = min(len(groups),max(1,math.ceil(.015*len(groups))))
    with (output/"evidence.jsonl").open("w",encoding="utf8") as log:
        for i,(mid,frame) in enumerate(tqdm(groups.items(),desc="Molecule rankings")):
            if time.monotonic()>=cfg["deadline"]:
                raise TimeoutError("Search exceeded budget. No partial submission.")
            pc_path = pc_dir/f"{mid}.json"
            pc = json.loads(pc_path.read_text()) if pc_path.is_file() and cfg["arm"]!="F" else {}
            values,rec = query(mid,frame,refs.get(mid,{}),pc,judge,gen,model,fcfg,background,cfg,
                               cfg["deadline"]-cfg["reserve_seconds"])
            if len(values)!=25 or len({key(s) for s in values})!=25 or not all(key(s) for s in values):
                raise ValueError(f"Invalid final row for {mid}")
            results[mid] = ";".join(values)
            log.write(json.dumps(rec,allow_nan=False)+"\n")
            log.flush()
            stats.update({k:int(rec[k]) for k in ("encoded","protected","changed","leader_change",
                          "samples","generated","novel","generated_in_25","generated_first","budget_stop")})
            stats["scored_duels"] += int(bool(rec["decision"].get("duels")))
            stats["pubchem_queries"] += int(bool(pc.get("structures")))
            stats["rows"] += 1
            if i+1==sample:
                print("Timed molecules",sample,"projected ranking seconds",round((time.monotonic()-start)*len(groups)/sample),flush=True)
    if not stats["encoded"] or (cfg["arm"]!="F" and not stats["samples"]):
        raise RuntimeError(f"No usable model coverage: {stats}")
    if cfg["arm"]!="F" and not stats["pubchem_queries"]:
        raise RuntimeError("No PubChem candidates returned")
    temp = output/"pending.csv"
    pd.DataFrame(results.items(),columns=["molecule_id","smiles"]).to_csv(temp,index=False)
    validate(str(temp),set(groups))
    (output/"receipt.json").write_text(json.dumps(stats,indent=2))
    print("Validated",dict(stats),flush=True)
    return stats
