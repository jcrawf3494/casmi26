"""Own bounded molecular-formula enumeration and spectrum-conditional scoring, no SIRIUS.

True formula is accessed for training/evaluation labels ONLY, never a query feature.
"""
from __future__ import annotations
import re
import os
from pathlib import Path
import numpy as np

ELEMENTS=('C','H','N','O','S','P','F','Cl','Br')
MASS=np.array([12.,1.007825032,14.003074004,15.99491462,31.97207117,
               30.973761998,18.998403163,34.96885268,78.9183376],dtype=float)
PAT=re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(formula):
    if not isinstance(formula,str):return None
    matches=PAT.findall(formula)
    if not matches or ''.join(a+b for a,b in matches)!=formula:return None
    out=np.zeros(len(ELEMENTS),dtype=np.int16)
    for elem,n in matches:
        if elem not in ELEMENTS:return None
        out[ELEMENTS.index(elem)]+=int(n or 1)
    return out


def to_formula(counts):
    d=dict(zip(ELEMENTS,np.asarray(counts,int)))
    return ''.join(f'{e}{d[e] if d[e]!=1 else ""}' for e in ELEMENTS if d[e]>0)


def dbe_ok(counts):
    c,h,n,o,s,p,f,cl,br=np.asarray(counts,int)
    dbe=(2*c+2+n+p-h-f-cl-br)/2.
    return c>=1 and h>=0 and dbe>=-0.01 and (dbe*2).is_integer()


def enumerate_formulas(mass,ppm,bounds,max_nodes,max_candidates):
    """Bounded deterministic DFS; H solved analytically, no true-answer insertion.

    The cap is transparent and may truncate recall; caller reports the truncated flag.
    """
    if not np.isfinite(mass) or mass<=0:return [],{'nodes':0,'truncated':False}
    low=mass*(1-ppm*1e-6);high=mass*(1+ppm*1e-6)
    vars_idx=[0,2,3,4,5,6,7,8];current=np.zeros(len(ELEMENTS),dtype=np.int16)
    out=[];nodes=0;stopped=False
    # Visit chemically common low counts first; carbon must be nonzero.
    def visit(depth,subtotal):
        nonlocal nodes,stopped
        if stopped:return
        nodes+=1
        if nodes>max_nodes or len(out)>=max_candidates:
            stopped=True;return
        if depth==len(vars_idx):
            h=int(round((mass-subtotal)/MASS[1]))
            if 0<=h<=bounds.get('H',150):
                current[1]=h;real=float(np.dot(current,MASS))
                if low<=real<=high and dbe_ok(current):out.append((to_formula(current),current.copy(),real))
            return
        j=vars_idx[depth];e=ELEMENTS[j]
        left=int(min(bounds.get(e,0),np.floor((high-subtotal)/MASS[j])))
        for n in range(1 if e=='C' else 0,max(left+1,0)):
            current[j]=n;visit(depth+1,subtotal+n*MASS[j])
            if stopped:break
        current[j]=0
    visit(0,0.)
    out.sort(key=lambda x:(abs(x[2]-mass),x[0]))
    return out,{'nodes':nodes,'truncated':stopped}


def fragment_evidence(spectra,formula_counts):
    """Inference-time neutral losses only, plus observed peak richness; no label fields."""
    values=[]
    typical=np.array([18.010565,17.026549,43.98983,27.994915,79.91652])
    for _,r in spectra.iterrows():
        m=np.asarray(r.ms2_mzs,dtype=float);x=np.asarray(r.ms2_normalized_intensities,dtype=float)
        n=min(len(m),len(x));m,x=m[:n],x[:n]
        good=np.isfinite(m)&np.isfinite(x)&(x>0);m,x=m[good],x[good]
        from .ownweights import adduct_charge
        precursor=float(r.precursor_mz);loss=(precursor-m)*adduct_charge(r.adduct)
        vals=[float(np.max(x[np.abs(loss-v)<.03])) if np.any(np.abs(loss-v)<.03) else 0. for v in typical]
        vals += [float(min(len(m),300)/300.),float(np.mean(x)) if len(x) else 0.]
        values.append(vals)
    return np.mean(values,axis=0).astype('float32') if values else np.zeros(7,dtype='float32')


def formula_features(spectra,candidates,query_mass):
    """Each row [elemental composition, ppm error, fragment-loss statistics]."""
    out=[]
    for _,comp,m in candidates:
        err=abs(m-query_mass)/max(query_mass,1)*1e6
        v=np.r_[np.asarray(comp,np.float32)/np.array([60,130,15,40,8,6,10,8,4]),
                 min(err,100)/100.,fragment_evidence(spectra,comp)]
        out.append(v.astype('float32'))
    return np.stack(out) if out else np.zeros((0,17),dtype='float32')


def scorer_model(width=128):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(17,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1))


def pick_candidates(candidates,scores,k):
    """Return top formulas with normalized log-priors; never insert the true formula."""
    z=np.asarray(scores,dtype=float).reshape(-1)
    if len(z)!=len(candidates):raise ValueError('candidate and score lengths differ')
    if not len(z):return []
    log_norm=float(np.logaddexp.reduce(z))
    log_prior=z-log_norm
    order=sorted(range(len(candidates)),key=lambda i:(-float(log_prior[i]),candidates[i][0]))[:k]
    return [{'formula':candidates[i][0],'score':float(log_prior[i]),'neutral_mass':float(candidates[i][2])}
            for i in order]


def batch_formula_loss(scores,true_idx):
    import torch
    return torch.nn.functional.cross_entropy(scores.reshape(1,-1),torch.as_tensor([true_idx],device=scores.device))


def coverage_summary(rows):
    """Candidate retention and top-k recall per mass/adduct, zero-safe aggregation."""
    import pandas as pd
    d=pd.DataFrame(rows)
    if d.empty:return d
    d['mass_band']=pd.cut(d['mass'],bins=[0,250,400,600,800,1200,1e7],include_lowest=True)
    grp=d.groupby(['novelty','adduct','mass_band'],observed=True,sort=True)
    return grp.agg(n=('id','size'),supported=('supported','mean'),retained=('retained','mean'),
                   top1=('top1','mean'),top5=('top5','mean'),truncation=('truncated','mean')).reset_index()
