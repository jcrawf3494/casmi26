"""Own bounded molecular-formula enumeration and spectrum-conditional scoring, no SIRIUS.

True formula is accessed for training/evaluation labels ONLY, never a query feature.
"""
from __future__ import annotations
import re
import os
from pathlib import Path
from functools import lru_cache
from itertools import product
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


@lru_cache(maxsize=2)
def _formula_tables(limits):
    """Reusable mass-sorted CHNO table joined to the small SP/F/Cl/Br table.

    Includes every in-bound combination compatible with nonnegative DBE; no
    data labels or molecule database enter this index. Build once per runtime.
    """
    cmax,hmax,nmax,omax,smax,pmax,fmax,clmax,brmax=limits
    rows=[]
    h,n,o=np.meshgrid(np.arange(hmax+1),np.arange(nmax+1),np.arange(omax+1),indexing='ij')
    h,n,o=h.ravel(),n.ravel(),o.ravel()
    for c in range(1,cmax+1):
        keep=h<=2*c+2+n+pmax  # other-half P can add DBE; halogens only subtract it
        rows.append(np.column_stack((np.full(keep.sum(),c),h[keep],n[keep],o[keep])).astype(np.int16))
    left=np.concatenate(rows) if rows else np.empty((0,4),dtype=np.int16)
    masses=left@MASS[:4];order=np.argsort(masses,kind='stable')
    right=np.array(list(product(range(smax+1),range(pmax+1),range(fmax+1),
                                range(clmax+1),range(brmax+1))),dtype=np.int16)
    return left[order],masses[order],right,right@MASS[4:]


def enumerate_formulas(mass,ppm,bounds,max_nodes,max_candidates):
    """Mass-index join covers all carbon counts before any candidate cap.

    max_nodes now limits *right-hand combinations*, not a carbon-first DFS.
    With the default bounds only 1,440 combinations exist. Candidate overflow
    is counted separately and capped only after full search, by mass error.
    """
    empty=dict(nodes=0,truncated=False,search_truncated=False,candidate_truncated=False,total_candidates=0)
    if not np.isfinite(mass) or mass<=0:return [],empty
    if ppm<0 or max_nodes<1 or max_candidates<1:raise ValueError('invalid enumeration budget')
    limits=tuple(int(bounds.get(e,150 if e=='H' else 0)) for e in ELEMENTS)
    if min(limits)<0:raise ValueError('negative elemental bound')
    left,lmass,right,rmass=_formula_tables(limits)
    low=mass*(1-ppm*1e-6);high=mass*(1+ppm*1e-6)
    ids=np.flatnonzero(rmass<=high)
    search_truncated=len(ids)>max_nodes;ids=ids[:max_nodes]
    starts=np.searchsorted(lmass,low-rmass[ids],side='left')
    ends=np.searchsorted(lmass,high-rmass[ids],side='right')
    comps=[];real=[]
    for j,a,b in zip(ids,starts,ends):
        if a==b:continue
        counts=np.column_stack((left[a:b],np.broadcast_to(right[j],(b-a,5))))
        dbe2=2*counts[:,0]+2+counts[:,2]+counts[:,5]-counts[:,1]-counts[:,6:9].sum(1)
        keep=dbe2>=0
        comps.extend(counts[keep]);real.extend((lmass[a:b]+rmass[j])[keep])
    # Full enumeration precedes top-k; no truth insertion and no low-carbon bias.
    out=[(to_formula(c),c,float(m)) for c,m in zip(comps,real)]
    out.sort(key=lambda x:(abs(x[2]-mass),x[0]))
    overflow=len(out)>max_candidates
    return out[:max_candidates],dict(nodes=len(ids),truncated=bool(search_truncated or overflow),
        search_truncated=bool(search_truncated),candidate_truncated=overflow,total_candidates=len(out))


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
    evidence=fragment_evidence(spectra,None)
    for _,comp,m in candidates:
        err=abs(m-query_mass)/max(query_mass,1)*1e6
        v=np.r_[np.asarray(comp,np.float32)/np.array([60,130,15,40,8,6,10,8,4]),
                 min(err,100)/100.,evidence]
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
