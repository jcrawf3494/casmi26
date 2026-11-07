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


def adduct_charge(adduct):
    """Absolute precursor charge, for converting m/z differences to neutral losses.

    A local copy of `ownweights.adduct_charge`: this module stays pure numpy so the enumeration
    and the feature builder import (and unit-test) without pulling RDKit in through that module.
    """
    text = str(adduct)
    if text.endswith('2+') or text.endswith('2-'):
        return 2
    if text.endswith('3+') or text.endswith('3-'):
        return 3
    return 1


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


def scorer_model(width=128,n_features=17):
    """v2 fed 17 features; v3 passes `feature_width()` so the spectral-explanation block fits."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_features,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1))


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


# ---- v3: per-candidate spectral explanation -----------------------------------------------------
# exp_018 v1/v2 scored every candidate of a query with the SAME seven spectral numbers
# (`fragment_evidence`), so the only per-candidate signal was elemental composition and the
# precursor ppm error: the spectrum could condition a composition prior but could not say which
# formula the peaks actually support. These helpers add that term. A candidate explains an
# observed peak when the neutral loss (precursor - peak) matches an in-bound composition that is
# a sub-multiset of the candidate, at a tight tolerance and with no hydrogen-shift allowance --
# exp_025 measured that loose tolerances plus H shifts let unrelated formulas explain ~95% of
# fragments by chance, so the discrimination is reported (true vs decoy) rather than assumed.

LOSS_CAPS = {'C': 12, 'H': 24, 'N': 3, 'O': 8, 'S': 1, 'P': 1, 'F': 2, 'Cl': 2, 'Br': 1}
BASE_EXPLANATION_FEATURES = ('explained_count_frac', 'explained_intensity_frac',
                             'explained_top_frac', 'max_unexplained_intensity', 'mean_abs_mda',
                             'explained_count_norm')
EXPLANATION_FEATURES = BASE_EXPLANATION_FEATURES + ('null_explained_intensity_frac',
                                                    'explained_intensity_lift')


def loss_limits(bounds):
    """Loss-side element caps: the query's own bounds, clipped to plausible neutral losses."""
    return tuple(min(int(bounds.get(e, 0)), LOSS_CAPS[e]) for e in ELEMENTS)


@lru_cache(maxsize=4)
def loss_table(limits, max_mass):
    """Mass-sorted table of in-bound neutral-loss compositions. Built from element bounds only.

    No molecule database, no data label and no spectrum enters this index, so it is as
    deployable on test as on train. Built once per runtime and cached.
    """
    cmax, hmax, nmax, omax, smax, pmax, fmax, clmax, brmax = limits
    c, h, n, o = np.meshgrid(np.arange(cmax + 1), np.arange(hmax + 1), np.arange(nmax + 1),
                             np.arange(omax + 1), indexing='ij')
    left = np.column_stack((c.ravel(), h.ravel(), n.ravel(), o.ravel())).astype(np.int16)
    lmass = left @ MASS[:4]
    left, lmass = left[lmass <= max_mass], lmass[lmass <= max_mass]
    right = np.array(list(product(range(smax + 1), range(pmax + 1), range(fmax + 1),
                                  range(clmax + 1), range(brmax + 1))), dtype=np.int16)
    rmass = right @ MASS[4:]
    comps, masses = [], []
    for j in np.flatnonzero(rmass <= max_mass):
        keep = lmass <= max_mass - rmass[j]
        if not keep.any():
            continue
        block = np.column_stack((left[keep], np.broadcast_to(right[j], (int(keep.sum()), 5))))
        dbe2 = (2 * block[:, 0] + 2 + block[:, 2] + block[:, 5]
                - block[:, 1] - block[:, 6:9].sum(1))
        comps.append(block[dbe2 >= 0])
        masses.append((lmass[keep] + rmass[j])[dbe2 >= 0])
    if not comps:
        return np.zeros((0, 9), dtype=np.int16), np.zeros(0)
    comps = np.concatenate(comps)
    masses = np.concatenate(masses)
    order = np.argsort(masses, kind='stable')
    return comps[order], masses[order]


def merged_peaks(spectra, max_peaks, min_loss_da):
    """One intensity-ranked neutral-loss list per MOLECULE, pooled over its spectra.

    Predictions are per molecule (rules: never per spectrum), so the peaks of every spectrum of
    the molecule are pooled and the strongest kept. Returns (losses, intensities), both float64.
    """
    losses, weights = [], []
    for _, r in spectra.iterrows():
        mz = np.asarray(r.ms2_mzs, dtype=float)
        it = np.asarray(r.ms2_normalized_intensities, dtype=float)
        k = min(len(mz), len(it))
        mz, it = mz[:k], it[:k]
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        precursor = float(r.precursor_mz)
        if not np.isfinite(precursor) or not len(mz):
            continue
        loss = (precursor - mz) * adduct_charge(r.adduct)
        keep = loss >= min_loss_da
        losses.append(loss[keep])
        weights.append(it[keep])
    if not losses:
        return np.zeros(0), np.zeros(0)
    losses = np.concatenate(losses)
    weights = np.concatenate(weights)
    order = np.argsort(-weights, kind='stable')[:max_peaks]
    return losses[order], weights[order]


def explanation_features(losses, intensities, candidate_comps, table, tol_da, max_matches, top_n=5):
    """[n_candidates, 6] sub-multiset explanation features. Vectorised over candidates.

    A candidate explains a peak when some tabled loss composition within `tol_da` of that peak's
    neutral loss is <= the candidate elementwise. Peaks with no tabled match are unexplainable by
    every candidate and so carry no discrimination; they still count against the explained share,
    which is what a deployable feature must do.
    """
    comps, masses = table
    n = len(candidate_comps)
    out = np.zeros((n, len(BASE_EXPLANATION_FEATURES)), dtype='float32')
    if not n or not len(losses) or not len(masses):
        return out
    weights = np.asarray(intensities, dtype=float)
    total = float(weights.sum()) or 1.0
    top = min(top_n, len(losses))
    top_total = float(weights[:top].sum()) or 1.0
    explained = np.zeros((n, len(losses)), dtype=bool)
    error = np.full((n, len(losses)), np.nan)
    for p, loss in enumerate(np.asarray(losses, dtype=float)):
        lo = np.searchsorted(masses, loss - tol_da, side='left')
        hi = np.searchsorted(masses, loss + tol_da, side='right')
        if lo >= hi:
            continue
        near = np.argsort(np.abs(masses[lo:hi] - loss), kind='stable')[:max_matches] + lo
        fits = (candidate_comps[:, None, :] >= comps[near][None, :, :]).all(-1)
        explained[:, p] = fits.any(-1)
        if explained[:, p].any():
            delta = np.abs(masses[near] - loss)
            masked = np.where(fits, delta[None, :], np.inf)
            best = masked.min(-1)
            error[:, p] = np.where(np.isfinite(best), best * 1000.0, np.nan)
    counts = explained.sum(1)
    out[:, 0] = counts / len(losses)
    out[:, 1] = (explained * weights[None, :]).sum(1) / total
    out[:, 2] = (explained[:, :top] * weights[None, :top]).sum(1) / top_total
    unexplained = np.where(explained, 0.0, weights[None, :])
    out[:, 3] = unexplained.max(1) / (float(weights.max()) or 1.0)
    any_match = np.isfinite(error).any(1)
    mean_err = np.full(n, np.nan)
    if any_match.any():
        with np.errstate(invalid='ignore'):
            mean_err[any_match] = np.nanmean(error[any_match], axis=1)
    out[:, 4] = np.nan_to_num(mean_err, nan=float(tol_da * 1000.0)) / max(tol_da * 1000.0, 1e-9)
    out[:, 5] = np.minimum(counts, 40) / 40.0
    return out


def chance_corrected_explanation(losses, intensities, candidate_comps, table, tol_da,
                                 max_matches, null_offset_da):
    """The six explanation features, plus a chance-explanation null and the lift over it.

    Sub-multiset containment alone rewards whichever composition happens to contain many small
    losses, so on its own it is a size/composition prior dressed up as evidence -- the first
    smoke test of this feature showed the true formula explaining LESS than the decoy mean. The
    null repeats the identical computation on the same losses shifted by `null_offset_da`, a mass
    region where real neutral losses are not expected, so each candidate is scored against what
    it would explain by chance. `explained_intensity_lift` is the observed share minus the null
    share: that is the quantity exp_025's ~95%-by-chance finding says we must look at.
    """
    observed = explanation_features(losses, intensities, candidate_comps, table, tol_da, max_matches)
    null = explanation_features(np.asarray(losses, dtype=float) + float(null_offset_da),
                                intensities, candidate_comps, table, tol_da, max_matches)
    return np.column_stack([observed, null[:, 1], observed[:, 1] - null[:, 1]]).astype('float32')


def candidate_features(spectra, candidates, query_mass, cfg):
    """v3 feature matrix: composition, mass error, chemistry ratios, spectral explanation.

    Columns are [9 composition] + [ppm error] + [DBE, H/C, O/C, N/C] + [6 explanation] + [7 global
    spectral evidence] = 27. The explanation block is the only part that differs per candidate
    *because of the spectrum*; v2 had no such term.
    """
    if not candidates:
        return np.zeros((0, feature_width()), dtype='float32')
    comps = np.stack([np.asarray(c[1], dtype=np.int16) for c in candidates])
    masses = np.array([float(c[2]) for c in candidates])
    losses, intensities = merged_peaks(spectra, int(cfg['max_peaks']), float(cfg['min_loss_da']))
    table = loss_table(loss_limits(cfg['element_bounds']), float(cfg['max_loss_da']))
    explain = chance_corrected_explanation(losses, intensities, comps, table,
                                           float(cfg['loss_tol_da']), int(cfg['max_loss_matches']),
                                           float(cfg['null_offset_da']))
    scale = np.array([60, 130, 15, 40, 8, 6, 10, 8, 4], dtype=float)
    composition = comps.astype(float) / scale
    ppm = np.minimum(np.abs(masses - query_mass) / max(query_mass, 1.0) * 1e6, 100.0) / 100.0
    c = comps[:, 0].astype(float)
    dbe = (2 * c + 2 + comps[:, 2] + comps[:, 5] - comps[:, 1] - comps[:, 6:9].sum(1)) / 2.0
    safe = np.maximum(c, 1.0)
    chemistry = np.column_stack([np.clip(dbe, -5, 40) / 40.0, comps[:, 1] / safe / 3.0,
                                 comps[:, 3] / safe / 2.0, comps[:, 2] / safe / 2.0])
    evidence = fragment_evidence(spectra, None)
    glob = np.broadcast_to(evidence, (len(candidates), len(evidence)))
    return np.column_stack([composition, ppm, chemistry, explain, glob]).astype('float32')


def feature_width():
    return 9 + 1 + 4 + len(EXPLANATION_FEATURES) + 7


def explanation_contrast(features, true_index, column=None):
    """Mean explained-intensity for the true formula minus the decoy mean, for one query.

    Reported so exp_025's chance-explanation finding is measured on this feature rather than
    assumed away. Returns None when the true formula was not enumerated.
    """
    if true_index is None or not len(features):
        return None
    # default: the chance-corrected lift, the column the verdict should be read on
    column = 9 + 1 + 4 + 7 if column is None else column
    values = np.asarray(features)[:, column]
    if len(values) < 2:
        return None
    decoys = np.delete(values, true_index)
    return float(values[true_index] - decoys.mean())


def top_k_table(records, hypotheses_by_key, emit):
    """Long-format predictions: one row per (key, rank) — the shape `formula_window.hypotheses`
    reads (`canonical_key`, `formula`, `rank`). v2 wrote a single JSON string column, which that
    consumer cannot read at all.
    """
    import pandas as pd
    rows = []
    for rec in records:
        for i, h in enumerate(hypotheses_by_key[rec['id']][:emit], start=1):
            rows.append(dict(canonical_key=rec['id'], formula=h['formula'], rank=i,
                             log_prior=float(h['score']), neutral_mass=float(h['neutral_mass']),
                             novelty=rec['novelty'], instrument=rec['instrument'],
                             adduct=rec['adduct'], is_np=bool(rec['is_np'])))
    return pd.DataFrame(rows)


def accuracy_table(rows, emit):
    """Unconditional top-k accuracy for k = 1..emit, plus the conditional (given enumerated) view.

    Unconditional is the deployable number: a formula we never enumerate is a lost answer, and
    v2's gate read the conditional figure only, which flatters the model.
    """
    import pandas as pd
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    out = []
    for k in range(1, emit + 1):
        col = frame[f'top{k}']
        retained = frame[frame.retained]
        out.append(dict(k=k, n=len(frame), unconditional=float(col.mean()),
                        n_retained=int(len(retained)),
                        conditional=float(retained[f'top{k}'].mean()) if len(retained) else 0.0))
    return pd.DataFrame(out)
