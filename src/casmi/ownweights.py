"""Competition-only multi-spectrum features, split hygiene, and trainable fingerprint heads.

No dataset download or pretrained parameter is used. Torch is imported lazily for stamps.
"""
from __future__ import annotations
import json
import re
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .metric import smiles_to_inchikey14, dedupe_candidates, mrr_at_25

ADDUCTS = ('[M+H]+','[M-H]-','[M+Na]+','[M+K]+','[M+NH4]+','[M+Cl]-','[M+2H]2+')
INSTRUMENTS = ('timsTOF','Orbitrap','QTOF','TOF','ion trap','FTICR')


def fingerprint(smiles, bits=1024, radius=2):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    m = Chem.MolFromSmiles(str(smiles))
    if m is None: return None
    g = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    return g.GetFingerprintAsNumPy(m).astype('float32')


# (shift, charge) with neutral_mass = precursor_mz * charge - shift. The seven-label table this
# started with covered only the head of the adduct vocabulary, so solvent adducts and the water-loss
# precursor returned NaN and their molecules were dropped as having no usable mass (exp_024 rejected
# 78/3000 report molecules on it, 2026-10-18). The ten labels of the test vocabulary are listed
# exactly; anything else goes through `parse_adduct`, which derives the same numbers from the label.
ADDUCT_SHIFTS={'[M+H]+':(1.007276,1),'[M-H]-':(-1.007276,1),
               '[M+Na]+':(22.989218,1),'[M+K]+':(38.963158,1),
               '[M+NH4]+':(18.033823,1),'[M+Cl]-':(34.969402,1),
               '[M+CH2O2-H]-':(44.998201,1),'[M+C2H4O2-H]-':(59.013851,1),
               '[M-H2O+H]+':(-17.003289,1),'[M+2H]2+':(2.014552,2)}
_ELECTRON=0.000548580
_ADDUCT_RX=re.compile(r'^\[(\d*)M((?:[+-](?:\d*)[A-Za-z0-9]+)*)\](\d*)([+-])$')
_TERM_RX=re.compile(r'([+-])(\d*)([A-Za-z0-9]+)')
_ATOM_RX=re.compile(r'([A-Z][a-z]?)(\d*)')


def _formula_mass(formula):
    """Monoisotopic mass of a neutral formula, NaN if any token is not an element."""
    from rdkit import Chem
    if not formula or ''.join(a+n for a,n in _ATOM_RX.findall(formula))!=formula:return np.nan
    pt=Chem.GetPeriodicTable();total=0.
    for atom,count in _ATOM_RX.findall(formula):
        try:total+=pt.GetMostCommonIsotopeMass(pt.GetAtomicNumber(atom))*int(count or 1)
        except (RuntimeError,ValueError):return np.nan
    return total


def parse_adduct(adduct):
    """(shift, charge, n_mers) derived from an adduct label, or None when it cannot be parsed.

    `[M+CH2O2-H]-` and friends are built from their own terms rather than a lookup, so a label
    outside `ADDUCT_SHIFTS` still yields a mass instead of being dropped. An electron mass per
    charge is applied, which is what makes `[M+H]+` 1.007276 and not the 1.007825 of an H atom.
    """
    match=_ADDUCT_RX.fullmatch(str(adduct).replace(' ',''))
    if match is None:return None
    mers,terms,charge,sign=match.groups()
    z=int(charge or 1);n=int(mers or 1)
    if z<1 or n<1:return None
    shift=0.
    for term_sign,count,formula in _TERM_RX.findall(terms):
        mass=_formula_mass(formula)
        if not np.isfinite(mass):return None
        shift+=(1 if term_sign=='+' else -1)*int(count or 1)*mass
    shift-=z*_ELECTRON if sign=='+' else -z*_ELECTRON
    return float(shift),z,n


def neutral_mass(mz, adduct):
    try:
        v=float(mz)
        if not np.isfinite(v) or v <= 0:return np.nan
        known=ADDUCT_SHIFTS.get(str(adduct))
        if known is not None:
            shift,z=known;n=1
        else:
            parsed=parse_adduct(adduct)
            if parsed is None:return np.nan
            shift,z,n=parsed
        mass=(v*z-shift)/n
        return float(mass) if np.isfinite(mass) and mass > 0 else np.nan
    except (ValueError,TypeError):return np.nan


def adduct_charge(adduct):
    """Absolute precursor charge used to convert m/z differences to neutral losses."""
    text=str(adduct)
    if text.endswith('2+') or text.endswith('2-'):return 2
    if text.endswith('3+') or text.endswith('3-'):return 3
    return 1


def group_neutral_mass(spectra):
    """Robust molecule mass from all available precursor/adduct observations."""
    values=[neutral_mass(r.precursor_mz,r.adduct) for _,r in spectra.iterrows()]
    values=np.asarray([v for v in values if np.isfinite(v) and v>0],dtype=float)
    return float(np.median(values)) if len(values) else np.nan


def select_split(folds, train, report_fold=2, calibration_fold=4, train_folds=(0,1,3)):
    """Use exp_004 canonical-key folds. Report/calib labels never enter training."""
    needed={'canonical_key','fold','novelty'}
    if not needed.issubset(folds):raise ValueError('missing exp_004 fold columns')
    f=folds[['canonical_key','fold','novelty']].dropna().copy()
    if f.groupby('canonical_key').fold.nunique().max() > 1:raise ValueError('key crosses folds')
    if f.groupby('canonical_key').novelty.nunique().max() > 1:raise ValueError('key crosses novelty classes')
    f=f.drop_duplicates('canonical_key')
    if set(train_folds)&{report_fold,calibration_fold} or report_fold==calibration_fold:raise ValueError('fold overlap')
    f['role']=np.select([f.fold.isin(train_folds),f.fold.eq(calibration_fold),f.fold.eq(report_fold)],
                       ['train','calibration','report'],default='excluded')
    d=train.merge(f,on='canonical_key',how='inner',validate='many_to_one')
    assert not (set(d.loc[d.role=='train','canonical_key']) & set(d.loc[d.role=='report','canonical_key']))
    assert not (set(d.loc[d.role=='calibration','canonical_key']) & set(d.loc[d.role=='report','canonical_key']))
    return d,f


def load_competition(train_path, key_path, fold_path, cfg):
    """Verified train schema; new model never reads test labels or test peaks."""
    columns=['normalized_smiles','molecular_formula','inchikey14','precursor_mz','adduct',
             'instrument_type','collision_energy_ev','ionization_mode','ingest_lib',
             'ms2_mzs','ms2_normalized_intensities','num_peaks']
    d=pd.read_parquet(train_path,columns=columns)
    km=pd.read_parquet(key_path,columns=['normalized_smiles','canonical_key']).drop_duplicates('normalized_smiles')
    d=d.merge(km,on='normalized_smiles',how='left',validate='many_to_one')
    d=d.dropna(subset=['canonical_key','normalized_smiles']).reset_index(drop=True)
    folds=pd.read_parquet(fold_path)
    d,manifest=select_split(folds,d,cfg['report_fold'],cfg['calibration_fold'],cfg['train_folds'])
    return d,manifest


def pick_molecules(d,role,limit,seed):
    """One group per metric-canonical structure, never sample spectra as independent labels."""
    groups=list(d[d.role==role].groupby('canonical_key',sort=True))
    if limit and len(groups)>limit:
        rng=np.random.default_rng(seed)
        choose=set(rng.choice(len(groups),size=limit,replace=False).tolist())
        groups=[g for i,g in enumerate(groups) if i in choose]
    return groups


def ce_features(value):
    """List-valued CE: count/mean/std/min/max and explicit observed flag."""
    if value is None:return np.zeros(6,dtype=np.float32)
    try: arr=np.asarray(value,dtype=np.float32).reshape(-1)
    except (TypeError,ValueError):return np.zeros(6,dtype=np.float32)
    arr=arr[np.isfinite(arr)]
    if not len(arr):return np.zeros(6,dtype=np.float32)
    return np.array([1.,min(len(arr),16)/16.,arr.mean()/100.,arr.std()/100.,
                     arr.min()/100.,arr.max()/100.],dtype=np.float32)


def metadata_features(row):
    """Static vocabularies work in offline inference; no training-only provenance features."""
    adduct=str(row.get('adduct',''))
    instr=str(row.get('instrument_type','')).strip().lower()
    pol=str(row.get('ionization_mode','')).lower()
    a=np.zeros(len(ADDUCTS)+1,dtype=np.float32)
    a[ADDUCTS.index(adduct) if adduct in ADDUCTS else -1]=1
    b=np.zeros(len(INSTRUMENTS)+1,dtype=np.float32)
    ix=next((i for i,s in enumerate(INSTRUMENTS) if s.lower()==instr),len(INSTRUMENTS))
    b[ix]=1
    mode=np.array([float('pos' in pol or '+' in adduct),float('neg' in pol or '-' in adduct)],dtype=np.float32)
    return np.r_[a,b,mode,ce_features(row.get('collision_energy_ev'))].astype(np.float32)


def peak_features(mzs, intensities, precursor, n_peaks):
    """Sub-Da absolute/relative m/z sinusoidal features, sqrt intensity and neutral loss."""
    m=np.asarray(mzs if mzs is not None else [],dtype=float).ravel()
    x=np.asarray(intensities if intensities is not None else [],dtype=float).ravel()
    m,x=m[:min(len(m),len(x))],x[:min(len(m),len(x))]
    ok=np.isfinite(m)&np.isfinite(x)&(m>0)&(x>0);m,x=m[ok],x[ok]
    if len(m)>n_peaks:
        idx=np.argsort(-x,kind='stable')[:n_peaks];m,x=m[idx],x[idx]
    order=np.argsort(m,kind='stable');m,x=m[order],x[order]
    p=float(precursor) if np.isfinite(precursor) else 0.
    waves=np.array([.02,.1,.5,2.,10.,50.])
    phases=m[:,None]*(2*np.pi/waves[None,:]);loss=np.maximum(0,p-m)
    out=np.zeros((n_peaks,17),dtype=np.float32)
    f=np.column_stack([m/1500.,loss/1500.,np.sqrt(x),
                       np.sin(phases),np.cos(phases),np.sin(loss[:,None]/waves[None,:])[:,:2]])
    n=len(m);out[:n]=f.astype('float32')
    mask=np.zeros(n_peaks,dtype=bool);mask[:n]=True
    return out,mask


def histogram(mzs,ints,precursor,bins=2048,bin_da=.5,max_peaks=128):
    m=np.asarray(mzs if mzs is not None else [],float).ravel()
    x=np.asarray(ints if ints is not None else [],float).ravel()
    m,x=m[:min(len(m),len(x))],x[:min(len(m),len(x))]
    ok=np.isfinite(m)&np.isfinite(x)&(m>0)&(x>0);m,x=m[ok],x[ok]
    if len(m)>max_peaks:
        idx=np.argsort(-x,kind='stable')[:max_peaks];m,x=m[idx],x[idx]
    out=np.zeros(2*bins,dtype=np.float32)
    for off,values in [(0,m),(bins,float(precursor)-m)]:
        valid=np.isfinite(values)&(values>=0)&(values<bins*bin_da)
        np.add.at(out,off+(values[valid]/bin_da).astype(int),np.sqrt(x[valid]))
    return out/max(np.linalg.norm(out),1.e-10)


def featurize_group(g,cfg,view='multi'):
    """Retain separate precursor/energy/instrument metadata per spectrum before pooling."""
    sub=g.sort_values(['instrument_type','precursor_mz'],kind='stable')
    if view=='single':sub=sub.iloc[:1]
    sub=sub.iloc[:cfg['max_spectra']]
    count=cfg['max_spectra'];p=cfg['max_peaks']
    hist=np.zeros((count,2*cfg['n_bins']),dtype='float32')
    peaks=np.zeros((count,p,17),dtype='float32')
    masks=np.zeros((count,p),dtype=bool)
    meta=np.zeros((count,len(ADDUCTS)+1+len(INSTRUMENTS)+1+2+6),dtype='float32')
    spec=np.zeros(count,dtype=bool)
    for i,(_,r) in enumerate(sub.iterrows()):
        mz=r.precursor_mz
        hist[i]=histogram(r.ms2_mzs,r.ms2_normalized_intensities,mz,cfg['n_bins'],cfg['bin_da'],p)
        peaks[i],masks[i]=peak_features(r.ms2_mzs,r.ms2_normalized_intensities,mz,p)
        meta[i]=metadata_features(r);spec[i]=True
    return {'hist':hist,'peaks':peaks,'peak_mask':masks,'meta':meta,'spec_mask':spec}


def collate(batch,torch):
    keys=('hist','peaks','peak_mask','meta','spec_mask')
    return {k:torch.from_numpy(np.stack([x[k] for x in batch])) for k in keys}


def distinct_decoys(true_index, window, n_decoys, rng):
    """No replacement, variable slates padded with -1, actual counts explicit."""
    other=np.unique(np.asarray(window,dtype=np.int64))
    other=other[(other!=true_index)&(other>=0)]
    if len(other)>n_decoys:other=rng.choice(other,size=n_decoys,replace=False)
    out=np.full(n_decoys+1,-1,dtype=np.int64);out[0]=int(true_index)
    out[1:len(other)+1]=other
    return out,int(len(other))


def candidate_logits(bit_logits,fps,slates):
    """fp logits are raw, centred per example; no sigmoid for retrieval."""
    import torch
    indices=slates.clamp_min(0)
    chosen=fps[indices]
    score=(chosen*bit_logits[:,None,:]).sum(-1)
    valid=slates.ge(0)
    average=(score*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
    return (score-average).masked_fill(~valid,-1e9)


def torch_models(cfg):
    """Independent calibration bit head and ranking head; no pretrained components."""
    import torch
    from torch import nn
    class HistogramMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.body=nn.Sequential(nn.Linear(2*cfg['n_bins'],cfg['hidden']),nn.GELU(),
                 nn.Dropout(cfg['dropout']),nn.Linear(cfg['hidden'],cfg['hidden']),nn.GELU())
            self.bit=nn.Linear(cfg['hidden'],cfg['fp_bits']);self.rank=nn.Linear(cfg['hidden'],cfg['fp_bits'])
        def forward(self,b,view='multi'):
            h=b['hist'];w=b['spec_mask'].float()
            if view=='single':h=h[:,0]
            else:h=(h*w[:,:,None]).sum(1)/w.sum(1,keepdim=True).clamp_min(1)
            z=self.body(h)
            return self.bit(z),self.rank(z)
    class PeakEncoder(nn.Module):
        def __init__(self,metadata=True,pool=True):
            super().__init__()
            self.metadata=metadata;self.pool=pool
            self.inp=nn.Linear(17,cfg['hidden'])
            layer=nn.TransformerEncoderLayer(cfg['hidden'],cfg['heads'],cfg['hidden']*2,
                cfg['dropout'],batch_first=True,activation='gelu')
            self.body=nn.TransformerEncoder(layer,cfg['layers'],enable_nested_tensor=False)
            self.meta=nn.Linear(len(ADDUCTS)+1+len(INSTRUMENTS)+1+2+6,cfg['hidden'])
            self.attn=nn.Linear(cfg['hidden'],1)
            self.bit=nn.Linear(cfg['hidden'],cfg['fp_bits']);self.rank=nn.Linear(cfg['hidden'],cfg['fp_bits'])
        def forward(self,b,view='multi'):
            x=b['peaks'];s,p=x.shape[1:3];bsize=x.shape[0]
            mask=b['peak_mask'].reshape(-1,p)
            safe=mask.clone();safe[:,0]|=~safe.any(1)
            enc=self.body(self.inp(x.reshape(-1,p,17)),src_key_padding_mask=~safe)
            h=(enc*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            h=h.reshape(bsize,s,-1)
            if self.metadata:h=h+self.meta(b['meta'])
            valid=b['spec_mask'];a=self.attn(h).squeeze(-1).masked_fill(~valid,-1e9)
            if self.pool:pooled=(torch.softmax(a,1)[:,:,None]*h).sum(1)
            else:pooled=h[:,0]
            return self.bit(pooled),self.rank(pooled)
    return HistogramMLP,PeakEncoder


def atomic_torch(payload,path):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(payload,tmp)
    os.replace(tmp,path);getattr(os,"sync",lambda:None)()


def rng_state(torch,rng):
    import random
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'python':random.getstate(),'numpy':np.random.get_state(),'generator':rng.bit_generator.state}


def restore_rng(torch,rng,st):
    import random
    torch.set_rng_state(st['torch'].cpu());random.setstate(st['python']);np.random.set_state(st['numpy'])
    if torch.cuda.is_available() and st['cuda']:torch.cuda.set_rng_state_all([x.cpu() for x in st['cuda']])
    rng.bit_generator.state=st['generator']


def ece(y,p,n_bins=10):
    y=np.asarray(y).ravel();p=np.asarray(p).ravel();bins=np.minimum((p*n_bins).astype(int),n_bins-1)
    return sum(np.sum(bins==k)/max(len(y),1)*abs(y[bins==k].mean()-p[bins==k].mean())
               for k in range(n_bins) if np.any(bins==k))


def calibrate_temperature(logits,labels,candidates=(.5,.75,1.,1.5,2.,3.,4.)):
    """Pick scalar temperature ONLY on calibration keys, never report keys."""
    z=np.asarray(logits,float);y=np.asarray(labels,float)
    def loss(t):
        x=np.clip(z/t,-40,40)
        return np.logaddexp(0,x).mean()-(y*x).mean()
    t=min(candidates,key=loss)
    p=1/(1+np.exp(-np.clip(z/t,-40,40)))
    return {'temperature':float(t),'bce':float(loss(t)),
            'brier':float(np.mean((p-y)**2)),'ece':float(ece(y,p))}


def calibration_metrics(logits, labels, temperature):
    """Evaluate a previously frozen temperature; never fit on report labels."""
    z=np.asarray(logits,float)/float(temperature);y=np.asarray(labels,float)
    if z.shape!=y.shape or not len(y):raise ValueError('nonempty aligned labels required')
    z=np.clip(z,-40,40);p=1/(1+np.exp(-z))
    return dict(temperature=float(temperature),bce=float(np.mean(np.logaddexp(0,z)-y*z)),
                brier=float(np.mean((p-y)**2)),ece=float(ece(y,p)),n=len(y))


def fingerprint_model(name, cfg):
    """One arm definition shared by fitting, checkpoint selection and reporting."""
    Hist,Peak=torch_models(cfg)
    if name=='peak_no_meta':return Peak(metadata=False,pool=False)
    if name=='peak_meta_singlepool':return Peak(metadata=True,pool=False)
    if name=='peak_meta_multipool':return Peak(metadata=True,pool=True)
    # exp_026 arms: one architecture, two names, so paired checkpoints never collide.
    if name in ('ssl_scratch','ssl_pretrained'):return Peak(metadata=True,pool=True)
    if name in ('control_single','control_merged','calibrated_mlp','bit_only_mlp') or name.startswith('oof_mlp_'):
        return Hist()
    raise ValueError(f'unknown fingerprint arm: {name}')


def structure_mass(smiles):
    """Candidate mass comes from its structure, never the query's measured precursor."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol=Chem.MolFromSmiles(str(smiles))
    return float(rdMolDescriptors.CalcExactMolWt(mol)) if mol is not None else np.nan


def paired_mrr_interval(predictions, control, truth, classes, cls, seed=42, draws=2000):
    from .metric import reciprocal_rank
    keys=sorted(k for k in truth if classes[k]==cls)
    differences=np.array([reciprocal_rank(predictions.get(k,[]),truth[k])-
                          reciprocal_rank(control.get(k,[]),truth[k]) for k in keys])
    if not len(keys):return dict(n=0,delta=None,ci95=None)
    rng=np.random.default_rng(seed)
    samples=rng.choice(differences,size=(draws,len(keys)),replace=True).mean(1)
    return dict(n=len(keys),delta=float(differences.mean()),
                ci95=np.quantile(samples,[.025,.975]).tolist())


def report_metric(predictions,truth,classes):
    """Single implementation for actual metric; include empty-class rows explicitly."""
    z=mrr_at_25(predictions,truth,classes)
    return {k:{'n':sum(c==k for c in classes.values()) if k!='all' else len(truth),
               'mrr25':float(z.get(k,0.))} for k in ('C1','C2','C3','all')}


def save_frame_atomic(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');frame.to_parquet(tmp,index=False)
    os.replace(tmp,path);getattr(os,"sync",lambda:None)()


def ensure_manifest(manifest,path,stamp):
    """Frozen manifest: an existing one may be re-read, never silently reselected.

    Nothing is hashed, digested or checksummed and no `.sha256` marker is written (rules.md
    §0.9). The saved frame is compared with the one being written row for row, which is a
    stronger check than comparing digests of it, and the `stamp` (exp_004's key_fingerprint,
    a §0.9 carve-out) is recorded alongside so a manifest built against different keys is
    refused rather than compared.
    """
    path=Path(path);canonical=manifest[['canonical_key','fold','novelty','role']].sort_values('canonical_key').reset_index(drop=True)
    marker=path.with_suffix('.keys.json')
    if path.exists():
        if marker.exists():
            seen=json.loads(marker.read_text()).get('key_fingerprint')
            if seen!=stamp:raise ValueError(f'split manifest was built against keys {seen}, not {stamp}: do not overwrite')
        if not pd.read_parquet(path).equals(canonical):raise ValueError('split manifest contents differ: do not overwrite')
    else:
        save_frame_atomic(canonical,path)
        tmp=marker.with_name(marker.name+'.tmp');tmp.write_text(json.dumps({'key_fingerprint':stamp},sort_keys=True))
        os.replace(tmp,marker);getattr(os,"sync",lambda:None)()
    return str(path)
