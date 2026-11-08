"""Exact trained 050 network/likelihood with a read-only saved fragment vocabulary."""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import math
import itertools
import numpy as np
from . import sprint_legacy_inverse as wm
from .metric import smiles_to_inchikey14

class FragmentBank:
    def __init__(self, folder, cfg):
        self.folder, self.cfg = Path(folder), cfg
        self.memory = OrderedDict()
    def base(self, smiles):
        key = smiles_to_inchikey14(smiles)
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        path = self.folder / (str(key) + '.npz')
        if not path.is_file():
            raise FileNotFoundError('Keep the completed 050 forward_fragments bank; missing: ' + str(path))
        with np.load(path, allow_pickle=False) as value:
            result = (value['mass'], value['features'], dict(raw=int(value['raw']), retained=len(value['mass']), censored=bool(value['censored'])))
        self.memory[key] = result
        while len(self.memory) > self.cfg['forward_memory_cache']:
            self.memory.popitem(last=False)
        return result
    def peaks(self,smiles,adduct):
            cfg=self.cfg;base,features,diag=self.base(smiles)
            shift,parent_charge=wm.ADDUCT_SHIFTS.get(str(adduct),(None,None))
            if shift is None:return None
            proton=-cfg['forward_proton_mass'] if str(adduct).endswith('-') else cfg['forward_proton_mass']
            shifts=list(dict.fromkeys([proton,shift/parent_charge]))
            charges=[1] if parent_charge==1 else [1,parent_charge]
            masses=[];desc=[]
            for transfer,charge,ion in itertools.product(cfg['forward_hydrogen_transfers'],charges,range(len(shifts))):
                values=(base+transfer*cfg['forward_hydrogen_mass']+shifts[ion]*charge)/charge
                valid=values>0
                for pos in np.flatnonzero(valid):
                    masses.append(float(values[pos]))
                    desc.append([*features[pos],transfer/2.,float(charge),float(ion),0.])
            if not masses:return None
            # Coalescing exact mass hypotheses prevents duplicate graph paths buying probability.
            at={}
            for mass,feature in zip(masses,desc):
                at.setdefault(round(mass,cfg['forward_mass_decimals']),(mass,feature))
            values=[at[k] for k in sorted(at)]
            return np.array([v[0] for v in values],np.float32),np.array([v[1] for v in values],np.float32),diag

def metadata(row,cfg):
    result=np.zeros(len(cfg['forward_adducts'])+1+5,np.float32)
    adduct=str(row.adduct);at=cfg['forward_adducts'].index(adduct) if adduct in cfg['forward_adducts'] else len(cfg['forward_adducts'])
    result[at]=1.
    energy=getattr(row,'collision_energy_ev',None)
    values=np.asarray([] if energy is None else energy,dtype=float).reshape(-1)
    values=values[np.isfinite(values)]
    if len(values):result[-5:-2]=np.clip([values.mean(),values.min(),values.max()],0,cfg['forward_ce_clip'])/cfg['forward_ce_scale']
    else:result[-2]=1.
    result[-1]=-1. if str(getattr(row,'ionization_mode','')).lower().startswith('neg') else 1.
    return result


def observations(row,cfg):
    mz=np.asarray(row.ms2_mzs,dtype=float);intensity=np.asarray(row.ms2_normalized_intensities,dtype=float)
    if mz.shape!=intensity.shape:raise ValueError('Unaligned observed spectrum')
    valid=np.isfinite(mz)&np.isfinite(intensity)&(mz>0)&(intensity>0)
    mz,intensity=mz[valid],intensity[valid]
    take=np.argsort(-intensity,kind='stable')[:cfg['forward_observed_peaks']]
    mz,intensity=mz[take],np.sqrt(intensity[take])
    if not len(mz):return None
    return mz.astype(np.float32),(intensity/max(float(intensity.sum()),1e-12)).astype(np.float32)


def make_model(cfg):
    import torch
    from torch import nn
    import torch.nn.functional as F
    class Forward(nn.Module):
        def __init__(self):
            super().__init__();d=cfg['forward_width']
            self.atom=nn.ModuleList(nn.Embedding(n,d) for n in wm.ATOM_SIZES)
            self.bond=nn.ModuleList(nn.Embedding(n,d) for n in [5,2,2])
            self.messages=nn.ModuleList(nn.Linear(d*2,d) for _ in range(cfg['forward_layers']))
            self.updates=nn.ModuleList(nn.GRUCell(d,d) for _ in range(cfg['forward_layers']))
            self.norm=nn.LayerNorm(d)
            self.intensity=nn.Sequential(nn.Linear(d+19+len(cfg['forward_adducts'])+6,d*2),nn.GELU(),nn.Linear(d*2,1))
        def encode(self,batch):
            h=sum(layer(batch['atoms'][:,i]) for i,layer in enumerate(self.atom))
            edge=sum(layer(batch['bonds'][:,i]) for i,layer in enumerate(self.bond));src,dst=batch['edges']
            for message,update in zip(self.messages,self.updates):
                values=F.silu(message(torch.cat([h[src],edge],dim=-1)))
                aggregate=torch.zeros_like(h).index_add(0,dst,values.to(h.dtype))
                h=update(aggregate,h)
            h=self.norm(h);out=torch.zeros(len(batch['counts']),h.shape[1],dtype=h.dtype,device=h.device)
            out.index_add_(0,batch['which'],h)
            return out/batch['counts'][:,None]
        def forward(self,graphs,features,meta,mask):
            graph=self.encode(graphs)
            count=features.shape[1]
            values=torch.cat([graph[:,None].expand(-1,count,-1),features,meta[:,None].expand(-1,count,-1)],dim=-1)
            logits=self.intensity(values).squeeze(-1).float().masked_fill(mask,float('-inf'))
            return logits.softmax(-1)
    return Forward()


def collate(examples,bank,cfg,device):
    """Examples are (graph,SMILES,one measured spectrum); the last component is background."""
    import torch
    retained=[]
    for graph,smiles,row in examples:
        observation=observations(row,cfg);peaks=bank.peaks(smiles,row.adduct)
        if observation is None or peaks is None:continue
        retained.append((graph,peaks,observation,row))
    if not retained:raise ValueError('No supported adduct/nonempty spectrum in forward batch')
    n=len(retained);nf=max(len(v[1][0])+1 for v in retained);no=max(len(v[2][0]) for v in retained)
    feature=np.zeros((n,nf,19),np.float32);mass=np.zeros((n,nf),np.float32)
    mask=np.ones((n,nf),bool);observed=np.zeros((n,no),np.float32);weights=np.zeros((n,no),np.float32)
    meta=[];bg=np.zeros(n,np.int64);ranges=np.zeros(n,np.float32)
    for i,(_,peaks,obs,row) in enumerate(retained):
        m,f,_=peaks;count=len(m);feature[i,:count]=f;mass[i,:count]=m
        feature[i,count,-1]=1.;bg[i]=count;mask[i,:count+1]=False
        observed[i,:len(obs[0])]=obs[0];weights[i,:len(obs[1])]=obs[1]
        ranges[i]=max(float(row.precursor_mz),float(obs[0].max()),cfg['forward_background_min_range'])+cfg['forward_background_margin']
        meta.append(metadata(row,cfg))
    tensors={name:torch.as_tensor(value,device=device) for name,value in
             dict(features=feature,mass=mass,mask=mask,observed=observed,weights=weights,
                  metadata=np.stack(meta),background_index=bg,ranges=ranges).items()}
    tensors['graphs']=wm.collate_graphs([v[0] for v in retained],device)
    return tensors


def likelihood(probabilities,batch,cfg):
    import torch
    mass=batch['mass'].float();observed=batch['observed'].float()
    sigma=torch.maximum(mass*cfg['forward_fragment_ppm']*1e-6,torch.full_like(mass,cfg['forward_fragment_da']))
    distance=(observed[:,:,None]-mass[:,None,:])/sigma[:,None,:]
    kernel=torch.exp(-.5*distance.square())/(math.sqrt(2*math.pi)*sigma[:,None,:])
    positions=torch.arange(mass.shape[1],device=mass.device)[None,:]
    is_background=positions==batch['background_index'][:,None]
    kernel=kernel.masked_fill(batch['mask'][:,None,:]|is_background[:,None,:],0.)
    density=(kernel*probabilities[:,None,:]).sum(-1)
    background=probabilities.gather(1,batch['background_index'][:,None]).squeeze(1)
    density=density+background[:,None]/batch['ranges'][:,None]
    score=(batch['weights']*density.clamp_min(cfg['forward_density_floor']).log()).sum(-1)
    explained=((abs(distance)<=cfg['forward_match_sigma'])&~(batch['mask']|is_background)[:,None,:]).any(-1)
    coverage=(explained*batch['weights']).sum(-1)
    return score,coverage,background
