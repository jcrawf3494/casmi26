"""Own precise-peak / molecular-graph scorer for the Molecular Sudoku wildcard.

No external weights, torch-geometric, online services or predicted formula input.
Graph representations use the same stereo/tautomer convention as the metric.
"""
from __future__ import annotations
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from rdkit import Chem
from . import next72 as n72, ranker_prod as rp

EDGE_DTYPE = np.dtype([('u','<u2'),('v','<u2'),('kind','u1'),('ring','u1'),('conj','u1')])
ATOM_SIZES = (119, 9, 9, 2, 9, 2, 9, 256)


@lru_cache(maxsize=50000)
def graph(smiles):
    canonical = n72.canonical_smiles(str(smiles))
    if not canonical:
        return None
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    atoms = np.array([[a.GetAtomicNum(), min(a.GetDegree(),8),
                        int(np.clip(a.GetFormalCharge()+4,0,8)), int(a.GetIsAromatic()),
                        min(a.GetTotalNumHs(),8), int(a.IsInRing()),
                        min(int(a.GetHybridization()),8), min(a.GetIsotope(),255)]
                       for a in mol.GetAtoms()], dtype=np.uint8)
    if not len(atoms) or len(atoms) >= 65536:
        return None
    edges = []
    for b in mol.GetBonds():
        kind = (4 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble()))
        kind = min(max(kind,1),4)
        for u,v in [(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),(b.GetEndAtomIdx(),b.GetBeginAtomIdx())]:
            edges.append((u,v,kind,int(b.IsInRing()),int(b.GetIsConjugated())))
    return dict(atoms=atoms, edges=np.array(edges,dtype=EDGE_DTYPE), smiles=canonical)


def build_cache(frame, folder, cfg, progress=lambda x: x):
    """Append-only cache; completed checkpoints can resume after an interrupted build."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    marker = folder/'progress.json'
    count = len(frame)
    offsets_a, offsets_e = np.zeros(count+1,np.int64), np.zeros(count+1,np.int64)
    valid = np.zeros(count,bool)
    start = 0
    if marker.exists():
        state = json.loads(marker.read_text())
        if state['count'] != count:
            raise ValueError('graph cache belongs to another pool')
        saved = np.load(folder/'offsets.npz')
        offsets_a, offsets_e, valid = saved['atoms'], saved['edges'], saved['valid']
        start = state['completed']
    with (folder/'atoms.bin').open('a+b') as af, (folder/'edges.bin').open('a+b') as ef:
        af.truncate(int(offsets_a[start])*8)
        ef.truncate(int(offsets_e[start])*EDGE_DTYPE.itemsize)
        af.seek(0,2); ef.seek(0,2)
        for i in progress(range(start,count)):
            value = graph(frame.iloc[i].smiles)
            keep = value is not None and len(value['atoms']) <= cfg['max_atoms']
            valid[i] = keep
            offsets_a[i+1],offsets_e[i+1] = offsets_a[i],offsets_e[i]
            if keep:
                value['atoms'].tofile(af); value['edges'].tofile(ef)
                offsets_a[i+1] += len(value['atoms']); offsets_e[i+1] += len(value['edges'])
            if (i+1)%cfg['cache_flush_every']==0 or i+1==count:
                af.flush();ef.flush();os.fsync(af.fileno());os.fsync(ef.fileno())
                tmp=folder/'offsets.tmp.npz'
                np.savez(tmp,atoms=offsets_a,edges=offsets_e,valid=valid)
                os.replace(tmp,folder/'offsets.npz')
                n72.atomic_json(dict(count=count,completed=i+1,atom_width=8,
                                     max_atoms=cfg['max_atoms']),marker)
        n72.atomic_json(dict(count=count,completed=count,atom_rows=int(offsets_a[-1]),
                             edge_rows=int(offsets_e[-1]),valid=int(valid.sum()),
                             atom_sizes=ATOM_SIZES,edge_itemsize=EDGE_DTYPE.itemsize),folder/'meta.json')
    graph.cache_clear()
    return GraphStore(folder)


class GraphStore:
    def __init__(self, folder):
        folder=Path(folder)
        self.meta=json.loads((folder/'meta.json').read_text())
        offsets=np.load(folder/'offsets.npz')
        self.a,self.e,self.valid=offsets['atoms'],offsets['edges'],offsets['valid']
        self.atoms=np.memmap(folder/'atoms.bin',mode='r',dtype=np.uint8,
                             shape=(self.meta['atom_rows'],8))
        self.edges=np.memmap(folder/'edges.bin',mode='r',dtype=EDGE_DTYPE,
                             shape=(self.meta['edge_rows'],))

    def __getitem__(self,index):
        if not self.valid[index]:
            return None
        return dict(atoms=self.atoms[self.a[index]:self.a[index+1]],
                    edges=self.edges[self.e[index]:self.e[index+1]])


def stage_cache(folder):
    """Avoid random training reads through the Drive FUSE mount."""
    local=Path(tempfile.mkdtemp(prefix='wildcard_graphs_'))/'graphs'
    shutil.copytree(folder,local)
    print('Graph cache staged to VM SSD:',local,flush=True)
    return local


def collate_graphs(values, device):
    import torch
    atoms,uv,bonds,which,counts=[],[],[],[],[]
    offset=0
    for i,value in enumerate(values):
        if value is None:
            raise ValueError('invalid graph passed to model')
        n=len(value['atoms']); counts.append(n)
        atoms.append(value['atoms'].astype(np.int64))
        edge=value['edges']
        uv.append(np.stack([edge['u'],edge['v']],axis=0).astype(np.int64)+offset)
        bonds.append(np.stack([edge['kind'],edge['ring'],edge['conj']],axis=1).astype(np.int64))
        which.append(np.full(n,i,np.int64));offset+=n
    return dict(atoms=torch.from_numpy(np.concatenate(atoms)).to(device),
        edges=torch.from_numpy(np.concatenate(uv,axis=1)).to(device),
        bonds=torch.from_numpy(np.concatenate(bonds)).to(device),
        which=torch.from_numpy(np.concatenate(which)).to(device),
        counts=torch.tensor(counts,dtype=torch.long,device=device))


def peak_width(cfg):
    return 12 + len(cfg['adducts']) + 1 + 4*len(cfg['fourier_frequencies'])


def spectrum(rows,cfg):
    """Each peak retains its spectrum's CE/adduct; no rounded mass bins."""
    masses=[m for m in (rp.query_mass(r,{}) for r in rows) if np.isfinite(m)]
    mass=float(np.median(masses)) if masses else 0.
    tokens=[]
    for row in rows[:cfg['spectra_eval']]:
        mz=np.asarray(row.ms2_mzs,dtype=float).reshape(-1)
        intensity=np.asarray(row.ms2_normalized_intensities,dtype=float).reshape(-1)
        if mz.shape!=intensity.shape:
            raise ValueError('unaligned spectrum arrays')
        keep=np.isfinite(mz)&np.isfinite(intensity)&(mz>0)&(intensity>0)
        mz,intensity=mz[keep],intensity[keep]
        pick=np.argsort(-intensity,kind='stable')[:cfg['peaks_per_spectrum']]
        mz,intensity=mz[pick],intensity[pick]
        energy=getattr(row,'collision_energy_ev',None)
        ce=np.asarray([] if energy is None else energy,dtype=float).reshape(-1)
        ce=ce[np.isfinite(ce)]
        ce_values=([ce.mean(),ce.min(),ce.max(),0.] if len(ce) else [0.,0.,0.,1.])
        adduct=np.zeros(len(cfg['adducts'])+1,np.float32)
        label=str(row.adduct)
        adduct[cfg['adducts'].index(label) if label in cfg['adducts'] else -1]=1.
        # Precursor token ensures even an empty fragment spectrum has one unmasked token.
        for m,z,is_precursor in [(float(row.precursor_mz),1.,1.)]+list(zip(mz,intensity,np.zeros(len(mz)))):
            loss=mass-m
            base=[m/cfg['mass_scale'],loss/cfg['mass_scale'],m/max(float(row.precursor_mz),1.),
                  np.sqrt(z),np.log1p(100*z)/np.log(101),ce_values[0]/cfg['ce_scale'],
                  ce_values[1]/cfg['ce_scale'],ce_values[2]/cfg['ce_scale'],ce_values[3],
                  mass/cfg['mass_scale'],is_precursor,
                  -1. if str(getattr(row,'ionization_mode','')).lower().startswith('neg') else 1.]
            fourier=[]
            for value in [m,loss]:
                for frequency in cfg['fourier_frequencies']:
                    fourier.extend([np.sin(value*frequency),np.cos(value*frequency)])
            tokens.append(np.array(base+adduct.tolist()+fourier,np.float32))
    if not tokens:
        tokens=[np.zeros(peak_width(cfg),np.float32)]
    return np.nan_to_num(np.stack(tokens),nan=0.,posinf=0.,neginf=0.)


def collate_spectra(values,device):
    import torch
    length=max(map(len,values));width=values[0].shape[1]
    x=np.zeros((len(values),length,width),np.float32)
    mask=np.ones((len(values),length),bool)
    for i,value in enumerate(values):
        x[i,:len(value)]=value;mask[i,:len(value)]=False
    return torch.from_numpy(x).to(device),torch.from_numpy(mask).to(device)


def make_model(cfg):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class SudokuScorer(nn.Module):
        def __init__(self):
            super().__init__()
            d=cfg['width']; self.d=d
            self.peak=nn.Sequential(nn.Linear(peak_width(cfg),d),nn.GELU(),nn.LayerNorm(d))
            block=nn.TransformerEncoderLayer(d,cfg['heads'],d*4,cfg['dropout'],
                                             batch_first=True,norm_first=True)
            self.transformer=nn.TransformerEncoder(block,cfg['peak_layers'],enable_nested_tensor=False)
            self.atom=nn.ModuleList(nn.Embedding(size,d) for size in ATOM_SIZES)
            self.bond=nn.ModuleList(nn.Embedding(size,d) for size in [5,2,2])
            self.messages=nn.ModuleList(nn.Linear(d*2,d) for _ in range(cfg['graph_layers']))
            self.updates=nn.ModuleList(nn.GRUCell(d,d) for _ in range(cfg['graph_layers']))
            self.graph_norm=nn.LayerNorm(d)
            self.cross=nn.MultiheadAttention(d,cfg['heads'],cfg['dropout'],batch_first=True)
            self.readout=nn.Sequential(nn.Linear(d*5,d*2),nn.GELU(),nn.Dropout(cfg['dropout']),
                                       nn.Linear(d*2,1))

        def encode_spectra(self,peaks,mask):
            value=self.transformer(self.peak(peaks),src_key_padding_mask=mask)
            weight=(~mask).to(value.dtype)
            pooled=(value*weight[:,:,None]).sum(1)/weight.sum(1,keepdim=True).clamp_min(1.)
            return value,F.normalize(pooled,dim=-1)

        def encode_graphs(self,batch):
            h=sum(layer(batch['atoms'][:,i]) for i,layer in enumerate(self.atom))
            e=sum(layer(batch['bonds'][:,i]) for i,layer in enumerate(self.bond))
            src,dst=batch['edges']
            for message,update in zip(self.messages,self.updates):
                m=F.silu(message(torch.cat([h[src],e],dim=-1)))
                aggregate=torch.zeros_like(h).index_add(0,dst,m.to(h.dtype))
                h=update(aggregate,h)
            h=self.graph_norm(h)
            count=batch['counts']; which=batch['which']; n=len(count)
            pooled=torch.zeros(n,self.d,device=h.device,dtype=h.dtype).index_add(0,which,h)
            pooled=F.normalize(pooled/count[:,None],dim=-1)
            ptr=torch.cat([count.new_zeros(1),count.cumsum(0)[:-1]])
            pos=torch.arange(len(h),device=h.device)-ptr[which]
            padded=torch.zeros(n,int(count.max()),self.d,device=h.device,dtype=h.dtype)
            mask=torch.ones(n,int(count.max()),device=h.device,dtype=torch.bool)
            padded[which,pos]=h;mask[which,pos]=False
            return pooled,padded,mask

        def forward(self,peaks,peak_mask,graphs,owner):
            tokens,q=self.encode_spectra(peaks,peak_mask)
            g,atoms,atom_mask=self.encode_graphs(graphs)
            aligned,_=self.cross(atoms,tokens[owner],tokens[owner],
                                  key_padding_mask=peak_mask[owner],need_weights=False)
            weight=(~atom_mask).to(aligned.dtype)
            aligned=(aligned*weight[:,:,None]).sum(1)/weight.sum(1,keepdim=True).clamp_min(1.)
            query=q[owner]
            cross=self.readout(torch.cat([query,g,aligned,query*g,abs(query-g)],dim=-1)).flatten()
            dual=(query*g).sum(-1)/cfg['contrastive_temperature']
            return cross+cfg['dual_score_weight']*dual,dual

    return SudokuScorer()


def score_candidates(models,tokens,values,cfg,device,chunk=None):
    import torch
    chunk=cfg['candidate_batch'] if chunk is None else chunk
    output=np.zeros(len(values),np.float32)
    for model in models:
        model.eval()
        with torch.no_grad():
            for start in range(0,len(values),chunk):
                stop=min(start+chunk,len(values))
                x,mask=collate_spectra([tokens],device)
                g=collate_graphs(values[start:stop],device)
                owner=torch.zeros(stop-start,dtype=torch.long,device=device)
                score,_=model(x,mask,g,owner)
                output[start:stop]+=score.float().cpu().numpy()/len(models)
    return output


def embed_pool(model,store,folder,cfg,device,progress=lambda x: x):
    import torch
    destination=Path(folder)/'pool_vectors.npy'
    vectors=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float16,
                                    shape=(len(store.valid),cfg['width']))
    model.eval()
    with torch.no_grad():
        for start in progress(range(0,len(store.valid),cfg['embed_batch'])):
            ids=[i for i in range(start,min(start+cfg['embed_batch'],len(store.valid))) if store.valid[i]]
            if ids:
                batch=collate_graphs([store[i] for i in ids],device)
                value,_,_=model.encode_graphs(batch)
                vectors[ids]=value.float().cpu().numpy().astype(np.float16)
            vectors.flush()
    return destination
