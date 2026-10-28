"""Small authoring checks only, never a competition-data experiment."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import runpy
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from casmi import wildcard_model as wm, forward_spectrum as fs, fragment_assembly as fa

root=Path(__file__).parent
for number,name in [('049','hard_negative'),('050','forward_spectrum'),('051','fragment_assembly')]:
    cfg=json.loads((root/'configs'/f'exp_{number}.yaml').read_text())
    source=(root/'src/casmi'/f'{name}.py').read_text();tree=ast.parse(source)
    compile(tree,name,'exec')
    reads={n.slice.value for n in ast.walk(tree) if isinstance(n,ast.Subscript)
           and isinstance(n.value,ast.Name) and n.value.id=='cfg'
           and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)}
    assert not reads-set(cfg),(name,reads-set(cfg))
print('Three module imports, syntax and CONFIG names passed',flush=True)

torch.set_num_threads(2);torch.manual_seed(42)
cfg=json.loads((root/'configs/exp_050.yaml').read_text())
cfg.update(forward_width=16,forward_layers=1,forward_max_fragments=12,forward_ring_pair_cap=3)
ctx=dict(cfg=cfg,out=root/'.smoke_cache')
ctx['out'].mkdir(exist_ok=True)
row=SimpleNamespace(adduct='[M+H]+',collision_energy_ev=[20.],ionization_mode='positive',
                    precursor_mz=90.,ms2_mzs=[31.018,45.033,60.],ms2_normalized_intensities=[1.,.5,.2])
model=fs.make_model(cfg);bank=fs.FragmentBank(ctx)
batch=fs.collate([(wm.graph(s),s,row) for s in ['CCO','CCCO']],bank,cfg,'cpu')
prob=model(batch['graphs'],batch['features'],batch['metadata'],batch['mask'])
score,coverage,background=fs.likelihood(prob,batch,cfg)
loss=-score.mean();loss.backward()
assert torch.isfinite(loss) and torch.isfinite(score).all()
assert torch.allclose(prob.sum(-1),torch.ones(2),atol=1e-6)
print('Tiny forward likelihood/backward passed; loss',float(loss.detach()),flush=True)

cfg=json.loads((root/'configs/exp_051.yaml').read_text())
smiles='CCNCCO';key=fa.smiles_to_inchikey14(smiles)
groups=fa.pieces(smiles,cfg,key);roundtrips=0
for group in groups:
    ends=[p for p in group if p['sites']==1];centres=[p for p in group if p['sites']==2]
    ordered=ends if len(group)==2 else [ends[0],centres[0],ends[1]] if len(ends)==2 and len(centres)==1 else []
    if not ordered:continue
    product=fa.join(ordered)
    if product and fa.smiles_to_inchikey14(product)==key:
        mass=rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(product))
        assert abs(sum(p['mass'] for p in ordered)-mass)<1e-6
        roundtrips+=1
assert roundtrips>0
print('Tiny attachment-fragment roundtrip and additive mass passed;',roundtrips,'roundtrips',flush=True)
print('No full tests, GPU run, training session or competition data were used.',flush=True)
