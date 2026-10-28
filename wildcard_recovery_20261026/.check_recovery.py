"""Small local smoke check only: imports, configuration, scorer parity, padding and bridges."""
import ast
import json
from pathlib import Path
import runpy
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from casmi import wildcard_accel as wa, wildcard_recovery as wr, wildcard_model as wm

root=Path(__file__).parent
cfg=runpy.run_path(str(root/'.build_recovery.py'))['CONFIG']
parent=json.loads((root.parent/'wildcard_20261025/configs/exp_046.yaml').read_text())
for name in ('wildcard_recovery.py','wildcard_accel.py'):
    source=(root/'src/casmi'/name).read_text()
    tree=ast.parse(source)
    compile(tree,name,'exec')
    names={n.slice.value for n in ast.walk(tree) if isinstance(n,ast.Subscript)
           and isinstance(n.value,ast.Name) and n.value.id in ('cfg','recovery_cfg')
           and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)}
    assert not names-set(cfg), (name,names-set(cfg))
print('Imports, syntax and recovery CONFIG lookups: passed')

torch.manual_seed(42);torch.set_num_threads(2)
mc=dict(parent,width=32,heads=4,peak_layers=1,graph_layers=1,dropout=0.,candidate_batch=2)
models=[wm.make_model(mc).eval() for _ in range(2)]
scorer=wa.FrozenScorer(models,mc,dict(cfg,candidate_batch=3),device='cpu')
tokens=np.random.default_rng(42).normal(size=(8,wm.peak_width(mc))).astype(np.float32)
graphs=[wm.graph(s) for s in ['CCO','COC','CCCO','CCCCO']]
numeric=wa.precision_probe(scorer,[('query',tokens,graphs)],cfg)
altered=tokens.copy();altered[0,0]+=1
assert scorer.encode('query',tokens) is not scorer.encode('query',altered)
print('Cached scorer vs original:',numeric)

state=dict(key='ANSWER',smiles='CCO',scores=[1.,1.],library_score=0.,generated=False,parents=[],route='database',sources=['database'])
tail=[dict(key=f'FILLER{i}',smiles='C') for i in range(25)]
node=dict(states=[state],tail=tail,window_keys=['ANSWER'],screened_keys=['ANSWER'],window_count=1,library_reference_present=False,library_top=0.)
empty=dict(node,states=[],window_keys=[],screened_keys=[],window_count=0)
case=dict(nodes={'A':node,'B':empty},generation={'A':{'rows':[]},'B':{'rows':[]}},answers={'A':'ANSWER','B':'ABSENT'},
          edges=[dict(a='A',b='B',similarity=.9)])
policy=dict(scorer='ensemble',fusion='ranker',generation='off',network_weight=.5,generated_offset=0.)
predictions,table=wr.predict_case(case,policy,cfg)
assert predictions['A'][0]=='ANSWER' and all(len(set(v))==25 for v in predictions.values())
assert table.rr.tolist()==[1.,0.]
print('Tail-only padding and empty-candidate network: passed')

search=dict(parent,edit_seconds=1.,edit_attempts=1500,edit_products=24,switch_attempts=100,switch_products=8)
mass=rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles('OOCCO'))
proposals,diag=wr.propose_parent(('CCO',mass,search,dict(cfg,parent_seconds=5.,bridge_mass_paths=10),True))
assert any(route=='bridge' for _,_,route in proposals),diag
assert all(abs(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s))-mass)<=mass*cfg['candidate_ppm']*1e-6 for s,_,_ in proposals)
print('Off-target intermediate / on-target final bridge: passed;',len(proposals),'proposals')
print('No competition data, training, full suite or GPU execution performed.')
