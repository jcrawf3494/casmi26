"""Focused authoring checks: legacy replay parity and independent-library routing."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
from casmi import wildcard_finishing as wf, library_fusion as lf, large_gain_common as lg
from casmi import pilot_replay, finish_diagnostics

root=Path(__file__).parent
cfg=json.loads((root/'configs/exp_046_v3.yaml').read_text())
for name in ('wildcard_finishing','library_fusion','finish_diagnostics'):
    tree=ast.parse((root/'src/casmi'/f'{name}.py').read_text())
    reads={n.slice.value for n in ast.walk(tree) if isinstance(n,ast.Subscript) and isinstance(n.ctx,ast.Load)
        and isinstance(n.value,ast.Name) and n.value.id=='cfg'
        and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)}
    assert not reads-set(cfg),(name,reads-set(cfg))
print('Imports, helper syntax and finishing CONFIG lookups passed.')

reference=root.parent/'wildcard_recovery_20261026/src/casmi/wildcard_recovery.py'
spec=importlib.util.spec_from_file_location('casmi.original_v2_reference',reference)
v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
def row(key,scores,generated=False):
    return dict(key=key,smiles='CCO',scores=scores,generated=generated,parents=[],
                route='direct' if generated else 'database',library_score=.1 if key.startswith('LIB') else 0.)
tail=[dict(key='TAIL'+str(i),smiles='C') for i in range(25)]
node=dict(states=[row('TRUE',[1.,1.]),row('LIB_A',[.3,.4]),row('LIB_B',[-1.,-.5])],
          tail=tail,library_top=.99,window_keys=['TRUE','LIB_A','LIB_B'],screened_keys=['TRUE'],
          window_count=3,library_reference_present=True)
case=dict(nodes={'QUERY':node},generation={'QUERY':{'rows':[row('GENERATED',[1.3,1.2],True)]}},
          answers={'QUERY':'TRUE'},queries={'QUERY':[]},edges=[])
cases={p:copy.deepcopy(case) for p in ('C1','C2','C3')}
policy=dict(scorer='ensemble',fusion='production',generation='direct',network_weight=0.,generated_offset=-2.)
old,old_table,old_predictions=v2.evaluate(cases,policy,cfg)
new,new_table,new_predictions=wf.evaluate(dict(cfg=cfg),cases,
    dict(view='best_ensemble',mode='legacy',lead=3,generation='direct',offset=-2.))
assert old_predictions==new_predictions
assert all(old[p]['mrr']==new[p]['mrr'] for p in cases)
print('Legacy saved-state replay matches original v2 scoring and predictions.')

library,confidence=lf.library(node,node['states'])
assert confidence==.1 and library==['LIB_A','LIB_B']
ctx=dict(cfg=cfg)
fixed,_,pred=wf.evaluate(ctx,cases,dict(view='best_ensemble',mode='retained',lead=3,generation='off',offset=0.))
assert pred['C1']['QUERY'][0]=='TRUE'
for proxy in cases:
    cases[proxy]['nodes']['QUERY']['independent_library']=[dict(key='OUTSIDE10',smiles='CC',score=.99)]
independent,_,pred=wf.evaluate(ctx,cases,dict(view='best_ensemble',mode='independent',lead=3,generation='off',offset=0.))
assert pred['C1']['QUERY'][0]=='OUTSIDE10'
shared,_,pred=lg.evaluate(ctx,cases,lg.frozen_score(ctx),dict(fusion='production'))
assert pred['C1']['QUERY'][0]=='OUTSIDE10'
assert all(len(set(order))==25 for proxy in pred.values() for order in proxy.values())
print('Confidence/list correction, independent 20-ppm evidence and shared pilot fusion passed.')
print('No competition-data run, GPU operation, training or full test suite performed.')
