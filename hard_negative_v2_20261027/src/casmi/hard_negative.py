"""exp_049: deployment-candidate hard-negative training with a paired random control.

Mining sees supervised TRAINING identities only. Calibration/report answers are
never inserted into inference candidates. Parent artifacts are read-only.
"""
from __future__ import annotations
from contextlib import nullcontext
from collections import OrderedDict
from functools import lru_cache
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import wildcard_model as wm, wildcard_training as wt, wildcard_search as ws
from . import wildcard_accel as wa, next72 as n72, large_gain_common as lg
from .metric import smiles_to_inchikey14


@lru_cache(maxsize=100000)
def formula(smiles):
    mol=Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def molecule_seed(key,seed):
    return int.from_bytes(hashlib.sha256((str(seed)+':'+key).encode()).digest()[:8],'little')


def training_keys(ctx,cfg):
    available=set(ctx['train_keys'])
    frame=ctx['frame']
    np_like=set(frame.loc[frame.ingest_lib.isin(cfg['hn_np_libraries']),'canonical_key']) & available
    rng=np.random.default_rng(cfg['seed'])
    n=min(cfg['hn_mining_molecules'],len(available))
    preferred=min(len(np_like),int(n*cfg['hn_np_share']))
    picked=set(rng.choice(sorted(np_like),preferred,replace=False).tolist()) if preferred else set()
    remaining=sorted(available-picked)
    picked.update(rng.choice(remaining,n-len(picked),replace=False).tolist())
    return sorted(picked)


def mine(ctx,cfg,progress):
    """Persist one record per training molecule; screen by each frozen seed + mean."""
    folder=Path(ctx['out'])/'mined_training';folder.mkdir(parents=True,exist_ok=True)
    chosen=training_keys(ctx,cfg)
    all_train=set(ctx['train_keys'])
    forbidden=set(ctx['frame'].canonical_key)-all_train
    n72.atomic_json(dict(keys=chosen,forbidden_identities=len(forbidden),
        rationale='Training identities only; NP and every non-training labelled identity excluded even as negatives.'),folder/'manifest.json')
    pool,store,teacher=ctx['pool'],ctx['store'],ctx['scorer']
    records=[];started=time.perf_counter()
    for key in progress(chosen,desc='Mine actual wrong training candidates'):
        path=folder/(key+'.json')
        if path.exists():
            record=json.loads(path.read_text())
            if record.get('usable'):records.append(record)
            continue
        rng=np.random.default_rng(molecule_seed(key,cfg['seed']))
        rows=lg.rows(ctx,key,rng)
        mass=ws.neutral(rows);true=pool.at[key]
        ids=pool.window(mass,cfg['candidate_ppm']) if np.isfinite(mass) else []
        eligible=np.asarray([int(i) for i in ids if int(i)!=true and store.valid[int(i)]
                             and pool.keys[int(i)] not in forbidden],dtype=np.int64)
        if true not in ids or not len(eligible):
            n72.atomic_json(dict(key=key,usable=False,reason='truth outside mass window or no distinct negatives'),path)
            continue
        tokens=wm.spectrum(rows,ctx['model_cfg'])
        q=teacher.screen_queries('mine:'+key,tokens)
        q=[v.detach().float().cpu().numpy() for v in q]
        dual=np.stack([np.asarray(v[eligible],np.float32)@vquery
                       for v,vquery in zip(ctx['vectors'],q)])
        shortlist=[]
        for values in list(dual)+[dual.mean(0)]:
            order=np.argsort(-values,kind='stable')[:cfg['hn_teacher_screen']]
            shortlist.extend(eligible[order].tolist())
        shortlist=list(dict.fromkeys(shortlist))
        scores=teacher.score('mine:'+key,tokens,[store[i] for i in shortlist]).mean(1)
        ranked=[i for i,_ in sorted(zip(shortlist,scores),key=lambda p:(-float(p[1]),pool.keys[p[0]]))]
        true_formula=formula(pool.smiles[true])
        same=[i for i in ranked if formula(pool.smiles[i])==true_formula][:cfg['hn_same_formula_quota']]
        hard=list(dict.fromkeys(same+ranked))[:cfg['hn_negatives']]
        if len(hard)<min(cfg['hn_negatives'],len(eligible)):
            remainder=[int(i) for i in eligible if int(i) not in hard]
            hard+=rng.choice(remainder,min(len(remainder),cfg['hn_negatives']-len(hard)),replace=False).tolist()
        random=rng.choice(eligible,len(hard),replace=False).tolist()
        virtual=[]
        if rng.random()<cfg['hn_virtual_share']:
            proposed=wt.virtual_negatives(pool.smiles[true],cfg['hn_virtual_attempts'],cfg['hn_virtual_products'])
            used=set(pool.keys[i] for i in [true]+hard+random)
            for smi in proposed:
                identity=smiles_to_inchikey14(smi);graph=wm.graph(smi)
                if identity and identity not in used|forbidden and graph is not None and len(graph['atoms'])<=ctx['model_cfg']['max_atoms']:
                    virtual.append(smi);used.add(identity)
        record=dict(key=key,usable=True,true=int(true),hard=hard,random=random,virtual=virtual,
                    natural_window=len(ids),eligible_negatives=len(eligible),teacher_scored=len(shortlist),
                    same_formula_negatives=sum(formula(pool.smiles[i])==true_formula for i in hard),
                    unique_negatives=len(hard)+len(virtual))
        n72.atomic_json(record,path);records.append(record)
    if not records:raise ValueError('No usable mined slates; inspect pool, mass and splits')
    summary=dict(requested=len(chosen),usable=len(records),seconds=time.perf_counter()-started,
                 median_unique_negatives=float(np.median([r['unique_negatives'] for r in records])),
                 same_formula_total=sum(r['same_formula_negatives'] for r in records),
                 virtual_total=sum(len(r['virtual']) for r in records),
                 note='Mined training slates may add their labelled positive; evaluation slates never do.')
    n72.atomic_json(summary,folder/'summary.json');print('Mining summary:',summary,flush=True)
    return records


def batch(ctx,records,arm,cfg,rng):
    tokens=[];graphs=[];owners=[];lengths=[]
    for record in rng.choice(records,size=cfg['hn_batch_queries'],replace=True):
        rows=lg.rows(ctx,record['key'],rng)
        tokens.append(wm.spectrum(rows,ctx['model_cfg']))
        ids=[record['true']]+record[arm]
        values=[ctx['store'][i] for i in ids]+[wm.graph(s) for s in record['virtual']]
        graphs.extend(values);owners.extend([len(tokens)-1]*len(values));lengths.append(len(values))
    return tokens,graphs,np.asarray(owners,np.int64),lengths


def segmented_loss(scores,lengths):
    """Each variable-length unique slate contributes equally; true candidate is first."""
    import torch
    losses=[];start=0
    for length in lengths:
        slate=scores[start:start+length]
        losses.append(torch.logsumexp(slate,0)-slate[0]);start+=length
    if start!=len(scores):raise ValueError('Segment lengths do not match candidate scores')
    return torch.stack(losses).mean()


class Scorer:
    def __init__(self,ctx,model):
        self.ctx=ctx
        self.model=model
        self.fast=wa.FrozenScorer([model],ctx['model_cfg'],ctx['cfg'],ctx['device'])
        self.cache=OrderedDict()

    def __call__(self,key,rows,candidates):
        self.model.eval()
        tokens=wm.spectrum(rows,self.ctx['model_cfg'])
        token=(key,hashlib.sha256(tokens.tobytes()).hexdigest(),tuple(c['key'] for c in candidates))
        if token in self.cache:
            self.cache.move_to_end(token)
            return self.cache[token].copy()
        values=[]
        for candidate in candidates:
            index=self.ctx['pool'].at.get(candidate['key'])
            values.append(self.ctx['store'][index] if index is not None else wm.graph(candidate['smiles']))
        if not values:return np.empty(0,np.float32)
        result=self.fast.score(key,tokens,values)[:,0]
        self.cache[token]=result.copy()
        while len(self.cache)>self.ctx['cfg']['hn_score_cache_queries']:self.cache.popitem(last=False)
        return result


def _state(model,optimizer,rng,step,best,history,device):
    import torch
    return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None,
        step=step,best=best,history=history)


def train(ctx,records,calibration,cfg,progress):
    """Same warm start, query RNG, counts and steps; only pool-negative selection changes."""
    import torch
    device=ctx['device'];out=Path(ctx['out']);result={}
    for arm in ('random','hard'):
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        rng=np.random.default_rng(cfg['seed'])
        model=wm.make_model(ctx['model_cfg']).to(device)
        model.load_state_dict(ctx['models'][cfg['hn_parent_seed_index']].state_dict(),strict=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['hn_lr'],weight_decay=cfg['hn_weight_decay'])
        folder=out/('finetune_'+arm);folder.mkdir(parents=True,exist_ok=True)
        resume=folder/'resume.pt';best_file=folder/'best.pt';start=0;best=-float('inf');history=[]
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
            if device=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
            start,best,history=state['step'],state['best'],state['history']
        initial=Scorer(ctx,model)
        # The starting checkpoint is selectable: further training is allowed to lose.
        if not best_file.exists():
            metrics,_,_=lg.evaluate(ctx,calibration,initial,dict(fusion='ranker'))
            best=metrics['C2']['mrr']
            wt.save_torch({k:v.detach().cpu() for k,v in model.state_dict().items()},best_file)
            history=[dict(step=0,calibration_mrr=best,c1=metrics['C1']['mrr'],loss=None)]
        baseline_c1=history[0]['c1']
        use_amp=bool(cfg['hn_bf16'] and device=='cuda' and torch.cuda.is_bf16_supported())
        tic=time.perf_counter();saved_at=tic;losses=[]
        print(arm,'training precision:','BF16 autocast' if use_amp else 'FP32',flush=True)
        for step in progress(range(start,cfg['hn_steps']),desc='Fine-tune '+arm):
            model.train();tokens,values,owner,lengths=batch(ctx,records,arm,cfg,rng)
            x,mask=wm.collate_spectra(tokens,device);graphs=wm.collate_graphs(values,device)
            owner=torch.from_numpy(owner).to(device)
            amp=torch.autocast('cuda',dtype=torch.bfloat16) if use_amp else nullcontext()
            try:
                with amp:
                    scores,dual=model(x,mask,graphs,owner)
                    loss=segmented_loss(scores.float(),lengths)+cfg['hn_dual_weight']*segmented_loss(dual.float(),lengths)
            except RuntimeError:
                if not use_amp:raise
                use_amp=False
                scores,dual=model(x,mask,graphs,owner)
                loss=segmented_loss(scores.float(),lengths)+cfg['hn_dual_weight']*segmented_loss(dual.float(),lengths)
                print('Hard-negative training: optional BF16 path unavailable; using FP32.',flush=True)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite hard-negative loss; stop and retain prior checkpoint')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['hn_grad_clip']);optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if step+1==start+cfg['hn_timing_steps']:
                seconds=(time.perf_counter()-tic)/cfg['hn_timing_steps']
                print(f'\n{seconds:.3f}s/update; {2*cfg["hn_steps"]*seconds/3600:.2f}h two-arm updates, excluding mining/validation',flush=True)
            due=(step+1)%cfg['hn_validate_every']==0 or step+1==cfg['hn_steps']
            if due:
                model.eval()
                scorer=Scorer(ctx,model)  # fresh query cache after any parameter update
                metrics,_,_=lg.evaluate(ctx,calibration,scorer,dict(fusion='ranker'))
                value=metrics['C2']['mrr'];safe=metrics['C1']['mrr']>=baseline_c1-cfg['hn_max_c1_regret']
                history.append(dict(step=step+1,calibration_mrr=value,c1=metrics['C1']['mrr'],
                                    eligible=bool(safe),loss=float(np.mean(losses[-cfg['hn_validate_every']:]))))
                if safe and value>best:
                    best=value;wt.save_torch({k:v.detach().cpu() for k,v in model.state_dict().items()},best_file)
                n72.atomic_json(history,folder/'history.json')
                print('\n',arm,'step',step+1,'C2',round(value,4),'best',round(best,4),'C1 guard',safe,flush=True)
            if due or time.perf_counter()-saved_at>=cfg['hn_checkpoint_minutes']*60:
                wt.save_torch(_state(model,optimizer,rng,step+1,best,history,device),resume)
                saved_at=time.perf_counter()
        model.load_state_dict(torch.load(best_file,map_location='cpu',weights_only=True));model.eval().requires_grad_(False)
        result[arm]=model
        n72.atomic_json(dict(best=best,history=history,bf16=use_amp),folder/'summary.json')
    return result


def final_report(ctx,models,calibration,report_cases,cfg):
    """Policy and arm choice are frozen on calibration; NP report is descriptive."""
    import torch
    scorers={arm:Scorer(ctx,model) for arm,model in models.items()}
    policies={arm:lg.choose_fusion(ctx,calibration,score) for arm,score in scorers.items()}
    for arm in policies:policies[arm]['tag']=arm
    calibration_values={}
    for arm,score in scorers.items():
        metrics,_,_=lg.evaluate(ctx,calibration,score,policies[arm])
        calibration_values[arm]=metrics['C2']['mrr']
    safe=[arm for arm in ('random','hard') if policies[arm].get('calibration_guard_passed',True)]
    chosen=max(safe or ['random','hard'],key=lambda arm:(calibration_values[arm],arm=='random'))
    results={arm:lg.compare(ctx,report_cases,score,policies[arm]) for arm,score in scorers.items()}
    _,hard_table,_=lg.evaluate(ctx,report_cases,scorers['hard'],policies['hard'])
    _,random_table,_=lg.evaluate(ctx,report_cases,scorers['random'],policies['random'])
    joined=hard_table.merge(random_table[['proxy','canonical_key','rr']],on=['proxy','canonical_key'],suffixes=('','_random'))
    paired={proxy:n72.interval(part.rr,part.rr_random,cfg['seed'],cfg['bootstrap_draws']) for proxy,part in joined.groupby('proxy')}
    isomers=same_formula_diagnostic(ctx,report_cases,scorers,cfg)
    comparisons=[paired['C2'],results['hard']['paired']['C2']]
    if not policies['hard'].get('calibration_guard_passed',True):
        verdict='REJECTED_C1_GUARD'
    elif all(x['ci95'][0]>=cfg['hn_minimum_gain'] for x in comparisons):
        verdict='SUPPORTED_HARD_NEGATIVE_GAIN'
    elif any(x['ci95'][1]<cfg['hn_minimum_gain'] for x in comparisons):
        verdict='NO_LARGE_HARD_NEGATIVE_GAIN'
    else:
        verdict='INCONCLUSIVE_HARD_NEGATIVE_GAIN'
    result=dict(arms=results,hard_minus_random=paired,same_formula_diagnostic=isomers,calibration_selected_arm=chosen,
        calibration_c2=calibration_values,policies=policies,
        verdict=verdict,calibration_selected_arm_verdict=results[chosen]['verdict'],
        predeclared_minimum_paired_c2_gain=cfg['hn_minimum_gain'],target=.7,hidden_score=None,
        limitations='Same screened candidate universe; cannot fix screening misses or generate a new scaffold. NP report already informed design; iterative development.',
        next_step='Adopt only if paired ranking gain survives controls; otherwise inspect same-formula representation instead of increasing steps.')
    n72.atomic_json(result,Path(ctx['out'])/'hard_negative_metrics.json')
    for arm,model in models.items():
        wt.save_torch({k:v.detach().cpu() for k,v in model.state_dict().items()},Path(ctx['out'])/f'{arm}_selected_weights.pt')
    return result


def same_formula_diagnostic(ctx,cases,scorers,cfg):
    """Labelled-report oracle-formula diagnostic only; never changes predictions."""
    case=cases['C2'];records=[]
    for key,node in case['nodes'].items():
        candidates=node['states'];answer=case['answers'][key]
        true=next((row for row in candidates if row['key']==answer),None)
        if true is None:continue
        target=formula(true['smiles'])
        subset=[i for i,row in enumerate(candidates) if formula(row['smiles'])==target]
        n=len(subset)
        if n<2:continue
        row=dict(canonical_key=key,n=n,random_order_mrr=n72.random_mrr(n,cfg['slots']))
        for arm,score_fn in scorers.items():
            values=score_fn(key,case['queries'][key],candidates)
            order=sorted(subset,key=lambda i:(-float(values[i]),candidates[i]['key']))
            row[arm]=n72.key_rr([candidates[i]['key'] for i in order],answer,cfg['slots'])
        records.append(row)
    if not records:return dict(n=0,scope='No reachable non-singleton same-formula groups in screened report slates')
    import pandas as pd
    table=pd.DataFrame(records);n72.save_frame(table,Path(ctx['out'])/'same_formula_diagnostic.parquet')
    return dict(n=len(table),hard_mrr=float(table.hard.mean()),random_trained_mrr=float(table.random.mean()),
        random_order_mrr=float(table.random_order_mrr.mean()),
        hard_minus_random_trained=n72.interval(table.hard,table.random,cfg['seed'],cfg['bootstrap_draws']),
        hard_minus_random_order=n72.interval(table.hard,table.random_order_mrr,cfg['seed'],cfg['bootstrap_draws']),
        per_group_size={str(n):dict(queries=len(part),hard=float(part.hard.mean()),
                                  random_trained=float(part.random.mean()),random_order=float(part.random_order_mrr.mean()))
                        for n,part in table.groupby('n')},
        scope='Oracle-formula diagnostic on already reached report answers; excludes singletons and is never deployed.')
