"""Resumable paired training, full mass-window evaluation and production refit."""
from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from . import sprint_io as sio
from . import sprint_data as sd


def save_checkpoint(path,state):
    import torch
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)


def negative_pools(cache,pool,train_keys,count):
    """No calibration/report identity appears in the optimizer's positive or negative set."""
    ids=np.array([pool.at[k] for k in train_keys if k in pool.at],int)
    if len(ids)<3:raise ValueError('at least three eligible training structures required')
    ids=ids[np.argsort(pool.mass[ids],kind='stable')];masses=pool.mass[ids]
    formulas=pool.frame.formula.to_numpy();groups={}
    for i in ids:groups.setdefault(formulas[i],[]).append(i)
    result={}
    for i in ids:
        pos=np.searchsorted(masses,pool.mass[i]);near=ids[max(0,pos-count):pos+count+1]
        same=[int(j) for j in groups[formulas[i]] if j!=i]
        rest=sorted((int(j) for j in near if j!=i),key=lambda j:(abs(pool.mass[j]-pool.mass[i]),j))
        result[pool.keys[i]]=np.array(list(dict.fromkeys(same+rest))[:count],int)
    return result


def sample(cache,pool,keys,pools,cfg,rng):
    keys=rng.choice(keys,size=min(cfg['batch_size'],len(keys)),replace=False)
    rows=[int(rng.choice(cache.groups[k])) for k in keys];x,meta=cache.spectra(rows)
    fp=[]
    for k in keys:
        neg=pools[k];chosen=rng.choice(neg,size=cfg['negatives'],replace=len(neg)<cfg['negatives'])
        # Unique alternatives only: pad repeats with a mask rather than double-counting identities.
        candidates=[pool.at[k]]+list(dict.fromkeys(chosen.tolist()))
        candidates += [pool.at[k]]*(cfg['negatives']+1-len(candidates))
        fp.append(pool.fps(candidates))
    return x,meta,np.stack(fp),keys


def _device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def fit(cache,pool,cfg,backbone,folder,calibration=None,refit_steps=None):
    import torch
    from torch.nn import functional as F
    from tqdm.auto import tqdm
    from .sprint_models import Ranker
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    effective=dict(cfg,backbone=backbone,refit_steps=refit_steps)
    if (folder/'config.json').exists() and sio.read_json(folder/'config.json')!=effective:
        raise ValueError('resume config differs; use a new run directory')
    sio.write_json(folder/'config.json',effective)
    device=_device()
    if cfg['require_gpu'] and device!='cuda':raise RuntimeError('training requires GPU; CPU is smoke only')
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    keys=sorted(cache.groups if refit_steps is not None else cache.mol.loc[cache.mol.role.eq('train'),'key'])
    pools=negative_pools(cache,pool,keys,cfg['negative_pool']);keys=sorted(pools)
    excluded=[] if refit_steps is not None else sorted(set(cache.mol.key)-set(keys))
    sio.write_json(folder/'training_scope.json',dict(training_keys=keys,excluded_keys=excluded,
        production_refit=refit_steps is not None,source_cache=str(cache.folder),smoke=cfg.get('smoke',False)))
    model=Ranker(cfg,backbone).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    steps=refit_steps if refit_steps is not None else cfg['steps']
    step=0;best=-1.;best_step=0;history=[];seen=set()
    if (folder/'resume.pt').exists():
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        step=state['step'];best=state['best'];best_step=state['best_step'];history=state['history'];seen=set(state['seen'])
        rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
        if device=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    t0=time.perf_counter();losses=[]
    for s in tqdm(range(step+1,steps+1),desc=f'{backbone} ranking',miniters=10,maxinterval=20):
        x,m,fp,batch_keys=sample(cache,pool,keys,pools,cfg,rng);seen.update(batch_keys)
        x=torch.tensor(x,device=device);m=torch.tensor(m,device=device);fp=torch.tensor(fp,device=device)
        model.train();optimizer.zero_grad(set_to_none=True)
        logits,aux=model(x,m,fp)
        repeated=(fp[:,1:]==fp[:,:1]).all(-1)
        logits[:,1:]=logits[:,1:].masked_fill(repeated,float('-inf'))
        loss=F.cross_entropy(logits,torch.zeros(len(x),dtype=torch.long,device=device))
        loss=loss+cfg['aux_weight']*F.binary_cross_entropy_with_logits(aux,fp[:,0])
        if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip']);optimizer.step()
        losses.append(float(loss.detach()))
        if s==step+cfg['benchmark_steps']:
            seconds=(time.perf_counter()-t0)/(s-step)
            print('BENCHMARK seconds/step',seconds,'projected train hours',seconds*steps/3600,flush=True)
            sio.write_json(folder/'benchmark.json',dict(seconds_per_step=seconds,projected_train_hours=seconds*steps/3600))
        if s%cfg['validate_every']==0 or s==steps:
            score=None
            if refit_steps is None:
                table=score_model(model,cache,pool,calibration,cfg,device)
                score=metrics(table,calibration)['all']['mrr25']
                if score>best:
                    best=score;best_step=s;save_checkpoint(folder/'best.pt',model.state_dict())
            history.append(dict(step=s,loss=float(np.mean(losses)),calibration_mrr=score,unique_training_molecules=len(seen)))
            losses=[]
            state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=s,best=best,
                best_step=best_step,history=history,seen=sorted(seen),numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None)
            save_checkpoint(folder/'resume.pt',state);sio.write_json(folder/'history.json',history)
            print(backbone,history[-1],flush=True)
    if refit_steps is not None:save_checkpoint(folder/'production.pt',model.state_dict())
    result=dict(backbone=backbone,completed_steps=steps,best_step=best_step,unique_training_molecules=len(seen),
        parameters=sum(p.numel() for p in model.parameters()),production_refit=refit_steps is not None)
    sio.write_json(folder/'result.json',result)
    return result


def score_model(model,cache,pool,queries,cfg,device=None):
    """Never inject a true answer; scores include every retrieved candidate."""
    import torch
    from tqdm.auto import tqdm
    device=device or _device();model.eval();rows=[]
    for q in tqdm(queries.itertuples(index=False),total=len(queries),desc='Score complete mass windows',miniters=5,maxinterval=20):
        ids=pool.window(q.neutral_mass,cfg['candidate_ppm'])
        sr=cache.groups[q.molecule_id];limit=cfg['spectra_limit']
        if limit:sr=sr[:limit]
        with torch.inference_mode():
            representations=[]
            for offset in range(0,len(sr),cfg['spectrum_batch']):
                x,m=cache.spectra(sr[offset:offset+cfg['spectrum_batch']])
                z,_=model.spectrum(torch.tensor(x,device=device),torch.tensor(m,device=device));representations.append(z)
            z=torch.cat(representations).mean(0,keepdim=True)
            for start in range(0,len(ids),cfg['candidate_batch']):
                part=ids[start:start+cfg['candidate_batch']]
                fp=torch.tensor(pool.fps(part)[None],device=device)
                scores=model.scores(z,fp).cpu().numpy()[0]
                for i,score in zip(part,scores):
                    rows.append(dict(molecule_id=q.molecule_id,candidate_key=pool.keys[i],
                        smiles=pool.frame.smiles.iloc[i],score=float(score),role=q.role))
    return pd.DataFrame(rows,columns=['molecule_id','candidate_key','smiles','score','role'])


def load_model(folder,device=None,production=False):
    import torch
    from .sprint_models import Ranker
    folder=Path(folder);cfg=sio.read_json(folder/'config.json');model=Ranker(cfg,cfg['backbone']).to(device or _device())
    model.load_state_dict(torch.load(folder/('production.pt' if production else 'best.pt'),map_location=device or _device(),weights_only=True))
    return model,cfg


def per_query(table,queries):
    if len(table) and table.duplicated(['molecule_id','candidate_key']).any():raise ValueError('duplicate candidate votes')
    groups={k:g.sort_values(['score','candidate_key'],ascending=[False,True]) for k,g in table.groupby('molecule_id',sort=True)}
    rows=[]
    for q in queries.itertuples(index=False):
        g=groups.get(q.molecule_id);keys=[] if g is None else g.candidate_key.tolist()
        rank=keys.index(q.answer_key)+1 if q.answer_key in keys else None
        rr=1/rank if rank is not None and rank<=25 else 0.
        reason=('database_missing' if not q.in_database else 'mass_window_missing' if not q.in_window
            else 'shortlist_missing' if rank is None else 'below_25' if rank>25 else 'ranked_first' if rank==1 else 'ranked_2_to_25')
        rows.append(dict(molecule_id=q.molecule_id,role=q.role,novelty_proxy=q.novelty_proxy,
            rr=rr,top1=rank==1,top3=rank is not None and rank<=3,recall25=rank is not None and rank<=25,
            candidate_count=len(keys),answer_rank=rank,failure=reason))
    return pd.DataFrame(rows)


def metrics(table,queries):
    per=per_query(table,queries);result={}
    for name,g in [('all',per)]+[(c,per[per.novelty_proxy==c]) for c in ['C1','C2','C3']]:
        result[name]=dict(n=len(g),mrr25=float(g.rr.mean()) if len(g) else None,
            top1=float(g.top1.mean()) if len(g) else None,top3=float(g.top3.mean()) if len(g) else None,
            recall25=float(g.recall25.mean()) if len(g) else None)
    result['failure_counts']=per.failure.value_counts().to_dict()
    return result


def paired(new,base,queries,seed=42,draws=2000):
    a=per_query(new,queries).set_index('molecule_id');b=per_query(base,queries).set_index('molecule_id')
    delta=(a.rr-b.rr).to_numpy();rng=np.random.default_rng(seed)
    samples=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(draws)]
    return dict(delta=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
        improved=int((delta>0).sum()),worsened=int((delta<0).sum()),n=len(delta))
