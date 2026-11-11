"""Resumable molecule-level ranking; calibration selects checkpoints, report never does."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm
from . import sprint_io as io, sprint_data as sd, sprint_train as old
from .post079_data import audit_table
from .post079_models import CandidateModel


def tensors(view,mid,candidates,cfg,rng=None,single=False,device='cpu',spectrum_ids=None):
    ids=view.groups[mid] if spectrum_ids is None else spectrum_ids
    limit=1 if single else cfg['max_spectra']
    if rng is not None and len(ids)>limit: ids=rng.choice(ids,limit,replace=False)
    else: ids=ids[:limit]
    x,m=view.spectra(ids)
    # Empty slots are padding, never fabricated measurements.
    xx=np.zeros((limit,cfg['max_peaks'],4),np.float32);mm=np.zeros((limit,8),np.float32)
    xx[:len(x)]=x[:,:cfg['max_peaks']];mm[:len(m)]=m
    fp=np.stack([np.unpackbits(sd.chemistry(s)[-1]).astype(np.float32) for s in candidates.smiles])
    n=len(candidates)
    return (torch.as_tensor(np.repeat(xx[None],n,0),device=device),
            torch.as_tensor(np.repeat(mm[None],n,0),device=device),torch.as_tensor(fp,device=device))


def predict(model,view,slates,queries,cfg,folder=None):
    device=next(model.parameters()).device;model.eval();parts=[]
    grouped={str(mid):g for mid,g in slates.groupby('molecule_id',sort=True)}
    folder=Path(folder) if folder else None
    if folder:folder.mkdir(parents=True,exist_ok=True)
    for q in tqdm(queries.itertuples(),total=len(queries),desc='Score molecule candidate lists',miniters=5):
        target=folder/f'{q.molecule_id}.parquet' if folder else None
        if target and target.exists(): parts.append(pd.read_parquet(target));continue
        g=grouped.get(q.molecule_id)
        if g is None or not len(g):raise ValueError(f'No candidate slate for {q.molecule_id}')
        chunks=[]
        for start in range(0,len(g),cfg['inference_batch']):
            sub=g.iloc[start:start+cfg['inference_batch']]
            ids=view.groups[q.molecule_id];limit=1 if cfg.get('single_spectrum',False) else cfg['max_spectra']
            predictions=[];weights=[]
            for offset in range(0,len(ids),limit):
                chosen=ids[offset:offset+limit]
                args=tensors(view,q.molecule_id,sub,cfg,single=cfg.get('single_spectrum',False),device=device,spectrum_ids=chosen)
                with torch.inference_mode():predictions.append(model(*args,smiles=sub.smiles.tolist()).float().cpu().numpy())
                weights.append(len(chosen))
            values=np.average(np.stack(predictions),axis=0,weights=weights)
            chunks.append(sub[['molecule_id','candidate_key','smiles']].assign(score=values))
        result=pd.concat(chunks,ignore_index=True)
        if target:io.write_frame(target,result)
        parts.append(result)
    table=pd.concat(parts,ignore_index=True);audit_table(table,queries,'trained model')
    if len(table)!=sum(len(grouped[q]) for q in queries.molecule_id):raise ValueError('Incomplete candidate scores')
    return table


def save(path,state):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');torch.save(state,tmp);tmp.replace(path)


def fit(view,slates,queries,cfg,kind,folder,asset=None,production_steps=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    effective=dict(cfg,kind=kind,asset=str(asset) if asset else None,production_steps=production_steps)
    if (folder/'config.json').exists() and io.read_json(folder/'config.json')!=effective:
        raise ValueError('Resume configuration changed; choose a new run')
    io.write_json(folder/'config.json',effective)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_gpu'] and device=='cpu':raise RuntimeError('Choose a GPU runtime')
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    model=CandidateModel(cfg,kind,asset).to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    train=queries if production_steps is not None else queries[queries.role.eq('train')]
    excluded=set() if production_steps is not None else set(view.mol.loc[view.mol.role.ne('train'),'key'])
    groups={k:g[~g.candidate_key.isin(excluded)] for k,g in slates.groupby('molecule_id',sort=True)}
    pool=None
    if cfg.get('training_universe')=='all_cache':
        pool=sd.Pool(view.record['pool'])
        chosen=view.mol if production_steps is not None else view.mol[view.mol.role.eq('train')]
        train=chosen[['key']].rename(columns={'key':'molecule_id'}).assign(answer_key=chosen.key.to_numpy())
        masses=view.base.spec.groupby('key',sort=True).neutral_mass.median()
        train['neutral_mass']=train.molecule_id.map(masses)
    answers=train.set_index('molecule_id').answer_key.to_dict()
    baseline_keys=[k for k in train.molecule_id if k in groups and answers[k] in set(groups[k].candidate_key) and len(groups[k])>=2]
    if pool is None:
        usable=[k for k in train.molecule_id if k in groups and answers[k] in set(groups[k].candidate_key) and len(groups[k])>=2]
    else:
        # Eligibility uses mass retrieval only; never append a positive outside that window.
        usable=[];locations={}
        for row in tqdm(train.itertuples(),total=len(train),desc='Training window eligibility',miniters=10):
            if row.molecule_id not in pool.at or not np.isfinite(row.neutral_mass):continue
            lo=int(np.searchsorted(pool.mass,row.neutral_mass*(1-cfg['candidate_ppm']*1e-6),'left'))
            hi=int(np.searchsorted(pool.mass,row.neutral_mass*(1+cfg['candidate_ppm']*1e-6),'right'))
            if lo<=pool.at[row.molecule_id]<hi and hi-lo>=2:
                usable.append(row.molecule_id);locations[row.molecule_id]=(lo,hi)
    if not usable:raise ValueError('No reachable training positives with negatives; inspect retrieval rather than injecting answers')
    usable=np.asarray(usable);baseline_keys=np.asarray(baseline_keys)
    calibration=queries[queries.role.eq('calibration')]
    total=production_steps if production_steps is not None else cfg['steps']
    scope=dict(training_keys=sorted(train.answer_key),excluded_keys=sorted(excluded),
        production_refit=production_steps is not None,scaffold_disjoint=production_steps is None,
        reachable_training_molecules=len(usable),unreachable_or_no_negatives=len(train)-len(usable))
    io.write_json(folder/'training_scope.json',scope)
    step=0;best=-1.;best_step=0;pending=False;seen=set();history=[]
    if (folder/'resume.pt').exists():
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'],strict=not kind.startswith('pretrained'));optimizer.load_state_dict(state['optimizer'])
        step=state['step'];best=state['best'];best_step=state['best_step'];rng.bit_generator.state=state['rng']
        pending=state.get('pending',False)
        seen=set(state.get('seen',[]))
        history=state.get('history',[])
        torch.set_rng_state(state['torch_rng'])
        if device=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    if pending:
        if production_steps is None:
            metric=old.metrics(predict(model,view,slates,calibration,cfg),calibration)['all']['mrr25']
            if metric>best:best=metric;best_step=step;save(folder/'best.pt',model.trainable_state())
        else:best_step=step
        state.update(best=best,best_step=best_step,pending=False);save(folder/'resume.pt',state)
    start=time.monotonic();losses=[];last_checkpoint=start
    def snapshot(s,pending):
        return dict(model=model.trainable_state(),optimizer=optimizer.state_dict(),step=s,best=best,best_step=best_step,
            rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None,
            seen=sorted(seen),history=history,pending=pending)
    for s in tqdm(range(step+1,total+1),desc=f'Train {kind}',miniters=5):
        model.train();optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg['accumulate_molecules']):
            candidates=baseline_keys if len(baseline_keys) and rng.random()<cfg.get('baseline_batch_fraction',.5) else usable
            mid=rng.choice(candidates);truth=answers[mid]
            if mid in groups:g=groups[mid]
            else:
                lo,hi=locations[mid];g=pool.frame.iloc[lo:hi][['key','smiles']].rename(columns={'key':'candidate_key'}).assign(molecule_id=mid,baseline_rank=0)
                g=g[~g.candidate_key.isin(excluded)]
            # A window with only held-out competitors is not a usable training example.
            if truth not in set(g.candidate_key) or len(g)<2:
                if not len(baseline_keys):raise ValueError('No training negatives remain after held-out identity exclusion')
                mid=rng.choice(baseline_keys);truth=answers[mid];g=groups[mid]
            seen.add(mid)
            positive=g[g.candidate_key.eq(truth)].iloc[:1]
            neg=g[~g.candidate_key.eq(truth)]
            n=min(cfg['negatives'],len(neg))
            if cfg['negative_policy']=='hard':
                # Live baseline shortlist order, followed by mass neighbors. No answer-based ordering.
                neg=neg.assign(_rank=neg.baseline_rank.where(neg.baseline_rank.gt(0),np.inf)).sort_values(['_rank','candidate_key'])
                hard=neg.head(max(1,n//2));rest=neg[~neg.candidate_key.isin(hard.candidate_key)]
                sampled=rest.iloc[rng.choice(len(rest),min(n-len(hard),len(rest)),replace=False)]
                neg=pd.concat([hard,sampled])
            else:neg=neg.iloc[rng.choice(len(neg),n,replace=False)]
            batch=pd.concat([positive,neg],ignore_index=True)
            args=tensors(view,mid,batch,cfg,rng,single=cfg.get('single_spectrum',False),device=device)
            logits=model(*args,smiles=batch.smiles.tolist())
            loss=F.cross_entropy(logits[None],torch.zeros(1,device=device,dtype=torch.long))/cfg['accumulate_molecules']
            if not torch.isfinite(loss):raise ValueError('Nonfinite ranking loss')
            loss.backward();losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip']);optimizer.step()
        if s==cfg['benchmark_steps']:
            projection=(time.monotonic()-start)/(s-step)*total/3600
            io.write_json(folder/'runtime.json',dict(projected_train_hours=projection,parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            print('Projected train hours:',projection,flush=True)
        if s%cfg['validate_every']==0 or s==total:
            # Save training state before lengthy calibration; interrupted validation is repeated on resume.
            state=snapshot(s,True);save(folder/'resume.pt',state)
            if production_steps is None:
                table=predict(model,view,slates,calibration,cfg)
                metric=old.metrics(table,calibration)['all']['mrr25']
                if metric>best:best=metric;best_step=s;save(folder/'best.pt',model.trainable_state())
            else:best_step=s
            history.append(dict(step=s,best_calibration_mrr=best,loss=float(np.mean(losses)),unique_training_molecules=len(seen)))
            io.write_json(folder/'history.json',history)
            state.update(best=best,best_step=best_step,pending=False);save(folder/'resume.pt',state)
            last_checkpoint=time.monotonic()
            print(kind,'step',s,'calibration MRR',best,'mean loss',float(np.mean(losses)),flush=True);losses=[]
        elif time.monotonic()-last_checkpoint>=cfg.get('checkpoint_every_seconds',600):
            save(folder/'resume.pt',snapshot(s,False));last_checkpoint=time.monotonic()
            print('Safety checkpoint saved:',s,flush=True)
    if production_steps is not None:save(folder/'production.pt',model.trainable_state())
    result=dict(kind=kind,best_step=best_step,completed_steps=total,production_refit=production_steps is not None,
        seconds=time.monotonic()-start,scope=scope,unique_training_molecules=len(seen))
    io.write_json(folder/'result.json',result)
    if production_steps is None:model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True),strict=not kind.startswith('pretrained'))
    return model,result


def load(folder,asset=None,production=False,device=None):
    folder=Path(folder);cfg=io.read_json(folder/'config.json');kind=cfg['kind']
    model=CandidateModel(cfg,kind,asset or cfg.get('asset')).to(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    state=torch.load(folder/('production.pt' if production else 'best.pt'),map_location='cpu',weights_only=True)
    expected={n for n,p in model.named_parameters() if p.requires_grad}
    if not expected<=set(state):raise ValueError('Checkpoint omits trainable model parameters')
    model.load_state_dict(state,strict=not kind.startswith('pretrained'))
    return model,cfg
