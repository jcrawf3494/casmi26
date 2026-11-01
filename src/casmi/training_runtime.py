"""Resumable own-weights training loops and molecule-level evaluation helpers."""
from __future__ import annotations
import json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from . import ownweights as ow


def examples(groups,cfg,view='multi',progress=lambda x:x):
    """Lazy one-example-per-canonical-molecule cache, not one row per spectrum."""
    result=[]
    for key,g in progress(groups):
        smi=str(min(g.normalized_smiles))
        fp=ow.fingerprint(smi,cfg['fp_bits'],cfg['radius'])
        if fp is None:continue
        f=ow.featurize_group(g,cfg,view=view)
        qmass=ow.group_neutral_mass(g)
        result.append(dict(key=key,smiles=smi,formula=g.iloc[0].molecular_formula,
             novelty=str(g.iloc[0].novelty),instrument=str(g.iloc[0].instrument_type),
             adduct=str(g.iloc[0].adduct),mass=qmass,fp=fp,features=f))
    return result


def cached_examples(groups,cfg,cache,view,progress=lambda x:x):
    path=Path(cache)
    # No signature over the group keys is computed (rules.md §0.9): the exact identity check
    # below compares the cached keys with the chosen ones directly, which is what a signature
    # over them could only approximate.
    sig=_feature_signature(cfg,view)+f'|n={len(groups)}|'+str(cfg.get('source_stamp',''))
    if path.exists():
        import pickle
        with open(path,'rb') as f:d=pickle.load(f)
        if d['config']!=sig:raise ValueError('feature cache config changed')
        if {r['key'] for r in d['rows']} != {key for key,_ in groups}:
            raise ValueError('cached training identities differ from chosen groups')
        return d['rows']
    d=examples(groups,cfg,view,progress)
    path.parent.mkdir(parents=True,exist_ok=True)
    import pickle
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f:pickle.dump({'config':sig,'rows':d},f,protocol=4)
    os.replace(tmp,path);getattr(os,"sync",lambda:None)();return d


def _feature_signature(cfg,view):
    return json.dumps({k:cfg[k] for k in ['fp_bits','radius','max_peaks','max_spectra','n_bins','bin_da']}|{'view':view},sort_keys=True)


def fingerprint_table(rows,torch,device):
    return torch.from_numpy(np.stack([r['fp'] for r in rows])).to(device)


def make_slate(rows,masses,sorted_order,sorted_mass,cfg,rng):
    from .fp_ranker import mass_window_sorted
    positives=[];counts=[]
    for i in rows:
        r=masses[i]
        w=mass_window_sorted(sorted_mass,sorted_order,r,cfg['candidate_ppm'])
        slate,n=ow.distinct_decoys(i,w,cfg['decoys'],rng)
        positives.append(slate);counts.append(n)
    return np.stack(positives),np.array(counts)


def make_batch(rows,torch,device):
    b=ow.collate([r['features'] for r in rows],torch)
    return {k:v.to(device,non_blocking=True) for k,v in b.items()}


def run_epoch(model,optimizer,records,pool_fps,sorted_mass,order,cfg,rng,device,view,
              progress=lambda x:x,limit_steps=None,report_every=None,save_callback=None,
              resume=None):
    """Training: distinct negative lists (masked), BCE bit head + separate rank objective."""
    import torch
    model.train()
    if resume is None:
        idx=np.arange(len(records));rng.shuffle(idx)
        resume=dict(order=idx.tolist(),offset=0,losses=[],counts=[],steps=0)
    idx=np.asarray(resume['order']);losses=list(resume['losses']);counts=list(resume['counts'])
    start=time.monotonic();steps=resume['steps']
    for offset in progress(range(resume['offset'],len(idx),cfg['batch_size'])):
        sel=idx[offset:offset+cfg['batch_size']]
        batch=[records[i] for i in sel]
        b=make_batch(batch,torch,device)
        target=torch.from_numpy(np.stack([r['fp'] for r in batch])).to(device)
        # Pool offsets are fixed by the caller: record pool_id is not a training label.
        slate=[];actual=[]
        from .fp_ranker import mass_window_sorted
        for r in batch:
            cand=mass_window_sorted(sorted_mass,order,r['mass'],cfg['candidate_ppm'])
            picked,n=ow.distinct_decoys(r['pool_id'],cand,cfg['decoys'],rng)
            slate.append(picked);actual.append(n)
        slates=torch.from_numpy(np.stack(slate)).to(device)
        bit_logits,rank_logits=model(b,view)
        logits=ow.candidate_logits(rank_logits,pool_fps,slates)
        rank_loss=torch.nn.functional.cross_entropy(logits,torch.zeros(len(batch),dtype=torch.long,device=device))
        bit_loss=torch.nn.functional.binary_cross_entropy_with_logits(bit_logits,target)
        loss=cfg['rank_weight']*rank_loss+cfg['bit_weight']*bit_loss
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_grad'])
        optimizer.step();losses.append(float(loss.item()));counts.extend(actual)
        steps+=1
        if save_callback and (time.monotonic()-start)>=cfg['checkpoint_seconds']:
            state=dict(order=idx.tolist(),offset=offset+len(batch),losses=losses,
                       counts=counts,steps=steps)
            save_callback(steps,float(np.mean(losses)),state);start=time.monotonic()
        if limit_steps and steps>=limit_steps:break
    return {'loss':float(np.mean(losses)) if losses else np.nan,
            'negative_mean':float(np.mean(counts)) if counts else 0.,
            'negative_min':int(min(counts)) if counts else 0,
            'negative_max':int(max(counts)) if counts else 0,'steps':steps}


def forward_model(model,records,cfg,device,view,batch_size,progress=lambda x:x):
    import torch
    model.eval();outs=[];ranks=[]
    with torch.no_grad():
        for off in progress(range(0,len(records),batch_size)):
            b=make_batch(records[off:off+batch_size],torch,device)
            z,r=model(b,view)
            outs.append(z.float().cpu().numpy());ranks.append(r.float().cpu().numpy())
    empty=np.zeros((0,cfg['fp_bits']),dtype='float32')
    return (np.concatenate(outs) if outs else empty,np.concatenate(ranks) if ranks else empty)


def fit_arm(name,records,pool,calibration,cfg,out,device,progress=lambda x:x,init_state=None):
    """Per-arm durable checkpoints contain model/optimizer/epoch/RNG/early-stop stats.

    `init_state` loads pretrained weights before the first step (exp_026). It is applied only
    on a fresh start: a resumed run restores its own checkpoint, which already carries them.
    """
    import torch
    import random
    random.seed(cfg['seed']);np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg['seed'])
    model=ow.fingerprint_model(name,cfg).to(device)
    if init_state is not None:
        missing,unexpected=model.load_state_dict(init_state,strict=False)
        if unexpected:raise ValueError(f'init_state carries unknown parameters: {sorted(unexpected)[:5]}')
        print(f'  {name}: initialized from pretrained weights ({len(missing)} head tensors left random)')
    view=('single' if name.endswith('single') else 'multi')
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    last=out/f'{name}_last.ckpt';best=out/f'{name}_best.ckpt'
    rng=np.random.default_rng(cfg['seed'])
    start_epoch=0;best_loss=float('inf');best_epoch=-1
    resume=None
    if last.exists():
        old=torch.load(last,map_location=device,weights_only=False)
        if old['config']!=cfg or old['arm']!=name:raise ValueError('checkpoint config mismatch')
        model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer'])
        ow.restore_rng(torch,rng,old['rng']);start_epoch=old['epoch']+1
        best_loss=old['best_loss'];best_epoch=old['best_epoch']
        resume=old.get('detail',{}).get('epoch_state')
        if resume is not None:start_epoch=old['epoch']
    fps=fingerprint_table(pool,torch,device)
    masses=np.array([r['mass'] for r in pool],dtype=float)
    order=np.argsort(np.where(np.isfinite(masses),masses,np.inf),kind='stable')
    masses_sorted=masses[order]
    valid_records=[r for r in records if r['pool_id'] is not None]
    # Train on uniformly sampled canonical keys; a huge library never dominates one molecule.
    log_path=out/f'{name}_epoch_log.csv'
    log=pd.read_csv(log_path).to_dict('records') if log_path.exists() else []
    start=time.perf_counter()
    def checkpoint(epoch,detail):
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=ow.rng_state(torch,rng),
                     epoch=epoch,arm=name,config=cfg,best_loss=best_loss,best_epoch=best_epoch,detail=detail)
        ow.atomic_torch(payload,last)
    for epoch in range(start_epoch,cfg['epochs']):
        def periodic(steps,loss,state):
            checkpoint(epoch,{'mid_epoch_step':steps,'loss':loss,'epoch_state':state})
        train=run_epoch(model,opt,valid_records,fps,masses_sorted,order,cfg,rng,device,view,
              progress=lambda x:progress(x),save_callback=periodic,resume=resume)
        resume=None
        cz,cal_rank=forward_model(model,calibration,cfg,device,view,cfg['eval_batch'])
        truth=np.stack([r['fp'] for r in calibration])
        import torch.nn.functional as F
        with torch.no_grad():
            bce=float(F.binary_cross_entropy_with_logits(torch.from_numpy(cz),torch.from_numpy(truth)).item())
        fixed=cfg.get('selection_policy')=='fixed_epochs'
        selection=-float(epoch) if fixed else bce
        if name.startswith('control') and not fixed:
            from .fp_ranker import mass_window_sorted
            calibration_ce=[]
            for row,rank_z in zip(calibration,cal_rank):
                ix=next((i for i,r in enumerate(pool) if r['key']==row['key']),None)
                if ix is None:continue
                ids=mass_window_sorted(masses_sorted,order,row['mass'],cfg['candidate_ppm'])
                if ix not in ids:continue
                scores=fps[torch.as_tensor(ids,device=device)]@torch.from_numpy(rank_z).to(device)
                target_index=int(np.flatnonzero(ids==ix)[0])
                calibration_ce.append(float(F.cross_entropy(scores.reshape(1,-1),torch.tensor([target_index],device=device)).item()))
            selection=float(np.mean(calibration_ce)) if calibration_ce else float('inf')
        if selection<best_loss:
            best_loss=selection;best_epoch=epoch
            ow.atomic_torch(dict(model=model.state_dict(),arm=name,config=cfg,epoch=epoch,loss=selection),best)
        log.append(dict(arm=name,epoch=epoch,calib_bce=bce,selection_loss=selection,best_loss=best_loss,**train))
        checkpoint(epoch,{'calib_bce':bce,'selection_loss':selection})
        pd.DataFrame(log).to_csv(out/f'{name}_epoch_log.csv',index=False)
        getattr(os,"sync",lambda:None)()
        print(f'  {name} epoch {epoch+1}/{cfg["epochs"]}: loss={train["loss"]:.4f} '
              f'calib BCE={bce:.4f} negatives={train["negative_mean"]:.1f} '
              f'best={best_epoch+1} elapsed={(time.perf_counter()-start)/60:.1f} min')
    if not best.exists():raise RuntimeError('no best checkpoint')
    return best


def rank_report(records,universe,report_bit_logits,report_rank_logits,cfg):
    from .fp_ranker import mass_window_sorted
    masses=np.array([r['mass'] for r in universe]);order=np.argsort(np.where(np.isfinite(masses),masses,np.inf))
    sorted_mass=masses[order];fp=np.stack([r['fp'] for r in universe]);out={};truth={};cl={};coverage={}
    for q,z in zip(records,report_rank_logits):
        indices=mass_window_sorted(sorted_mass,order,q['mass'],cfg['candidate_ppm'])
        score=fp[indices]@z
        order_ix=np.lexsort((indices,-score))
        out[q['key']]=ow.dedupe_candidates([universe[int(j)]['smiles'] for j in indices[order_ix]],25)
        truth[q['key']]=q['smiles'];cl[q['key']]=q['novelty']
        coverage[q['key']]=bool(q['key'] in {universe[int(j)]['key'] for j in indices})
    return out,truth,cl,coverage


def crossfit_error_profile(records,pool,cfg,out,device,progress=lambda x:x):
    """Three small supervised cross-fits wholly INSIDE allowed train folds.

    True and predicted fingerprints never come from held-out report/calibration keys.
    """
    import torch
    out=Path(out);all_t=[];all_p=[];all_keys=[]
    for hold in cfg['train_folds']:
        tr=[r for r in records if r['fold']!=hold]
        va=[r for r in records if r['fold']==hold]
        if not tr or not va:continue
        local={**cfg,'epochs':cfg['oof_epochs'],'max_train_keys':cfg['oof_train_limit']}
        if len(tr)>cfg['oof_train_limit']:
            rng=np.random.default_rng(cfg['seed']+hold)
            tr=[tr[i] for i in sorted(rng.choice(len(tr),cfg['oof_train_limit'],replace=False))]
        best=fit_arm('oof_mlp_'+str(hold),tr,pool,va[:cfg['oof_calib_limit']],local,out/'oof',device,progress)
        Hist,_=ow.torch_models(local);model=Hist().to(device)
        model.load_state_dict(torch.load(best,map_location=device,weights_only=False)['model'])
        calibration=va[:cfg['oof_calib_limit']]
        heldout=va[cfg['oof_calib_limit']:cfg['oof_calib_limit']+cfg['oof_report_limit']]
        if not heldout:continue
        cz,_=forward_model(model,calibration,cfg,device,'multi',cfg['eval_batch'])
        temp=ow.calibrate_temperature(cz,np.stack([r['fp'] for r in calibration]))['temperature']
        z,_=forward_model(model,heldout,cfg,device,'multi',cfg['eval_batch'],progress)
        all_t.append(np.stack([r['fp'] for r in heldout]))
        all_p.append(torch.sigmoid(torch.from_numpy(z)/temp).numpy())
        all_keys.extend(r['key'] for r in heldout)
    if not all_t:raise ValueError('no out-of-fold train predictions')
    true=np.concatenate(all_t);pred=np.concatenate(all_p)
    rates=__import__('casmi.structure_decoder',fromlist=['error_profile']).error_profile(true,pred)
    tmp=out/'oof_error_profile.tmp.npz';np.savez_compressed(tmp,fp_rate=rates[0],fn_rate=rates[1],n=len(true))
    os.replace(tmp,out/'oof_error_profile.npz');getattr(os,"sync",lambda:None)()
    # Preserve joint soft prediction vectors for decoder training on the same input domain.
    tmp=out/'oof_predictions.tmp.npz'
    np.savez_compressed(tmp,truth=true,probabilities=pred,keys=np.asarray(all_keys,dtype=str))
    os.replace(tmp,out/'oof_predictions.npz');getattr(os,"sync",lambda:None)()
    return len(true)


def score_frozen_layer_a(report_groups,library,cfg,progress=lambda x:x):
    """Freeze exp_010 winner; remove query-source library and held-out spectrum rows.

    Evidence pool includes report C1 *structure* only via separate library spectra;
    no same-source query spectrum can be an exact lookup.
    """
    from .layer_a import LibraryIndex,fuse_max,rank_keys
    km=dict(zip(library.normalized_smiles,library.canonical_key))
    idx=LibraryIndex(library,key_map=km,ppm_window=20,similarity='entropy',
                     curate_top_n=128,curate_floor=0.,curate_sqrt=False,cand_cap=None)
    out={};confidence={}
    for key,g in progress(report_groups):
        sims=[]
        for _,row in g.iterrows():
            hits=idx.match(row.ms2_mzs,row.ms2_normalized_intensities,row.ionization_mode,
                           row.adduct,float(row.precursor_mz),same_adduct=True,
                           exclude_lib=str(row.ingest_lib))
            # The allowed C2/C3 evidence pool omits all keys in those novelty classes.
            sims.append(hits)
        fused=fuse_max(sims)
        rank=rank_keys(fused,cfg['layer_a_topk'])
        confidence[key]=float(fused.get(rank[0],0.)) if rank else 0.
        out[key]=ow.dedupe_candidates([idx.best_smiles[k] for k in rank],25)
    return out,confidence
