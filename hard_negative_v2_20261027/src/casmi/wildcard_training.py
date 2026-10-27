"""Training, held-out interventions, policy selection and export for one wildcard idea."""
from __future__ import annotations
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from . import wildcard_model as wm, wildcard_search as ws, next72 as n72
from . import ranker_prod as rp, pool_cv as pc, layer_a, repair_probe as repair
from . import experiment_validation as ev, ranking_probe as probes
from .metric import reciprocal_rank, smiles_to_inchikey14


def split(frame,cfg,out):
    np_keys=set(frame.loc[frame.ingest_lib==cfg['np_library'],'canonical_key'])
    train=sorted(set(frame.loc[frame.fold.isin(cfg['train_folds']),'canonical_key'])-np_keys)
    eligible=set(frame.loc[frame.fold==cfg['calibration_fold'],'canonical_key'])-np_keys
    libsets=frame.groupby('canonical_key',sort=True).ingest_lib.agg(lambda s:set(s)).to_dict()
    rng=np.random.default_rng(cfg['seed']);cal=set()
    for lib in cfg['calibration_libraries']:
        keys=sorted(k for k in eligible-cal if lib in libsets[k])
        if keys:
            cal.update(rng.choice(keys,min(len(keys),cfg['calibration_per_library']),replace=False).tolist())
    if not train or not cal or not np_keys:
        raise ValueError('empty training/calibration/report population')
    assert not set(train)&(cal|np_keys) and not cal&np_keys
    manifest=dict(train_keys=train,calibration_keys=sorted(cal),report_keys=sorted(np_keys),
                   np_library=cfg['np_library'],
                   note='Every NP identity excluded from all supervised training and checkpoint/policy selection.')
    n72.atomic_json(manifest,Path(out)/'split_manifest.json')
    return manifest


def query_groups(frame,keys,cfg):
    output={}
    for key,group in frame[frame.canonical_key.isin(keys)].groupby('canonical_key',sort=True):
        # All NP report queries use the matched library's spectra only.
        selected=group[group.ingest_lib==cfg['np_library']]
        if len(selected):
            group=selected
        output[key]=list(group.head(cfg['spectra_eval']).itertuples(index=False))
    return output


@lru_cache(maxsize=12000)
def virtual_negatives(smiles,attempts,products):
    # Fixed attempt cap, no wall clock censoring, so checkpoint resume regenerates
    # the same virtual training negatives even when the in-memory cache was lost.
    values,_=repair.switches(smiles,attempts,products,10**9,True)
    return tuple(values)


def sample_batch(frame,indices,train,np_like,pool,store,cfg,rng,step,forbidden):
    spectra,graphs=[],[]
    owners=[];attempts=0
    while len(spectra)<cfg['batch_size'] and attempts<cfg['batch_size']*cfg['batch_retry_multiplier']:
        attempts+=1
        choices=np_like if np_like and rng.random()<cfg['np_training_share'] else train
        key=choices[int(rng.integers(len(choices)))]
        positions=indices[key]
        chosen=frame.iloc[int(rng.choice(positions))]
        mass=rp.query_mass(chosen,{})
        ids=pool.window(mass,cfg['candidate_ppm'])
        true=pool.at.get(key)
        if true is None or not store.valid[true] or true not in ids:
            continue
        other=np.array([i for i in ids if i!=true and store.valid[i] and pool.keys[i] not in forbidden],dtype=int)
        if not len(other):
            continue
        if rng.random()<cfg['hard_negative_share']:
            fp=pool.fps(other);target=pool.fps([true])[0]
            similarity=np.minimum(fp,target).sum(1)/np.maximum(np.maximum(fp,target).sum(1),1.)
            order=np.argsort(-similarity,kind='stable')[:cfg['hard_negative_pool']]
            other=other[order]
        picked=rng.choice(other,size=cfg['negatives'],replace=len(other)<cfg['negatives'])
        values=[store[true]]+[store[int(i)] for i in picked]
        if step>=cfg['virtual_start'] and rng.random()<cfg['virtual_negative_share']:
            virtual=virtual_negatives(pool.smiles[true],cfg['virtual_attempts'],cfg['virtual_products'])
            virtual=[wm.graph(s) for s in virtual if smiles_to_inchikey14(s) not in forbidden]
            virtual=[g for g in virtual if g is not None and len(g['atoms'])<=cfg['max_atoms']]
            for j,value in enumerate(virtual[:min(len(virtual),cfg['negatives'])]):
                values[-1-j]=value
        n_spectra=int(rng.integers(1,min(len(positions),cfg['spectra_train'])+1))
        selected=rng.choice(positions,n_spectra,replace=False)
        rows=[frame.iloc[int(i)] for i in selected]
        spectra.append(wm.spectrum(rows,cfg))
        graphs.extend(values);owners.extend([len(spectra)-1]*len(values))
    if not spectra:
        raise RuntimeError('no valid training slate; inspect adduct/mass/pool alignment')
    return spectra,graphs,np.asarray(owners,np.int64)


def save_torch(value,path):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);os.replace(tmp,path)


def train(frame,pool,store,external_keys,manifest,cfg,out,device,progress):
    import torch
    train_keys=[k for k in manifest['train_keys'] if k in pool.at and store.valid[pool.at[k]]]
    indices=frame.groupby('canonical_key',sort=True).indices
    np_like=set(frame.loc[frame.ingest_lib.isin(cfg['np_training_libraries']),'canonical_key'])
    np_like=sorted(set(train_keys)&np_like)
    forbidden=set(frame.loc[frame.ingest_lib==cfg['np_library'],'canonical_key']) | set(manifest['calibration_keys'])
    cal=manifest['calibration_keys'][:cfg['checkpoint_calibration_queries']]
    queries=query_groups(frame,cal,cfg)
    answers=frame.groupby('canonical_key',sort=True).normalized_smiles.min().to_dict()
    exclude=set(cal)-set(external_keys)
    all_history=[]
    for seed in cfg['training_seeds']:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        rng=np.random.default_rng(seed)
        model=wm.make_model(cfg).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        folder=Path(out)/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
        resume=folder/'resume.pt';best_file=folder/'best.pt'
        start=0;best=-np.inf;history=[]
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
            if device=='cuda' and state['cuda_rng'] is not None:
                torch.cuda.set_rng_state_all(state['cuda_rng'])
            start,best,history=state['step'],state['best'],state['history']
        tic=time.perf_counter();saved_at=tic
        for step in progress(range(start,cfg['steps']),desc=f'Wildcard seed {seed}',miniters=cfg['tqdm_miniters']):
            model.train()
            tokens,values,owner=sample_batch(frame,indices,train_keys,np_like,pool,store,cfg,rng,step,forbidden)
            x,mask=wm.collate_spectra(tokens,device)
            graphs=wm.collate_graphs(values,device)
            owner=torch.from_numpy(owner).to(device)
            score,dual=model(x,mask,graphs,owner)
            score=score.reshape(len(tokens),cfg['negatives']+1)
            dual=dual.reshape_as(score)
            labels=torch.zeros(len(tokens),dtype=torch.long,device=device)
            loss=torch.nn.functional.cross_entropy(score,labels)+cfg['dual_loss_weight']*torch.nn.functional.cross_entropy(dual,labels)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite wildcard training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip']);optimizer.step()
            if step+1==start+cfg['timing_steps']:
                per=(time.perf_counter()-tic)/cfg['timing_steps']
                print(f'\n{per:.3f}s/update; {len(cfg["training_seeds"])*cfg["steps"]*per/3600:.1f}h '
                      'training projection excluding validation/cache/export; virtual phase can cost more')
            due=(step+1)%cfg['validate_every']==0 or step+1==cfg['steps']
            if due:
                model.eval();model_scores=[]
                with torch.no_grad():
                    for key in progress(sorted(queries),desc='Calibration only',miniters=cfg['tqdm_miniters']):
                        rows=queries[key];mass=ws.neutral(rows)
                        ids=pool.window(mass,cfg['candidate_ppm'])
                        ids=[int(i) for i in ids if store.valid[int(i)] and pool.keys[int(i)] not in exclude]
                        # Checkpoint choice uses a bounded whole-window sample. Query truth is NOT
                        # inserted. A cap's miss stays a miss; the final report prints screening recall.
                        if len(ids)>cfg['checkpoint_candidate_cap']:
                            ids=ids[:cfg['checkpoint_candidate_cap']]
                        if ids:
                            scores=wm.score_candidates([model],wm.spectrum(rows,cfg),[store[i] for i in ids],cfg,device)
                            ordered=sorted(zip(ids,scores),key=lambda p:(-float(p[1]),pool.keys[p[0]]))
                            prediction=[pool.smiles[i] for i,_ in ordered[:cfg['slots']]]
                        else:
                            prediction=[]
                        model_scores.append(reciprocal_rank(prediction,answers[key]))
                value=float(np.mean(model_scores)) if model_scores else 0.
                history.append(dict(step=step+1,loss=float(loss.detach().cpu()),calibration_mrr=value))
                if value>best:
                    best=value
                    save_torch({k:v.detach().cpu() for k,v in model.state_dict().items()},best_file)
                n72.atomic_json(history,folder/'training_history.json')
                print(f'\nseed {seed} step {step+1}: calibration MRR {value:.4f}; best {best:.4f}')
            if due or time.perf_counter()-saved_at>=cfg['checkpoint_minutes']*60:
                state=dict(step=step+1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None,
                    best=best,history=history)
                save_torch(state,resume);saved_at=time.perf_counter()
        all_history.append(dict(seed=seed,history=history,best=best))
    return all_history


def load_models(out,cfg,device):
    import torch
    models=[]
    for seed in cfg['training_seeds']:
        model=wm.make_model(cfg)
        model.load_state_dict(torch.load(Path(out)/f'seed_{seed}'/'best.pt',map_location='cpu',weights_only=True))
        models.append(model.to(device).eval())
    return models


def build_vectors(models,store,cfg,out,device,progress):
    paths=[]
    for model,seed in zip(models,cfg['training_seeds']):
        folder=Path(out)/f'seed_{seed}'
        marker=folder/'vectors_identity.json'
        digest=ev.file_digest(folder/'best.pt')
        destination=folder/'pool_vectors.npy'
        if not (destination.exists() and marker.exists() and json.loads(marker.read_text()).get('weights')==digest):
            wm.embed_pool(model,store,folder,cfg,device,
                          progress=lambda it:progress(it,desc=f'Pool vectors seed {seed}',miniters=cfg['tqdm_miniters']))
            n72.atomic_json(dict(weights=digest),marker)
        paths.append(destination)
    return [np.load(p,mmap_mode='r') for p in paths]


def reference_library(frame,excluded,refs,cfg,query_hashes=None,progress=lambda x:x):
    base=frame[~frame.canonical_key.isin(excluded)]
    if refs:
        base=pd.concat([base]+refs,ignore_index=True)
    if query_hashes:
        keep=[probes.spectrum_digest(r) not in query_hashes for r in progress(base.itertuples(index=False))]
        base=base.loc[keep]
    if cfg['library_quality_ppm'] is not None:
        ppm=pd.to_numeric(base.precursor_error_ppm,errors='coerce')
        base=base[ppm.isna()|(abs(ppm)<=cfg['library_quality_ppm'])]
    key_map=base.set_index('normalized_smiles').canonical_key.to_dict()
    return layer_a.LibraryIndex(base,key_map,ppm_window=cfg['library_ppm'],similarity='entropy',
        curate_top_n=cfg['library_peaks'],frag_tol_da=cfg['fragment_tolerance'],cand_cap=None)


def prepare_proxies(engine,frame,keys,external_keys,cfg,out,label,progress):
    """No weights or policy fitted here. Held-out answer structures are never injected."""
    out=Path(out)/label;out.mkdir(parents=True,exist_ok=True)
    query=query_groups(frame,keys,cfg)
    answers=frame.groupby('canonical_key',sort=True).normalized_smiles.min().to_dict()
    selected_answers={k:answers[k] for k in query}
    library=reference_library(frame,set(keys),[],cfg)
    prepared={}
    for proxy,excluded in [('C2',set(keys)-set(external_keys)),('C3',set(keys))]:
        result=engine.prepare(query,library,exclude=excluded,
                              progress=lambda it:progress(it,desc=f'{label}/{proxy}',miniters=cfg['tqdm_miniters']))
        result['answers']=selected_answers
        prepared[proxy]=result
        n72.atomic_json(result,out/f'{proxy}_prepared.json')
    del library
    c1_queries={};refs=[];query_hashes=set()
    groups=rp.molecule_groups(frame,set(keys))
    for key in sorted(groups):
        group=groups[key]
        np_rows=group[group.ingest_lib==cfg['np_library']]
        if len(np_rows):group=np_rows
        q,ref=probes.split_spectra(group)
        if q is not None:
            c1_queries[key]=list(q.head(cfg['spectra_eval']).itertuples(index=False))
            refs.append(ref)
            query_hashes.update(probes.spectrum_digest(r) for r in q.itertuples(index=False))
    if c1_queries:
        library=reference_library(frame,set(keys),refs,cfg,query_hashes,
            progress=lambda it:progress(it,desc=f'{label}/exact-duplicate guard',miniters=cfg['tqdm_miniters']))
        result=engine.prepare(c1_queries,library,exclude=set(),
            progress=lambda it:progress(it,desc=f'{label}/C1',miniters=cfg['tqdm_miniters']))
        result['answers']={k:answers[k] for k in c1_queries}
        prepared['C1']=result;n72.atomic_json(result,out/'C1_prepared.json')
    return prepared


def metrics_for(engine,prepared,policy):
    result={};predictions={};rows=[]
    for proxy,case in prepared.items():
        prediction=engine.predict(case,policy);predictions[proxy]=prediction
        for key,answer in case['answers'].items():
            states=case['states'][key]
            rank=reciprocal_rank(prediction.get(key,[]),answer)
            answer_key=smiles_to_inchikey14(answer)
            hit=next((r for r in states if r['key']==answer_key),None)
            rows.append(dict(proxy=proxy,canonical_key=key,rr=rank,
                candidate_reach=hit is not None,generated_hit=bool(hit and hit['generated']),
                screen_reach=answer_key in case['stats'][key]['screen_keys'],
                network_degree=sum(key in (e['a'],e['b']) for e in case['edges']),
                generated_candidates=case['stats'][key]['generated_unique']))
        values=[r for r in rows if r['proxy']==proxy]
        result[proxy]=dict(n=len(values),mrr=float(np.mean([r['rr'] for r in values])) if values else None,
            candidate_recall=float(np.mean([r['candidate_reach'] for r in values])) if values else None,
            generated_recall=float(np.mean([r['generated_hit'] for r in values])) if values else None,
            seconds=case['seconds'],edges=len(case['edges']))
    return result,pd.DataFrame(rows),predictions


def calibrate(engine,prepared,cfg,out):
    """Tune only on calibration identities. Missing C1 cannot be silently omitted."""
    candidates=[]
    for weight,offset,tau in itertools.product(cfg['network_weight_grid'],cfg['generated_offset_grid'],cfg['anchor_tau_grid']):
        policy=dict(network_weight=float(weight),generated_offset=float(offset),anchor_tau=float(tau),
                    anchor_bonus=cfg['anchor_bonus'])
        metrics,_,_=metrics_for(engine,prepared,policy)
        if set(metrics)!={'C1','C2','C3'} or any(metrics[k]['n']<cfg['min_policy_queries'] for k in metrics):
            continue
        score=float(np.mean([metrics[k]['mrr'] for k in ('C1','C2','C3')]))
        candidates.append(dict(policy=policy,score=score,metrics=metrics))
    if not candidates:
        raise ValueError('Need adequate measured C1, C2 AND deletion-C3 calibration strata; do not drop the cost side')
    controlled=[]
    for row in candidates:
        policy=row['policy']
        reference=next(r for r in candidates if r['policy']['network_weight']==0. and
                       r['policy']['generated_offset']==policy['generated_offset'] and
                       r['policy']['anchor_tau']==policy['anchor_tau'])
        if all(row['metrics'][proxy]['mrr']>=reference['metrics'][proxy]['mrr']-cfg['max_network_regret']
               for proxy in ('C1','C2')):
            controlled.append(row)
    if not controlled:
        raise ValueError('No calibrated policy satisfies the measured C1/C2 network-regret guard')
    candidates=controlled
    candidates.sort(key=lambda r:(-r['score'],r['policy']['network_weight'],abs(r['policy']['generated_offset'])))
    # Equal proxy weighting is an explicit development convention, NOT an inferred hidden mix.
    selected=candidates[0]
    n72.atomic_json(dict(selected=selected,grid=candidates,
                         criterion='equal proxy mean on calibration only; not a board forecast'),Path(out)/'policy.json')
    return selected['policy'],candidates


def report(engine,prepared,policy,cfg,out):
    metrics,rows,predictions=metrics_for(engine,prepared,policy)
    independent=dict(policy,network_weight=0.)
    solo,solo_rows,_=metrics_for(engine,prepared,independent)
    database_cases={proxy:dict(case,states={key:[r for r in rows if not r['generated']]
                    for key,rows in case['states'].items()}) for proxy,case in prepared.items()}
    database_only,database_rows,_=metrics_for(engine,database_cases,dict(independent,generated_offset=0.))
    merged=rows.merge(solo_rows[['proxy','canonical_key','rr']],on=['proxy','canonical_key'],suffixes=('','_solo'))
    gains={}
    for proxy,part in merged.groupby('proxy',sort=True):
        gains[proxy]=n72.interval(part.rr,part.rr_solo,cfg['seed'],cfg['bootstrap_draws'])
    generation_gains={}
    generation_pair=solo_rows.merge(database_rows[['proxy','canonical_key','rr']],
        on=['proxy','canonical_key'],suffixes=('','_database'))
    for proxy,part in generation_pair.groupby('proxy',sort=True):
        generation_gains[proxy]=n72.interval(part.rr,part.rr_database,cfg['seed'],cfg['bootstrap_draws'])
    # Scenario arithmetic is a stress test only. Class shares are UNVERIFIED.
    scenario={}
    for name,shares in cfg['scenario_shares'].items():
        if all(k in metrics and metrics[k]['mrr'] is not None for k in shares):
            scenario[name]=dict(arithmetic=sum(shares[k]*metrics[k]['mrr'] for k in shares),
                candidate_oracle_upper_bound=sum(shares[k]*metrics[k]['candidate_recall'] for k in shares),
                C3_needed_for_07=(cfg['target_mrr']-shares['C1']*metrics['C1']['mrr']-
                                  shares['C2']*metrics['C2']['mrr'])/shares['C3'],
                caveat='Unknown hidden mix; deletion proxy is easier than genuine novelty; NOT predicted LB.')
    result=dict(verdict='UNPROVEN_WILDCARD',target=cfg['target_mrr'],proxies=metrics,
                independent=solo,database_only=database_only,paired_network_lift=gains,
                paired_generation_lift=generation_gains,scenario_arithmetic=scenario,
                actual_hidden_C3=None,actual_hidden_MRR=None,
                scope='NP report untouched by supervised training, checkpoint and policy selection. '
                      'C1 uses disjoint spectra with exact duplicates removed; near duplicates can remain. '
                      'C2 is external retrieval; C3 is artificial deletion, not genuine PubChem/COCONUT novelty.')
    n72.save_frame(merged,Path(out)/'wildcard_report.parquet')
    n72.atomic_json(result,Path(out)/'wildcard_metrics.json')
    n72.atomic_json(predictions,Path(out)/'report_predictions.json')
    return result


def export(out,pool,store_folder,cfg,policy,stamp):
    """Package only; no network upload, no training from hidden test data."""
    out=Path(out);folder=out/'casmi26-wildcard-sudoku';folder.mkdir(exist_ok=True)
    n72.save_frame(pool.frame,folder/'wildcard_pool.parquet')
    np.save(folder/'wildcard_pool_fps.npy',pool.packed)
    shutil.copytree(store_folder,folder/'graphs',dirs_exist_ok=True)
    for seed in cfg['training_seeds']:
        for src,name in [('best.pt',f'weights_{seed}.pt'),('pool_vectors.npy',f'vectors_{seed}.npy')]:
            shutil.copy2(out/f'seed_{seed}'/src,folder/name)
    files={str(p.relative_to(folder)).replace('\\','/'):ev.file_digest(p)
           for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='wildcard_meta.json'}
    meta=dict(exp_id='exp_046',casmi_stamp=stamp,config=cfg,policy=policy,files=files,pool_bits=pool.bits,
              key_fingerprint=__import__('casmi.external_pool',fromlist=['key_fingerprint']).key_fingerprint(),
              external_data=True,external_assets=['coconut'],training='Own random-init models on competition data only',
              status='EXPERIMENTAL_UNPROVEN',target=.7,hidden_score=None,
              eligibility='Competition data; registered COCONUT CC0/CC BY 4.0; own code/weights; no competitor artifacts/NIST')
    n72.atomic_json(meta,folder/'wildcard_meta.json')
    return folder
