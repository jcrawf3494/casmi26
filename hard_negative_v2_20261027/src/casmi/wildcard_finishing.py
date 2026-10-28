"""exp_046 v3: immutable v2 replay, independent library fusion and checkpoint rescue.

The original saved candidate universe is retained. Final checkpoints are rerankers
on that universe; they are not advertised as newly embedded retrieval models.
"""
from __future__ import annotations
import copy
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import next72 as n72, experiment_validation as ev, large_gain_common as lg
from . import wildcard_recovery as wr, wildcard_model as wm, wildcard_search as ws
from . import wildcard_accel as wa, library_fusion as lf, ranker_prod as rp


def _inside(root, relative):
    target=(Path(root)/relative).resolve()
    if not target.is_relative_to(Path(root).resolve()):raise ValueError('Input path escapes CKPTS')
    return target


def read_saved(paths,cfg,progress=lambda it,**kw:it):
    folder=_inside(paths.CKPTS,cfg['recovery_relative'])
    identity=json.loads((folder/'run_identity.json').read_text())
    if wr.fingerprint(identity)[:20]!=folder.name:raise ValueError('v2 directory identity mismatch')
    if identity['code_stamp']!=cfg['expected_recovery_source']:raise ValueError('Unexpected executed v2 source')
    split=json.loads((folder/'split_manifest.json').read_text())
    saved_policy=json.loads((folder/'selected_policy.json').read_text())
    saved_metrics=json.loads((folder/'recovery_metrics.json').read_text())
    raw={};hashes={}
    for label in ('calibration','np_report'):
        raw[label]={}
        for proxy in ('C1','C2','C3'):
            base=folder/label/proxy
            summary=json.loads((base/'summary.json').read_text())
            nodes={};generation={}
            for path in progress(sorted((base/'unary').glob('*.json')),desc='Read v2 '+label+'/'+proxy):
                value=path.read_bytes();hashes[str(path.relative_to(folder))]=__import__('hashlib').sha256(value).hexdigest()
                key=path.stem;nodes[key]=json.loads(value)
                generated=base/'generation'/path.name
                value=generated.read_bytes();hashes[str(generated.relative_to(folder))]=__import__('hashlib').sha256(value).hexdigest()
                generation[key]=json.loads(value)
            if len(nodes)!=summary['queries']:raise ValueError('Incomplete saved '+label+'/'+proxy)
            if proxy!='C1' and set(nodes)!=set(split['calibration_keys' if label=='calibration' else 'report_keys']):
                raise ValueError('Saved cohort keys differ from frozen manifest')
            raw[label][proxy]=dict(nodes=nodes,generation=generation,summary=summary)
    for name in ('run_identity.json','split_manifest.json','selected_policy.json','recovery_metrics.json'):
        hashes[name]=ev.file_digest(folder/name)
    return dict(folder=folder,identity=identity,manifest=split,policy=saved_policy,metrics=saved_metrics,
                raw=raw,hashes=hashes,state_digest=wr.fingerprint(hashes))


def open_context(paths,cfg,stamp,device,progress):
    print('Reading and hashing saved v2 candidates; no candidate generation/training starts.',flush=True)
    saved=read_saved(paths,cfg,progress)
    parent=wr.parent_run(paths,cfg)
    if saved['identity']['inputs']['parent']!=parent['parent_digest'] or saved['manifest']!=parent['manifest']:
        raise ValueError('v2 and original training parent/split disagree')
    checkpoints={}
    if cfg['compare_final_checkpoints']:
        for seed in cfg['expected_seeds']:
            path=parent['parent']/f'seed_{seed}'/'resume.pt'
            if not path.is_file():
                raise FileNotFoundError(f'Need original final checkpoint {path}. Keep seed folders from v1 training; do not retrain. Set compare_final_checkpoints=False only for an explicitly reduced replay.')
            checkpoints[str(seed)]=dict(path=str(path),sha256=ev.file_digest(path))
    cfg['finishing_inputs']=dict(v2_state=saved['state_digest'],final_checkpoints=copy.deepcopy(checkpoints))
    ctx=lg.open_context(paths,cfg,stamp,device,progress)
    ctx.update(saved_v2=saved,final_checkpoints=checkpoints,final_models=[],final_scorer=None)
    n72.atomic_json(saved['hashes'],ctx['out']/'v2_state_hashes.json')
    if checkpoints:
        import torch
        for seed in cfg['expected_seeds']:
            path=Path(checkpoints[str(seed)]['path'])
            # Own optimizer/RNG checkpoint, authenticated by its run parent and SHA256.
            state=torch.load(path,map_location='cpu',weights_only=False)
            if state['step']!=ctx['model_cfg']['steps']:
                raise ValueError(f'Seed {seed} resume.pt is step {state["step"]}, not completed step {ctx["model_cfg"]["steps"]}')
            model=wm.make_model(ctx['model_cfg'])
            model.load_state_dict(state['model'],strict=True);model.requires_grad_(False).to(device).eval()
            ctx['final_models'].append(model)
            checkpoints[str(seed)]['step']=int(state['step'])
            del state
        ctx['final_scorer']=wa.FrozenScorer(ctx['final_models'],ctx['model_cfg'],cfg,device)
    n72.atomic_json(checkpoints,ctx['out']/'final_checkpoint_inventory.json')
    return ctx


def load_cases(ctx,cohort,progress):
    label='calibration' if cohort=='calibration' else 'np_report'
    keys=ctx['manifest']['calibration_keys' if label=='calibration' else 'report_keys']
    query,_,c1,_,_=wr.make_contexts(ctx['frame'],keys,ctx['model_cfg'])
    result={}
    for proxy,saved in ctx['saved_v2']['raw'][label].items():
        source=c1 if proxy=='C1' else query
        if set(saved['nodes'])-set(source):raise ValueError('Saved query spectra cannot be reconstructed')
        queries={k:source[k] for k in saved['nodes']}
        _,edges=ws.query_network(queries,ctx['model_cfg'])
        if len(edges)!=saved['summary']['edges']:raise ValueError('Saved network topology count changed')
        result[proxy]=dict(nodes=copy.deepcopy(saved['nodes']),generation=copy.deepcopy(saved['generation']),
                           queries=queries,answers={k:k for k in queries},edges=edges,cohort=cohort)
    return result


def score_final(ctx,cases,label,progress):
    """Reuse both packaged score columns; compute final weights only on existing graphs."""
    for proxy,case in cases.items():
        for key in progress(sorted(case['nodes']),desc=label+'/'+proxy+' final checkpoint scoring'):
            records=case['nodes'][key]['states']+case['generation'][key]['rows']
            unique={r['key']:r for r in records};order=sorted(unique)
            path=ctx['out']/'checkpoint_scores'/label/proxy/(key+'.json')
            if path.exists():
                saved=json.loads(path.read_text())
                if saved['keys']!=order:raise ValueError('Checkpoint-score cache candidate order mismatch')
                extra=np.asarray(saved['final_scores'],np.float32)
                if len(order)==0:extra=extra.reshape(0,len(ctx['final_models']))
            else:
                if ctx['final_scorer'] is not None and order:
                    graphs=[]
                    for identity in order:
                        at=ctx['pool'].at.get(identity)
                        graph=ctx['store'][at] if at is not None and ctx['store'].valid[at] else wm.graph(unique[identity]['smiles'])
                        if graph is None:raise ValueError('Invalid saved graph '+identity)
                        graphs.append(graph)
                    extra=ctx['final_scorer'].score(key,wm.spectrum(case['queries'][key],ctx['model_cfg']),graphs)
                else:extra=np.empty((len(order),len(ctx['final_models']) if not order else 0),np.float32)
                n72.atomic_json(dict(keys=order,final_scores=extra.tolist()),path)
            if extra.shape!=(len(order),len(ctx['final_models'])):raise ValueError('Final-score column mismatch')
            lookup={identity:extra[j].tolist() for j,identity in enumerate(order)}
            for row in records:row['checkpoint_scores']=list(row['scores'])+lookup[row['key']]
    return cases


def check_cached_parity(ctx,cases,progress):
    """Tiny unlabelled guard before mixing saved best scores and new final scores."""
    cfg=ctx['cfg'];case=cases['C2'];checks=[]
    keys=[k for k in sorted(case['nodes']) if case['nodes'][k]['states']][:cfg['cached_parity_queries']]
    for key in progress(keys,desc='Verify reused packaged scores'):
        rows=case['nodes'][key]['states'][:cfg['cached_parity_candidates']]
        graphs=[ctx['store'][ctx['pool'].at[r['key']]] for r in rows]
        actual=ctx['scorer'].score(key,wm.spectrum(case['queries'][key],ctx['model_cfg']),graphs)
        expected=np.asarray([r['scores'] for r in rows],np.float32)
        checks.append(float(np.max(abs(actual-expected))))
    if not checks or max(checks)>cfg['cached_parity_atol']:
        raise ValueError('Cached best-checkpoint scores differ from current runtime; do not compare final checkpoints until score alignment is resolved')
    record=dict(queries=len(checks),max_error=max(checks),atol=cfg['cached_parity_atol'],
                scope='Small label-free implementation/runtime guard, not full-data equality proof.')
    n72.atomic_json(record,ctx['out']/'cached_score_parity.json')
    print('Cached-score parity:',record,flush=True)
    return record


def _rows(case,key,policy):
    rows=[dict(r) for r in case['nodes'][key]['states']];seen={r['key'] for r in rows}
    if policy['generation']!='off':
        for row in case['generation'][key]['rows']:
            if policy['generation']=='direct' and row['route']=='bridge':continue
            if row['key'] not in seen:rows.append(dict(row));seen.add(row['key'])
    return rows


def evaluate(ctx,cases,policy):
    cfg=ctx['cfg'];weights=np.asarray(cfg['checkpoint_views'][policy['view']],float)
    metrics={};tables=[];predictions={}
    for proxy,case in cases.items():
        data=[];predictions[proxy]={}
        for key,node in case['nodes'].items():
            rows=_rows(case,key,policy)
            columns=np.asarray([r.get('checkpoint_scores',r['scores']) for r in rows],float)
            if len(rows):
                if columns.shape[1]<len(weights) and np.any(weights[columns.shape[1]:]):raise ValueError('Unavailable checkpoint view')
                raw=columns@weights[:columns.shape[1]]
                database=np.array([not r['generated'] for r in rows],bool)
                base=raw[database] if database.any() else raw
                score=(raw-float(base.mean()))/max(float(base.std()),cfg['score_std_floor'])
                score+=policy['offset']*np.array([r['generated'] for r in rows])
                ranker=[r['key'] for r,_ in sorted(zip(rows,score),key=lambda p:(-float(p[1]),p[0]['key']))]
            else:ranker=[]
            mode=policy['mode']
            retained=sorted([r for r in rows if r.get('library_score',0.)>0 and not r['generated']],
                            key=lambda r:(-r['library_score'],r['key']))
            if mode=='independent':library,top=lf.library(node,rows)
            else:
                library=[r['key'] for r in retained]
                top=(node.get('legacy_library_top',node['library_top']) if mode=='legacy' else
                     max((r['library_score'] for r in retained),default=0.))
            order=ranker if mode=='ranker' else rp.fuse_order(library,top,ranker,dict(cfg,fusion_lead_a=policy['lead']))
            order=list(dict.fromkeys(order));final=list(dict.fromkeys(order+[r['key'] for r in node['tail']]))[:cfg['slots']]
            if len(final)!=cfg['slots']:raise ValueError('Finishing replay failed 25 unique slots')
            answer=case['answers'][key];rank=final.index(answer)+1 if answer in final else None
            neural={r['key'] for r in rows};available=neural|(set(library) if mode!='ranker' else set())
            hit=next((r for r in rows if r['key']==answer),None)
            data.append(dict(proxy=proxy,canonical_key=key,rr=n72.key_rr(final,answer,cfg['slots']),rank=rank,
                top1=rank==1,top3=rank is not None and rank<=3,top25=rank is not None,
                candidate_reach=answer in available,neural_reach=answer in neural,library_reach=answer in library,
                generated_reach=bool(hit and hit['generated']),padding_hit=rank is not None and answer not in order))
            predictions[proxy][key]=final
        table=pd.DataFrame(data);tables.append(table)
        metrics[proxy]=dict(n=len(table),mrr=float(table.rr.mean()),top1=float(table.top1.mean()),
            top3=float(table.top3.mean()),top25=float(table.top25.mean()),candidate_recall=float(table.candidate_reach.mean()),
            neural_recall=float(table.neural_reach.mean()),library_recall=float(table.library_reach.mean()),
            generated_recall=float(table.generated_reach.mean()),padding_hits=int(table.padding_hit.sum()))
    metrics['macro_proxy_mrr']=float(np.mean([metrics[k]['mrr'] for k in ('C1','C2','C3')]))
    return metrics,pd.concat(tables,ignore_index=True),predictions


def policies(ctx):
    cfg=ctx['cfg'];views=[]
    for name,weights in cfg['checkpoint_views'].items():
        if ctx['final_models'] or not any(weights[2:]):views.append(name)
    for view in views:
        for mode,lead in [('ranker',0)]+[(m,l) for m in ('retained','independent') for l in cfg['library_leads']]:
            base=dict(view=view,mode=mode,lead=lead,generation='off',offset=0.)
            yield base
            for generation,offset in itertools.product(cfg['finishing_generation_grid'],cfg['generated_offset_grid']):
                yield dict(base,generation=generation,offset=offset)


def select(ctx,cases,progress):
    control=dict(view='best_ensemble',mode='independent',lead=3,generation='off',offset=0.)
    baseline,_,_=evaluate(ctx,cases,control);records=[]
    for policy in progress(list(policies(ctx)),desc='Saved-score calibration finishing grid'):
        metrics,table,_=evaluate(ctx,cases,policy)
        safe=all(metrics[k]['mrr']>=baseline[k]['mrr']-ctx['cfg']['max_generation_regret'] for k in ('C1','C2'))
        enough=policy['generation']=='off' or int(table.loc[table.proxy=='C3','top25'].sum())>=ctx['cfg']['min_generated_calibration_hits']
        records.append(dict(policy=policy,metrics=metrics,eligible=bool(safe and enough)))
    eligible=[r for r in records if r['eligible']]
    eligible.sort(key=lambda r:(-r['metrics']['macro_proxy_mrr'],r['policy']['generation']!='off',
                               r['policy']['view']!='best_ensemble',r['policy']['lead']!=3))
    chosen=eligible[0]
    payload=dict(selected=chosen,control=control,grid=records,
                 scope='Non-NP calibration only; fixed screened universe; equal proxy mean is not hidden class mix.')
    n72.atomic_json(payload,ctx['out']/'finishing_policy.json')
    return chosen['policy'],payload


def replay_v2(ctx,cases):
    saved=ctx['saved_v2']['policy']['selected']['policy']
    old_cfg=ctx['saved_v2']['identity']['config']
    view={'0':'best_42','1':'best_1337','ensemble':'best_ensemble'}[saved['scorer']]
    if saved['network_weight']!=0.:raise ValueError('This finishing contract requires the recorded zero-network v2 policy')
    policy=dict(view=view,mode='legacy' if saved['fusion']=='production' else 'ranker',lead=old_cfg['fusion_lead_a'],
                generation=saved['generation'],offset=saved['generated_offset'])
    replay_ctx=dict(ctx,cfg=dict(ctx['cfg'],**{k:old_cfg[k] for k in
        ('fusion_tau','fusion_lead_a','fusion_lead_ranker','score_std_floor','slots')}))
    metrics,_,_=evaluate(replay_ctx,cases,policy)
    for proxy in ('C1','C2','C3'):
        expected=ctx['saved_v2']['metrics']['arms']['selected'][proxy]['mrr']
        if abs(metrics[proxy]['mrr']-expected)>ctx['cfg']['replay_atol']:
            raise ValueError('Saved v2 replay does not reproduce recorded '+proxy+' MRR')
    n72.atomic_json(metrics,ctx['out']/'exact_v2_replay.json')
    print('Exact v2 replay reproduced:',{k:metrics[k]['mrr'] for k in ('C1','C2','C3')},flush=True)
    return metrics


def report(ctx,cases,selected,network,truncation):
    arms=dict(selected=selected,
        v2_database=dict(view='best_ensemble',mode='legacy',lead=3,generation='off',offset=0.),
        retained_confidence=dict(view='best_ensemble',mode='retained',lead=3,generation='off',offset=0.),
        independent_library=dict(view='best_ensemble',mode='independent',lead=3,generation='off',offset=0.))
    for view,weights in ctx['cfg']['checkpoint_views'].items():
        if not ctx['final_models'] and any(weights[2:]):continue
        arms['ranker_only_'+view]=dict(view=view,mode='ranker',lead=0,generation='off',offset=0.)
    for lead in ctx['cfg']['library_leads']:
        arms['library_lead_'+str(lead)]=dict(view='best_ensemble',mode='independent',lead=lead,generation='off',offset=0.)
    results={};tables={};predictions={}
    for name,policy in arms.items():
        results[name],tables[name],predictions[name]=evaluate(ctx,cases,policy)
        n72.save_frame(tables[name],ctx['out']/('np_'+name+'.parquet'))
    paired={}
    for name in results:
        joined=tables[name].merge(tables['v2_database'][['proxy','canonical_key','rr']],on=['proxy','canonical_key'],suffixes=('','_base'))
        paired[name]={proxy:n72.interval(part.rr,part.rr_base,ctx['cfg']['seed'],ctx['cfg']['bootstrap_draws']) for proxy,part in joined.groupby('proxy')}
    scenarios={}
    for name,shares in ctx['cfg']['scenario_shares'].items():
        values=results['selected']
        scenarios[name]=dict(proxy_arithmetic=sum(shares[k]*values[k]['mrr'] for k in shares),
            candidate_oracle=sum(shares[k]*values[k]['candidate_recall'] for k in shares),
            caveat='Assumed shares; iterative NP deletion proxies; not a hidden score estimate.')
    gain=results['selected']['macro_proxy_mrr']-results['v2_database']['macro_proxy_mrr']
    metrics=dict(verdict='REVIEW_FINISHING_GAIN' if gain>0 else 'NO_FINISHING_GAIN',selected_policy=selected,
        arms=results,paired_vs_v2_database=paired,network=network,truncation=truncation,
        scenario_arithmetic=scenarios,hidden_score=None,trained=False,
        scope='Calibration selected before NP reporting; NP already informed project direction. No production/wildcard ensemble measured.',
        limitations='Final checkpoints scored on frozen best-checkpoint candidate universe; newly generated audit candidates never enter policy selection.')
    n72.atomic_json(predictions,ctx['out']/'np_prediction_keys.json')
    n72.atomic_json(metrics,ctx['out']/'finishing_metrics.json')
    print(pd.DataFrame({name:{p:m[p]['mrr'] for p in ('C1','C2','C3')} for name,m in results.items()}).T,flush=True)
    print('Paired selected vs v2 database:',paired['selected'],flush=True)
    return metrics
