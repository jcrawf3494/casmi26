"""Shared, frozen-data contract for local exp_049--051 notebook pilots.

No experiment downloads data, starts another experiment, or writes Git. Candidate
padding never enters a learned score. Report NP identities were already inspected
in prior work, so these are iterative development results rather than a new holdout.
"""
from __future__ import annotations
import copy
import gc
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import next72 as n72, experiment_validation as ev, ranker_prod as rp
from . import wildcard_accel as wa, wildcard_recovery as wr, wildcard_training as wt
from . import library_fusion as lf

save_torch = wt.save_torch


def open_context(paths, cfg, stamp, device, progress):
    parent = wr.parent_run(paths, cfg)
    parent = wr.stage_inputs(parent, paths, cfg, progress)
    frame, backend = wr.load_frame(paths, parent, cfg)
    models, pool, store, vectors = wr.load_models(parent, cfg, device)
    model_cfg = parent['meta']['config']
    scorer = wa.FrozenScorer(models, model_cfg, cfg, device)
    scorer.precision = 'fp32'
    effective = dict(cfg, metadata_backend_used=backend['selected'])
    inputs = dict(parent=parent['parent_digest'], manifest=parent['manifest_digest'],
                  package=wr.fingerprint(parent['meta']['files']), **parent['verified_inputs'])
    digest, identity = ev.run_identity(effective, stamp, inputs)
    out = Path(paths.CKPTS)/cfg['exp_id']/cfg['revision']/digest[:20]
    out.mkdir(parents=True, exist_ok=True)
    marker = out/'run_identity.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError('Output identity collision')
    n72.atomic_json(identity, marker)
    manifest = copy.deepcopy(parent['manifest'])
    n72.atomic_json(manifest, out/'split_manifest.json')
    n72.atomic_json(backend, out/'metadata_backend.json')
    train = [k for k in manifest['train_keys'] if k in pool.at and store.valid[pool.at[k]]]
    forbidden = set(manifest['calibration_keys']) | set(manifest['report_keys'])
    if forbidden & set(train):
        raise ValueError('Frozen training and held-out identities overlap')
    if not train:
        raise ValueError('No graph-supported training keys')
    index = wa.DeviceIndex(pool, vectors, store.valid, device, cfg)
    print('Authenticated parent:', parent['parent'], flush=True)
    print('Frozen train/calibration/NP:', len(train),len(manifest['calibration_keys']),
          len(manifest['report_keys']), '; GPU index GiB:',round(index.bytes/1024**3,2),flush=True)
    print('Output:', out, '; parent runtime graph-null hotfix was not in its old source stamp.',flush=True)
    return dict(frame=frame,pool=pool,store=store,vectors=vectors,models=models,
                scorer=scorer,index=index,model_cfg=model_cfg,parent=parent,
                manifest=manifest,out=out,device=device,cfg=cfg,stamp=stamp,
                indices=frame.groupby('canonical_key',sort=True).indices,
                train_keys=train,forbidden=forbidden,cases_cache={},paths=paths,progress=progress)


def rows(ctx, key, rng=None):
    group = ctx['frame'].iloc[ctx['indices'][key]]
    if rng is None:
        preferred = group[group.ingest_lib==ctx['model_cfg']['np_library']]
        if len(preferred):group=preferred
        selected = group.head(ctx['model_cfg']['spectra_eval'])
    else:
        count=min(len(group),ctx['model_cfg']['spectra_train'])
        count=int(rng.integers(1,count+1))
        selected=group.iloc[rng.choice(len(group),count,replace=False)]
    return list(selected.itertuples(index=False))


def cases(ctx, cohort, progress):
    if cohort not in ('calibration','report'):
        raise ValueError('cohort must be calibration or report')
    if cohort in ctx['cases_cache']:return ctx['cases_cache'][cohort]
    keys=ctx['manifest']['calibration_keys' if cohort=='calibration' else 'report_keys']
    # This engine only builds the frozen candidate universe. No chemistry jobs.
    settings=dict(ctx['cfg'],own_seeds=0,neighbor_seeds=0,wide_seeds=0,proposal_workers=1)
    engine=wr.RecoveryEngine(ctx['scorer'],ctx['index'],ctx['pool'],ctx['store'],
                             ctx['model_cfg'],settings)
    label='calibration' if cohort=='calibration' else 'np_report'
    try:
        result=wr.prepare_cohort(engine,ctx['frame'],keys,ctx['parent'],ctx['out'],label,progress)
    finally:
        engine.close()
    query,_,c1,_,_=wr.make_contexts(ctx['frame'],keys,ctx['model_cfg'])
    for proxy,case in result.items():
        source=c1 if proxy=='C1' else query
        case['queries']={k:source[k] for k in case['nodes']}
        case['cohort']=cohort
    result=lf.enrich(ctx,result,cohort,progress)
    ctx['cases_cache'][cohort]=result
    return result


def frozen_score(ctx):
    def score(key, query_rows, candidate_rows):
        return np.asarray([float(np.mean(r['scores'])) for r in candidate_rows],np.float32)
    return score


def evaluate(ctx, cases, score_fn, policy):
    """MRR on metric keys, equivalent to metric.reciprocal_rank after canonicalization."""
    cfg=ctx['cfg'];tables=[];predictions={};metrics={}
    for proxy,case in cases.items():
        detail=[];predictions[proxy]={}
        iterator=ctx.get('progress',lambda it,**kw:it)(case['nodes'].items(),desc='Score '+proxy)
        for key,node in iterator:
            candidate_rows=node['states']
            if policy.get('generation')=='off':
                candidate_rows=[r for r in candidate_rows if not r.get('generated',False)]
            score=np.asarray(score_fn(key,case['queries'][key],candidate_rows),dtype=float)
            if score.shape!=(len(candidate_rows),) or not np.isfinite(score).all():
                raise ValueError('Scorer returned wrong shape or nonfinite scores')
            order=[r['key'] for r,_ in sorted(zip(candidate_rows,score),
                                             key=lambda pair:(-float(pair[1]),pair[0]['key']))]
            library,library_top=lf.library(node,candidate_rows)
            if policy.get('fusion','ranker')=='production':
                order=rp.fuse_order(library,library_top,order,cfg)
            ranked=list(dict.fromkeys(order))
            final=list(dict.fromkeys(ranked+[r['key'] for r in node['tail']]))[:cfg['slots']]
            if len(final)!=cfg['slots']:
                raise ValueError('Final predictions must contain 25 unique metric keys')
            answer=case['answers'][key]
            rank=final.index(answer)+1 if answer in final else None
            hit=next((r for r in candidate_rows if r['key']==answer),None)
            available={r['key'] for r in candidate_rows}
            if policy.get('fusion','ranker')=='production':available.update(library)
            rr=n72.key_rr(final,answer,cfg['slots'])
            predictions[proxy][key]=final
            detail.append(dict(proxy=proxy,canonical_key=key,rr=rr,rank=rank,
                top1=rank==1,top3=rank is not None and rank<=3,top25=rank is not None,
                candidate_reach=answer in available,in_window=answer in node['window_keys'],
                screen_reach=answer in node['screened_keys'],
                generated_reach=bool(hit and hit.get('generated',False)),
                answer_only_in_padding=rank is not None and answer not in ranked,
                candidates=len(candidate_rows),window_count=node['window_count'],
                library_reference_present=node['library_reference_present']))
        table=pd.DataFrame(detail)
        if table.empty:raise ValueError('Empty proxy population')
        reached=table[table.candidate_reach]
        metrics[proxy]=dict(n=len(table),mrr=float(table.rr.mean()),
            top1=float(table.top1.mean()),top3=float(table.top3.mean()),top25=float(table.top25.mean()),
            candidate_recall=float(table.candidate_reach.mean()),generated_recall=float(table.generated_reach.mean()),
            conditional_mrr=float(reached.rr.mean()) if len(reached) else None,
            padding_hits=int(table.answer_only_in_padding.sum()))
        tables.append(table)
    metrics['macro_proxy_mrr']=float(np.mean([metrics[k]['mrr'] for k in ('C1','C2','C3')]))
    return metrics,pd.concat(tables,ignore_index=True),predictions


def choose_fusion(ctx, cases, score_fn):
    choices=[]
    for fusion in ctx['cfg']['fusion_variants']:
        policy=dict(fusion=fusion,generation='all')
        result,_,_=evaluate(ctx,cases,score_fn,policy)
        base,_,_=evaluate(ctx,cases,frozen_score(ctx),dict(policy,generation='off'))
        safe=result['C1']['mrr']>=base['C1']['mrr']-ctx['cfg']['max_generation_regret']
        choices.append(dict(policy=policy,metrics=result,baseline=base,eligible=safe))
    good=[r for r in choices if r['eligible']]
    # A negative result must still produce its report. A failed guard forbids adoption.
    candidates=good or choices
    candidates.sort(key=lambda r:(-r['metrics']['C2']['mrr'],-r['metrics']['C1']['mrr']))
    selected=dict(candidates[0]['policy'],calibration_guard_passed=bool(good),deployment_allowed=bool(good))
    n72.atomic_json(dict(selected=selected,grid=choices,cohort='non-NP calibration only'),
                    ctx['out']/'fusion_policy.json')
    return selected


def compare(ctx, cases, score_fn, policy):
    current,table,predictions=evaluate(ctx,cases,score_fn,policy)
    baseline,control,basepred=evaluate(ctx,cases,frozen_score(ctx),dict(policy,generation='off'))
    paired=table.merge(control[['proxy','canonical_key','rr']],on=['proxy','canonical_key'],suffixes=('','_baseline'))
    intervals={proxy:n72.interval(part.rr,part.rr_baseline,ctx['cfg']['seed'],ctx['cfg']['bootstrap_draws'])
               for proxy,part in paired.groupby('proxy',sort=True)}
    scenarios={}
    for name,shares in ctx['cfg']['scenario_shares'].items():
        scenarios[name]=dict(proxy_arithmetic=sum(shares[k]*current[k]['mrr'] for k in shares),
            candidate_oracle=sum(shares[k]*current[k]['candidate_recall'] for k in shares),
            required_C3=(ctx['cfg']['target_mrr']-shares['C1']*current['C1']['mrr']-shares['C2']*current['C2']['mrr'])/shares['C3'],
            note='Assumed shares; artificial C3 deletion; NOT a leaderboard forecast.')
    gain=current['C2']['mrr']-baseline['C2']['mrr']
    verdict='REVIEW_GAIN' if gain>=ctx['cfg']['minimum_c2_gain'] else 'NO_LARGE_C2_GAIN'
    if policy.get('calibration_guard_passed') is False:verdict='REJECTED_C1_GUARD'
    result=dict(verdict=verdict,selected_policy=policy,selected=current,baseline=baseline,
                paired=intervals,scenario_arithmetic=scenarios,hidden_score=None,
                report_scope='NP examples were already inspected; iterative development, not fresh holdout.',
                candidate_scope='Fixed screened mass-window universe; no truth insertion or scored padding.')
    tag=policy.get('tag','selected')
    n72.save_frame(table,ctx['out']/f'report_{tag}.parquet')
    n72.save_frame(control,ctx['out']/f'report_{tag}_baseline.parquet')
    n72.atomic_json(dict(selected=predictions,baseline=basepred),ctx['out']/'report_prediction_keys.json')
    n72.atomic_json(result,ctx['out']/'metrics.json')
    return result


def finish(ctx, metrics, started, hardware):
    # n72 uses bounded archive threads, retains a local fallback, never appends Git CSVs.
    n72.atomic_json(dict(metrics=metrics,hardware=hardware,parent=str(ctx['parent']['parent']),
                        elapsed_session_minutes=(time.time()-started)/60,
                        parent_hotfix='Graph-null guard applied at v1 runtime; parent stamp omitted that hotfix.'),
                    ctx['out']/'session_record.json')
    n72.finish(ctx['cfg'],ctx['stamp'],metrics,ctx['out'],ctx['paths'],started)
    print('Update experiment ledgers only after reviewing actual outputs. No scored submission made.')
