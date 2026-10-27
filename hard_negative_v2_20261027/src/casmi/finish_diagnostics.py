"""Bounded diagnostics for the wildcard finishing pass, never a hidden-score claim.

The direct-cap audit replays prediction-input seeds on a fixed calibration subset.
It does not reproduce products that the old time-censored search never recorded,
and its expanded products never enter finishing-pass policy selection or NP output.
"""
from __future__ import annotations
from collections import Counter
import itertools
from pathlib import Path
import json
import time
import numpy as np
from . import next72 as n72, wildcard_model as wm, wildcard_search as ws
from . import wildcard_recovery as wr
from .metric import smiles_to_inchikey14


def _saved_stats(cases):
    result={}
    for proxy,case in cases.items():
        queries=case.get('generation',{})
        parents=[];source_capped=0;source_discarded=0;source_available=0
        for value in queries.values():
            stats=value.get('stats',{})
            parents.extend(stats.get('parents',[]))
            for entry in stats.get('proposals',{}).values():
                available=int(entry.get('available',0));retained=int(entry.get('retained',0))
                source_available+=available
                source_capped+=available>retained
                source_discarded+=max(0,available-retained)
        result[proxy]=dict(queries=len(queries),recorded_parent_calls=len(parents),
            censored_parent_calls=sum(bool(p.get('censored',False)) for p in parents),
            source_routes_capped=source_capped,source_unique_available=source_available,
            source_candidates_discarded=source_discarded,
            limitation='Old parent diagnostics omit unique_before_cap; parent-level lost identities cannot be reconstructed from these caches.')
    return result


def _parents(case,key,cfg):
    """Exactly the old seed rule and cached frontier; no answer enters this function."""
    # seed_rows only reads cfg and node; avoid constructing a new executor/index.
    engine=object.__new__(wr.RecoveryEngine);engine.cfg=cfg
    node=case['nodes'][key]
    buckets=dict(own=[(key,r) for r in engine.seed_rows(node)],
                 wide=[(key,r) for r in node.get('wide',[])[:cfg['wide_seeds']]],neighbor=[])
    neighbours=[]
    for edge in sorted(case.get('edges',[]),key=lambda e:(-e['similarity'],e['a'],e['b'])):
        if key in (edge['a'],edge['b']):
            other=edge['b'] if edge['a']==key else edge['a']
            if other in case['nodes']:neighbours.append(other)
    groups=[[(other,r) for r in engine.seed_rows(case['nodes'][other])] for other in neighbours]
    buckets['neighbor']=[pair for group in itertools.zip_longest(*groups)
                         for pair in group if pair is not None][:cfg['neighbor_seeds']]
    return buckets


def _cap(values,score,limit,model_ranked):
    """Deduplicate before either selection rule. Labels are never consulted."""
    unique=list(dict.fromkeys(values))
    if model_ranked:unique.sort(key=lambda key:(-float(score[key]),key))
    else:unique.sort()
    return unique[:limit]


def _replay_one(ctx,case,key,cfg):
    """Expand direct calls, then price the two cap rules on the SAME observed pool."""
    started=time.perf_counter();node=case['nodes'][key];query=case['queries'][key]
    if node.get('mass') is None:
        return dict(canonical_key=key,status='INVALID_OBSERVED_MASS',seconds=0.)
    search=dict(ctx['model_cfg'],candidate_ppm=cfg['candidate_ppm'],
        edit_seconds=cfg['edit_seconds'],edit_attempts=cfg['edit_attempts'],
        edit_products=cfg['finish_audit_edit_products'],switch_attempts=cfg['switch_attempts'],
        switch_products=cfg['switch_products'])
    graphs={};smiles={};groups={};parent_stats=[]
    for bucket,parents in _parents(case,key,cfg).items():
        groups[bucket]=[]
        for other,parent in parents:
            proposals,diag=ws.edits(parent['smiles'],node['mass'],search)
            keys=[]
            for smi,operator in proposals:
                identity=smiles_to_inchikey14(smi)
                if identity is None or identity==parent['key']:continue
                graph=wm.graph(smi)
                if graph is None or len(graph['atoms'])>ctx['model_cfg']['max_atoms']:continue
                graphs.setdefault(identity,graph);smiles.setdefault(identity,smi);keys.append(identity)
            groups[bucket].append(list(dict.fromkeys(keys)))
            parent_stats.append(dict(source=bucket,parent_query=other,parent_key=parent['key'],
                returned_unique=len(set(keys)),unique_before_expanded_cap=diag.get('unique_before_cap'),
                original_parent_cap=cfg['edit_products'],**diag))
    identities=sorted(graphs)
    if identities:
        scores=ctx['scorer'].score('cap-audit:'+key,wm.spectrum(query,ctx['model_cfg']),
                                   [graphs[k] for k in identities]).mean(1)
        score={key:float(value) for key,value in zip(identities,scores)}
    else:score={}
    modes={};source_diagnostics={}
    for ranked in (False,True):
        name='model_ranked' if ranked else 'key_prefix';selected=[]
        for bucket,parent_groups in groups.items():
            after_parent=[]
            for group in parent_groups:
                after_parent.extend(_cap(group,score,cfg['edit_products'],ranked))
            after_source=_cap(after_parent,score,cfg['products_per_source_route'],ranked)
            selected.extend(after_source)
            source_diagnostics[bucket+'/'+name]=dict(
                before_parent_cap=len(set(itertools.chain.from_iterable(parent_groups))),
                after_parent_cap=len(set(after_parent)),after_source_cap=len(after_source))
        modes[name]=list(dict.fromkeys(selected))
    # A separate expanded cap gives a bounded headroom number, never an exhaustive oracle.
    expanded=[]
    for parent_groups in groups.values():
        expanded.extend(_cap(list(itertools.chain.from_iterable(parent_groups)),score,
                             cfg['finish_audit_source_products'],False))
    modes['expanded_key_prefix']=list(dict.fromkeys(expanded))
    # Truth is read only AFTER the prediction-input proposal universe is complete.
    answer=case['answers'][key]
    saved=case.get('generation',{}).get(key,{}).get('rows',[])
    metrics={}
    for name,chosen in modes.items():
        order=sorted(chosen,key=lambda k:(-score[k],k))
        metrics[name]=dict(retained=len(chosen),answer_reached=answer in chosen,
                           proposal_only_rr=n72.key_rr(order,answer,cfg['slots']))
    return dict(canonical_key=key,status='DIRECT_REPLAY_DIAGNOSTIC',
        seconds=time.perf_counter()-started,expanded_observed_unique=len(identities),
        answer_in_expanded_observed_pool=answer in graphs,
        answer_in_old_saved_candidates=any(r['key']==answer for r in saved),
        cap_modes=metrics,source_diagnostics=source_diagnostics,parent_calls=parent_stats,
        scored_candidates=[dict(key=k,smiles=smiles[k],score=score[k]) for k in identities],
        scope='Calibration direct-only diagnostic; no label-conditioned seeds; same observed pool for cap-rule comparison. Not inserted into finishing predictions.')


def audit_truncation(ctx,cases,label,progress):
    """Summarize old censoring, plus an optional bounded calibration-only replay."""
    cfg=ctx['cfg'];folder=Path(ctx['out'])/'diagnostics'/'truncation'
    folder.mkdir(parents=True,exist_ok=True)
    summary=dict(saved_cache=_saved_stats(cases),label=label,
        original_parent_cap=cfg['edit_products'],original_source_cap=cfg['products_per_source_route'],
        expanded_parent_cap=cfg['finish_audit_edit_products'],
        expanded_source_cap=cfg['finish_audit_source_products'],
        never_recorded_original_products_available=False,
        bridge_replay_performed=False,
        scope='Saved-state censoring counts are exact for the caches. Expanded direct replay is a new bounded diagnostic, not a reconstruction of every original missing proposal.')
    if label!='calibration' or not cfg['finish_audit_enabled']:
        summary['status']='SAVED_STATS_ONLY'
        summary['reason']='No report-set search tuning; or replay disabled in CONFIG.'
        n72.atomic_json(summary,folder/(label+'_summary.json'))
        return summary
    if 'C3' not in cases:raise ValueError('Truncation replay requires the calibration deleted-C3 case')
    case=cases['C3'];eligible=sorted(case['nodes'])
    rng=np.random.default_rng(cfg['finish_audit_seed'])
    keys=sorted(rng.choice(eligible,min(len(eligible),cfg['finish_audit_queries']),replace=False).tolist())
    n72.atomic_json(dict(keys=keys,selection='Seeded calibration keys, independent of labels/hits'),folder/'query_manifest.json')
    records=[]
    for key in progress(keys,desc='Bounded calibration direct-cap diagnostic'):
        path=folder/'queries'/(key+'.json')
        if path.exists():record=json.loads(path.read_text())
        else:
            record=_replay_one(ctx,case,key,cfg)
            n72.atomic_json(record,path)
        records.append(record)
    usable=[r for r in records if r['status']=='DIRECT_REPLAY_DIAGNOSTIC']
    summary.update(status='CALIBRATION_DIRECT_REPLAY_COMPLETE',requested=len(keys),usable=len(usable),
        answer_in_old_saved=sum(r['answer_in_old_saved_candidates'] for r in usable),
        answer_in_expanded_observed=sum(r['answer_in_expanded_observed_pool'] for r in usable),
        expanded_observed_candidates=sum(r['expanded_observed_unique'] for r in usable),
        replay_parent_calls=sum(len(r['parent_calls']) for r in usable),
        replay_censored_parent_calls=sum(bool(p['censored']) for r in usable for p in r['parent_calls']),
        total_replay_seconds=sum(r['seconds'] for r in usable),
        warnings=[
            'Changing the product cap can change elapsed-time censoring. Old-vs-replayed recall differences are not attributable solely to cap ordering.',
            'Model-vs-key cap comparison is paired on the replayed observed pool, not the unreachable full grammar.',
            'Switch search remains bounded; this direct-only audit does not test bridge scheduling or network proposal certificates.',
            'The expanded search and labelled diagnostic are not used to choose the deployed finishing policy.'])
    modes={}
    for name in ('key_prefix','model_ranked','expanded_key_prefix'):
        values=[r['cap_modes'][name] for r in usable]
        modes[name]=dict(n=len(values),answer_reached=sum(v['answer_reached'] for v in values),
                         mean_proposal_only_rr=float(np.mean([v['proposal_only_rr'] for v in values])) if values else None,
                         retained=sum(v['retained'] for v in values))
    summary['cap_modes']=modes
    n72.atomic_json(summary,folder/(label+'_summary.json'))
    print('Truncation diagnostic:',summary,flush=True)
    return summary


def _connectivity(cases):
    output={}
    for proxy,case in cases.items():
        nodes=set(case['nodes']);edges=case.get('edges',[]);degree=Counter()
        for edge in edges:
            if edge['a'] not in nodes or edge['b'] not in nodes:
                raise ValueError('Network edge refers to a missing query')
            degree[edge['a']]+=1;degree[edge['b']]+=1
        certificates=0
        for key,value in case.get('generation',{}).items():
            for row in value.get('rows',[]):
                certificates+=sum(p.get('query') in nodes and p.get('query')!=key for p in row.get('parents',[]))
        output[proxy]=dict(queries=len(nodes),edges=len(edges),connected_queries=len(degree),
            isolated_queries=len(nodes)-len(degree),max_degree=max(degree.values(),default=0),
            recorded_cross_query_certificates=certificates)
    return output


def network_audit(ctx,calcases,reportcases,selected_policy,progress):
    """Connectivity and identifiability, with no report-selected network weight."""
    calibration=_connectivity(calcases);report=_connectivity(reportcases)
    total=sum(r['edges'] for r in calibration.values())
    certificates=sum(r['recorded_cross_query_certificates'] for r in calibration.values())
    minimum=ctx['cfg'].get('networkrequire_cal_edges',1)
    if total<minimum:
        status='UNTESTED_INSUFFICIENT_CALIBRATION_EDGES'
        reason='Zero/sparse calibration edges make a zero-weight tie-break non-evidence about whether coupling can help.'
    elif not certificates:
        status='UNTESTED_NO_CALIBRATION_COMPATIBILITY_CERTIFICATES'
        reason='Mass/spectral edges exist, but recorded structural certificates cannot identify a useful coupling weight.'
    else:
        status='UNTESTED_FINISHING_PASS_DOES_NOT_FIT_COUPLING'
        reason='Connected calibration support exists, but this finishing pass intentionally leaves network fitting to a separate paired experiment.'
    result=dict(status=status,reason=reason,calibration=calibration,report=report,
        selected_finishing_policy=selected_policy,network_weight_selection_performed=False,
        report_network_grid_performed=False,
        next_test='Use unseen non-NP connected families selected from observed inputs, with disconnected and no-network controls; fit weights before any report evaluation.',
        scope='A network weight of zero in this notebook is not a rejection of molecular networking.')
    n72.atomic_json(result,Path(ctx['out'])/'diagnostics'/'network_identifiability.json')
    print('Network diagnostic:',result,flush=True)
    return result
