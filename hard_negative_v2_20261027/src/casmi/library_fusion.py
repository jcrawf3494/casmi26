"""Independent spectral-library evidence and confidence/list-consistent fusion.

Library hits satisfy the library's per-spectrum 20-ppm contract. They do not have
to belong to a graph-supported 10-ppm neural candidate window. They are never
silently added to learned graph scores or used as off-mass neural negatives.
"""
from __future__ import annotations
import gc
import json
from pathlib import Path
from . import layer_a, wildcard_training as wt, wildcard_recovery as wr, next72 as n72
from . import ranker_prod as rp
from .metric import smiles_to_inchikey14


def library(node, states):
    """Return exactly the list whose maximum score supplies fusion confidence."""
    if 'independent_library' in node:
        rows=sorted(node['independent_library'],key=lambda r:(-float(r['score']),r['key']))
        keys=list(dict.fromkeys(r['key'] for r in rows if float(r['score'])>0.))
        top=max((float(r['score']) for r in rows if r['key'] in keys),default=0.)
        return keys,top
    rows=sorted([r for r in states if r.get('library_score',0.)>0 and not r.get('generated',False)],
                key=lambda r:(-float(r['library_score']),r['key']))
    keys=list(dict.fromkeys(r['key'] for r in rows))
    return keys,max((float(r['library_score']) for r in rows),default=0.)


def fuse(ranker, library_keys, confidence, cfg, lead=None):
    settings=cfg if lead is None else dict(cfg,fusion_lead_a=int(lead))
    return rp.fuse_order(library_keys,confidence,ranker,settings)


def enrich(ctx, cases, cohort, progress):
    """Attach independent 20-ppm library lists to existing fixed neural slates.

    Reconstruct the identical reference-exclusion and C1 exact-duplicate contract.
    Matching is input-only; query labels are never inserted into a hit list.
    """
    if cohort not in ('calibration','report','np_report'):
        raise ValueError('Unknown library cohort')
    label='calibration' if cohort=='calibration' else 'np_report'
    names='calibration_keys' if cohort=='calibration' else 'report_keys'
    keys=ctx['manifest'][names]
    heldout=set(keys)
    cfg=ctx['cfg'];model_cfg=dict(ctx['model_cfg'])
    model_cfg['library_ppm']=cfg.get('finish_library_ppm',20.)
    count=cfg.get('finish_library_candidates',cfg['slots'])
    query,_,c1,refs,hashes=wr.make_contexts(ctx['frame'],keys,model_cfg)
    folder=Path(ctx['out'])/'independent_library'/label
    audits={};shared_library=None
    for proxy in ('C2','C3','C1'):
        if proxy=='C1':
            shared_library=None;gc.collect()
        case=cases[proxy]
        queries=case.get('queries') or (c1 if proxy=='C1' else query)
        library_index=None
        metrics=[]
        for key in progress(sorted(case['nodes']),desc=label+'/'+proxy+' independent library'):
            node=case['nodes'][key]
            path=folder/proxy/(key+'.json')
            if path.exists():
                saved=json.loads(path.read_text())
            else:
                # C2 and C3 have identical query spectra and reference exclusions;
                # deleting candidate structures changes only the neural/seed pool.
                c2_cache=folder/'C2'/(key+'.json')
                if proxy=='C3' and c2_cache.exists():
                    saved=json.loads(c2_cache.read_text())
                    n72.atomic_json(saved,path)
                else:
                    saved=None
            if not path.exists():
                if library_index is None:
                    if proxy=='C1':
                        library_index=wt.reference_library(ctx['frame'],set(keys),refs,model_cfg,hashes,
                            progress=lambda it:progress(it,desc=label+' C1 reference duplicate guard'))
                    else:
                        if shared_library is None:
                            shared_library=wt.reference_library(ctx['frame'],set(keys),[],model_cfg)
                        library_index=shared_library
                if proxy=='C1' and key not in library_index.best_smiles:
                    raise ValueError('Previously retained C1 reference disappeared after identical curation: '+key)
                scores=layer_a.fuse_max([library_index.match(r.ms2_mzs,r.ms2_normalized_intensities,
                    r.ionization_mode,r.adduct,r.precursor_mz,same_adduct=True) for r in queries[key]])
                hits=[]
                for identity in layer_a.rank_keys(scores,count):
                    smiles=library_index.best_smiles[identity]
                    if smiles_to_inchikey14(smiles)!=identity:
                        raise ValueError('Independent library SMILES/key convention mismatch: '+identity)
                    hits.append(dict(key=identity,smiles=smiles,score=float(scores[identity])))
                saved=dict(hits=hits,ppm=model_cfg['library_ppm'],reference_present=key in library_index.best_smiles,
                           scope='Independent reference list; not clipped to neural pool/window/graph support.')
                n72.atomic_json(saved,path)
            original=float(node.get('legacy_library_top',node.get('library_top',0.)))
            node.setdefault('legacy_library_top',original)
            retained=max((float(r.get('library_score',0.)) for r in node['states']
                          if not r.get('generated',False)),default=0.)
            node['independent_library']=saved['hits']
            node['library_top']=max((r['score'] for r in saved['hits']),default=0.)
            if proxy in ('C2','C3') and any(r['key'] in heldout for r in saved['hits']):
                raise ValueError('Held-out identity leaked into independent spectral references')
            if proxy=='C1' and not saved['reference_present']:
                raise ValueError('C1 library cache says reference missing: '+key)
            metrics.append(dict(canonical_key=key,legacy_confidence=original,
                retained_confidence=retained,independent_confidence=node['library_top'],
                legacy_false_lead=original>=cfg['fusion_tau'] and retained<cfg['fusion_tau'],
                independent_hits=len(saved['hits']),
                independent_outside_neural_window=sum(r['key'] not in set(node['window_keys']) for r in saved['hits'])))
        if library_index is not None:del library_index
        gc.collect()
        audits[proxy]=dict(n=len(metrics),legacy_false_lead=sum(r['legacy_false_lead'] for r in metrics),
            outside_neural_window=sum(r['independent_outside_neural_window'] for r in metrics))
        n72.atomic_json(metrics,folder/(proxy+'_audit.json'))
    n72.atomic_json(audits,folder/'summary.json')
    print('Independent library audit:',label,audits,flush=True)
    return cases
