"""exp_046 v2: inference-only recovery with immutable parent weights and paired controls."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError
import gc
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from . import next72 as n72, experiment_validation as ev, external_pool as xp
from . import wildcard_model as wm, wildcard_training as wt, wildcard_search as ws
from . import wildcard_accel as wa, ranker_prod as rp, ranking_probe as probes, layer_a
from .metric import smiles_to_inchikey14, reciprocal_rank


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def parent_run(paths, cfg):
    parent = (Path(paths.CKPTS) / cfg['parent_relative']).resolve()
    if not parent.is_relative_to(Path(paths.CKPTS).resolve()):
        raise ValueError('Parent must be inside CKPTS')
    package = parent / 'casmi26-wildcard-sudoku'
    required = [parent/'run_identity.json', parent/'split_manifest.json', package/'wildcard_meta.json']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Missing completed exp_046 input: {path}. Training will NOT be started.')
    identity = json.loads(required[0].read_text())
    manifest = json.loads(required[1].read_text())
    meta = json.loads(required[2].read_text())
    if fingerprint(identity)[:20] != parent.name:
        raise ValueError('Parent run identity does not match its content-addressed directory')
    if meta['casmi_stamp'] != identity['code_stamp'] or meta['config'] != identity['config']:
        raise ValueError('Export and training run identity disagree')
    if meta['key_fingerprint'] != xp.key_fingerprint():
        raise ValueError('Metric/RDKit key convention differs from the parent')
    sets = [set(manifest[k]) for k in ('train_keys','calibration_keys','report_keys')]
    if any(a & b for a,b in itertools.combinations(sets,2)):
        raise ValueError('Parent split manifest overlaps')
    if meta['config']['training_seeds'] != cfg['expected_seeds']:
        raise ValueError('Unexpected parent seed inventory')
    return dict(parent=parent, package=package, identity=identity, manifest=manifest, meta=meta,
                parent_digest=fingerprint(identity), manifest_digest=ev.file_digest(required[1]))


def stage_inputs(parent, paths, cfg, progress):
    """Read/hash each exported asset while copying to SSD; never mutate parent files."""
    package, meta = parent['package'], parent['meta']
    stage = Path(tempfile.gettempdir()) / ('casmi_recovery_' + parent['parent_digest'][:20])
    stage.mkdir(parents=True, exist_ok=True)
    needed = ['wildcard_pool.parquet', 'wildcard_pool_fps.npy', 'graphs/atoms.bin',
              'graphs/edges.bin', 'graphs/offsets.npz', 'graphs/meta.json']
    for seed in cfg['expected_seeds']:
        needed += [f'weights_{seed}.pt', f'vectors_{seed}.npy']
    for name in progress(needed, desc='Verify / stage parent assets'):
        expected = meta['files'].get(name)
        if not expected:
            raise ValueError(f'Parent manifest does not authenticate {name}')
        target = stage / name
        if target.is_file() and ev.file_digest(target) == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name+'.partial')
        digest = hashlib.sha256()
        with (package/name).open('rb') as source, tmp.open('wb') as output:
            for block in iter(lambda: source.read(cfg['copy_block_bytes']), b''):
                output.write(block); digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Parent asset failed SHA256: {name}')
        os.replace(tmp, target)
    up = Path(paths.CKPTS)/'exp_004'
    current = {'train':paths.TRAIN_PARQUET,
               **{name:up/name for name in ('canonical_keys.parquet','canonical_keys.meta.json','fold_assignments.parquet')}}
    current['coconut'] = Path(paths.CANDIDATES)/meta['config']['external_dataset']/'coconut_pool.parquet'
    hashes = {}
    for name,path in progress(list(current.items()), desc='Authenticate competition inputs'):
        hashes[name] = ev.file_digest(path)
        if hashes[name] != parent['identity']['inputs'][name]:
            raise ValueError(f'{name} changed since training; restore the frozen input version')
    parent.update(stage=stage, verified_inputs=hashes)
    parent['external_keys'] = set(pd.read_parquet(current['coconut'],columns=['canonical_key']).canonical_key)
    return parent


def load_frame(paths, parent, cfg):
    columns = ['normalized_smiles','precursor_mz','adduct','ingest_lib','ms2_mzs',
               'ms2_normalized_intensities','num_peaks','collision_energy_ev','ionization_mode',
               'instrument_type','precursor_error_ppm']
    frame = pd.read_parquet(paths.TRAIN_PARQUET, columns=columns)
    up = Path(paths.CKPTS)/'exp_004'
    keys = pd.read_parquet(up/'canonical_keys.parquet', columns=['normalized_smiles','canonical_key'])
    mapped, backend = wa.key_mapping(frame.normalized_smiles, keys, cfg)
    frame['canonical_key'] = mapped
    frame = frame.dropna(subset=['canonical_key'])
    frame = frame[pd.to_numeric(frame.num_peaks, errors='coerce').fillna(0)>0].copy()
    folds = pd.read_parquet(up/'fold_assignments.parquet').drop_duplicates('canonical_key')
    frame['fold'] = frame.canonical_key.map(folds.set_index('canonical_key').fold)
    if frame.fold.isna().any():
        raise ValueError('Missing frozen folds')
    manifest = parent['manifest']
    present = set(frame.canonical_key)
    for name in ('calibration_keys','report_keys'):
        if set(manifest[name])-present:
            raise ValueError(f'Parent {name} no longer present in competition data')
    np_keys = set(frame.loc[frame.ingest_lib==parent['meta']['config']['np_library'],'canonical_key'])
    if np_keys != set(manifest['report_keys']):
        raise ValueError('NP population differs from the completed run')
    return frame.reset_index(drop=True), backend


def load_models(parent, cfg, device):
    import torch
    model_cfg = parent['meta']['config']
    models = []
    for seed in cfg['expected_seeds']:
        model = wm.make_model(model_cfg)
        state = torch.load(parent['stage']/f'weights_{seed}.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False); model.to(device).eval(); models.append(model)
    pool = rp.Pool(pd.read_parquet(parent['stage']/'wildcard_pool.parquet'),
                   np.load(parent['stage']/'wildcard_pool_fps.npy', mmap_mode='r'),parent['meta']['pool_bits'])
    store = wm.GraphStore(parent['stage']/'graphs')
    vectors = [np.load(parent['stage']/f'vectors_{seed}.npy', mmap_mode='r') for seed in cfg['expected_seeds']]
    if len(store.valid) != len(pool.keys) or any(v.shape != (len(pool.keys),model_cfg['width']) for v in vectors):
        raise ValueError('Graph/vector/pool row alignment failed')
    if len(set(pool.keys)) != len(pool.keys) or store.valid.sum()<cfg['slots']:
        raise ValueError('Pool cannot provide unique valid metric identities')
    return models, pool, store, vectors


def probe_inputs(frame, parent, pool, store, cfg):
    model_cfg = parent['meta']['config']
    groups = wt.query_groups(frame,parent['manifest']['calibration_keys'],model_cfg)
    items = []
    for key,rows in groups.items():
        ids = [int(i) for i in pool.window(ws.neutral(rows),cfg['candidate_ppm']) if store.valid[int(i)]]
        if len(ids)>=cfg['probe_min_candidates']:
            items.append(('precision:'+key,wm.spectrum(rows,model_cfg),
                          [store[i] for i in ids[:cfg['precision_probe_candidates']]]))
        if len(items)>=cfg['precision_probe_queries']:
            break
    return items


def open_output(paths, parent, cfg, stamp, backend, precision):
    effective = dict(cfg, active_precision=precision['selected'],
                     metadata_backend_used=backend['selected'])
    inputs = dict(parent=parent['parent_digest'], parent_manifest=parent['manifest_digest'],
                  package_files=fingerprint(parent['meta']['files']), **parent['verified_inputs'])
    digest, identity = ev.run_identity(effective,stamp,inputs)
    out = Path(paths.CKPTS)/cfg['exp_id']/cfg['revision']/digest[:20]
    out.mkdir(parents=True,exist_ok=True)
    marker = out/'run_identity.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError('Recovery output identity collision')
    n72.atomic_json(identity,marker)
    n72.atomic_json(dict(metadata=backend,precision=precision),out/'acceleration.json')
    n72.atomic_json(parent['manifest'],out/'split_manifest.json')
    return out


def propose_parent(task):
    """Spawn-safe CPU chemistry worker. No labels, GPU models or DataFrames passed."""
    source,target,search_cfg,recovery_cfg,allow_bridge = task
    started = time.perf_counter()
    values,diag = ws.edits(source,target,search_cfg)
    output = [(s,op,'direct') for s,op in values]
    bridge_count = 0; censored = bool(diag.get('censored'))
    if allow_bridge:
        mol = Chem.MolFromSmiles(source)
        if mol is not None:
            mass = rdMolDescriptors.CalcExactMolWt(mol)
            deltas = sorted(set(ws.transformation_deltas(search_cfg)+[-d for d in ws.transformation_deltas(search_cfg)]))
            tolerance = target*search_cfg['candidate_ppm']*1e-6
            paths = [d for d in deltas if mass+d>0 and abs(mass+d-target)>tolerance
                     and any(abs(target-mass-d-d2)<=tolerance for d2 in deltas)]
            mids = []; seen = set()
            for delta in paths[:recovery_cfg['bridge_mass_paths']]:
                if time.perf_counter()-started>=recovery_cfg['parent_seconds']:
                    censored=True; break
                intermediate,_ = ws.edits(source,mass+delta,search_cfg)
                for smi,op in intermediate[:recovery_cfg['bridge_per_mass']]:
                    key = smiles_to_inchikey14(smi)
                    if key and key not in seen:
                        seen.add(key);mids.append((smi,op))
            for mid,op1 in mids[:recovery_cfg['bridge_intermediates']]:
                if time.perf_counter()-started>=recovery_cfg['parent_seconds']:
                    censored=True; break
                finals,extra = ws.edits(mid,target,search_cfg)
                censored |= bool(extra.get('censored'))
                for smi,op2 in finals:
                    output.append((smi,op1+' -> '+op2,'bridge')); bridge_count+=1
    return output,dict(seconds=time.perf_counter()-started, direct=len(values),
                       bridge_proposals=bridge_count,censored=censored)


class RecoveryEngine:
    def __init__(self, scorer, index, pool, store, model_cfg, cfg):
        self.scorer,self.index,self.pool,self.store = scorer,index,pool,store
        self.model_cfg,self.cfg = model_cfg,cfg
        self.workers = None
        if cfg['proposal_workers']>1:
            self.workers=ProcessPoolExecutor(max_workers=min(cfg['proposal_workers'],os.cpu_count() or 1),
                         mp_context=multiprocessing.get_context('spawn'))

    def close(self):
        if self.workers is not None:
            self.workers.shutdown(wait=True); self.workers=None

    def fallback(self, mass, excluded):
        mass = mass if np.isfinite(mass) else float(np.median(self.pool.mass))
        ids = self.pool.nearest(mass,self.cfg['fallback_scan'])
        result = [dict(key=self.pool.keys[int(i)],smiles=self.pool.smiles[int(i)]) for i in ids
                  if self.store.valid[int(i)] and self.pool.keys[int(i)] not in excluded]
        if len(result)<self.cfg['slots']:
            raise ValueError('Not enough valid fallback identities')
        return result[:self.cfg['slots']]

    def unary(self,key,rows,library,excluded):
        cfg=self.cfg;mass=ws.neutral(rows);tokens=wm.spectrum(rows,self.model_cfg)
        if np.isfinite(mass):
            width=mass*cfg['candidate_ppm']*1e-6
            window=self.index.eligible(mass-width,mass+width,excluded)
            queries=self.scorer.screen_queries(key,tokens)
            ids=self.index.rank(window,queries,cfg['screen_per_view'],union=True)
            wide_ids=self.index.eligible(mass-cfg['wide_mass_da'],mass+cfg['wide_mass_da'],excluded)
            wide=self.index.rank(wide_ids,queries,cfg['wide_seeds'])
        else:
            window,ids,wide=[],[],[]
        library_scores=layer_a.fuse_max([library.match(r.ms2_mzs,r.ms2_normalized_intensities,
                       r.ionization_mode,r.adduct,r.precursor_mz,same_adduct=True) for r in rows])
        allowed=set(map(int,window))
        library_ids=[self.pool.at[k] for k in layer_a.rank_keys(library_scores,cfg['library_candidates'])
                     if k in self.pool.at and self.pool.at[k] in allowed]
        screened=list(ids);ids=list(dict.fromkeys(ids+library_ids))
        scores=self.scorer.score(key,tokens,[self.store[i] for i in ids]) if ids else np.empty((0,len(self.scorer.models)))
        states=[dict(key=self.pool.keys[i],smiles=self.pool.smiles[i],scores=scores[j].tolist(),
                     library_score=float(library_scores.get(self.pool.keys[i],0.)),generated=False,
                     parents=[],route='database',sources=['database']) for j,i in enumerate(ids)]
        wide=[dict(key=self.pool.keys[i],smiles=self.pool.smiles[i]) for i in wide]
        return dict(states=states,tail=self.fallback(mass,excluded),wide=wide,
                    mass=float(mass) if np.isfinite(mass) else None,
                    library_reference_present=key in library.best_smiles,
                    window_count=len(window),window_keys=[self.pool.keys[int(i)] for i in window],
                    screened_keys=[self.pool.keys[i] for i in screened],
                    library_top=float(max(library_scores.values(),default=0.)))

    def seed_rows(self, node):
        library=sorted([r for r in node['states'] if r['library_score']>=self.cfg['seed_library_threshold']],
                       key=lambda r:(-r['library_score'],r['key']))[:self.cfg['seed_library_count']]
        ranked=sorted(node['states'],key=lambda r:(-float(np.mean(r['scores'])),r['key']))
        unique={r['key']:r for r in library+ranked}
        return list(unique.values())[:self.cfg['own_seeds']]

    def generate(self,key,rows,node,nodes,edges):
        cfg=self.cfg
        if node['mass'] is None:
            return dict(rows=[],stats=dict(invalid_mass=True,seconds=0.))
        neighbours=[]
        for edge in sorted(edges,key=lambda e:(-e['similarity'],e['a'],e['b'])):
            if key in (edge['a'],edge['b']):
                neighbours.append(edge['b'] if edge['a']==key else edge['a'])
        buckets=dict(own=[(key,r) for r in self.seed_rows(node)],
                     wide=[(key,r) for r in node['wide'][:cfg['wide_seeds']]],neighbor=[])
        # Round robin across neighbours; reserve an explicit proposal quota for each source.
        groups=[[(other,r) for r in self.seed_rows(nodes[other])] for other in neighbours]
        buckets['neighbor']=[pair for group in itertools.zip_longest(*groups) for pair in group if pair is not None][:cfg['neighbor_seeds']]
        search_cfg=dict(self.model_cfg,candidate_ppm=cfg['candidate_ppm'],edit_seconds=cfg['edit_seconds'],
                        edit_attempts=cfg['edit_attempts'],edit_products=cfg['edit_products'],
                        switch_attempts=cfg['switch_attempts'],switch_products=cfg['switch_products'])
        tasks=[];origins=[]
        for bucket,parents in buckets.items():
            for pos,(other,parent) in enumerate(parents):
                tasks.append((parent['smiles'],node['mass'],search_cfg,cfg,pos<cfg['bridge_parents_per_source']))
                origins.append((bucket,other,parent))
        results=list(self.workers.map(propose_parent,tasks)) if self.workers else [propose_parent(t) for t in tasks]
        accepted={name:[] for name in buckets};diagnostics=[]
        for (bucket,other,parent),(proposals,diag) in zip(origins,results):
            diagnostics.append(dict(source=bucket,parent=parent['key'],**diag))
            for smi,op,route in proposals:
                identity=smiles_to_inchikey14(smi)
                if not identity or identity==parent['key']:
                    continue
                accepted[bucket].append(dict(key=identity,smiles=smi,route=route,
                    parents=[dict(query=other,key=parent['key'],operator=op)] if other!=key else []))
        proposed={};counts={}
        for bucket,values in accepted.items():
            # Direct and bridge quotas prevent early direct proposals swallowing all bridges.
            for route in ('direct','bridge'):
                candidates={v['key']:v for v in values if v['route']==route}
                chosen=sorted(candidates)[:cfg['products_per_source_route']]
                counts[bucket+'/'+route]=dict(available=len(candidates),retained=len(chosen))
                for identity in chosen:
                    value=candidates[identity]
                    if identity in proposed:
                        row=proposed[identity]
                        if route=='direct':row['route']='direct'
                        row['parents']+=value['parents'];row['sources'].append(bucket)
                    else:
                        proposed[identity]=dict(value,sources=[bucket])
        base={r['key']:r for r in node['states']}
        fresh=[]
        for identity,row in sorted(proposed.items()):
            if identity in base:
                # Compatibility evidence for a database candidate is retained separately.
                fresh.append(dict(row,scores=base[identity]['scores'],generated=False,existing=True,
                                  library_score=base[identity]['library_score']))
            else:
                graph=wm.graph(row['smiles'])
                if graph is not None and len(graph['atoms'])<=self.model_cfg['max_atoms']:
                    fresh.append(dict(row,generated=True,existing=False,library_score=0.))
        new=[r for r in fresh if not r['existing']]
        if new:
            scores=self.scorer.score(key,wm.spectrum(rows,self.model_cfg),[wm.graph(r['smiles']) for r in new])
            for row,score in zip(new,scores):row['scores']=score.tolist()
        return dict(rows=fresh,stats=dict(proposals=counts,parents=diagnostics,
                    seconds=sum(d['seconds'] for d in diagnostics),generated=len(new)))

    def prepare(self,queries,library,excluded,folder,progress):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        _,edges=ws.query_network(queries,self.model_cfg)
        nodes={};started=time.perf_counter()
        for key in progress(sorted(queries),desc=folder.name+' / database'):
            path=folder/'unary'/f'{key}.json'
            if path.exists():nodes[key]=json.loads(path.read_text())
            else:
                nodes[key]=self.unary(key,queries[key],library,excluded)
                n72.atomic_json(nodes[key],path)
        generated={}
        for key in progress(sorted(queries),desc=folder.name+' / chemistry'):
            path=folder/'generation'/f'{key}.json'
            if path.exists():generated[key]=json.loads(path.read_text())
            else:
                generated[key]=self.generate(key,queries[key],nodes[key],nodes,edges)
                n72.atomic_json(generated[key],path)
        return dict(nodes=nodes,generation=generated,edges=edges,
                    resumed_or_new_seconds=time.perf_counter()-started)


def make_contexts(frame,keys,model_cfg):
    queries=wt.query_groups(frame,keys,model_cfg)
    answers={key:smiles_to_inchikey14(rows[0].normalized_smiles) for key,rows in queries.items()}
    if any(key!=value for key,value in answers.items()):
        raise ValueError('Query labels do not match frozen canonical keys')
    c1={};refs=[];hashes=set()
    groups=rp.molecule_groups(frame,set(keys))
    for key,group in sorted(groups.items()):
        np_rows=group[group.ingest_lib==model_cfg['np_library']]
        if len(np_rows):group=np_rows
        q,ref=probes.split_spectra(group)
        if q is not None:
            c1[key]=list(q.head(model_cfg['spectra_eval']).itertuples(index=False))
            refs.append(ref)
            hashes.update(probes.spectrum_digest(r) for r in q.itertuples(index=False))
    return queries,answers,c1,refs,hashes


def prepare_cohort(engine,frame,keys,parent,out,label,progress):
    model_cfg=parent['meta']['config']
    query,answers,c1,refs,query_hashes=make_contexts(frame,keys,model_cfg)
    cases={}
    print(label,': building reference index; label identities excluded',flush=True)
    library=wt.reference_library(frame,set(keys),[],model_cfg)
    for proxy,excluded in [('C2',set(keys)-parent['external_keys']),('C3',set(keys))]:
        print(label,proxy,':',len(query),'queries',flush=True)
        cases[proxy]=engine.prepare(query,library,excluded,Path(out)/label/proxy,progress)
        cases[proxy]['answers']=answers
    del library;gc.collect()
    print(label,': constructing disjoint-spectrum C1 references',flush=True)
    library=wt.reference_library(frame,set(keys),refs,model_cfg,query_hashes,
                 progress=lambda it:progress(it,desc=label+' / exact duplicate guard'))
    missing=sorted(k for k in c1 if k not in library.best_smiles)
    c1={k:v for k,v in c1.items() if k in library.best_smiles}
    n72.atomic_json(dict(before=len(c1)+len(missing),retained=len(c1),
                        no_reference_after_filter=missing),Path(out)/label/'c1_reference_audit.json')
    if not c1:raise ValueError('No C1 queries retain reference spectra after filtering')
    cases['C1']=engine.prepare(c1,library,set(),Path(out)/label/'C1',progress)
    cases['C1']['answers']={key:answers[key] for key in c1}
    del library;gc.collect()
    for proxy,case in cases.items():
        n72.atomic_json(dict(queries=len(case['answers']),edges=len(case['edges']),
                           seconds=case['resumed_or_new_seconds']),Path(out)/label/proxy/'summary.json')
    return cases


def unique(values):
    return list(dict.fromkeys(values))


def score_column(scores,variant):
    value=np.asarray(scores,dtype=float)
    if value.ndim==1:value=value.reshape(0,2) if not len(value) else value[None,:]
    return value.mean(1) if variant=='ensemble' else value[:,int(variant)]


def policy_states(case,policy,cfg):
    states={}
    for key,node in case['nodes'].items():
        rows=[dict(row,parents=[]) for row in node['states']]
        at={r['key']:r for r in rows}
        if policy['generation']!='off':
            for row in case['generation'][key]['rows']:
                if policy['generation']=='direct' and row['route']=='bridge':continue
                if row['key'] in at:
                    at[row['key']]['parents']+=row['parents']
                else:
                    value=dict(row);rows.append(value);at[row['key']]=value
        raw=score_column([r['scores'] for r in rows],policy['scorer'])
        database=np.array([not r['generated'] for r in rows],bool)
        base=raw[database] if database.any() else raw
        centre=float(base.mean()) if len(base) else 0.
        spread=max(float(base.std()),cfg['score_std_floor']) if len(base) else 1.
        for row,score in zip(rows,raw):row['unary']=float((score-centre)/spread)
        states[key]=rows
    return states


def predict_case(case,policy,cfg,library_only=False):
    from . import library_fusion as lf
    states=policy_states(case,policy,cfg)
    if policy['network_weight']:
        params=dict(policy,anchor_tau=2.,anchor_bonus=0.)
        nonempty={k:rows for k,rows in states.items() if rows}
        edges=[e for e in case['edges'] if e['a'] in nonempty and e['b'] in nonempty]
        values=ws.joint_scores(nonempty,edges,params,cfg)
        values.update({k:np.empty(0) for k,rows in states.items() if not rows})
    else:
        values={k:np.array([r['unary']+policy['generated_offset']*int(r['generated']) for r in rows])
                for k,rows in states.items()}
    predictions={};details=[]
    for key,rows in states.items():
        node=case['nodes'][key]
        ranking=[r['key'] for r,_ in sorted(zip(rows,values[key]),key=lambda pair:(-float(pair[1]),pair[0]['key']))]
        library,library_top=lf.library(node,rows)
        if library_only:ranking=library
        elif policy['fusion']=='production':
            ranking=rp.fuse_order(library,library_top,ranking,cfg)
        eligible=unique(ranking)
        final=unique(eligible+[r['key'] for r in node['tail']])[:cfg['slots']]
        if len(final)!=cfg['slots']:raise ValueError('Recovery failed to fill 25 unique slots')
        predictions[key]=final
        answer=case['answers'][key]
        rank=(final.index(answer)+1) if answer in final else None
        hit=next((r for r in rows if r['key']==answer),None)
        available=set(library) if library_only else {r['key'] for r in rows}
        if policy['fusion']=='production' and not library_only:available.update(library)
        details.append(dict(canonical_key=key,rr=1./rank if rank else 0.,rank=rank,
            top1=rank==1,top25=rank is not None,mass_window_reach=answer in node['window_keys'],
            screened_reach=answer in node['screened_keys'],candidate_reach=answer in available,
            generated_reach=bool(hit and hit['generated']),
            bridge_reach=bool(hit and hit['generated'] and hit['route']=='bridge'),
            answer_only_in_padding=answer not in eligible and rank is not None,
            window_count=node['window_count'],database_candidates=len(node['states']),
            final_padding_slots=max(0,cfg['slots']-len(eligible)),
            library_reference_present=node['library_reference_present'],
            network_degree=sum(key in (e['a'],e['b']) for e in case['edges'])))
    return predictions,pd.DataFrame(details)


def evaluate(cases,policy,cfg,library_only=False):
    metrics={};tables=[];predictions={}
    for proxy,case in cases.items():
        predictions[proxy],table=predict_case(case,policy,cfg,library_only)
        table['proxy']=proxy;tables.append(table)
        metrics[proxy]=dict(n=len(table),mrr=float(table.rr.mean()),top1=float(table.top1.mean()),
             top25=float(table.top25.mean()),candidate_recall=float(table.candidate_reach.mean()),
             generated_recall=float(table.generated_reach.mean()),bridge_recall=float(table.bridge_reach.mean()),
             mass_window_recall=float(table.mass_window_reach.mean()),screen_recall=float(table.screened_reach.mean()),
             padding_answer_hits=int(table.answer_only_in_padding.sum()),edges=len(case['edges']))
    metrics['macro_proxy_mrr']=float(np.mean([metrics[k]['mrr'] for k in ('C1','C2','C3')]))
    return metrics,pd.concat(tables,ignore_index=True),predictions


def calibrate(cases,cfg,out,progress):
    if set(cases)!= {'C1','C2','C3'} or any(len(c['answers'])<cfg['min_policy_queries'] for c in cases.values()):
        raise ValueError('Calibration requires adequate C1, C2 and deletion-C3 populations')
    policies=[]
    for scorer,fusion in itertools.product(cfg['scorer_variants'],cfg['fusion_variants']):
        base=dict(scorer=scorer,fusion=fusion,generation='off',network_weight=0.,generated_offset=0.)
        policies.append(base)
        for generation,weight,offset in itertools.product(cfg['generation_variants'],cfg['network_weight_grid'],cfg['generated_offset_grid']):
            policies.append(dict(base,generation=generation,network_weight=weight,generated_offset=offset))
    records=[];baseline={}
    for policy in progress(policies,desc='Calibration policies (no NP labels)'):
        metrics,table,_=evaluate(cases,policy,cfg)
        token=(policy['scorer'],policy['fusion'])
        if policy['generation']=='off':baseline[token]=metrics
        ref=baseline[token]
        safe=all(metrics[k]['mrr']>=ref[k]['mrr']-cfg['max_generation_regret'] for k in ('C1','C2'))
        enough=(policy['generation']=='off' or int(table.loc[table.proxy=='C3','top25'].sum())>=cfg['min_generated_calibration_hits'])
        records.append(dict(policy=policy,metrics=metrics,eligible=bool(safe and enough)))
    eligible=[r for r in records if r['eligible']]
    eligible.sort(key=lambda r:(-r['metrics']['macro_proxy_mrr'],
        r['policy']['generation']!='off',r['policy']['generation']=='bridge',
        r['policy']['network_weight'],cfg['scorer_variants'].index(r['policy']['scorer'])))
    chosen=eligible[0]
    result=dict(selected=chosen,grid=records,
                criterion='Equal proxy mean on calibration; C1/C2 regret guard; generation-off is selectable.',
                scope='Policy selection only. Not a hidden-class mixture or predicted leaderboard score.')
    n72.atomic_json(result,Path(out)/'selected_policy.json')
    return chosen['policy'],result


def legacy_audit(parent,frame,keys,cfg,out,label,progress):
    """Replay recorded v1 scores and apply only mass filtering/normalization, no new candidates."""
    query,answers,c1,refs,hashes=make_contexts(frame,keys,parent['meta']['config'])
    output=[];summaries={}
    for proxy in ('C1','C2','C3'):
        path=parent['parent']/label/f'{proxy}_prepared.json'
        if not path.is_file():
            summaries[proxy]=dict(status='missing parent prepared file; paired replay unavailable')
            continue
        case=json.loads(path.read_text());rows_for=c1 if proxy=='C1' else query
        if parent['meta']['policy']['network_weight']!=0.:
            raise ValueError('Recorded v1 replay currently requires its selected zero-network policy')
        policy=parent['meta']['policy']
        for key in progress(sorted(case['answers']),desc='Replay '+label+'/'+proxy):
            rows=case['states'][key];mass=ws.neutral(rows_for[key])
            answer=smiles_to_inchikey14(case['answers'][key])
            def ranked(values,recentre=False):
                centre=0.;spread=1.
                if recentre:
                    base=[r['raw_score'] for r in values if not r['generated']]
                    centre=float(np.mean(base)) if base else 0.
                    spread=max(float(np.std(base)),cfg['score_std_floor']) if base else 1.
                def score(row):
                    unary=(row['raw_score']-centre)/spread if recentre else row['unary']
                    return unary+policy['generated_offset']*int(row['generated'])+policy['anchor_bonus']*int(row['library_score']>=policy['anchor_tau'])
                return [r['key'] for r in sorted(values,key=lambda r:(-score(r),r['key']))]
            before=unique(ranked(rows))[:cfg['slots']]
            compatible=[]
            if np.isfinite(mass):
                for row in rows:
                    mol=Chem.MolFromSmiles(row['smiles'])
                    if mol is not None and abs(rdMolDescriptors.CalcExactMolWt(mol)-mass)<=mass*cfg['candidate_ppm']*1e-6:
                        compatible.append(row)
            # Preserve v1's remaining candidates as tail padding only for this paired replay.
            after=unique(ranked(compatible,True)+before+ranked(rows))[:cfg['slots']]
            rr=lambda values:1./(values.index(answer)+1) if answer in values else 0.
            output.append(dict(proxy=proxy,canonical_key=key,old_rr=rr(before),filtered_rr=rr(after),
                old_candidates=len(rows),compatible=len(compatible),
                old_top1_off_mass=bool(before and before[0] not in {r['key'] for r in compatible}),
                padding_expansion=len([r for r in rows if not r['generated']])>parent['meta']['config']['rerank_candidates']+parent['meta']['config']['library_candidates']))
        del case
    table=pd.DataFrame(output)
    if len(table):
        for proxy,part in table.groupby('proxy',sort=True):
            summaries[proxy]=dict(n=len(part),v1_replayed_mrr=float(part.old_rr.mean()),
               filter_only_mrr=float(part.filtered_rr.mean()),
               paired=n72.interval(part.filtered_rr,part.old_rr,cfg['seed'],cfg['bootstrap_draws']),
               padding_expansions=int(part.padding_expansion.sum()),off_mass_winners=int(part.old_top1_off_mass.sum()))
        n72.save_frame(table,Path(out)/f'{label}_legacy_padding_audit.parquet')
    n72.atomic_json(summaries,Path(out)/f'{label}_legacy_padding_audit.json')
    return summaries


def report(cases,selected,cfg,out,legacy):
    arms={'selected':selected,'database_control':dict(selected,generation='off',network_weight=0.,generated_offset=0.),
          'no_network':dict(selected,network_weight=0.),
          'forced_direct':dict(selected,generation='direct',network_weight=0.),
          'forced_bridge':dict(selected,generation='bridge',network_weight=0.)}
    for scorer in cfg['scorer_variants']:
        arms['database_scorer_'+scorer]=dict(selected,scorer=scorer,generation='off',network_weight=0.,generated_offset=0.)
    metrics={};tables={};prediction_tables={}
    for name,policy in arms.items():
        metrics[name],tables[name],prediction_tables[name]=evaluate(cases,policy,cfg)
    metrics['library_only'],tables['library_only'],prediction_tables['library_only']=evaluate(cases,arms['database_control'],cfg,True)
    paired={}
    for name,table in tables.items():
        if name=='selected':continue
        merged=tables['selected'].merge(table[['proxy','canonical_key','rr']],on=['proxy','canonical_key'],suffixes=('','_control'))
        paired[name]={proxy:n72.interval(part.rr,part.rr_control,cfg['seed'],cfg['bootstrap_draws'])
                      for proxy,part in merged.groupby('proxy',sort=True)}
    reach=metrics['forced_bridge'];scenarios={}
    for name,shares in cfg['scenario_shares'].items():
        scenarios[name]=dict(proxy_arithmetic=sum(shares[k]*metrics['selected'][k]['mrr'] for k in shares),
            proposal_oracle=sum(shares[k]*reach[k]['candidate_recall'] for k in shares),
            C3_needed_for_07=(cfg['target_mrr']-shares['C1']*metrics['selected']['C1']['mrr']-shares['C2']*metrics['selected']['C2']['mrr'])/shares['C3'],
            caveat='Unverified class shares; artificial deletion; NOT a leaderboard forecast.')
    gain=metrics['selected']['macro_proxy_mrr']-metrics['database_control']['macro_proxy_mrr']
    verdict='REVIEW_RECOVERY' if gain>0 else 'KEEP_DATABASE_CONTROL_AND_DIAGNOSE'
    result=dict(verdict=verdict,selected_policy=selected,arms=metrics,paired=paired,
        legacy_padding_audit=legacy,scenario_arithmetic=scenarios,
        scope='Existing NP report was already inspected; this is iterative development, not a fresh holdout.',
        target=cfg['target_mrr'],hidden_score=None,trained=False,
        deployment='Evaluation only. Existing exp_047 v1 is not compatible with this recovery engine/policy.')
    for name,table in tables.items():n72.save_frame(table,Path(out)/f'np_{name}.parquet')
    n72.atomic_json(prediction_tables,Path(out)/'np_prediction_keys.json')
    n72.atomic_json(result,Path(out)/'recovery_metrics.json')
    return result


def finish(metrics,cfg,parent,out,paths,stamp,started,hardware,scorer):
    elapsed=time.time()-started
    report=dict(author='J',notebook='exp_046_wildcard-molecular-sudoku_v2.ipynb',
                source=stamp,parent_run=str(parent['parent']),parent_digest=parent['parent_digest'],
                elapsed_session_minutes=elapsed/60,hardware=hardware,config=cfg,
                scoring_batch=scorer.batch,oom_reductions=scorer.oom_reductions,metrics=metrics,
                eligibility='Existing competition data, registered COCONUT, own exp_046 weights; optional cuDF Apache-2.0.',
                scope='No training. Parent unchanged. NP results are iterative development. No hidden score.')
    destination=Path(paths.DRIVE_ROOT)/'executed_experiments'/cfg['exp_id']/('v2_'+Path(out).name)
    destination.mkdir(parents=True,exist_ok=True)
    text='# exp_046 v2 recovery\n\n'+json.dumps(ev.json_safe(report),indent=2)
    (Path(out)/'results.md').write_text(text,encoding='utf-8')
    (destination/'results.md').write_text(text,encoding='utf-8')
    def notebook_copy():
        from google.colab import _message
        reply=_message.blocking_request('get_ipynb',timeout_sec=cfg['archive_timeout_s'])
        notebook=reply.get('ipynb') if isinstance(reply,dict) else None
        if not isinstance(notebook,dict):return 'Colab did not return notebook JSON; download the executed notebook manually.'
        target=destination/'exp_046_wildcard-molecular-sudoku_v2_executed.ipynb'
        target.write_text(json.dumps(notebook),encoding='utf-8')
        return str(target)
    executor=ThreadPoolExecutor(max_workers=1)
    try:
        archive=executor.submit(notebook_copy).result(timeout=cfg['archive_timeout_s'])
    except Exception as exc:
        archive=f'Manual executed-notebook download required: {type(exc).__name__}: {exc}'
    finally:executor.shutdown(wait=False)
    print('Verdict:',metrics['verdict'])
    print('Selected per-proxy MRR:',{k:metrics['arms']['selected'][k]['mrr'] for k in ('C1','C2','C3')})
    print('Results:',destination,'session minutes:',round(elapsed/60,1))
    print('Notebook archive:',archive)
    print('Keep the executed notebook with outputs. Review before any updated exp_047 deployment.')
    return report
