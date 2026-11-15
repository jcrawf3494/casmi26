"""Full-cohort offline inference and enforced model/fusion participation records."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import shutil
import zipfile
import numpy as np
import pandas as pd
from . import sprint_io as io, sprint_data as sd, sprint_train as old
from . import post079_data as data
from .post079_selection import baseline_scores


def unpack(root,work,marker):
    """Accept Kaggle folder or ZIP payloads without silently selecting multiple versions."""
    root=Path(root);work=Path(work)
    direct=list(root.rglob(marker))
    if len(direct)>1:raise ValueError(f'Multiple {marker} files attached; choose one version')
    archives=list(root.rglob('*.zip'))
    if len(direct)==1 and not archives:return direct[0].parent
    target=work/('unpacked_'+marker.replace('.','_'));target.mkdir(parents=True,exist_ok=True)
    for p in root.rglob('*'):
        if p.is_file() and p.suffix!='.zip':
            destination=target/p.relative_to(root);destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,destination)
    for p in archives:
        destination=target/p.relative_to(root).with_suffix('');destination.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(p) as archive:
            for name in archive.namelist():
                if not (destination/name).resolve().is_relative_to(destination.resolve()):raise ValueError('Unsafe archive member')
            archive.extractall(destination)
    direct=list(target.rglob(marker))
    if len(direct)!=1:raise ValueError(f'Need exactly one {marker}; found {direct}')
    return direct[0].parent


def existing_model(folder,name,view,queries,slates,device,out):
    import torch
    model,cfg=old.load_model(folder,device=device,production=True);model.eval();parts=[];started=time.monotonic()
    from tqdm.auto import tqdm
    groups={k:g for k,g in slates.groupby('molecule_id',sort=True)}
    for q in tqdm(queries.itertuples(),total=len(queries),desc=f'{name} full-cohort',miniters=5):
        sr=view.groups[q.molecule_id];zs=[];g=groups[q.molecule_id]
        with torch.inference_mode():
            for offset in range(0,len(sr),cfg['spectrum_batch']):
                x,m=view.spectra(sr[offset:offset+cfg['spectrum_batch']])
                z,_=model.spectrum(torch.as_tensor(x,device=device),torch.as_tensor(m,device=device));zs.append(z)
            z=torch.cat(zs).mean(0,keepdim=True);values=[]
            for start in range(0,len(g),cfg['candidate_batch']):
                sub=g.iloc[start:start+cfg['candidate_batch']]
                fp=np.stack([np.unpackbits(sd.chemistry(s)[-1]).astype(np.float32) for s in sub.smiles])
                values.extend(model.scores(z,torch.as_tensor(fp[None],device=device))[0].cpu().tolist())
        parts.append(g[['molecule_id','candidate_key','smiles']].assign(score=values))
    table=pd.concat(parts,ignore_index=True);data.audit_table(table,queries,name)
    if len(table)!=len(slates) or set(table.molecule_id)!=set(queries.molecule_id):raise RuntimeError(f'{name}: incomplete scoring')
    io.write_frame(Path(out)/(name+'_scores.parquet'),table)
    return name,table,dict(model=name,complete=True,molecules=len(queries),candidate_rows=len(table),seconds=time.monotonic()-started,device=str(device))


def run(cfg,paths,out):
    from . import sprint_baseline as baseline, sprint_fusion as fusion
    from .sprint_pipeline import QueryCache
    from .post079_workflow import shortlist
    from . import post079_train as training
    from .submission import validate
    from .metric import dedupe_candidates
    import torch
    started=time.monotonic();input_root=Path(paths.WORK).parent/'input'
    roots=[p for p in input_root.rglob(cfg['package_dataset']) if p.is_dir()]
    if len(roots)!=1:raise ValueError(f'Attach exactly one {cfg["package_dataset"]}')
    package=unpack(roots[0],out,'post079_package.json');manifest=io.read_json(package/'post079_package.json')
    if manifest.get('complete') is not True:raise ValueError('Incomplete selected package')
    selection=io.read_json(package/'selection.json')
    manifests=list(input_root.rglob('resolved_assets.json'))
    if len(manifests)!=1:raise ValueError('Attach completed 072 source package with one resolved_assets.json')
    if cfg.get('predicted_lb') is None:raise ValueError('Record a pre-submission predicted_lb')
    bc=dict(cfg,asset_manifest=str(manifests[0]),baseline_mode='reproduce',force_full_visible=True)
    baseline_record=baseline.run(bc,Path(out)/'baseline',input_root,paths.WORK)
    if baseline_record.get('verdict') not in ('READY_FOR_SCORING','VISIBLE_SMOKE_ONLY'):
        raise RuntimeError('Full baseline inference did not complete; refusing setup-only predictions')
    base=pd.read_csv(Path(paths.WORK)/'submission.csv',dtype=str)
    shutil.copy2(Path(paths.WORK)/'submission.csv',Path(out)/'baseline_current.csv')
    comp=baseline.resolve_competition(input_root);test=pd.read_parquet(comp/'test.parquet')
    test.molecule_id=test.molecule_id.astype(str);expected=set(test.molecule_id)
    if set(base.molecule_id)!=expected:raise ValueError('Baseline molecule coverage differs')
    if not base.smiles.str.split(';').map(len).eq(25).all():raise ValueError('Baseline has incomplete lists')
    runtime=[];fallbacks=[]
    if selection['selected_model']=='baseline':final=base.copy()
    else:
        retrieval=package/'retriever';pool=sd.Pool(retrieval/'pool')
        source_selection=io.read_json(retrieval/'selection.json');names=source_selection['selected_models']
        if len(names)!=4 or set(names)!=set(cfg['expected_models']):raise ValueError('Expected original four production models for shortlist parity')
        first=io.read_json(retrieval/names[0]/'config.json');view=QueryCache(test,first)
        if set(view.groups)!=expected:raise ValueError('Some molecules have no accepted neural spectra')
        qs=[]
        for mid,ids in view.groups.items():
            values=pd.to_numeric(view.spec.loc[ids,'neutral_mass'],errors='coerce').dropna()
            qs.append(dict(molecule_id=mid,neutral_mass=float(values.median()) if len(values) else np.nan))
        q=pd.DataFrame(qs);slates=data.candidate_union(q,pool,base,cfg)
        devices=[f'cuda:{i}' for i in cfg['gpu_devices'] if i<torch.cuda.device_count()]
        if not devices:raise RuntimeError('GPU inference required')
        # One worker per T4, sequential models inside each device group.
        def worker(index):
            return [existing_model(retrieval/name,name,view,q,slates,devices[index],out) for i,name in enumerate(names) if i%len(devices)==index]
        with ThreadPoolExecutor(max_workers=len(devices)) as executor:
            scored=[item for group in executor.map(worker,range(len(devices))) for item in group]
        features=slates.copy();features['baseline_rr']=np.where(features.baseline_rank.gt(0),1/(3+features.baseline_rank),0.)
        for name,table,record in scored:
            features=features.merge(table[['molecule_id','candidate_key','score']].rename(columns={'score':name}),on=['molecule_id','candidate_key'],validate='one_to_one')
            runtime.append(record)
        settings=io.read_json(package/'inference.json')['model_cfg']
        slate=shortlist(features,settings['rerank_candidates'])
        model,model_cfg=training.load(package/'model',asset=package/'pretrained' if (package/'pretrained').exists() else None,production=True,device=devices[0])
        before=time.monotonic();scores=training.predict(model,view,slate,q,model_cfg)
        runtime.append(dict(model=selection['selected_model'],complete=True,molecules=len(q),candidate_rows=len(scores),seconds=time.monotonic()-before,device=devices[0]))
        io.write_frame(Path(out)/'challenger_scores.parquet',scores)
        final_scores=fusion.blend({'baseline':baseline_scores(base),'challenger':scores},
            {'baseline':1-selection['challenger_weight'],'challenger':selection['challenger_weight']})
        # A thin or missing fused list for one molecule must not cost the whole scored rerun:
        # keep that molecule's already-verified baseline 25 and record the fallback.
        baseline_lists=base.set_index('molecule_id').smiles
        groups={mid:g for mid,g in final_scores.groupby('molecule_id',sort=True)}
        rows=[]
        for mid in sorted(expected):
            g=groups.get(mid)
            items=dedupe_candidates(g.sort_values(['score','candidate_key'],ascending=[False,True]).smiles.tolist()) if g is not None else []
            if len(items)!=25:
                fallbacks.append(dict(molecule_id=mid,fused_slots=len(items),
                    reason='NO_FUSED_SCORES' if g is None else 'FUSED_LIST_SHORT'))
                items=str(baseline_lists[mid]).split(';')
            rows.append(dict(molecule_id=mid,smiles=';'.join(items)))
        final=pd.DataFrame(rows,columns=['molecule_id','smiles'])
        if set(final.molecule_id)!=expected:raise RuntimeError('Fusion omitted molecules')
        if fallbacks:
            name=f"{cfg.get('exp_id','exp097')}_baseline_fallbacks.parquet"   # rules.md §1c
            io.write_frame(Path(out)/name,pd.DataFrame(fallbacks))
            print(len(fallbacks),'molecules kept their baseline list; see',name,flush=True)
    if not final.smiles.str.split(';').map(len).eq(25).all():raise RuntimeError('Final ranking must contain 25 distinct valid metric identities')
    final.to_csv(Path(out)/'submission.pending.csv',index=False);validate(str(Path(out)/'submission.pending.csv'),expected)
    final.set_index('molecule_id').sort_index().to_csv(Path(paths.WORK)/'submission.csv')
    a=base.set_index('molecule_id').smiles;b=final.set_index('molecule_id').smiles.reindex(a.index)
    changes=pd.DataFrame(dict(molecule_id=a.index,list_changed=(a!=b).to_numpy(),
        leader_changed=(a.str.split(';').str[0]!=b.str.split(';').str[0]).to_numpy(),
        ranks_2_25_changed=(a.str.split(';').str[1:].map(tuple)!=b.str.split(';').str[1:].map(tuple)).to_numpy()))
    io.write_frame(Path(out)/'ranking_changes.parquet',changes);io.write_frame(Path(out)/'model_execution.parquet',pd.DataFrame(runtime))
    result=dict(verdict='FULL_INFERENCE_COMPLETE',molecules=len(expected),models=runtime,
        fusion=dict(selected=selection['selected_model'],weight=selection['challenger_weight']),
        changed_lists=int(changes.list_changed.sum()),changed_leaders=int(changes.leader_changed.sum()),
        changed_tail_lists=int(changes.ranks_2_25_changed.sum()),seconds=time.monotonic()-started,
        baseline_fallbacks=len(fallbacks),fallback_reasons=pd.DataFrame(fallbacks).reason.value_counts().to_dict() if fallbacks else {},
        hidden_rerun=bool(baseline_record.get('hidden_rerun',False)))
    if result['seconds']>cfg['maximum_seconds']:raise RuntimeError('Runtime budget exceeded; do not submit this package')
    io.write_json(Path(out)/'submission_manifest.json',result)
    return result
