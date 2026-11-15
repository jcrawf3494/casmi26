"""Instrumented visible-data baseline execution; original source remains unchanged.

Author: J. Original models, inference and physical rules are credited in the bundled
Gold Apex reference. Diagnostic adaptations are recorded separately from 0.481 scoring.
"""
from pathlib import Path
import ast
import gc
import json
import os
import shutil
import sys
import time
import zipfile
import numpy as np
import pandas as pd
from . import sprint_io as io
from . import baseline_diagnostics as bd
from .metric import smiles_to_inchikey14

REFERENCE=Path(__file__).parent/'resources'/'gold_apex_supplied.ipynb'
REVISION=2


class PackedSmiles:
    """The upstream PubChem store uses a byte buffer plus row offsets, not strings."""
    def __init__(self,buffer,offsets):
        self.buffer=buffer;self.offsets=offsets
        if len(offsets)<1 or int(offsets[0])!=0 or int(offsets[-1])>len(buffer):
            raise ValueError('Invalid packed SMILES offsets')

    def __len__(self):return len(self.offsets)-1

    def __getitem__(self,index):
        lo,hi=int(self.offsets[index]),int(self.offsets[index+1])
        return bytes(self.buffer[lo:hi]).decode('ascii')


def source_store(folder,prefix):
    folder=Path(folder)
    mass=np.load(folder/f'{prefix}_mass.npy',mmap_mode='r')
    smiles=np.load(folder/f'{prefix}_smiles.npy',mmap_mode='r')
    offsets=folder/f'{prefix}_off.npy'
    if offsets.exists():smiles=PackedSmiles(smiles,np.load(offsets,mmap_mode='r'))
    if len(mass)!=len(smiles):raise ValueError('Source mass/SMILES alignment differs')
    return mass,smiles


def cells():
    return json.loads(REFERENCE.read_text(encoding='utf-8'))['cells']


def execute(index,namespace):
    source=''.join(cells()[index]['source'])
    exec(compile(source,f'attributed_outer_{index}','exec'),namespace)


def cohort(train,out,cfg):
    """Select identities before loading their spectra; labels never enter query features."""
    if cfg.get('prebuilt_input'):
        from .post079_data import prebuilt_cohort
        return prebuilt_cohort(train,out,cfg)
    import pyarrow.parquet as pq
    from tqdm.auto import tqdm
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'cohort.json').exists():
        if io.read_json(out/'cohort.json')['config']!=cfg:raise ValueError('Cohort settings changed; choose a fresh run')
        return out/'input'
    meta=pd.read_parquet(train,columns=['inchikey14','normalized_smiles','ingest_lib'])
    meta['_np']=meta.ingest_lib.astype(str).str.contains('enveda',case=False,regex=False)
    meta=meta.sort_values('_np',ascending=False,kind='stable').drop_duplicates('inchikey14')
    rng=np.random.default_rng(cfg['seed']);meta=meta.iloc[rng.permutation(len(meta))]
    np_rows=meta[meta.ingest_lib.astype(str).str.contains('enveda',case=False,regex=False)]
    order=pd.concat([np_rows.head(cfg['molecules']//2),meta]).drop_duplicates('inchikey14')
    selected={};labels=[];seen=set()
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    for r in order.itertuples():
        key=smiles_to_inchikey14(r.normalized_smiles)
        if not key or key in seen:continue
        seen.add(key);mid=f'audit_{len(labels):05d}';selected[str(r.inchikey14)]=mid
        labels.append(dict(molecule_id=mid,answer_key=key,answer_smiles=r.normalized_smiles,
            exact_mass=ExactMolWt(Chem.MolFromSmiles(r.normalized_smiles)),source=str(r.ingest_lib),
            novelty_proxy='UNASSIGNED',exposure=bd.EXPOSURE))
        if len(labels)==cfg['molecules']:break
    if len(labels)!=cfg['molecules'] or len(labels)<4:raise ValueError('Insufficient valid cohort molecules')
    del meta,order,np_rows;gc.collect()
    columns=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode',
             'instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
    available=pq.ParquetFile(train).schema_arrow.names
    cols=['inchikey14']+[c for c in columns if c in available];parts=[];offset=0
    for batch in tqdm(pq.ParquetFile(train).iter_batches(batch_size=cfg['batch_rows'],columns=cols),desc='Select complete cohort spectra',miniters=5,maxinterval=20):
        frame=batch.to_pandas();keep=frame.inchikey14.astype(str).isin(selected)
        sub=frame.loc[keep].copy();sub['molecule_id']=sub.inchikey14.astype(str).map(selected)
        sub['spectrum_id']=[f'audit_s_{offset+int(i)}' for i in frame.index[keep]]
        parts.append(sub.drop(columns='inchikey14'));offset+=len(frame)
    queries=pd.concat(parts,ignore_index=True)
    if set(queries.molecule_id)!=set(r['molecule_id'] for r in labels):raise ValueError('Some selected molecules lack spectra')
    roles=np.array(['calibration']*(len(labels)//2)+['report']*(len(labels)-len(labels)//2));rng.shuffle(roles)
    labels=pd.DataFrame(labels);labels['role']=roles
    target=out/'input';target.mkdir(exist_ok=True)
    io.write_frame(target/'test.parquet',queries)
    pd.DataFrame(dict(molecule_id=labels.molecule_id,smiles='CCO')).to_csv(target/'sample_submission.csv',index=False)
    link=target/'train.parquet'
    if not link.exists():link.symlink_to(Path(train).resolve())
    io.write_frame(out/'queries.parquet',queries);io.write_frame(out/'labels.parquet',labels)
    io.write_json(out/'cohort.json',dict(config=cfg,molecules=len(labels),spectra=len(queries),exposure=bd.EXPOSURE))
    print('Cohort prepared:',len(labels),'molecules;',len(queries),'spectra; no spectrum cap.',flush=True)
    return target


def candidate_rows(mid,smiles,stage,source,scores=None):
    result=[];seen=set()
    for rank,s in enumerate(smiles,1):
        key=smiles_to_inchikey14(str(s))
        if not key or key in seen:continue
        seen.add(key)
        score=float(scores[rank-1]) if scores is not None and rank<=len(scores) and np.isfinite(scores[rank-1]) else None
        result.append(dict(molecule_id=str(mid),stage=stage,source=source,rank=rank,
                           candidate_key=key,smiles=str(s),score=score))
    return result


def snapshot_csv(path,out,stage,source):
    path=Path(path)
    if not path.exists():return
    frame=pd.read_csv(path,dtype=str,keep_default_na=False);rows=[]
    for r in frame.itertuples():rows.extend(candidate_rows(r.molecule_id,str(r.smiles).split(';'),stage,source))
    io.write_frame(Path(out)/'trace'/f'{source}_{stage}.parquet',pd.DataFrame(rows,columns=
        ['molecule_id','stage','source','rank','candidate_key','smiles','score']))


def observe(scope,index,out):
    """Called inside the upstream engine process; observes but does not edit predictions."""
    out=Path(out)
    maps=[('ENG','engine2','smiles'),('PC','pubchem','pc'),('BASE','main','tuple')]
    for name,source,field in maps:
        if (name,index) not in {('ENG',32),('PC',34),('BASE',39)}:continue
        rows=[]
        for mid,value in scope.get(name,{}).items():
            smis=value[0] if field=='tuple' else value.get(field,[])
            rows.extend(candidate_rows(mid,smis,'shortlist',source))
        io.write_frame(out/'trace'/f'{source}_shortlist.parquet',pd.DataFrame(rows,columns=
            ['molecule_id','stage','source','rank','candidate_key','smiles','score']))
    if index==37:
        original=scope['V'].run;count=[0]
        scope['_audit_original_run']=original
        mids=list(scope['pd'].read_parquet(Path(scope['COMP'])/'test.parquet').groupby('molecule_id',sort=False).groups)
        def logged(spectra,target):
            # The public main-engine loop follows te.groupby(sort=False) exactly.
            mid=scope.get('mid',mids[min(count[0],len(mids)-1)]);count[0]+=1
            value=original(spectra,target)
            rows=candidate_rows(mid,value[0].smiles,'retrieved','main')
            io.write_frame(out/'trace'/f'main_retrieved_{mid}.parquet',pd.DataFrame(rows,columns=
                ['molecule_id','stage','source','rank','candidate_key','smiles','score']))
            return value
        scope['V'].run=logged
        source_windows(scope,out)
    if index==39 and '_audit_original_run' in scope:scope['V'].run=scope.pop('_audit_original_run')
    if index in (43,45,48,49,52,53):snapshot_csv('submission.csv',out,f'core_{index}','baseline')


def source_windows(scope,out):
    """Stream source witnesses to disk; retain only one molecule/source window in RAM."""
    from tqdm.auto import tqdm
    out=Path(out);cfg=io.read_json(out/'audit_config.json')
    labels=pd.read_parquet(out/'labels.parquet');queries=pd.read_parquet(out/'queries.parquet')
    sources={};unavailable=[];pool=scope.get('P')
    if pool is not None and hasattr(pool,'smiles') and hasattr(pool,'mass'):
        sources['main']=(np.asarray(pool.mass),np.asarray(pool.smiles))
    else:
        path=Path(scope.get('POOL_DIR','__missing__'))/'pool_meta.parquet'
        if path.exists():
            meta=pd.read_parquet(path)
            if {'mass','smiles'}<=set(meta):
                meta=meta.sort_values('mass',kind='stable');sources['main']=(meta.mass.to_numpy(),meta.smiles.to_numpy())
            else:unavailable.append('main')
        else:unavailable.append('main')
    pc=Path(scope.get('PC_DIR','__missing__'))
    try:sources['pubchem']=source_store(pc,'pc')
    except (FileNotFoundError,ValueError):unavailable.append('pubchem')
    for prefix in ['delta_pc','growth_pc']:
        try:sources[prefix]=source_store(scope.get('POP','__missing__'),prefix)
        except (FileNotFoundError,ValueError):unavailable.append(prefix)
    lotus=sorted(Path('/kaggle/input').rglob('candidates_lotus.parquet'))
    if lotus:
        frame=pd.read_parquet(lotus[0],columns=['monoisotopic_mass','smiles']).sort_values('monoisotopic_mass',kind='stable')
        sources['lotus']=(frame.monoisotopic_mass.to_numpy(),frame.smiles.to_numpy())
    else:unavailable.append('lotus')
    import pyarrow as pa
    import pyarrow.parquet as pq
    from itertools import islice
    schema=pa.schema([('molecule_id',pa.string()),('source',pa.string()),
        ('source_row',pa.int64()),('candidate_key',pa.string()),('smiles',pa.string()),
        ('mass',pa.float64()),('truth_only',pa.bool_()),('identity_known',pa.bool_())])
    batch_rows=int(cfg.get('source_window_batch_rows',4096))
    if batch_rows<1:raise ValueError('source_window_batch_rows must be positive')
    pending=out/'source_windows.pending.parquet'
    members=[]
    with pq.ParquetWriter(pending,schema) as writer:
        for q in tqdm(labels.itertuples(index=False),total=len(labels),desc='Audit source neighborhoods',miniters=5,maxinterval=20):
            spectra=queries[queries.molecule_id.eq(q.molecule_id)]
            centers=[]
            observed=[bd.neutral_mass(r.precursor_mz,r.adduct) for r in spectra.itertuples()]
            observed=[m for m in observed if np.isfinite(m) and m>0]
            if observed:centers.append(float(np.median(observed)))
            for r in spectra.itertuples():
                for adduct in list(dict.fromkeys([r.adduct]+cfg['alternative_adducts'])):
                    if (adduct.endswith('+') and str(r.ionization_mode)!='positive') or (adduct.endswith('-') and str(r.ionization_mode)!='negative'):continue
                    mass=bd.neutral_mass(r.precursor_mz,adduct)
                    if np.isfinite(mass) and mass>0:centers.append(mass)
            for source,(masses,smiles) in sources.items():
                if len(masses)!=len(smiles):raise ValueError('Source mass/structure alignment differs')
                selected={};present=False;identity_complete=True;resolved={}
                budget=cfg.get('identity_budget_per_source_query',64)
                for center,truth in [(q.exact_mass,True)]+[(m,False) for m in sorted(set(centers))]:
                    tol=center*cfg['capture_ppm']*1e-6
                    lo=np.searchsorted(masses,center-tol,'left');hi=np.searchsorted(masses,center+tol,'right')
                    for i in range(lo,hi):
                        value=smiles[i];text=value.decode('ascii') if isinstance(value,(bytes,np.bytes_)) else str(value);known=False
                        if text==q.answer_smiles:key=q.answer_key;known=True
                        elif text in resolved:key=resolved[text];known=True
                        elif len(resolved)<budget:
                            key=smiles_to_inchikey14(text);resolved[text]=key;known=True
                        else:key=None
                        if known and not key:continue
                        if truth and not known:identity_complete=False
                        if truth and key==q.answer_key:present=True
                        if i not in selected or not truth:
                            selected[i]=dict(molecule_id=q.molecule_id,source=source,source_row=int(i),candidate_key=key,
                                smiles=text,mass=float(masses[i]),truth_only=truth,identity_known=known)
                values=iter(selected.values())
                while True:
                    chunk=list(islice(values,batch_rows))
                    if not chunk:break
                    writer.write_table(pa.Table.from_pylist(chunk,schema=schema))
                members.append(dict(molecule_id=q.molecule_id,source=source,
                    available=identity_complete or present,answer_present=present if identity_complete or present else None))
            members.extend(dict(molecule_id=q.molecule_id,source=s,available=False,answer_present=None) for s in unavailable)
    pending.replace(out/'source_windows.parquet')
    io.write_frame(out/'source_membership.parquet',pd.DataFrame(members))


def run(cfg,out,input_root,work):
    """Kaggle-only labeled diagnostic; never enables a hidden competition submission."""
    from tqdm.auto import tqdm
    from .sprint_baseline import resolve_competition
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):raise RuntimeError('081 is diagnostic only; do not submit it')
    out=Path(out).resolve();work=Path(work).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'evidence.json').exists():return io.read_json(out/'evidence.json')
    if not cfg.get('external_data') or 'public_baseline' not in cfg.get('external_assets',[]):
        raise ValueError('Audit requires the registered public baseline path')
    if (out/'captured.json').exists():
        old=io.read_json(out/'audit_config.json')
        if {k:v for k,v in old.items() if k!='resume_run'}!={k:v for k,v in cfg.items() if k!='resume_run'}:
            raise ValueError('Audit settings differ from captured run')
        started=time.monotonic();ns=io.read_json(out/'captured.json')
        spectrum_scores(out,ns,cfg)
        return finalize(out,work,cfg,started)
    if (work/'work/spec_meta.parquet').exists() or (work/'submission.csv').exists():
        raise RuntimeError('Use a fresh Kaggle session for the instrumented baseline; existing work is preserved')
    manifests=sorted(Path(input_root).rglob('resolved_assets.json'))
    if len(manifests)!=1:raise ValueError('Attach the completed 072 source package')
    io.require_assets(io.read_json(manifests[0]))
    if cfg.get('prebuilt_input'):
        from .post079_data import original_competition
        competition=original_competition(input_root)
    else:
        competition=resolve_competition(input_root)
    diagnostic=cohort(competition/'train.parquet',out,cfg)
    io.write_json(out/'audit_config.json',cfg)
    old_env={k:os.environ.get(k) for k in ['CASMI_AUDIT_OUT','CASMI_AUDIT_INPUT','PYTHONPATH','CASMI_TEST_PATH','CASMI_SAMPLE_PATH']}
    os.environ.update(CASMI_AUDIT_OUT=str(out),CASMI_AUDIT_INPUT=str(diagnostic),
        PYTHONPATH=str(Path(__file__).parent.parent)+os.pathsep+(os.environ.get('PYTHONPATH') or ''),
        CASMI_TEST_PATH=str(diagnostic/'test.parquet'),CASMI_SAMPLE_PATH=str(diagnostic/'sample_submission.csv'))
    ns={'__name__':'__main__'};stages=[];started=time.monotonic()
    # Run only computational cells; plotting and leaderboard commentary are omitted.
    indices=[4,5,11,12,13,14,15,16,17,19,20,22]
    try:
        for index in tqdm(indices,desc='Audit attributed baseline stages',miniters=5,maxinterval=20):
            before=time.monotonic();status='ok'
            try:
                execute(index,ns)
                if index==5:
                    if ns.get('IS_RERUN'):raise RuntimeError('081 is restricted to the visible diagnostic environment')
                    ns.update(COMP=diagnostic,IS_RERUN=True,RUN_PIPELINE=True,SHOW=False,
                        SAMPLE_IDS=pd.read_csv(diagnostic/'sample_submission.csv',dtype=str).molecule_id.tolist())
                if index==12:
                    original=ns['run_stage']
                    def audited_stage(args,log,name,quiet=None):
                        args=list(args)
                        if len(args)>1 and Path(str(args[1])).name=='runner.py':
                            args[1]=str(Path(__file__).with_name('baseline_audit_runner.py'))
                        return original(args,log,name,quiet)
                    ns['run_stage']=audited_stage
                if (work/'submission.csv').exists():
                    snapshot_csv(work/'submission.csv',out,f'outer_{index}','baseline')
                    shutil.copy2(work/'submission.csv',out/f'outer_{index}.csv')
            except Exception:
                status='failed';raise
            finally:
                stages.append(dict(cell=index,seconds=time.monotonic()-before,status=status))
                io.write_json(out/'outer_stages.json',stages)
                for log in work.glob('*.log'):shutil.copy2(log,out/log.name)
        capture(out,work,ns,cfg)
        io.write_json(out/'captured.json',{k:ns[k] for k in ['PUB_BUNDLE','OURS_BUNDLE']})
    except BaseException as exc:
        try:
            archive_failure(out, work, exc)
        except Exception as archive_exc:
            print('Failure archive unavailable:',type(archive_exc).__name__,'; original run files remain in',out,flush=True)
        raise
    finally:
        for key,value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
    # GPU evidence is saved per molecule/model, allowing a restart in the same live session.
    spectrum_scores(out,ns,cfg)
    return finalize(out,work,cfg,started)


def archive_failure(out, work, exc):
    """Retain partial evidence as explicitly incomplete; never a resumable success ZIP."""
    out=Path(out);work=Path(work)
    io.write_json(out/'failure.json',dict(complete=False,error_type=type(exc).__name__,message=str(exc),
        note='Partial diagnostic evidence only. Do not feed to089 as a completed baseline.'))
    package=work/'exp088_failed_evidence.zip'
    extra=['eng_lists.json','submission_pipeline.log','submission.csv','baseline_submission.csv',
           'ice_work/ice_out.json','ice_work/ice_out.json.meta.json',
           'gl_work/gl_out.json','gl_work/gl_out.json.meta.json']
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(out.rglob('*')):
            if p.is_file() and 'input' not in p.relative_to(out).parts:
                archive.write(p,Path('audit')/p.relative_to(out))
        for name in extra:
            if (work/name).is_file():archive.write(work/name,Path('work')/name)
    print('Failure preserved:',package,'; incomplete evidence, not an089 input or restart checkpoint.',flush=True)
    return package


def finalize(out,work,cfg,started):
    per=bd.per_molecule(pd.read_csv(out/'final.csv',dtype=str),pd.read_parquet(out/'labels.parquet'))
    report=dict(schema=bd.SCHEMA,complete=True,verdict='AUDIT_COMPLETE',exposure=bd.EXPOSURE,
        capture_ppm=cfg['capture_ppm'],alternative_adducts=cfg['alternative_adducts'],
        metrics=bd.summary(per),seconds=time.monotonic()-started,public_lb=None,
        adaptations=['labeled train cohort; no hidden-test access','force full processing of selected visible cohort',
                     'adapt preflight 28 path; retain original receipt 50; replace terminal inventory receipt 54','read-only candidate hooks'])
    io.write_json(out/'evidence.json',report)
    if (work/'submission.csv').exists():(work/'submission.csv').replace(work/'audit_predictions.csv')
    package=work/'baseline_audit_evidence.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(out.rglob('*')):
            if p.is_file() and 'input' not in p.relative_to(out).parts:archive.write(p,p.relative_to(out))
    print('Download',package,'and place it at Drive workflow/exp088_baseline_audit_evidence.zip '
          '(rules.md §1c): that exact name is what 089 and 115 read. The already-executed '
          '082–086 used the old workflow/baseline_audit_evidence.zip name for the 081 archive.',flush=True)
    return report


def capture(out,work,ns,cfg):
    if ns['PUB_BUNDLE']==ns['OURS_BUNDLE']:raise ValueError('v80 not found: refusing a duplicated public model')
    resources=Path(__file__).parent/'resources'
    for name in ['ATTRIBUTION.md','PUBLIC_ASSET_REVIEW.md']:
        if (resources/name).exists():shutil.copy2(resources/name,out/name)
    shutil.copy2(REFERENCE,out/'attributed_reference.ipynb')
    manifests=sorted(Path('/kaggle/input').rglob('resolved_assets.json'))
    if len(manifests)==1:shutil.copy2(manifests[0],out/'resolved_assets.json')
    names=['frozen_candidate_evidence.parquet','neural_candidate_features.parquet','neural_public.parquet',
        'neural_ours.parquet','outsider_neural_features.parquet','effective_query_spectra.parquet',
        'submission_baseline0465.csv','execution_receipt.json','spectral_parallax_report.json',
        'merge_report.json','v8_report.json','e004_verification.json','e004_candidate_inputs.json',
        'experiment_verification.json','experiment_audit_factorial.json','rank2_overlay.json']
    for name in names:
        if (work/name).exists():shutil.copy2(work/name,out/name)
    for required in names[:4]:
        if not (out/required).exists():raise ValueError(f'Baseline failed to export {required}')
    expected=set(pd.read_parquet(out/'labels.parquet').molecule_id)
    raw=pd.read_parquet(out/'frozen_candidate_evidence.parquet')
    if set(raw.molecule_id)!=expected or not raw.processed.all():raise ValueError('Partial/placeholder baseline evidence')
    for name in ['neural_public.parquet','neural_ours.parquet']:
        if not pd.read_parquet(out/name).neural_ok.all():raise ValueError(f'Incomplete scorer: {name}')
    shutil.copy2(work/'submission.csv',out/'final.csv')
    if set(pd.read_csv(out/'final.csv',dtype=str).molecule_id)!=expected:raise ValueError('Final cohort differs')
    snapshot_csv(out/'submission_baseline0465.csv',out,'core_final','baseline')
    snapshot_csv(out/'final.csv',out,'final','baseline')
    frames=[pd.read_parquet(p) for p in sorted((out/'trace').glob('*.parquet'))]
    io.write_frame(out/'candidates.parquet',pd.concat(frames,ignore_index=True))
    shutil.copytree(work/'p2s_code',out/'helpers',dirs_exist_ok=True)
    if (work/'frag_rescore.py').exists():shutil.copy2(work/'frag_rescore.py',out/'helpers'/'frag_rescore.py')
    # Record only lookups used by these candidates for faithful outer-layer replay.
    maps=ns['_load_pop_prior'](work,Path('/kaggle/input'))
    keys=set(pd.read_parquet(out/'candidates.parquet').candidate_key)
    io.write_json(out/'priors.json',{name:{k:float(mapping.get(k,0)) for k in keys}
        for name,mapping in zip(['pop','spectral','natural_product'],maps)})
    lotus=sorted(Path('/kaggle/input').rglob('candidates_lotus.parquet'))
    if lotus:shutil.copy2(lotus[0],out/'candidates_lotus.parquet')
    io.write_json(out/'baseline_flags.json',{name:ns.get(name) for name in
        ['PHYSICAL','PROVENANCE','MASS_ON','RR8_ON','POP_W','NP_W','SPEC_W','CUSTOM','V8']})
    io.write_json(out/'runtime_stages.json',dict(stages=ns.get('STAGES',[]),marks=ns.get('STAGE_MARKS',{})))
    summaries=[];previous=None
    for index in [14,15,17,19,20,22]:
        path=out/f'outer_{index}.csv'
        if not path.exists():continue
        current=bd.ranking(pd.read_csv(path,dtype=str))
        summaries.append(dict(cell=index,molecules=len(current),candidate_count=sum(map(len,current.values())),
            leaders_changed=sum(current[k][:1]!=previous.get(k,[])[:1] for k in current) if previous else None,
            tails_changed=sum(current[k][1:]!=previous.get(k,[])[1:] for k in current) if previous else None))
        previous=current
    io.write_frame(out/'decision_audit.parquet',pd.DataFrame(summaries))
    fallbacks=[]
    for log in out.glob('*.log'):
        for number,line in enumerate(log.read_text(encoding='utf-8',errors='replace').splitlines(),1):
            if any(word in line.lower() for word in ['fallback','failed','error','skipped','budget']):
                fallbacks.append(dict(log=log.name,line=number,message=line[:600]))
    io.write_frame(out/'fallback_mentions.parquet',pd.DataFrame(fallbacks,columns=['log','line','message']))


def spectrum_scores(out,ns,cfg,device='cuda'):
    """Original public/v80 feature and model APIs, with scores saved for every spectrum."""
    import torch
    from tqdm.auto import tqdm
    sys.path.insert(0,str(out/'helpers'))
    from neural_scores import load_model
    raw=pd.read_parquet(out/'frozen_candidate_evidence.parquet')
    queries=pd.read_parquet(out/'queries.parquet');parts=out/'spectrum_parts';parts.mkdir(exist_ok=True)
    for name,bundle in [('public',ns['PUB_BUNDLE']),('v80',ns['OURS_BUNDLE'])]:
        model,feat,mcfg=load_model(bundle,'final_model.pt',device)
        with torch.inference_mode():
            for mid,g in tqdm(raw.groupby('molecule_id',sort=False),desc=f'{name} per-spectrum evidence',miniters=5,maxinterval=20):
                target=parts/f'{name}_{mid}.parquet'
                if target.exists():continue
                g=g.sort_values('baseline_rank',kind='stable');F=torch.tensor(np.stack([
                    feat.structure(s,mcfg['fp_bits'])[-1] for s in g.smiles]),device=device,dtype=torch.float32)
                M=model.encode_molecules(F);records=[];identifiers=[];rejected=[]
                for r in queries[queries.molecule_id.eq(mid)].itertuples(index=False):
                    try:
                        pk,n=feat.peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz,mcfg['max_peaks'])
                        if n<mcfg['min_peaks']:continue
                        meta,adduct=feat.metadata(r.precursor_mz,r.adduct,r.ionization_mode,r.collision_energy_ev)
                    except (ValueError,TypeError) as exc:
                        rejected.append(dict(spectrum_id=str(r.spectrum_id),error=str(exc)));continue
                    records.append((pk,n,meta,adduct));identifiers.append(r)
                if not records:raise ValueError(f'No usable spectra for {mid}')
                rows=[]
                for start in range(0,len(records),64):
                    b=records[start:start+64]
                    Z,P=model.encode_spectra(torch.tensor(np.stack([v[0] for v in b]),device=device),
                        torch.tensor([v[1] for v in b],device=device,dtype=torch.long),
                        torch.tensor(np.stack([v[2] for v in b]),device=device),
                        torch.tensor([v[3] for v in b],device=device,dtype=torch.long))
                    cosine=(Z@M.T).cpu().numpy();fingerprint=(P@F.T/mcfg['fp_bits']).cpu().numpy()
                    scores=cosine/mcfg['temperature']+mcfg['fp_score_weight']*fingerprint
                    if not np.isfinite(scores).all():raise ValueError('Nonfinite per-spectrum scores')
                    for r,values in zip(identifiers[start:start+64],scores):
                        intens=np.asarray(r.ms2_normalized_intensities,float);intens=intens[np.isfinite(intens)&(intens>0)]
                        prob=intens/intens.sum() if len(intens) else np.array([])
                        entropy=float(-(prob*np.log(prob)).sum())
                        quality=float(np.sqrt(len(prob))*(1+entropy/max(np.log(max(len(prob),2)),1e-8))) if len(prob) else 1e-8
                        rows.extend(dict(molecule_id=mid,model=name,spectrum_id=str(r.spectrum_id),
                            candidate_key=k,score=float(v),quality=quality,adduct=r.adduct)
                            for k,v in zip(g.metric_key,values))
                io.write_frame(target,pd.DataFrame(rows))
                io.write_json(parts/f'{name}_{mid}_rejected.json',rejected)
        del model
        if device=='cuda':torch.cuda.empty_cache()
    combined=pd.concat([pd.read_parquet(p) for p in sorted(parts.glob('*.parquet'))],ignore_index=True)
    for name,filename in [('public','neural_public.parquet'),('v80','neural_ours.parquet')]:
        means=combined[combined.model.eq(name)].groupby(['molecule_id','candidate_key']).score.mean()
        expected=pd.read_parquet(out/filename).set_index(['molecule_id','metric_key']).neural_score
        actual=means.reindex(expected.index)
        if actual.isna().any() or not np.allclose(actual,expected,atol=1e-5,rtol=1e-5):
            raise ValueError(f'{name} per-spectrum means differ from the original scorer; preserve parts for review')
    io.write_frame(out/'spectrum_scores.parquet',combined)
