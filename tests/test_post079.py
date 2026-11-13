from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from casmi import sprint_io as io, sprint_data as sd
from casmi import post079_data as data, post079_train as training
from casmi.post079_models import CandidateModel
from casmi.post079_workflow import shortlist


def config():
    return dict(width=24,layers=1,heads=3,frequencies=2,dropout=0.,max_peaks=4,max_spectra=2,
        temperature=.1,steps=2,validate_every=1,benchmark_steps=1,accumulate_molecules=1,
        negatives=1,negative_policy='hard',single_spectrum=False,lr=.001,weight_decay=.01,
        grad_clip=1.,require_gpu=False,inference_batch=2,rerank_candidates=25,
        prefix_tokens_per_spectrum=2,smiles_tokens=12,lora_rank=2,lora_alpha=4,gradient_checkpointing=False,seed=42)


@pytest.mark.parametrize('kind',['compact','compact_cross','qwen_causal','qwen_bidir'])
def test_actual_numeric_models_backward_and_padding(kind):
    torch.set_num_threads(1);cfg=config();model=CandidateModel(cfg,kind)
    x=torch.zeros(2,2,4,4);x[:,0,:2]=torch.tensor([[30.,1.,70.,1.],[50.,.6,50.,1.]])
    meta=torch.zeros(2,2,8);fp=torch.zeros(2,2048);fp[0,10]=1;fp[1,20]=1
    score=model(x,meta,fp)
    assert score.shape==(2,) and torch.isfinite(score).all()
    score.sum().backward();assert any(p.grad is not None for p in model.parameters())


def test_explicit_attention_masks_differ_only_by_causality():
    masks=[]
    class Encoder(torch.nn.Module):
        def forward(self,inputs_embeds,attention_mask,use_cache):
            masks.append(attention_mask.detach());return SimpleNamespace(last_hidden_state=inputs_embeds)
    tokens=torch.randn(1,3,24);mask=torch.tensor([[True,True,False]])
    for kind in ['qwen_causal','qwen_bidir']:
        model=CandidateModel(config(),kind);model.encoder=Encoder();model.encode(tokens,mask)
    assert masks[0][0,0,0,1]<-1e10
    assert masks[1][0,0,0,1]==0
    assert (masks[1][...,2]<-1e10).all()


def test_shortlist_preserves_baseline_and_is_label_free():
    f=pd.DataFrame(dict(molecule_id=['a']*60,candidate_key=[f'k{i:02}' for i in range(60)],
        baseline_rank=list(range(1,26))+[0]*35,baseline_rr=[1/(i+4) for i in range(25)]+[0]*35,
        qwen_42=np.arange(60),answer_key=['do_not_use']*60))
    a=shortlist(f,32);f.answer_key='different';b=shortlist(f,32)
    assert a.candidate_key.tolist()==b.candidate_key.tolist()
    assert set(f.loc[f.baseline_rank.gt(0),'candidate_key'])<=set(a.candidate_key)
    assert len(a)==32


def test_union_keeps_out_of_window_baseline_without_injecting_answer():
    smiles=['CCO','CCC'];rows=[sd.chemistry(s) for s in smiles]
    pool=SimpleNamespace(frame=pd.DataFrame(dict(smiles=smiles)),window=lambda mass,ppm:np.array([0]))
    q=pd.DataFrame(dict(molecule_id=['a'],neutral_mass=[46.],answer_key=['imaginary']))
    base=pd.DataFrame(dict(molecule_id=['a'],smiles=['CCC']))
    result=data.candidate_union(q,pool,base,dict(candidate_ppm=10.))
    assert set(result.smiles)==set(smiles)
    assert 'imaginary' not in set(result.candidate_key)
    assert result.loc[result.smiles.eq('CCC'),'baseline_rank'].iloc[0]==1


def tiny_view():
    keys=[sd.chemistry(s)[0] for s in ['CCO','CCC','CCN','CCCl']]
    mol=pd.DataFrame(dict(key=keys,role=['train','train','calibration','report']))
    peaks=np.zeros((4,4,4),np.float32);peaks[:,:2]=np.array([[20.,1.,50.,1.],[30.,.5,40.,1.]])
    def spectra(ids):return peaks[ids],np.ones((len(ids),8),np.float32)
    view=SimpleNamespace(groups={k:np.array([i]) for i,k in enumerate(keys)},mol=mol,spectra=spectra)
    q=pd.DataFrame(dict(molecule_id=keys,answer_key=keys,role=mol.role,novelty_proxy=['C2']*4,in_database=[True]*4,in_window=[True]*4))
    slates=pd.DataFrame([dict(molecule_id=k,candidate_key=sd.chemistry(s)[0],smiles=s,baseline_rank=i+1)
        for k in keys for i,s in enumerate(['CCO','CCC','CCN','CCCl'])])
    return view,q,slates


def test_training_pending_validation_resume_and_production(tmp_path):
    view,q,slates=tiny_view();cfg=config();folder=tmp_path/'dev'
    model,result=training.fit(view,slates,q,cfg,'compact_cross',folder)
    assert result['best_step']>0
    table=training.predict(model,view,slates,q,cfg)
    assert len(table)==16
    state=torch.load(folder/'resume.pt',weights_only=False);state['pending']=True
    training.save(folder/'resume.pt',state);(folder/'best.pt').unlink()
    # Force the completed final validation to be selected again; no extra optimizer update.
    state['best']=-1;training.save(folder/'resume.pt',state)
    _,result=training.fit(view,slates,q,cfg,'compact_cross',folder)
    assert (folder/'best.pt').exists() and result['completed_steps']==2
    _,result=training.fit(view,slates,q,cfg,'compact_cross',tmp_path/'production',production_steps=2)
    assert result['scope']['production_refit'] and not result['scope']['excluded_keys']
    loaded,_=training.load(tmp_path/'production',production=True,device='cpu')
    assert loaded.kind=='compact_cross'


@pytest.mark.parametrize('kind',['pretrained_frozen','pretrained_lora'])
def test_qwen_prefix_forward_uses_real_pretrained_api_without_network(monkeypatch,kind):
    import transformers
    from transformers import Qwen3Config,Qwen3Model
    cfg=config()
    class Batch(dict):
        def __getattr__(self,n):return self[n]
        def to(self,device):return Batch({k:v.to(device) for k,v in self.items()})
    class Tokenizer:
        eos_token_id=2
        def __call__(self,smiles,**kwargs):
            return Batch(input_ids=torch.tensor([[1,3,4]]*len(smiles)),attention_mask=torch.ones(len(smiles),3,dtype=torch.long))
    qc=Qwen3Config(vocab_size=16,hidden_size=24,intermediate_size=48,num_hidden_layers=1,
        num_attention_heads=3,num_key_value_heads=3,head_dim=8,use_cache=False)
    monkeypatch.setattr(transformers.AutoModel,'from_pretrained',lambda *a,**k:Qwen3Model(qc))
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:Tokenizer())
    model=CandidateModel(cfg,kind,'local_fixture')
    x=torch.zeros(2,2,4,4);x[:,0,:,3]=1;x[:,0,:,0]=10
    values=model(x,torch.zeros(2,2,8),torch.zeros(2,2048),smiles=['CCO','CCC'])
    assert torch.isfinite(values).all();values.sum().backward()
    assert model.project.weight.grad is not None
    if kind=='pretrained_frozen':assert all(p.grad is None for p in model.llm.parameters())
    else:assert any(p.grad is not None for n,p in model.llm.named_parameters() if 'lora_' in n)


def test_benchmark_original_spectra_reference_exclusion_and_all_cache_training(tmp_path):
    smiles=['C'*i+'O' for i in range(2,10)];rows=[sd.chemistry(s) for s in smiles]
    mol=pd.DataFrame([dict(key=r[0],smiles=s,mass=r[2],formula=r[3],scaffold=r[4],role='train') for s,r in zip(smiles,rows)])
    folder=tmp_path/'cache';part=folder/'part_00000';part.mkdir(parents=True)
    io.write_frame(folder/'molecules.parquet',mol)
    spec=pd.DataFrame(dict(key=mol.key,row=np.arange(8),part=[0]*8,neutral_mass=mol.mass,ingest_lib=['source']*8))
    io.write_frame(part/'spectra.parquet',spec);io.write_frame(part/'molecules.parquet',mol)
    io.write_json(part/'complete.json',dict(accepted=8,rejected=0))
    io.write_json(folder/'ready.json',dict(full_input=True,molecules=8,spectra=8))
    peaks=np.zeros((8,4,4),np.float32);peaks[:,:2]=[[20,1,30,1],[30,.5,20,1]]
    np.save(part/'peaks.npy',peaks);np.save(part/'meta.npy',np.ones((8,8),np.float32))
    pool=tmp_path/'pool';pool.mkdir();pf=mol.sort_values('mass').reset_index(drop=True)
    io.write_frame(pool/'pool.parquet',pf);np.save(pool/'fingerprints.npy',np.stack([sd.chemistry(s)[-1] for s in pf.smiles]))
    io.write_json(pool/'ready.json',dict(rows=8))
    raw=pd.DataFrame([dict(normalized_smiles=s,inchikey14=r[0],ms2_mzs=[10.,20.,30.,40.,50.],
        ms2_normalized_intensities=[1.,.8,.6,.4,.2],precursor_mz=r[2]+1.007276,adduct='[M+H]+',ionization_mode='positive',instrument_type='original instrument') for s,r in zip(smiles,rows)])
    source=tmp_path/'train.parquet';io.write_frame(source,raw)
    paths=SimpleNamespace(WORK=tmp_path,CKPTS=tmp_path/'ckpts',TRAIN_PARQUET=source)
    cfg=dict(cache='cache',pool='pool',train_path=None,tier='Best',seed=42,train_fraction=.5,calibration_end=.75,
        queries_per_role=dict(train=2,calibration=1,report=1),candidate_ppm=1000000,batch_rows=3)
    output=tmp_path/'benchmark';data.benchmark(cfg,paths,output)
    queries=pd.read_parquet(output/'queries.parquet');exported=pd.read_parquet(output/'baseline_input/test.parquet')
    assert exported.ms2_mzs.map(len).eq(5).all()  # Original full spectra, not the smaller cache.
    assert set(exported.instrument_type)=={'original instrument'}
    assert not {'answer_key','normalized_smiles','inchikey14'}&set(exported)
    assert 'exact_mass' in queries
    # Simulate the already-published 087 schema and a noisy observed mass.
    legacy=queries.drop(columns='exact_mass').copy();legacy['neutral_mass']+=7
    io.write_frame(output/'baseline_input/labels.parquet',legacy)
    adapted=data.prebuilt_cohort(source,tmp_path/'adapted',dict(prebuilt_input=str(output/'baseline_input'),batch_rows=3))
    reference=pd.read_parquet(adapted/'train.parquet')
    assert not set(reference.inchikey14)&set(queries.answer_key)
    labels=pd.read_parquet(tmp_path/'adapted/labels.parquet')
    assert np.allclose(labels.exact_mass,queries.exact_mass)
    assert not np.allclose(labels.exact_mass,labels.neutral_mass)
    # Exercise the observer that actually crashed, not just the cohort export.
    from casmi import baseline_audit as audit
    io.write_json(tmp_path/'adapted/audit_config.json',dict(alternative_adducts=[],capture_ppm=40.))
    audit.source_windows(dict(P=SimpleNamespace(mass=pf.mass.to_numpy(),smiles=pf.smiles.to_numpy())),tmp_path/'adapted')
    membership=pd.read_parquet(tmp_path/'adapted/source_membership.parquet')
    assert membership.loc[membership.source.eq('main'),'answer_present'].eq(True).all()
    view=data.View(output)
    # Train-time pool retrieval supplies additional train identities absent from the baseline subset.
    baseline=pd.DataFrame(dict(molecule_id=queries.molecule_id,smiles=[';'.join(smiles)]*len(queries)))
    slates=data.candidate_union(queries,sd.Pool(pool),baseline,dict(candidate_ppm=1000000))
    mc=dict(config(),training_universe='all_cache',candidate_ppm=1000000,baseline_batch_fraction=.5)
    _,result=training.fit(view,slates,queries,mc,'compact',tmp_path/'all_cache_fit')
    assert len(result['scope']['training_keys'])==4
    assert result['unique_training_molecules']>0


@pytest.mark.parametrize('broken', ['missing_structure', 'invalid_structure', 'invalid_mass'])
def test_bad_benchmark_labels_fail_before_reference_scan(tmp_path,broken):
    labels=pd.DataFrame(dict(molecule_id=['a'],answer_key=['a'],answer_smiles=['CCO'],
                             role=['report'],novelty_proxy=['C2']))
    if broken=='missing_structure':labels=labels.drop(columns='answer_smiles')
    elif broken=='invalid_structure':labels['answer_smiles']='not a structure'
    else:labels['exact_mass']=np.nan
    source=tmp_path/'benchmark';source.mkdir();io.write_frame(source/'labels.parquet',labels)
    with pytest.raises(ValueError,match='Benchmark labels|Invalid benchmark'):
        data.prebuilt_cohort(tmp_path/'unreadable_train.parquet',tmp_path/'out',dict(prebuilt_input=str(source)))
    assert not (tmp_path/'out/input/reference.pending.parquet').exists()


def test_exp088_v4_repairs_labels_before_calling_existing_audit(tmp_path,monkeypatch):
    import json,time
    from casmi import baseline_audit as audit
    source=tmp_path/'input/casmi26-hard-benchmark-v1';source.mkdir(parents=True)
    labels=pd.DataFrame(dict(molecule_id=['a'],answer_key=['a'],answer_smiles=['CCO'],
        role=['report'],novelty_proxy=['C2'],neutral_mass=[222.]))
    spectra=pd.DataFrame(dict(molecule_id=['a'],precursor_mz=[47.049141],
        adduct=['[M+H]+'],ionization_mode=['positive'],spectrum_id=['s0'],
        ms2_mzs=[[10.,20.]],ms2_normalized_intensities=[[1.,.5]],collision_energy_ev=[[20.]]))
    io.write_frame(source/'labels.parquet',labels);io.write_frame(source/'test.parquet',spectra)
    spectra=pd.read_parquet(source/'test.parquet')
    labels[['molecule_id']].assign(smiles='CCO').to_csv(source/'sample_submission.csv',index=False)
    out=tmp_path/'working/run';out.mkdir(parents=True)
    def existing_audit(cfg,out,input_root,work):
        assert Path(cfg['prebuilt_input']).relative_to(out).parts[0]=='input'
        repaired=pd.read_parquet(Path(cfg['prebuilt_input'])/'labels.parquet')
        assert repaired.exact_mass.iloc[0]==pytest.approx(sd.chemistry('CCO')[2])
        assert repaired.neutral_mass.iloc[0]==222.
        pd.testing.assert_frame_equal(pd.read_parquet(Path(cfg['prebuilt_input'])/'test.parquet'),spectra)
        return dict(verdict='FIXTURE_COMPLETE')
    monkeypatch.setattr(audit,'run',existing_audit)
    notebook=json.loads((Path(__file__).parents[1]/'notebooks/exp_088_hard-baseline-replay_v4.ipynb').read_text(encoding='utf-8'))
    ns=dict(INPUT=tmp_path/'input',OUT=out,CONFIG=dict(heartbeat_seconds=60,source_window_batch_rows=1024),Path=Path,np=np,time=time,sio=io,CASMI_CODE_INFO=dict(commit='fixture'),
            paths=SimpleNamespace(WORK=tmp_path/'working'))
    exec(compile(''.join(notebook['cells'][4]['source']),'exp088_v4_workflow','exec'),ns)
    assert ns['METRICS']['verdict']=='FIXTURE_COMPLETE'
    assert not ns['_HEARTBEAT_THREAD'].is_alive()
    assert 'exact_mass' not in pd.read_parquet(source/'labels.parquet')


def test_published_zip_layout_preserves_model_and_retriever_directories(tmp_path):
    import zipfile
    from casmi.post079_inference import unpack
    root=tmp_path/'published';root.mkdir()
    io.write_json(root/'post079_package.json',dict(complete=True))
    for name in ['model','retriever']:
        with zipfile.ZipFile(root/(name+'.zip'),'w') as z:z.writestr('config.json',name)
    result=unpack(root,tmp_path/'work','post079_package.json')
    assert (result/'model/config.json').read_text()=='model'
    assert (result/'retriever/config.json').read_text()=='retriever'


def test_original_competition_is_distinguished_from_attached_benchmark(tmp_path):
    for name in ['competition','casmi26-hard-benchmark-v1']:
        folder=tmp_path/name;folder.mkdir()
        (folder/'test.parquet').touch();(folder/'sample_submission.csv').touch()
    (tmp_path/'competition/train.parquet').touch()
    assert data.original_competition(tmp_path)==(tmp_path/'competition').resolve()


def test_offline_full_pipeline_records_all_models_and_fusion(tmp_path,monkeypatch):
    from casmi import post079_inference as inference,sprint_baseline as baseline
    input_root=tmp_path/'input';work=tmp_path/'working';work.mkdir();out=work/'audit';out.mkdir()
    package=input_root/'casmi26-post079-selected-v1';package.mkdir(parents=True)
    io.write_json(package/'post079_package.json',dict(complete=True))
    io.write_json(package/'selection.json',dict(selected_model='cross__selected',challenger_weight=.25))
    cfg=config();io.write_json(package/'inference.json',dict(model_cfg=cfg,kind='compact_cross'))
    model_dir=package/'model';model_dir.mkdir()
    io.write_json(model_dir/'config.json',dict(cfg,kind='compact_cross',asset=None,production_steps=2))
    training.save(model_dir/'production.pt',CandidateModel(cfg,'compact_cross').state_dict())
    retriever=package/'retriever';retriever.mkdir()
    names=['compact_42','compact_1337','qwen_42','qwen_1337']
    io.write_json(retriever/'selection.json',dict(selected_models=names))
    for name in names:
        (retriever/name).mkdir();io.write_json(retriever/name/'config.json',dict(cfg,min_peaks=2))
    smiles=['C'*i+'O' for i in range(2,27)]
    rows=[sd.chemistry(s) for s in smiles]
    pool=retriever/'pool';pool.mkdir()
    io.write_frame(pool/'pool.parquet',pd.DataFrame([dict(key=r[0],smiles=s,mass=r[2],formula=r[3]) for s,r in zip(smiles,rows)]))
    np.save(pool/'fingerprints.npy',np.stack([r[-1] for r in rows]));io.write_json(pool/'ready.json',dict(rows=25))
    comp=input_root/'competition';comp.mkdir();frame=pd.DataFrame([dict(molecule_id=mid,precursor_mz=47.04914,
        adduct='[M+H]+',ms2_mzs=[20.,30.],ms2_normalized_intensities=[1.,.5]) for mid in ['m1','m2']])
    io.write_frame(comp/'test.parquet',frame);io.write_json(input_root/'resolved_assets.json',{})
    base=pd.DataFrame(dict(molecule_id=['m1','m2'],smiles=[';'.join(smiles)]*2))
    def run_baseline(*args):
        base.to_csv(work/'submission.csv',index=False)
        return dict(verdict='READY_FOR_SCORING')
    monkeypatch.setattr(baseline,'run',run_baseline);monkeypatch.setattr(baseline,'resolve_competition',lambda root:comp)
    def score(folder,name,view,q,slates,device,output):
        table=slates[['molecule_id','candidate_key','smiles']].assign(score=np.arange(len(slates),dtype=float))
        return name,table,dict(model=name,complete=True,molecules=2,candidate_rows=len(table),seconds=.1,device=device)
    monkeypatch.setattr(inference,'existing_model',score)
    original=training.load
    monkeypatch.setattr(training,'load',lambda folder,asset,production,device:original(folder,asset,production,device='cpu'))
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    result=inference.run(dict(package_dataset='casmi26-post079-selected-v1',predicted_lb=.481,candidate_ppm=10.,
        expected_models=names,gpu_devices=[0,1],maximum_seconds=300),SimpleNamespace(WORK=work),out)
    assert result['molecules']==2 and len(result['models'])==5
    assert all(r['complete'] for r in result['models'])
    assert result['fusion']['selected']=='cross__selected'
    assert pd.read_csv(work/'submission.csv').smiles.str.split(';').map(len).eq(25).all()
    assert (out/'ranking_changes.parquet').exists()
