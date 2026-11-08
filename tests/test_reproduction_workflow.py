"""Decision-critical checks for retrieval, split isolation, training and deployment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from casmi import sprint_data as sd, sprint_train as st, sprint_fusion as sf, sprint_pipeline as sp
from casmi import sprint_io as sio
from casmi.sprint_models import Ranker


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def prepared(tmp_path):
    molecules=['C'*i for i in range(1,26)]+['CCCO','CC(O)C','COCC','CCCCO','CC(O)CC','CCOCC']
    rows=[]
    for smi in molecules:
        k,s,m,f,sc,fp=sd.chemistry(smi)
        for repeat in range(2):
            rows.append(dict(normalized_smiles=smi,precursor_mz=m+1.007276,adduct='[M+H]+',
                ms2_mzs=[15.001+repeat*.01,25.123,35.234],ms2_normalized_intensities=[1.,.5,.3],
                ingest_lib='fixture',collision_energy_ev=[20],instrument_type='timsTOF'))
    train=tmp_path/'train.parquet';pd.DataFrame(rows).to_parquet(train)
    cfg=dict(max_peaks=8,min_peaks=3,batch_rows=16,max_input_rows=0,seed=42,
             split_mode='identity',candidate_ppm=10.,queries_per_role=0)
    sd.prepare(train,tmp_path/'cache',cfg);cache=sd.Cache(tmp_path/'cache')
    pool=sd.build_pool(cache,None,tmp_path/'pool');queries=sd.queries(cache,pool,cfg)
    return cache,pool,queries,cfg


def model_cfg():
    return dict(width=24,layers=1,heads=3,dropout=0.,max_peaks=8,min_peaks=3,frequencies=4,
        min_wavelength=.02,max_wavelength=2000.,temperature=.1,batch_size=4,negatives=2,negative_pool=8,
        steps=2,validate_every=1,benchmark_steps=1,aux_weight=.5,lr=.001,weight_decay=.01,grad_clip=1.,
        candidate_ppm=10.,spectra_limit=0,spectrum_batch=8,candidate_batch=16,require_gpu=False,seed=42)


def test_float32_and_split_resume(prepared):
    cache,pool,queries,cfg=prepared
    x,_=cache.spectra([0]);assert x.dtype==np.float32
    assert abs(float(x[0,0,0])-15.001)<1e-5
    before=cache.spec.copy();sd.prepare(cache.folder.parent/'train.parquet',cache.folder,cfg)
    pd.testing.assert_frame_equal(before,sd.Cache(cache.folder).spec)
    groups=[set(cache.mol.loc[cache.mol.role==r,'key']) for r in ['train','calibration','report']]
    assert not any(groups[i]&groups[j] for i in range(3) for j in range(i))
    pools=st.negative_pools(cache,pool,sorted(groups[0]),8)
    assert all(set(pool.keys[i] for i in ids)<=groups[0] for ids in pools.values())


def test_retrieval_does_not_insert_truth(prepared):
    cache,pool,queries,cfg=prepared
    q=queries.copy();q['neutral_mass']=10000.
    model=Ranker(model_cfg(),'compact')
    scores=st.score_model(model,cache,pool,q,model_cfg(),device='cpu')
    assert scores.empty
    m=st.metrics(scores,q)
    assert m['all']['mrr25']==0


@pytest.mark.parametrize('backbone',['compact','qwen'])
def test_training_resume_and_production_roundtrip(prepared,tmp_path,backbone):
    cache,pool,queries,cfg=prepared;c=model_cfg()
    folder=tmp_path/backbone
    result=st.fit(cache,pool,c,backbone,folder,queries[queries.role=='calibration'])
    assert result['completed_steps']==2
    model,_=st.load_model(folder,'cpu')
    first=st.score_model(model,cache,pool,queries,c,'cpu')
    st.fit(cache,pool,c,backbone,folder,queries[queries.role=='calibration'])
    resumed,_=st.load_model(folder,'cpu')
    pd.testing.assert_frame_equal(first,st.score_model(resumed,cache,pool,queries,c,'cpu'))
    prod=tmp_path/(backbone+'_prod');st.fit(cache,pool,c,backbone,prod,refit_steps=result['best_step'])
    selected=dict(selected_models=[backbone],weights={backbone:1.})
    package=sf.package(selected,{backbone:prod},pool.folder,tmp_path/'package',{'commit':'fixture'})
    original=pd.read_parquet(cache.folder.parent/'train.parquet')
    original['molecule_id']=[sd.chemistry(s)[0] for s in original.normalized_smiles]
    test=tmp_path/'test.parquet';original.drop(columns='normalized_smiles').to_parquet(test)
    output=tmp_path/'infer';output.mkdir()
    sp.infer_package(package,test,dict(baseline_csv=None,challenger_weight=1.),output)
    sub=pd.read_csv(output/'submission.csv');assert sub.smiles.str.split(';').map(len).eq(25).all()


def test_scope_and_unknown_model_protection(prepared,tmp_path):
    cache,pool,queries,cfg=prepared
    rows=[]
    for q in queries.itertuples():
        i=pool.at[q.answer_key]
        rows.append(dict(molecule_id=q.molecule_id,candidate_key=q.answer_key,smiles=pool.frame.smiles.iloc[i],score=1.))
    table=pd.DataFrame(rows)
    assert not sf.clean_scope({},queries)
    assert not sf.clean_scope(dict(excluded_keys=queries.answer_key.tolist(),smoke=True),queries)
    assert not sf.clean_scope(dict(excluded_keys=queries.answer_key.tolist(),production_refit=True),queries)
    with pytest.raises(ValueError,match='no clean'):
        sf.select({'unknown':table},queries,{},tmp_path,dict(blend_grid=[.5],bootstrap_draws=10,seed=42,minimum_gain=.005))
    scope={'excluded_keys':queries.answer_key.tolist()}
    selected=sf.select({'clean':table},queries,{'clean':scope},tmp_path,dict(blend_grid=[.5],bootstrap_draws=10,seed=42,minimum_gain=.005))
    assert selected['selected_models']==['clean']


def test_assets_require_actual_review():
    with pytest.raises(ValueError):sio.require_assets({'assets':[{'ref':'x/y','version':1}]})
    sio.require_assets({'assets':[dict(ref='x/y',version=1,review_status='verified',evidence='source licence and training record',nist_gradient_free=True)]})


def test_code_submission_uses_named_api_arguments(tmp_path):
    from casmi.sprint_baseline import score_receipt
    class Fake:
        def competition_submit_code(self,*,file_name,message,competition,kernel,kernel_version):
            assert file_name=='submission.csv' and kernel_version==3
            return 'receipt'
    result=score_receipt(Fake(),'owner/kernel',3,dict(submit_baseline=True,predicted_lb=.481,
        submission_message='control',competition='competition'),tmp_path)
    assert result=='receipt'


def test_offline_wrapper_rejects_visible_prediction_inputs(tmp_path):
    with pytest.raises(ValueError,match='internal'):
        sp.infer_with_baseline(dict(baseline_csv='visible.csv'),None,None,None,tmp_path)


def test_baseline_setup_preserves_kaggle_submission_launch_file(tmp_path,monkeypatch):
    from casmi import sprint_baseline as baseline
    work=tmp_path/'work';work.mkdir();inputs=tmp_path/'input';inputs.mkdir()
    comp=inputs/'competition';comp.mkdir()
    pd.DataFrame({'molecule_id':['m0']}).to_parquet(comp/'test.parquet')
    pd.DataFrame({'molecule_id':['m0'],'smiles':['CCO']}).to_csv(comp/'sample_submission.csv',index=False)
    (inputs/'config_used.json').write_text('{}')
    manifest=tmp_path/'assets.json'
    sio.write_json(manifest,{'assets':[dict(ref='fixture/asset',version=1,review_status='verified',evidence='fixture',nist_gradient_free=True)]})
    reference=tmp_path/'reference.ipynb'
    source=f"from pathlib import Path\nPath({str(work/'submission.csv')!r}).write_text('molecule_id,smiles\\nm0,CCO\\n')\nPIPELINE_DONE=False\nIS_RERUN=False\n"
    reference.write_text(json.dumps({'cells':[dict(cell_type='code',source=[source])]}))
    monkeypatch.setattr(baseline,'REFERENCE',reference)
    result=baseline.run(dict(asset_manifest=str(manifest),baseline_mode='reproduce'),tmp_path/'out',inputs,work)
    assert result['verdict']=='SETUP_ONLY'
    assert (work/'submission.csv').read_bytes()==(work/'setup_placeholder_preview.csv').read_bytes()


def test_linked_pair_comparison_selection_refit(prepared,tmp_path):
    from types import SimpleNamespace
    cache,pool,queries,cfg=prepared
    qp=tmp_path/'queries.parquet';queries.to_parquet(qp)
    paths=SimpleNamespace(WORK=tmp_path,SCRATCH=tmp_path/'scratch')
    pair=tmp_path/'pair'
    result=sp.train_pair(dict(cache=str(cache.folder),pool=str(pool.folder),queries=str(qp),
        backbones=['compact','qwen'],seeds=[42],model=model_cfg(),stage_local=True),paths,pair)
    assert result['verdict']=='TRAINED_EVALUATED'
    config=dict(pair_run=str(pair),cache=str(cache.folder),pool=str(pool.folder),additional_evidence={},
        blend_grid=[.5],seed=42,bootstrap_draws=10,minimum_gain=.005)
    sp.comparison(config,paths,tmp_path/'comparison')
    selected=sp.selection(config,paths,tmp_path/'selection')
    assert selected['selected_models']
    result=sp.refit(dict(selection_run=str(tmp_path/'selection'),cache=str(cache.folder),
        pool=str(pool.folder),stage_local=True),paths,tmp_path/'refit',dict(commit='fixture'))
    assert result['verdict']=='REFIT_PACKAGED'
