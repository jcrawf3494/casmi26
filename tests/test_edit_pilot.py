"""Production insertion, official identity, packaging and completion contracts."""
from pathlib import Path
from types import SimpleNamespace
import time
import zipfile
import json
import numpy as np
import pandas as pd
import pytest
from casmi import edit_pilot as pilot
from casmi.metric import smiles_to_inchikey14


@pytest.fixture(autouse=True)
def restore_rng():
    import torch
    state=torch.random.get_rng_state(); ns=np.random.get_state()
    yield
    torch.random.set_rng_state(state);np.random.set_state(ns)


def base(scores=None):
    smiles = ['C'*(i+1) for i in range(25)]
    return pd.DataFrame(dict(molecule_id='m', smiles=smiles,
        candidate_key=[smiles_to_inchikey14(s) for s in smiles], score=scores if scores is not None else np.arange(25,0,-1)))


def props(values):
    return pd.DataFrame([dict(molecule_id='m', smiles=s, candidate_key=smiles_to_inchikey14(s), judge_score=v, log_prior=0.) for s,v in values],
        columns=['molecule_id','smiles','candidate_key','judge_score','log_prior'])


def test_zero_edits_and_ties_preserve_original_order():
    b=base(); assert pilot.insert_edits(b,props([]),1.,1.).smiles.tolist()==b.smiles.tolist()
    # adjusted=24 ties rank2. Strict comparison places it after rank2.
    result=pilot.insert_edits(b,props([('CO',25.)]),1.,1.)
    assert result.smiles.iloc[:3].tolist()==['C','CC','CO']


def test_protect_leader_keep_existing_order_and_full25():
    b=base(); result=pilot.insert_edits(b,props([('CO',100.),('CCO',90.)]),1.,1.)
    assert result.smiles.iloc[:3].tolist()==['C','CO','CCO']
    assert len(result)==25 and result.candidate_key.nunique()==25
    existing=result[result.origin.eq('baseline')].smiles.tolist()
    assert existing==b.smiles.tolist()[:23]


def test_requires_exceeding_every_remaining_baseline_judge_score():
    b=base([25.,1.,23.]+list(np.arange(22,0,-1)))
    result=pilot.insert_edits(b,props([('CO',21.)]),1.,1.)
    # A weak rank2 judge score does not let a proposal jump stronger later entries.
    assert result.smiles.tolist().index('CO')>result.smiles.tolist().index('CCC')


def test_metric_duplicates_and_nonfinite_proposals_do_not_consume_slots():
    b=base(); p=props([('C',100.),('CO',np.nan),('CO',100.),('OC',90.)])
    result=pilot.insert_edits(b,p,1.,1.)
    assert len(result)==25 and result.candidate_key.nunique()==25
    assert result.candidate_key.eq(smiles_to_inchikey14('CO')).sum()==1
    bad=b.copy();bad.loc[3,'score']=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):pilot.insert_edits(bad,p,1.,1.)


@pytest.mark.parametrize('rooted',[False,True])
def test_kaggle_directory_zips_and_wheels_are_found(tmp_path,rooted):
    src=tmp_path/'attached';src.mkdir()
    (src/'edit_pilot.json').write_text('{}')
    for name,file in [('pool','pool.parquet'),('judge','compact_42/best.pt'),('wheels','example.whl')]:
        with zipfile.ZipFile(src/(name+'.zip'),'w') as z:z.writestr((name+'/' if rooted else '')+file,b'fixture')
    folder=pilot.unpack_pilot(src,tmp_path/'work')
    assert (folder/'pool/pool.parquet').exists()
    assert (folder/'judge/compact_42/best.pt').exists()
    assert (folder/'wheels/example.whl').exists()


def test_reject_unsafe_archive(tmp_path):
    src=tmp_path/'attached';src.mkdir()
    with zipfile.ZipFile(src/'pool.zip','w') as z:z.writestr('../outside','bad')
    with pytest.raises(ValueError,match='Unsafe'):pilot.unpack_pilot(src,tmp_path/'work')


def test_inference_failure_removes_baseline_csv(tmp_path,monkeypatch):
    import torch
    from casmi import sprint_baseline as baseline
    work=tmp_path/'working';work.mkdir();root=tmp_path/'input';root.mkdir()
    package=root/'casmi26-edit-pilot-v1';package.mkdir()
    (root/'resolved_assets.json').write_text('{}')
    (package/'offline_target.json').write_text(json.dumps({'target_python':f'{__import__("sys").version_info.major}.{__import__("sys").version_info.minor}'}))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(pilot,'validate_package',lambda _: {})
    def fail(*args):
        (work/'submission.csv').write_text('wrong')
        raise RuntimeError('fixture baseline failed')
    monkeypatch.setattr(baseline,'run',fail)
    cfg=dict(package_dataset=package.name,predicted_lb=.481)
    with pytest.raises(RuntimeError,match='fixture baseline failed'):pilot.infer(cfg,SimpleNamespace(WORK=work),tmp_path/'out',package)
    assert not (work/'submission.csv').exists()


def tiny_package(tmp_path):
    import torch
    from casmi.sprint_models import Ranker
    from casmi.sprint_data import chemistry
    from casmi.formula_model import scorer_model, feature_width
    torch.set_num_threads(1);torch.manual_seed(42)
    folder=tmp_path/'package';folder.mkdir()
    for name in pilot.MODELS:
        cfg=dict(backbone='qwen' if name.startswith('qwen') else 'compact', width=12,layers=1,heads=3,
            min_wavelength=.01,max_wavelength=1000.,frequencies=2,dropout=0.,max_peaks=4,min_peaks=2,
            spectrum_batch=4,temperature=.1,candidate_batch=32)
        path=folder/'judge'/name;path.mkdir(parents=True)
        (path/'config.json').write_text(json.dumps(cfg));(path/'training_scope.json').write_text('{"production_refit": false}')
        torch.save(Ranker(cfg,cfg['backbone']).state_dict(),path/'best.pt')
    records=[chemistry('C'*i) for i in range(1,26)]
    frame=pd.DataFrame([dict(key=r[0],smiles=r[1],mass=r[2]) for r in records]).sort_values('mass')
    (folder/'pool').mkdir();frame.to_parquet(folder/'pool/pool.parquet',index=False)
    np.save(folder/'pool/fingerprints.npy',np.stack([r[-1] for r in records]))
    fc=dict(formula_hidden=8,formula_ppm=20.,element_bounds={'C':6,'H':16,'O':2},max_nodes=100,
        formula_infer_candidates=128,formula_top_k=5,max_peaks=4,min_loss_da=1.5,max_loss_da=80.,loss_tol_da=.005,max_loss_matches=6,null_offset_da=.5)
    (folder/'formula_config.json').write_text(json.dumps(fc));torch.save(scorer_model(8,feature_width()).state_dict(),folder/'formula_scorer.pt')
    (folder/'replay.json').write_text('{}')
    (folder/'edit_pilot.json').write_text(json.dumps(dict(complete=True,policy=pilot.POLICY,rdkit='2026.03.3',models=pilot.MODELS,pool_rows=25)))
    return folder


def test_real_four_model_scoring_all_spectra_and_full25_inference(tmp_path):
    import torch
    from casmi.class3_judge import encode
    torch.set_num_threads(1);folder=tiny_package(tmp_path)
    good=dict(molecule_id='m',precursor_mz=45.069876,adduct='[M+H]+',instrument_type='timsTOF',collision_energy_ev=[20.],
        ms2_mzs=[15.,20.,30.],ms2_normalized_intensities=[1.,.8,.5])
    test=pd.DataFrame([good,dict(good,ms2_mzs=[16.,21.,29.]),dict(good,molecule_id='bad',ms2_mzs=[],ms2_normalized_intensities=[])])
    judge=pilot.LiveJudge(folder,test,'cpu',16)
    z=judge.encode('m');expected,_=encode(judge.models,judge.view,judge.view.groups['m'],'cpu')
    assert np.allclose(z,expected)
    score=judge.score(z,['CO','CCO'])
    assert score.shape==(2,) and np.isfinite(score).all()
    assert judge.relatives(z,44.0626,pilot.POLICY)
    baseline=pd.DataFrame([dict(molecule_id=m,smiles=';'.join(base().smiles)) for m in ['m','bad']])
    out=tmp_path/'out';out.mkdir()
    final,record=pilot.apply_to_baseline(folder,baseline,test,dict(device='cpu',pool_batch=16),out)
    assert len(final)==2 and final.smiles.str.split(';').map(len).eq(25).all()
    assert final.smiles.str.split(';').str[0].eq('C').all()
    assert record['fallback_counts']=={'NO_ACCEPTED_SPECTRA':1}
    execution=pd.read_parquet(out/'edit_execution.parquet').set_index('molecule_id')
    assert execution.at['m','models_completed']==4 and execution.at['m','accepted_spectra']==2
    assert execution.at['bad','models_completed']==0


@pytest.mark.parametrize('mode',['complete','model_failure','budget_pressure'])
def test_final_csv_only_installed_after_complete_valid_inference(tmp_path,monkeypatch,mode):
    import torch,sys
    from casmi import sprint_baseline as baseline
    work=tmp_path/'working';work.mkdir();inputs=tmp_path/'input';inputs.mkdir()
    folder=inputs/'casmi26-edit-pilot-v1';folder.mkdir()
    (inputs/'resolved_assets.json').write_text('{}')
    (folder/'offline_target.json').write_text(json.dumps({'target_python':f'{sys.version_info.major}.{sys.version_info.minor}'}))
    comp=inputs/'competition';comp.mkdir();pd.DataFrame({'molecule_id':['m']}).to_parquet(comp/'test.parquet')
    frame=pd.DataFrame([dict(molecule_id='m',smiles=';'.join(base().smiles))])
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(pilot,'validate_package',lambda _: {})
    def run(*args):
        frame.to_csv(work/'submission.csv',index=False)
        return dict(verdict='READY_FOR_SCORING',hidden_rerun=True)
    monkeypatch.setattr(baseline,'run',run);monkeypatch.setattr(baseline,'resolve_competition',lambda _:comp)
    seen={}
    def apply(*args):
        if mode=='model_failure':raise RuntimeError('model failed')
        seen['deadline']=args[5]
        return frame,dict(changed_lists=0,molecules=1,edited_molecules=1)
    monkeypatch.setattr(pilot,'apply_to_baseline',apply)
    out=tmp_path/'out';out.mkdir()
    cfg=dict(package_dataset=folder.name,predicted_lb=.481,maximum_seconds=-1 if mode=='budget_pressure' else 100.)
    if mode=='model_failure':
        with pytest.raises(RuntimeError):pilot.infer(cfg,SimpleNamespace(WORK=work),out,folder)
        assert (out/'baseline_current.csv').exists() and not (work/'submission.csv').exists()
        return
    result=pilot.infer(cfg,SimpleNamespace(WORK=work),out,folder)
    assert result['hidden_rerun'] and (out/'baseline_current.csv').exists()
    assert pd.read_csv(work/'submission.csv').equals(frame)
    assert (out/'submission_manifest.json').exists()
    assert result['verdict']=='EDIT_PILOT_FULL_INFERENCE'
    assert result['submission_audit']['full25']==1 and result['baseline_audit']['rows']==1
    # The budget is a deadline handed to the edit loop, never a late exception that
    # throws away a finished submission (exp_113 v3).
    assert seen['deadline']<=__import__('time').monotonic()+float(cfg['maximum_seconds'])
    assert result['budget_exceeded'] is (mode=='budget_pressure')


def test_replay_exact_native_control_then_live_score_insertion(tmp_path):
    from casmi import class3_eval as ev
    from casmi.class3_judge import load_models
    from casmi.sprint_io import write_json
    folder=tiny_package(tmp_path);judge=tmp_path/'saved_judge';judge.mkdir();edits=tmp_path/'saved_edits';edits.mkdir()
    mids=['cal0','cal1','rep0','rep1']
    baseline=pd.concat([base().assign(molecule_id=m,rank=np.arange(1,26)) for m in mids],ignore_index=True)
    proposals=pd.concat([props([('CO',100.)]).assign(molecule_id=m,proposer='edit020',proposer_rank=1,proposer_score=0.,formula='CH4O') for m in mids],ignore_index=True)
    answers=pd.DataFrame(dict(molecule_id=mids,role=['calibration']*2+['report']*2,cohort='absent',novelty_proxy='C3',smiles='CO',answer_key=smiles_to_inchikey14('CO')))
    hyp=pd.DataFrame(dict(molecule_id=mids,formula='CH4O',log_prior=0.))
    baseline.to_parquet(judge/'baseline.parquet');proposals.to_parquet(edits/'proposals.parquet')
    np.save(judge/'z.npy',np.ones((4,4,12),np.float32)/np.sqrt(12))
    pd.DataFrame(dict(molecule_id=mids,row=np.arange(4))).to_parquet(judge/'index.parquet')
    cfg=dict(delta_grid=[0.,1.,2.,4.,8.],lambda_grid=[0.,.5,1.],seed=42,bootstrap_draws=2000)
    native=ev.evaluate(baseline,proposals,answers,hyp,cfg);write_json(edits/'evaluation.json',{'edit020':native})
    policy=dict(pilot.POLICY,delta=native['selected']['delta'],lam=native['selected']['lam'])
    bench=SimpleNamespace(answers=lambda:answers,hypotheses=hyp)
    out=tmp_path/'replay';out.mkdir()
    result=pilot.replay(bench,judge,edits,policy,out,load_models(folder/'judge',pilot.MODELS,'cpu'),'cpu')
    assert result['native']['paired_vs_baseline']['delta']==native['paired_vs_baseline']['delta']
    assert result['insertion']['paired']['n']==2
    assert result['insertion']['rank1_lost']==0
    assert len(pd.read_parquet(out/'replay_per_query.parquet'))==2


def test_full_visible_leaves_supplied_modules_intact_and_marks_child_env(tmp_path, monkeypatch):
    """exp_113 v2 failed when MODULES['runner.py'] was edited: the supplied source check rejected it."""
    import json, os, subprocess, sys
    from casmi import sprint_baseline as sb
    monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    original = "import os,sys,json,hashlib\nfrom pathlib import Path\nprint('runner')\n"
    cells = [f"x{i} = {i}" for i in range(5)]
    cells.append("import os\nIS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))\nRUN_PIPELINE = SHOW = False")
    cells.append(f"MODULES = {{'runner.py': {original!r}}}")
    cells.append(f"assert MODULES['runner.py'] == {original!r}, 'runner.py'\n"
                 "import subprocess, sys\n"
                 "CHILD = subprocess.run([sys.executable, '-c', \"import os; print(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))\"],"
                 " env={**os.environ}, capture_output=True, text=True).stdout.strip()")
    nb = dict(cells=[dict(cell_type='code', source=c) for c in cells])
    ref = tmp_path / 'ref.ipynb'; ref.write_text(json.dumps(nb))
    seen = {}
    real_exec = exec

    def spy(code, ns):
        real_exec(code, ns); seen.update(ns)
    monkeypatch.setattr(sb, 'REFERENCE', ref)
    monkeypatch.setattr(sb.sio, 'read_json', lambda p: {})
    monkeypatch.setattr(sb.sio, 'require_assets', lambda m: None)
    monkeypatch.setattr(sb, 'input_inventory', lambda root: {'config_used.json': ['x']})
    monkeypatch.setattr(sb, 'resolve_competition', lambda root: (_ for _ in ()).throw(RuntimeError('stop after cells')))
    monkeypatch.setattr(sb, 'exec', spy, raising=False)
    import pytest
    with pytest.raises(RuntimeError, match='stop after cells'):
        sb.run(dict(asset_manifest='m', baseline_mode='reproduce', force_full_visible=True), tmp_path / 'out', tmp_path, tmp_path / 'work')
    assert seen['CHILD'] == '1'
    assert seen['_CASMI_ACTUAL_RERUN'] is False and seen['IS_RERUN'] is True
    assert 'KAGGLE_IS_COMPETITION_RERUN' not in os.environ


def hidden_rerun_fixture(tmp_path):
    """Two molecules: one with a tautomer-duplicate pair and only 24 entries, one unusable."""
    from casmi.metric import dedupe_candidates
    good=dict(molecule_id='m',precursor_mz=45.069876,adduct='[M+H]+',instrument_type='timsTOF',
        collision_energy_ev=[20.],ms2_mzs=[15.,20.,30.],ms2_normalized_intensities=[1.,.8,.5])
    test=pd.DataFrame([good,dict(good,ms2_mzs=[16.,21.,29.]),
        dict(good,molecule_id='bad',ms2_mzs=[],ms2_normalized_intensities=[])])
    # 'CC(=O)CC' and 'CC(O)=CC' are one tautomer pair: distinct SMILES, one official key.
    short=base().smiles.tolist()[:23]+['CC(=O)CC','CC(O)=CC']
    assert len(dedupe_candidates(short))==24
    baseline=pd.DataFrame([dict(molecule_id=m,smiles=';'.join(short)) for m in ['m','bad']])
    return test,baseline,short


def test_short_and_metric_duplicate_baseline_lists_survive_the_hidden_rerun(tmp_path):
    """The visible format example never produces these; unseen chemistry can (exp_113 v3)."""
    import torch
    torch.set_num_threads(1);folder=tiny_package(tmp_path)
    test,baseline,short=hidden_rerun_fixture(tmp_path)
    out=tmp_path/'out';out.mkdir()
    final,report=pilot.apply_to_baseline(folder,baseline,test,dict(device='cpu',pool_batch=16),out)
    assert set(final.molecule_id)=={'m','bad'}
    for text in final.smiles:
        items=text.split(';')
        keys=[smiles_to_inchikey14(s) for s in items]
        assert len(items)<=25 and len(set(keys))==len(items)
        assert items[0]==short[0]
    execution=pd.read_parquet(out/'edit_execution.parquet').set_index('molecule_id')
    assert execution.at['m','status']=='COMPLETE'
    assert execution.at['bad','status']=='NO_ACCEPTED_SPECTRA'
    assert execution.at['m','control_slots']==24 and execution.at['m','baseline_slots']==25
    assert report['short_control_lists']==2 and report['dropped_leaders']==0


def test_one_molecule_edit_failure_keeps_its_baseline_list(tmp_path,monkeypatch):
    import torch
    from casmi import parallel_avenues
    torch.set_num_threads(1);folder=tiny_package(tmp_path)
    test,baseline,short=hidden_rerun_fixture(tmp_path)
    def explode(*args,**kwargs):raise ValueError('unseen chemistry')
    monkeypatch.setattr(parallel_avenues,'mass_filtered_edits',explode)
    out=tmp_path/'out';out.mkdir()
    final,report=pilot.apply_to_baseline(folder,baseline,test,dict(device='cpu',pool_batch=16),out)
    assert len(final)==2
    execution=pd.read_parquet(out/'edit_execution.parquet').set_index('molecule_id')
    assert execution.at['m','status']=='EDIT_ERROR'
    assert 'unseen chemistry' in execution.at['m','detail']
    assert report['edited_molecules']==0 and report['fallback_counts']['EDIT_ERROR']==1
    assert final.set_index('molecule_id').at['m','smiles'].split(';')[0]==short[0]


def test_budget_deadline_answers_every_molecule_from_the_baseline(tmp_path):
    import torch
    torch.set_num_threads(1);folder=tiny_package(tmp_path)
    test,baseline,short=hidden_rerun_fixture(tmp_path)
    out=tmp_path/'out';out.mkdir()
    final,report=pilot.apply_to_baseline(folder,baseline,test,dict(device='cpu',pool_batch=16),out,
                                         time.monotonic()-1)
    assert report['budget_stopped']==2 and report['inserted_edits']==0
    assert len(final)==2 and final.smiles.str.split(';').map(len).eq(24).all()


def test_submittable_reports_soft_problems_and_refuses_real_ones():
    frame=pd.DataFrame([dict(molecule_id='m',smiles=';'.join(base().smiles)),
                        dict(molecule_id='n',smiles='CO;not-a-smiles')])
    report=pilot.submittable(frame,{'m','n'})
    assert report['rows']==2 and report['full25']==1 and report['unparseable']==1
    assert report['short_rows']==1 and report['min_slots']==2
    with pytest.raises(ValueError,match='covers'):pilot.submittable(frame,{'m','n','o'})
    waste=pd.DataFrame([dict(molecule_id='m',smiles='CC(=O)CC;CC(O)=CC')])
    with pytest.raises(ValueError,match='duplicates'):pilot.submittable(waste,{'m'})


def supplied_fixture(tmp_path, work, rows, slots):
    """A stand-in for the supplied reference: records the run mode, then writes a CSV."""
    cells = [f'x{i} = {i}' for i in range(5)]
    cells.append("import os\nIS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))\n"
                 'RUN_PIPELINE = SHOW = False\nPIPELINE_DONE = True')
    cells.append(f'import pandas as pd\npd.DataFrame({rows!r}).to_csv({str(work/"submission.csv")!r}, index=False)')
    nb = dict(cells=[dict(cell_type='code', source=c) for c in cells])
    ref = tmp_path / 'ref.ipynb'; ref.write_text(json.dumps(nb))
    return ref


@pytest.mark.parametrize('rerun', [False, True])
def test_scoring_rerun_runs_unforced_and_keeps_a_short_hidden_list(tmp_path, monkeypatch, rerun):
    """V2 threw on the hidden rerun's short lists; V3 records them and keeps the run (exp_113 v3)."""
    import os
    from casmi import sprint_baseline as sb
    work = tmp_path / 'work'; work.mkdir()
    comp = tmp_path / 'comp'; comp.mkdir()
    pd.DataFrame({'molecule_id': ['m', 'n']}).to_parquet(comp / 'test.parquet')
    full = ';'.join(base().smiles)
    rows = [dict(molecule_id='m', smiles=full), dict(molecule_id='n', smiles=';'.join(base().smiles[:20]))]
    ref = supplied_fixture(tmp_path, work, rows, 20)
    if rerun:
        monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', '1')
    else:
        monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    (work / 'execution_receipt.json').write_text(json.dumps(dict(processed_molecules=2, is_full_run=True)))
    monkeypatch.setattr(sb, 'REFERENCE', ref)
    monkeypatch.setattr(sb.sio, 'read_json', lambda p: json.loads(Path(p).read_text()) if Path(p).is_file() else {})
    monkeypatch.setattr(sb.sio, 'require_assets', lambda m: None)
    monkeypatch.setattr(sb, 'input_inventory', lambda root: {'config_used.json': ['x']})
    monkeypatch.setattr(sb, 'resolve_competition', lambda root: comp)
    (tmp_path / 'manifest.json').write_text('{}')
    cfg = dict(asset_manifest=str(tmp_path / 'manifest.json'), baseline_mode='reproduce', force_full_visible=True)
    if not rerun:
        # The visible run must still refuse an incomplete list: that was the v1 regression.
        with pytest.raises(ValueError, match='incomplete lists'):
            sb.run(cfg, tmp_path / 'out', tmp_path, work)
        return
    result = sb.run(cfg, tmp_path / 'out', tmp_path, work)
    assert result['verdict'] == 'READY_FOR_SCORING' and result['hidden_rerun'] is True
    assert result['short_lists'] == 1 and result['full_visible_forced'] is False
    assert os.environ['KAGGLE_IS_COMPETITION_RERUN'] == '1'


def test_an_empty_supplied_row_keeps_the_other_molecules_answers(tmp_path):
    import torch
    torch.set_num_threads(1);folder=tiny_package(tmp_path)
    test,_,short=hidden_rerun_fixture(tmp_path)
    baseline=pd.DataFrame([dict(molecule_id='m',smiles=';'.join(short)),dict(molecule_id='bad',smiles='')])
    out=tmp_path/'out';out.mkdir()
    final,report=pilot.apply_to_baseline(folder,baseline,test,dict(device='cpu',pool_batch=16),out)
    assert set(final.molecule_id)=={'m','bad'}
    execution=pd.read_parquet(out/'edit_execution.parquet').set_index('molecule_id')
    assert execution.at['bad','status']=='BASELINE_TOO_SHORT'
    assert execution.at['m','status']=='COMPLETE'
