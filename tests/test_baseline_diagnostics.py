"""Scientific and orchestration checks for the six baseline diagnostic notebooks."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from casmi import baseline_diagnostics as bd, baseline_audit as ba, baseline_replay as br, sprint_io as io
from casmi.metric import smiles_to_inchikey14

@pytest.fixture
def diagnostic(tmp_path):
 root=tmp_path/'evidence';root.mkdir()
 smis=['C','CC','CCC','CCO'];keys=[smiles_to_inchikey14(s) for s in smis]
 labels=pd.DataFrame([dict(molecule_id=f'm{i}',answer_key=keys[i],answer_smiles=smis[i],
  exact_mass=16.,role='calibration' if i<2 else 'report',novelty_proxy='UNASSIGNED') for i in range(4)])
 labels.to_parquet(root/'labels.parquet',index=False)
 final=pd.DataFrame(dict(molecule_id=labels.molecule_id,smiles=';'.join(smis)))
 final.to_csv(root/'final.csv',index=False);final.to_csv(root/'submission_baseline0465.csv',index=False)
 features=[];traces=[];spectrum=[];queries=[];windows=[];members=[]
 for i in range(4):
  mid=f'm{i}'
  for sid in range(2):
   queries.append(dict(molecule_id=mid,spectrum_id=f'{mid}_s{sid}',precursor_mz=17.038576,
    adduct='[M+H]+',ionization_mode='positive',instrument_type='fixture',collision_energy_ev=[20],
    ms2_mzs=np.array([10.,12.]),ms2_normalized_intensities=np.array([1.,.5]),nm=16.0313))
  for rank,(s,k) in enumerate(zip(smis,keys),1):
   features.append(dict(molecule_id=mid,smiles=s,metric_key=k,baseline_rank=rank,neural_score=5.-rank,
    neural_ok=True,processed=True,library_max=0.,proxy_gl=False,ice=None,gl=None,
    main_rank=rank,prefusion_rank=rank,engine2_rank=rank,pubchem_rank=rank,
    neural_cos=0.,neural_fp=0.,neural_std=0.,n_spectra=2,n_adducts=1))
   for stage in ['retrieved','shortlist','core_final','final']:
    for source in ['main','engine2']:
     traces.append(dict(molecule_id=mid,stage=stage,source=source,rank=rank,candidate_key=k,smiles=s,score=5.-rank))
   for model in ['public','v80']:
    for sid in range(2):spectrum.append(dict(molecule_id=mid,model=model,spectrum_id=f'{mid}_s{sid}',
     candidate_key=k,score=5.-rank,quality=1.+sid,adduct='[M+H]+'))
   windows.append(dict(molecule_id=mid,source='main',candidate_key=k,smiles=s,mass=16.0313+rank*.00001,truth_only=False))
  members.append(dict(molecule_id=mid,source='main',available=True,answer_present=True))
  members.append(dict(molecule_id=mid,source='pubchem',available=False,answer_present=None))
 f=pd.DataFrame(features)
 for name in ['neural_public','neural_ours','neural_candidate_features','frozen_candidate_evidence']:f.to_parquet(root/f'{name}.parquet',index=False)
 for name,rows in [('candidates',traces),('spectrum_scores',spectrum),('queries',queries),('effective_query_spectra',queries),('source_windows',windows),('source_membership',members)]:pd.DataFrame(rows).to_parquet(root/f'{name}.parquet',index=False)
 io.write_json(root/'evidence.json',dict(schema=1,complete=True,capture_ppm=100.,alternative_adducts=['[M+H]+','[M-H]-']))
 io.write_json(root/'priors.json',{k:{} for k in ['pop','spectral','natural_product']})
 io.write_json(root/'e004_candidate_inputs.json',dict(
  engine2={m:dict(smiles=smis) for m in labels.molecule_id},
  pubchem={m:dict(pc=smis) for m in labels.molecule_id},
  base_tail={m:smis for m in labels.molecule_id},
  fusion_overflow={m:[] for m in labels.molecule_id}))
 helpers=root/'helpers';helpers.mkdir()
 for c in ba.cells():
  if c['cell_type']!='code':continue
  for node in ast.walk(ast.parse(''.join(c['source']))):
   if not isinstance(node,ast.Assign) or not isinstance(node.value,ast.Constant) or not isinstance(node.value.value,str):continue
   for t in node.targets:
    if isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=='MODULES':
     (helpers/ast.literal_eval(t.slice)).write_text(node.value.value,encoding='utf-8')
    if isinstance(t,ast.Name) and t.id=='_physical':(helpers/'frag_rescore.py').write_text(node.value.value,encoding='utf-8')
 return root,labels


def config():return dict(seed=42,bootstrap_draws=20,tail_neural_weight=.75,
 ppm_windows=[5.,10.],offsets_ppm=[0.],alternative_adducts=['[M+H]+'],
 library_gates=[.78,.9],margin_gates=[.1,.5],minimum_source_votes=2,
 ablations=['remove_mass','remove_documentation','remove_physical','remove_v80_neural'])


def test_metrics_match_mrr_and_unknown_classes(diagnostic):
 root,labels=diagnostic
 per=bd.per_molecule(pd.read_csv(root/'final.csv'),labels)
 np.testing.assert_allclose(per.rr,[1.,.5,1/3,1/4])
 s=bd.summary(per);assert s['C1']['mrr25'] is None and s['all']['n']==4
 with pytest.raises(ValueError):bd.per_molecule(pd.concat([pd.read_csv(root/'final.csv')]*2),labels)


def test_funnel_does_not_claim_unobserved_source_absence(diagnostic,tmp_path):
 root,labels=diagnostic
 members=pd.read_parquet(root/'source_membership.parquet');members['answer_present']=None
 members.to_parquet(root/'source_membership.parquet',index=False)
 report=bd.retrieval_funnel(root,tmp_path/'funnel',config())
 assert report['stages']['source_mass_index']['unknown']==4
 assert report['stages']['final']['answer_present']==4


def test_aggregation_uses_same_candidates_and_preserves_full_cohort(diagnostic,tmp_path):
 root,labels=diagnostic
 report=bd.spectrum_aggregation(root,tmp_path/'aggregation',config())
 assert report['arms']['quality_weighted']['by_role']['report']['n']==2
 assert (tmp_path/'aggregation'/'individual_spectrum_neural_ranks.parquet').exists()
 assert report['arms']['control']['by_role']['report']['delta']==0


def test_mass_search_excludes_truth_only_rows_and_checks_capture(diagnostic,tmp_path):
 root,labels=diagnostic
 bank=pd.read_parquet(root/'source_windows.parquet');bank['truth_only']=True
 bank.to_parquet(root/'source_windows.parquet',index=False)
 bd.mass_robustness(root,tmp_path/'mass',config())
 assert not pd.read_parquet(tmp_path/'mass'/'mass_per_molecule.parquet').answer_retrieved.any()
 cfg=config();cfg['ppm_windows']=[200.]
 with pytest.raises(ValueError,match='exceeds'):bd.mass_robustness(root,tmp_path/'bad_mass',cfg)


def test_confidence_selection_uses_calibration_only(diagnostic,tmp_path):
 root,labels=diagnostic
 first=bd.confidence(root,tmp_path/'first',config())
 labels.loc[labels.role.eq('report'),'answer_key']='XXXXXXXXXXXXXX';labels.to_parquet(root/'labels.parquet',index=False)
 second=bd.confidence(root,tmp_path/'second',config())
 assert first['selected_rule']==second['selected_rule']
 assert first['rules']==second['rules']
 assert second['deployable'] is False


def test_actual_outer_replay_and_fidelity_gate(diagnostic,tmp_path):
 root,labels=diagnostic
 cfg=config();first=br.replay(root,tmp_path/'first',cfg)
 expected=pd.read_csv(root/'final.csv',dtype=str)
 pd.testing.assert_frame_equal(first,expected)
 report=br.ablations(root,tmp_path/'arms',cfg)
 assert report['control_fidelity'] is True
 changed=expected.copy();changed.loc[0,'smiles']='CCO;CCC;CC;C';changed.to_csv(root/'final.csv',index=False)
 with pytest.raises(ValueError,match='Control replay differs'):
  br.ablations(root,tmp_path/'mismatch',cfg)


def test_replay_missing_input_fails_before_execution(diagnostic,tmp_path,monkeypatch):
 root,_=diagnostic
 (root/'e004_candidate_inputs.json').unlink()
 monkeypatch.setattr(ba,'execute',lambda *a:pytest.fail('executed before preflight'))
 with pytest.raises(FileNotFoundError,match='Recover'):
  br.replay(root,tmp_path/'missing',config())


def test_replay_rejects_caught_physical_failure(diagnostic,tmp_path,monkeypatch):
 root,_=diagnostic; original=ba.execute
 def execute(index,ns):
  original(index,ns)
  if index==15:ns['PARALLAX_DIAGNOSTICS']={'error':'physical_overlay_failed','control_restored':True}
 monkeypatch.setattr(ba,'execute',execute)
 with pytest.raises(ValueError,match='Physical replay failed'):
  br.replay(root,tmp_path/'failed',config())
 assert not (tmp_path/'failed/replay.json').exists()


def test_replay_rejects_old_success_cache(diagnostic,tmp_path):
 root,_=diagnostic; out=tmp_path/'old';out.mkdir()
 io.write_json(out/'replay.json',dict(complete=True,contract={},physical={}))
 pd.read_csv(root/'final.csv').to_csv(out/'predictions.csv',index=False)
 with pytest.raises(ValueError,match='stale'):
  br.replay(root,out,config())


def test_cohort_streams_all_selected_spectra_and_removes_labels(tmp_path,monkeypatch):
 import os,shutil
 if os.name=='nt':monkeypatch.setattr(Path,'symlink_to',lambda self,target:shutil.copy2(target,self))
 rows=[]
 for s in ['C','CC','CCC','CCO','CCCC','CCCO']:
  for j in range(2):rows.append(dict(inchikey14=smiles_to_inchikey14(s),normalized_smiles=s,
   ingest_lib='enveda-fixture',precursor_mz=50.,adduct='[M+H]+',ionization_mode='positive',
   instrument_type='fixture',ms2_mzs=[10.,20.],ms2_normalized_intensities=[1.,.5],collision_energy_ev=[20]))
 train=tmp_path/'train.parquet';pd.DataFrame(rows).to_parquet(train,index=False)
 cfg=dict(seed=42,molecules=4,batch_rows=3)
 path=ba.cohort(train,tmp_path/'cohort',cfg)
 q=pd.read_parquet(path/'test.parquet')
 assert len(q)==8 and q.molecule_id.nunique()==4
 assert not {'normalized_smiles','inchikey14','molecular_formula'}&set(q)
 assert set(pd.read_parquet(tmp_path/'cohort'/'labels.parquet').role)=={'calibration','report'}
 assert ba.cohort(train,tmp_path/'cohort',cfg)==path



def test_runner_observes_original_process_without_package_namespace_collision(diagnostic,tmp_path):
 import os,subprocess,sys,base64
 root,labels=diagnostic
 (root/'source_windows.parquet').unlink();(root/'source_membership.parquet').unlink()
 work=tmp_path/'work';work.mkdir();code=work/'code';code.mkdir();inp=tmp_path/'input';inp.mkdir()
 pd.read_parquet(root/'queries.parquet').to_parquet(inp/'test.parquet',index=False)
 pd.DataFrame(dict(molecule_id=labels.molecule_id,smiles='C')).to_csv(inp/'sample_submission.csv',index=False)
 (code/'export_evidence.py').write_text((root/'helpers'/'export_evidence.py').read_text(encoding='utf-8'),encoding='utf-8')
 init="""import os,pandas as pd,numpy as np
from pathlib import Path
from types import SimpleNamespace
COMP='will_be_overridden'
ENG={};PC={};BASE={};ICE_SCORES={}
chem=SimpleNamespace(score_key=lambda s:'VNWKTOKETHGBQD')
metric_identity=lambda s:('VNWKTOKETHGBQD',0)
gl_of=lambda mid:{}
IS_RERUN=True
import time,subprocess
T0=time.time();SMOKE_N=12;n_err=0
subprocess.check_output=lambda *a,**k:'fixture GPU'
"""
 setup="""te=pd.read_parquet(Path(COMP)/'test.parquet')
P=SimpleNamespace(mass=np.array([16.0313]),smiles=np.array(['C']))
V=SimpleNamespace(run=lambda spectra,target:(SimpleNamespace(smiles=['C']),None,None,None,{}))
"""
 infer="""for mid,sub in te.groupby('molecule_id',sort=False):
 V.run([],16.0313)
 BASE[mid]=(['C'],['VNWKTOKETHGBQD'],0.)
pd.DataFrame({'molecule_id':list(te.molecule_id.unique()),'smiles':'C'}).to_csv('submission.csv',index=False)
ENG={mid:dict(smiles=[],keys=[]) for mid in BASE}
PREFUSION_LISTS={mid:['C'] for mid in BASE}
BASE_TAIL_CANDIDATES={mid:['C'] for mid in BASE};FUSION_OVERFLOW={}
for name in ['baseline_submission.csv','submission_reference.csv']:
 Path(name).write_bytes(Path('submission.csv').read_bytes())
for name in ['candidate_audit.json','experiment_audit.json']:
 Path(name).write_text('{}')
"""
 nodes=[dict(cell_type='code',source=['pass']) for _ in range(57)]
 nodes[4]['source']=[init];nodes[37]['source']=[setup];nodes[39]['source']=[infer]
 # Run actual original dependency cells, rather than replacing them with pass.
 original=None
 for c in ba.cells():
  if c['cell_type']!='code':continue
  for a in ast.walk(ast.parse(''.join(c['source']))):
   if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in a.targets):
    original=json.loads(base64.b64decode(ast.literal_eval(a.value)))
 for i in [28,50,52]:nodes[i]=original['cells'][i]
 # Install an upstream-only casmi package before the observer uses our retained helpers.
 upstream=tmp_path/'upstream';package=upstream/'casmi';package.mkdir(parents=True)
 (package/'__init__.py').write_text('UPSTREAM_ONLY=True\n',encoding='utf-8')
 nodes[36]['source']=[f"import sys\nsys.path.insert(0,{str(upstream)!r})\nimport casmi\nassert casmi.UPSTREAM_ONLY\n"]

 frozen=code/'frozen.ipynb';frozen.write_text(json.dumps(dict(cells=nodes)),encoding='utf-8')
 io.write_json(root/'audit_config.json',dict(capture_ppm=100.,alternative_adducts=['[M+H]+']))
 env=dict(os.environ,CASMI_AUDIT_OUT=str(root),CASMI_AUDIT_INPUT=str(inp),
  PYTHONPATH=str(Path(ba.__file__).resolve().parent.parent))
 result=subprocess.run([sys.executable,str(Path(ba.__file__).with_name('baseline_audit_runner.py')),str(frozen),'unused',str(work)],
  env=env,capture_output=True,text=True,encoding='utf-8',timeout=120)
 assert result.returncode==0,result.stdout+result.stderr
 assert len(pd.read_parquet(root/'trace'/'main_retrieved_m0.parquet'))==1
 assert io.read_json(work/'execution_receipt.json')['processed_molecules']==4
 assert any(s['status']=='replaced_observer' for s in io.read_json(root/'engine_stages.json'))
 assert io.read_json(work/'e004_verification.json')['experiment']=='E004'
 assert io.read_json(work/'experiment_verification.json')['same_run_control_reconstructed']
 stages={r['cell']:r for r in io.read_json(root/'engine_stages.json')}
 assert stages[50]['status']=='ok' and stages[52]['status']=='ok'
 assert stages[28]['status']=='diagnostic_path_preflight'



def test_mass_unknown_identities_are_bounds_not_misses(diagnostic,tmp_path):
 root,labels=diagnostic
 bank=pd.read_parquet(root/'source_windows.parquet');bank['candidate_key']=None
 bank['source_row']=bank.groupby(['molecule_id','source']).cumcount()
 bank.to_parquet(root/'source_windows.parquet',index=False)
 labels['exact_mass']=16.0313;labels.to_parquet(root/'labels.parquet',index=False)
 bd.mass_robustness(root,tmp_path/'bounded',config())
 result=pd.read_parquet(tmp_path/'bounded'/'mass_per_molecule.parquet')
 assert result.answer_retrieved.isna().all()
 assert result.recall_lower.eq(0).all() and result.recall_upper.eq(1).all()
 assert result.candidate_count.eq(4).all()


def test_other_branch_shortlist_proves_retrieval(diagnostic,tmp_path):
 root,labels=diagnostic
 trace=pd.read_parquet(root/'candidates.parquet')
 trace=trace[~(trace.stage.eq('retrieved')&trace.candidate_key.eq(labels.answer_key.iloc[0]))]
 trace.to_parquet(root/'candidates.parquet',index=False)
 bd.retrieval_funnel(root,tmp_path/'branches',config())
 result=pd.read_parquet(tmp_path/'branches'/'funnel.parquet')
 assert result[result.molecule_id.eq('m0')&result.stage.eq('retrieved')].answer_present.iloc[0]


def test_evidence_zip_reuse_and_path_escape(diagnostic,tmp_path):
 import zipfile
 root,labels=diagnostic
 archive=tmp_path/'valid.zip'
 with zipfile.ZipFile(archive,'w') as z:
  for name in ['evidence.json','labels.parquet']:z.write(root/name,name)
 first,_=bd.evidence(archive);second,_=bd.evidence(archive)
 assert first==second and (first/'unpacked.json').exists()
 unsafe=tmp_path/'unsafe.zip'
 with zipfile.ZipFile(unsafe,'w') as z:z.writestr('../escaped.txt','bad')
 with pytest.raises(ValueError,match='Unsafe'):bd.evidence(unsafe)
 assert not (tmp_path/'escaped.txt').exists()



def test_per_spectrum_evidence_matches_mean_and_resumes(diagnostic,monkeypatch):
 import sys,torch
 from types import SimpleNamespace
 root,labels=diagnostic
 q=pd.read_parquet(root/'queries.parquet')
 bad=q.iloc[[0]].copy();bad['spectrum_id']='invalid';bad['ms2_mzs']=[np.array([-1.])]
 pd.concat([q,bad],ignore_index=True).to_parquet(root/'queries.parquet',index=False)
 smis=['C','CC','CCC','CCO'];mapping={s:np.eye(4,dtype=np.float32)[i] for i,s in enumerate(smis)}
 def peaks(mz,it,prec,max_peaks):
  if mz[0]<0:raise ValueError('invalid spectrum')
  return np.zeros((4,2),np.float32),2
 feat=SimpleNamespace(peaks=peaks,structure=lambda s,n:(mapping[s],),
  metadata=lambda *a:(np.zeros(3,np.float32),0))
 class Toy:
  def encode_molecules(self,F):return F
  def encode_spectra(self,x,lengths,meta,adduct):
   z=torch.arange(1,5,dtype=torch.float32).repeat(len(x),1)
   return z,z*.1
 cfg=dict(fp_bits=4,max_peaks=4,min_peaks=1,temperature=2.,fp_score_weight=.5)
 monkeypatch.setitem(sys.modules,'neural_scores',SimpleNamespace(load_model=lambda *a:(Toy(),feat,cfg)))
 for file in ['neural_public.parquet','neural_ours.parquet']:
  f=pd.read_parquet(root/file);f['neural_score']=f.baseline_rank*.5125
  f.to_parquet(root/file,index=False)
 old_path=list(sys.path)
 try:
  ba.spectrum_scores(root,dict(PUB_BUNDLE='public',OURS_BUNDLE='v80'),{},device='cpu')
  assert len(io.read_json(root/'spectrum_parts'/'public_m0_rejected.json'))==1
  first=pd.read_parquet(root/'spectrum_scores.parquet')
  monkeypatch.setattr(Toy,'encode_spectra',lambda *a:pytest.fail('completed part recomputed'))
  ba.spectrum_scores(root,dict(PUB_BUNDLE='public',OURS_BUNDLE='v80'),{},device='cpu')
  pd.testing.assert_frame_equal(first,pd.read_parquet(root/'spectrum_scores.parquet'))
 finally:sys.path[:]=old_path



def test_pubchem_packed_smiles_reader_uses_offsets(tmp_path):
 strings=['C','CCO','CC(=O)O'];encoded=[s.encode('ascii') for s in strings]
 np.save(tmp_path/'pc_mass.npy',np.array([16.,46.,60.]))
 np.save(tmp_path/'pc_smiles.npy',np.frombuffer(b''.join(encoded),dtype=np.uint8))
 np.save(tmp_path/'pc_off.npy',np.array([0,1,4,11],np.int64))
 masses,reader=ba.source_store(tmp_path,'pc')
 assert len(masses)==len(reader)==3
 assert [reader[i] for i in range(3)]==strings



@pytest.mark.parametrize('old_code',[True,False])
def test_081_v2_setup_repairs_existing_code_without_publication(tmp_path,old_code):
 import os,subprocess,sys,shutil
 repo=Path(__file__).resolve().parents[1]
 nb=json.loads((repo/'notebooks'/'exp_081_baseline-execution-audit_v2.ipynb').read_text(encoding='utf-8'))
 setup=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and '[cell 02]' in ''.join(c['source']))
 repair=setup[setup.index('# exp_081: repair'):setup.index('print("[cell 02 done]')]
 code=tmp_path/'code';package=code/'casmi';package.mkdir(parents=True)
 for path in Path(ba.__file__).parent.glob('*.py'):shutil.copy2(path,package/path.name)
 if old_code:
  path=package/'baseline_diagnostics.py';text=path.read_text(encoding='utf-8')
  text=text.replace('from .sprint_data import ADDUCTS, SHIFTS\n','',1)
  text=text.replace('def neutral_mass(precursor,adduct):\n','def neutral_mass(precursor,adduct):\n    from .sprint_data import ADDUCTS,SHIFTS\n',1)
  path.write_text(text,encoding='utf-8')
  path=package/'baseline_audit_runner.py';text=path.read_text(encoding='utf-8')
  start=text.index("            text=''.join(cell['source'])")
  end=text.index('\n            if index==26:',start)
  original="            exec(compile(''.join(cell['source']),f'original_engine_cell_{index}','exec'),scope)"
  text=(text[:start]+original+text[end:]).replace('if index==54:','if index in (28,50,54):',1)
  path.write_text(text,encoding='utf-8')
 script=tmp_path/'setup.py';out=tmp_path/'out';out.mkdir()
 script.write_text('from pathlib import Path\nfrom casmi import sprint_io as sio\nOUT=Path('+repr(str(out))+')\n'+repair,encoding='utf-8')
 env=dict(os.environ,PYTHONPATH=str(code))
 result=subprocess.run([sys.executable,str(script)],env=env,capture_output=True,text=True,encoding='utf-8',timeout=120)
 assert result.returncode==0,result.stdout+result.stderr
 assert io.read_json(out/'runtime_repairs.json')['original_cell50_retained']
 fixed=(package/'baseline_audit_runner.py').read_text(encoding='utf-8')
 assert 'if index in (28,50,54):' not in fixed and 'if index==54:' in fixed
 assert "assert comp == os.path.realpath(os.environ['CASMI_AUDIT_INPUT'])" in fixed
