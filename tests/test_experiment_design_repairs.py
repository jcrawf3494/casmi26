"""Real chemistry, cache isolation, paired training and decision regressions."""
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from casmi import ownweights as ow, parallel_avenues as pa, training_runtime as tr
from casmi import experiment_validation as ev, audited_experiments as ae


def test_complete_edits_reach_bonds_after_old_256_cutoff():
    analog = 'CC(C)CCCC(C)CCCC(C)CCCC(C)CCCC(C)CCCC(C)CCO'
    target = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(analog)) - 2*1.00782503223
    proposals, diag = pa.mass_filtered_edits([analog], target, 20, 256, return_diagnostics=True)
    assert diag['raw_edits'] > 256
    assert diag['operations']['bond_order'] >= 28  # tautomer dedupe can merge raw edits
    assert len(proposals) == 28
    assert diag['unique_before_cap'] == 28
    assert len({key for key, _ in proposals}) == len(proposals)
    assert all(abs(ow.structure_mass(smi)-target) <= target*20e-6 for _,smi in proposals)
    capped, limited = pa.mass_filtered_edits([analog], target, 20, 3, return_diagnostics=True)
    assert capped == proposals[:3]
    assert limited['unique_before_cap'] == 28 and limited['proposal_truncated']
    with pytest.raises(ValueError, match='Raw edit caps'):
        pa.one_edit_smiles(analog, max_raw=256)


def test_no_file_hashing_or_content_addressed_run_identity_remains():
    # rules.md §0.9: no file digests, no checksums, no digest-named run directories. The two
    # helpers that produced them are gone, and the module must not reach for hashlib again.
    assert not hasattr(ev, 'file_digest') and not hasattr(ev, 'run_identity')
    source = Path(ev.__file__).read_text(encoding='utf-8')
    for banned in ('hashlib', 'sha256', 'blake2b', 'md5', 'hashing input'):
        assert banned not in source, f'{banned} is back in experiment_validation'


def test_cache_requires_unique_exact_report_keys():
    ev.validate_cached_rows([{'key':'a'}], ['a','b'])
    for rows, complete in [([{'key':'a'}],True), ([{'key':'c'}],False),
                           ([{'key':'a'},{'key':'a'}],False)]:
        with pytest.raises(ValueError): ev.validate_cached_rows(rows,['a','b'],complete)


def _setup_paths(tmp_path):
    from types import SimpleNamespace
    for filename in ('train.parquet','canonical_keys.parquet','fold_assignments.parquet','canonical_keys.meta.json'):
        (tmp_path/filename).write_text('synthetic input',encoding='utf-8')
    return SimpleNamespace(TRAIN_PARQUET=tmp_path/'train.parquet',CKPTS=tmp_path/'ckpts')


def test_run_directory_is_a_plain_timestamp_and_records_inputs_by_path(tmp_path):
    import json as _json, re as _re
    paths=_setup_paths(tmp_path)
    cfg=dict(exp_id='exp_020',revision='v2',max_analogs=16)
    out=ev.prepare_run(cfg,'code',paths,tmp_path)
    # the directory is ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>, never a content digest
    assert _re.fullmatch(r'\d{8}-\d{4}', out.name), out.name
    assert out.parent.name=='v2' and out.parent.parent.name=='exp_020'
    assert cfg['source_stamp']==out.name
    identity=_json.loads((out/'run_identity.json').read_text())
    # inputs are named by path, which is what says what the run was built from
    assert identity['inputs']['train']==str(paths.TRAIN_PARQUET)
    assert identity['code_stamp']=='code'
    assert set(identity['inputs'])=={'train','keys','folds','key_metadata'}
    # nothing anywhere in the run record is a 64-char digest, and no checksum file is written
    assert not any(p.suffix=='.sha256' for p in out.rglob('*'))
    assert not any(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)
                   for v in identity['inputs'].values())


def test_setup_rerun_reuses_the_directory_and_refuses_a_changed_config_in_it(tmp_path):
    paths=_setup_paths(tmp_path)
    cfg=dict(exp_id='exp_020',revision='v2',max_analogs=16)
    first=ev.prepare_run(cfg,'code',paths,tmp_path)
    # re-running Setup is idempotent: the same minute, the same run, the same directory
    assert ev.prepare_run(cfg,'code',paths,tmp_path)==first
    # but it must not quietly relabel that directory as a different run's
    with pytest.raises(ValueError, match='same minute'):
        ev.prepare_run(dict(cfg,max_analogs=32),'code',paths,tmp_path)


def test_prepare_run_names_a_missing_input_instead_of_hashing_it(tmp_path):
    paths=_setup_paths(tmp_path)
    (tmp_path/'fold_assignments.parquet').unlink()
    with pytest.raises(FileNotFoundError, match='folds'):
        ev.prepare_run(dict(exp_id='exp_020',revision='v2'),'code',paths,tmp_path)


def test_report_sampling_is_seeded_and_full_fold_is_explicit():
    groups = [(f'{c}{i:03d}',pd.DataFrame({'novelty':[c]}))
              for c in ('C1','C2','C3') for i in range(100)]
    cfg=dict(report_seed=42,max_report_per_class=10,min_report_per_class=1)
    a,pop = ev.sample_report(groups,cfg)
    b,_ = ev.sample_report(list(reversed(groups)),cfg)
    assert [k for k,_ in a] == [k for k,_ in b]
    assert len(a) == 30 and pop == dict(C1=100,C2=100,C3=100)
    assert [k for k,_ in a[:10]] != [f'C1{i:03d}' for i in range(10)]
    assert len(ev.sample_report(groups,{**cfg,'max_report_per_class':None})[0]) == 300


def test_fallback_never_overfills_and_excludes_report_truth():
    fallback=[dict(key=ow.smiles_to_inchikey14('C'*i),smiles='C'*i,mass=ow.structure_mass('C'*i)) for i in range(1,31)]
    records=[dict(key='report',mass=80.)]
    full=[r['smiles'] for r in fallback[:25]]
    assert ev.fill_predictions({'report':full},records,fallback)['report'] == full
    result=ev.fill_predictions({'report':['CC','CC']},records,fallback)['report']
    assert len(result)==len({ow.smiles_to_inchikey14(s) for s in result})==25
    with pytest.raises(ValueError,match='exclude report'):
        ev.fill_predictions({},[dict(key=fallback[0]['key'],mass=80.)],fallback)


def test_low_ece_does_not_imply_probability_skill_or_automatic_rejection():
    labels=np.zeros((20,100)); labels[:,:4]=1
    constant=np.full_like(labels,.04)
    base,_=ev.probability_scores(labels,constant)
    assert base['ece']==pytest.approx(0)
    good,_=ev.probability_scores(labels,labels*.8+.1)
    assert good['bce'] < base['bce']
    # Equal paired arms yield an interval crossing a positive gain target only
    # when uncertainty warrants it; low baseline ECE is not an acceptance floor.
    interval=ev.paired_interval(np.full((3,100),.008),np.full((3,100),.009),draws=50,relative=True)
    assert interval['estimate']==pytest.approx(1/9)
    assert ev.gate_intervals([(interval,.02)])=='SUPPORTED'
    assert ev.gate_intervals([(dict(ci95=[-.03,.04]),.02)])=='INCONCLUSIVE'
    assert ev.gate_intervals([(dict(ci95=[-.03,-.01]),.02)])=='REJECTED'
    assert ev.gate_intervals([(interval,.02)],False)=='INCONCLUSIVE'
    floor=ev.paired_interval(np.zeros((3,10)),np.zeros((3,10)),relative=True)
    assert ev.gate_intervals([(floor,.02)])=='INCONCLUSIVE'


def test_nine_of_two_hundred_is_inconclusive_against_five_percent():
    result=ev.recall_interval([1]*9+[0]*191)
    assert result['rate']==.045
    assert result['ci95'][0] < .05 < result['ci95'][1]
    assert ev.gate_intervals([(result,.05)])=='INCONCLUSIVE'


def small_data():
    cfg=dict(seed=42,fp_bits=32,radius=2,n_bins=16,bin_da=1.,max_peaks=4,max_spectra=1,
             hidden=8,heads=2,layers=1,dropout=.1,batch_size=2,eval_batch=2,epochs=1,
             lr=.001,weight_decay=0.,rank_weight=1.,bit_weight=0.,candidate_ppm=1e6,
             decoys=4,clip_grad=1.,checkpoint_seconds=1e6,selection_policy='fixed_epochs')
    records=[]
    for i,smi in enumerate(['CCO','CCN','CCC','CCF','CCCl','CCBr']):
        group=pd.DataFrame([dict(normalized_smiles=smi,precursor_mz=ow.structure_mass(smi)+1.007276,
            adduct='[M+H]+',instrument_type='timsTOF',ionization_mode='positive',
            collision_energy_ev=[20],ms2_mzs=[15.,25.],ms2_normalized_intensities=[1.,.5])])
        records.append(dict(key=ow.smiles_to_inchikey14(smi),smiles=smi,fp=ow.fingerprint(smi,32),
             mass=ow.structure_mass(smi),pool_id=i,novelty='C2',features=ow.featurize_group(group,cfg)))
    return cfg,records


def test_paired_mlp_arms_share_initialization_batches_and_dropout(tmp_path):
    import torch
    torch.set_num_threads(1)
    cfg,records=small_data()
    paths=[tr.fit_arm(name,records[:4],records,records[4:],cfg,tmp_path/name,'cpu')
           for name in ('control_merged','calibrated_mlp')]
    weights=[torch.load(p,weights_only=False)['model'] for p in paths]
    assert all(torch.equal(weights[0][key],weights[1][key]) for key in weights[0])


def test_mid_epoch_resume_matches_uninterrupted_training(tmp_path,monkeypatch):
    import torch
    torch.set_num_threads(1)
    cfg,records=small_data();cfg['checkpoint_seconds']=0
    baseline=tr.fit_arm('calibrated_mlp',records[:4],records,records[4:],cfg,tmp_path/'baseline','cpu')
    save=ow.atomic_torch
    def crash_after_save(payload,path):
        save(payload,path)
        if payload.get('detail',{}).get('epoch_state'):
            raise RuntimeError('simulated runtime loss')
    with monkeypatch.context() as patch:
        patch.setattr(ow,'atomic_torch',crash_after_save)
        with pytest.raises(RuntimeError,match='runtime loss'):
            tr.fit_arm('calibrated_mlp',records[:4],records,records[4:],cfg,tmp_path/'resume','cpu')
    resumed=tr.fit_arm('calibrated_mlp',records[:4],records,records[4:],cfg,tmp_path/'resume','cpu')
    a,b=[torch.load(p,weights_only=False)['model'] for p in (baseline,resumed)]
    assert all(torch.equal(a[key],b[key]) for key in a)


def test_auxiliary_only_changes_label_source_and_step_count_matches(tmp_path):
    import torch
    from casmi import parallel_train as pt
    torch.set_num_threads(1)
    cfg,records=small_data();cfg['extra_bit_weight']=1.;cfg['bit_weight']=.5
    rows=[dict(r) for r in records];rows[-1]['pool_id']=None
    for arm in ('repeat_eligible','pool_excluded'):
        best=pt.fit_aux_arm(arm,rows,records,records[-2:],cfg,tmp_path,'cpu')
        assert best.exists()
    left=pd.read_csv(tmp_path/'repeat_eligible_epochs.csv')
    right=pd.read_csv(tmp_path/'pool_excluded_epochs.csv')
    assert left.steps.tolist()==right.steps.tolist()==[3]


def test_model_stages_score_save_and_decide_on_cpu(tmp_path):
    import torch
    torch.set_num_threads(1)
    cfg,records=small_data()
    cfg.update(exp_id='exp_017',training_seeds=[42],arms=['control_merged','calibrated_mlp','bit_only_mlp'],
        bit_weight=.5,bit_top_k=8,bootstrap_seed=1,bootstrap_draws=20,
        min_relative_loss_gain=.02,max_c2_loss=.02,tier='Good',min_training_seeds=3,
        decision_min_per_class=1,max_missing_mass_fraction=.01)
    for row,cls in zip(records[-3:],('C1','C2','C3')):row['novelty']=cls
    data=dict(train=records[:3],cal=records[:3],report=records[-3:],pool=records,
        prior=ev.prevalence(records[:3]),scope=dict(report_mass=dict(missing_mass_molecules=0)),
        fallback=[dict(key=ow.smiles_to_inchikey14('C'*i),smiles='C'*i,mass=ow.structure_mass('C'*i)) for i in range(1,31)])
    best=ae.train_models(data,cfg,tmp_path,'cpu')
    evaluation=ae.evaluate_models(data,cfg,tmp_path,best,'cpu')
    result=ae.decide_models(evaluation,data,cfg,tmp_path)
    assert result['verdict']=='INCONCLUSIVE'
    assert len(result['arms'])==3
    assert (tmp_path/'metrics.json').exists()
    for arm in cfg['arms']:
        rows=pd.read_parquet(tmp_path/'seed_42'/f'{arm}_report.parquet')
        assert all(len(p)==25 for p in rows.predictions)


def test_analog_stages_resume_and_record_pre_cap_coverage(tmp_path):
    cfg=dict(source_stamp='test',n_bins=32,bin_da=1.,max_peaks=8,max_spectra=1,
        signature_flush=5,mass_gap=200.,max_analogs=2,proposal_ppm=20.,proposal_limit=256,
        atom_choices=(6,7,8,9,16,17),bench_queries=5,query_flush=1,
        recall_ks=(32,128,256),min_proposal_recall=.05,tier='Good',
        decision_min_per_class=1,max_missing_mass_fraction=.01)
    def group(smi,cls):
        return pd.DataFrame([dict(normalized_smiles=smi,novelty=cls,instrument_type='timsTOF',
            precursor_mz=ow.structure_mass(smi)+1.007276,adduct='[M+H]+',
            ms2_mzs=[15.,25.],ms2_normalized_intensities=[1.,.5])])
    training=[(ow.smiles_to_inchikey14('C'*i),group('C'*i,'C2')) for i in range(1,31)]
    report=[(ow.smiles_to_inchikey14(smi),group(smi,cls)) for smi,cls in [('CCO','C1'),('CCN','C2'),('CCF','C3')]]
    data=dict(train_groups=training,report_groups=report,scope={})
    meta,sig=ae.analog_signatures(data,cfg,tmp_path)
    rows=ae.generate_edits(data,meta,sig,cfg,tmp_path)
    again=ae.generate_edits(data,meta,sig,cfg,tmp_path)
    assert rows==again
    result=ae.evaluate_edits(data,rows,meta,cfg,tmp_path)
    assert result['verdict']=='INCONCLUSIVE'
    assert result['proposal_recall']['256']['C2+C3']['n']==2
    assert (tmp_path/'query_diagnostics.parquet').exists()


def test_new_notebooks_config_and_syntax_are_consistent():
    from casmi import stamp
    root=Path(__file__).resolve().parents[1]
    for number,version in [(17,3),(20,2),(21,3)]:
        path=next((root/'notebooks').glob(f'exp_{number:03d}_*_v{version}.ipynb'))
        nb=json.loads(path.read_text(encoding='utf-8'))
        # Their cell 00 must still match the modules it carries (the precheck's test). Adding a new
        # module to src/casmi/ does not make an old notebook stale: rules.md §1.3b.8, no re-stamping.
        assert stamp.staleness(nb) is None, stamp.staleness(nb)
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
                assert not cell['outputs'] and cell['execution_count'] is None
        config_node=next(n.value for n in ast.parse(''.join(nb['cells'][2]['source'])).body
                         if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in n.targets))
        cfg=ast.literal_eval(config_node)
        assert json.loads(json.dumps(cfg))==json.loads((root/'configs'/f'exp_{number:03d}.yaml').read_text())
        actual=ev.configure(dict(cfg))
        assert actual['max_train_keys'] is None
        assert actual['train_folds']==(0,1,2)
        assert 'not a known-library' in ev.PROXY_NOTE.lower()
