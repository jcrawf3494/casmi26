"""Regression tests for defects found in the executed exp_017/018/019 notebooks."""
import itertools
import json
from pathlib import Path
import types
import numpy as np
import pytest
from casmi import ownweights as ow,formula_model as fm,structure_decoder as sd

BOUNDS=dict(C=60,H=135,N=12,O=35,S=4,P=3,F=5,Cl=3,Br=2)


@pytest.mark.parametrize('formula',['C6H12O6','C8H10N4O2','C15H12O5','C20H30O2','C30H50O5','C40H60N4O10'])
def test_mass_join_reaches_carbon_counts_old_dfs_never_visited(formula):
    truth=fm.parse_formula(formula);mass=float(truth@fm.MASS)
    results,meta=fm.enumerate_formulas(mass,20.,BOUNDS,20000,16384)
    assert any(np.array_equal(c,truth) for _,c,_ in results)
    assert not meta['truncated']
    assert all(abs(m-mass)<=mass*20e-6+1e-9 for _,_,m in results)


def test_mass_join_matches_independent_exhaustive_small_bounds():
    limits=dict(C=3,H=10,N=1,O=2,S=0,P=1,F=1,Cl=0,Br=0)
    mass=60.;ppm=500000.
    actual,meta=fm.enumerate_formulas(mass,ppm,limits,10000,10000)
    expected=set()
    for counts in itertools.product(*(range(limits[e]+1) for e in fm.ELEMENTS)):
        c,h,n,o,s,p,f,cl,br=counts
        m=float(np.array(counts)@fm.MASS)
        if c>=1 and 2*c+2+n+p-h-f-cl-br>=0 and mass*(1-ppm*1e-6)<=m<=mass*(1+ppm*1e-6):
            expected.add(tuple(counts))
    assert {tuple(c) for _,c,_ in actual}==expected
    assert not meta['truncated']
    capped,capmeta=fm.enumerate_formulas(mass,ppm,limits,10000,1)
    assert len(capped)==1 and capmeta['candidate_truncated']
    assert capmeta['total_candidates']==len(expected) and not capmeta['search_truncated']


def test_no_metadata_factory_is_identical_for_fit_and_evaluation():
    cfg=dict(n_bins=8,hidden=16,dropout=0.,fp_bits=16,heads=4,layers=1)
    a=ow.fingerprint_model('peak_no_meta',cfg);b=ow.fingerprint_model('peak_no_meta',cfg)
    b.load_state_dict(a.state_dict())
    assert not a.metadata and not b.metadata and not a.pool
    assert ow.fingerprint_model('peak_meta_singlepool',cfg).metadata
    assert ow.fingerprint_model('peak_meta_multipool',cfg).pool


def test_report_calibration_uses_frozen_temperature_not_report_selection():
    fitted=ow.calibrate_temperature(np.array([[2.,-2.]]),np.array([[1.,0.]]))
    report=ow.calibration_metrics(np.array([[2.,-2.]]),np.array([[0.,1.]]),fitted['temperature'])
    assert report['temperature']==fitted['temperature']
    assert report['ece']>.9


def test_corruption_does_not_erase_new_false_positives():
    class Fixed:
        def random(self,n):return np.full(n,.05)
    out=sd.realistic_corruption([0.,1.],[.1,.1],[.8,.8],Fixed())
    np.testing.assert_array_equal(out,[1.,0.])


def test_soft_training_inputs_match_empirical_probability_domain():
    y=np.array([[0,1],[1,0],[0,1],[1,0]])
    p=np.array([[.2,.7],[.8,.1],[.2,.7],[.8,.1]])
    profile=sd.soft_error_profile(y,p)
    np.testing.assert_allclose(sd.sample_soft_fingerprint([0,1],profile,np.random.default_rng(4)),[.2,.7])


def test_tokenizer_refuses_silent_truncation():
    with pytest.raises(ValueError,match='max_len'):sd.encode_smiles('CCCCCCCC',5)


def test_prefix_budget_handles_halogen_and_aromatic_boundaries():
    assert sd.formula_prefix_allowed('Cc1ccccc1',fm.parse_formula('C7H8'))
    assert sd.formula_prefix_allowed('CCl',fm.parse_formula('CH3Cl'))
    assert sd.formula_prefix_allowed('C',fm.parse_formula('HCl'))
    assert not sd.formula_prefix_allowed('CCC',fm.parse_formula('C2H6O'))
    assert not sd.formula_prefix_allowed('N',fm.parse_formula('C2H6O'))


def test_beam_rejects_early_wrong_formula_eos_and_keeps_live_path():
    import torch
    cfg=dict(fp_bits=4,embed=4,hidden=8,layers=1)
    model=sd.torch_decoder(cfg)
    def forward(self,tokens,fp,formula):
        out=torch.full((len(tokens),tokens.shape[1],len(sd.TOKENS)),-100.)
        step=tokens.shape[1]-1
        token=['C','C','O'][step] if step<3 else '<eos>'
        out[:,-1,sd.STOI[token]]=10.
        out[:,-1,sd.EOS]=11.  # tempt the search to finish too early
        return out
    model.forward=types.MethodType(forward,model)
    proposals=model.propose(torch.zeros(1,4),torch.zeros(1,9),1,7,1.,fm.parse_formula('C2H6O'))
    assert proposals and proposals[0][0]=='CCO'
    assert model.proposal_diagnostics['eos_attempts']>model.proposal_diagnostics['formula_eos']


def test_unknown_adduct_cannot_silently_become_neutral_mass():
    assert np.isnan(ow.neutral_mass(100.,'[unsupported]'))
    assert ow.structure_mass('CCO')==pytest.approx(46.041864812,abs=1e-6)


def test_decoder_selects_checkpoint_by_calibration_loss(tmp_path):
    import torch
    cfg=dict(seed=42,fp_bits=16,radius=2,embed=8,hidden=16,layers=1,max_len=20,
             epochs=1,batch_size=2,lr=.001,weight_decay=0.,clean_fraction=.5,
             clip_grad=1.,checkpoint_seconds=100000)
    records=[dict(key=s,smiles=s,fp=ow.fingerprint(s,16),formula=fm.parse_formula(f).astype('float32'))
             for s,f in [('CCO','C2H6O'),('CCN','C2H7N'),('CCC','C3H8')]]
    profile=sd.soft_error_profile(np.stack([r['fp'] for r in records[:2]]),np.stack([r['fp']*.8+.1 for r in records[:2]]))
    best=sd.fit_decoder(records[:2],records[2:],{'CCC':records[2]['fp']*.8+.1},profile,cfg,tmp_path,'cpu')
    checkpoint=torch.load(best,weights_only=False)
    assert np.isfinite(checkpoint['validation_loss'])
    assert (tmp_path/'decoder_last.ckpt').exists()
    resumed=sd.fit_decoder(records[:2],records[2:],{'CCC':records[2]['fp']*.8+.1},profile,cfg,tmp_path,'cpu')
    assert resumed==best


def test_revision_notebooks_are_syntactically_valid_and_isolate_outputs():
    import ast
    root=Path(__file__).resolve().parents[1]
    # exp_018 was rewritten as v3 (2026-11-07): report fold 4, long-format output and
    # per-candidate spectral features. exp_017 is v3 and exp_019 is still v2.
    versions = {17: 3, 18: 3, 19: 2}
    for number in (17,18,19):
        version=versions[number]
        path=next((root/'notebooks').glob(f'exp_0{number}_*_v{version}.ipynb'))
        nb=json.loads(path.read_text(encoding='utf-8'))
        for i,cell in enumerate(nb['cells']):
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']),filename=f'{path.name}:{i}')
        config=''.join(nb['cells'][2]['source']);setup=''.join(nb['cells'][3]['source'])
        squashed=setup.replace(' ','')
        if number==17:
            assert "'revision': 'v3'" in config
            assert 'ev.prepare_run(CONFIG,CASMI_STAMP,paths,UP)' in setup
        else:
            assert f"revision='v{version}'" in config.replace(' ','')
            assert "/CONFIG['revision']" in squashed
