"""Local helper smoke tests. Run via PYTHONPATH=src pytest tests/test_exp014_015.py."""
import numpy as np
import pandas as pd
import torch
from casmi import analog as an, fp_ranker as fp
from casmi.metric import smiles_to_inchikey14, mrr_at_25

def test_formula_mass():
    assert abs(an.formula_mass('C2H6O')-46.0418648)<0.0001
    assert np.isnan(an.formula_mass('??'))
    assert abs(an.neutral_mass(47.049141,'[M+H]+',{'[M+H]+':(1.007276,1)})-46.041865)<1e-4
    assert np.isnan(an.neutral_mass(47.049141,'[M+X]+',{'[M+H]+':(1.007276,1)}))

def test_representative_instrument_and_richness():
    d=pd.DataFrame({'ckey':['a','a','a','b'], 'instrument_type':['Orbitrap','timsTOF','timsTOF','QTOF'],
                    'num_peaks':[1000,10,25,50]})
    reps=an.choose_representatives(d)
    assert len(reps)==2 and reps.iloc[0].num_peaks==25

def test_precise_propagation_and_metric():
    rep=pd.DataFrame({'normalized_smiles':['CCO']})
    pool=pd.DataFrame({'ckey':['a','b'],'normalized_smiles':['CCO','c1ccccc1']})
    repfp=an.fingerprints(rep,2048,2)
    fps=an.fingerprints(pool,2048,2)
    s=an.propagate([(0,0.8)],rep,repfp,fps,[0,1],3)
    assert abs(s[0]-0.8**3)<1e-7
    assert s[1]<s[0]
    ranked=an.rank_scores(s,[0,1],pool,[],n=25)
    assert mrr_at_25({'q':ranked},{'q':'CCO'})['all']==1.0
    assert smiles_to_inchikey14('OCC')==smiles_to_inchikey14('CCO')

def test_fingerprint_cross_entropy_and_decoys():
    slate=fp.make_decoys(4,np.array([1,2,3,4]),63,np.random.default_rng(42))
    assert len(slate)==64 and slate[0]==4 and 4 not in slate[1:]
    z=torch.ones((2,4),dtype=torch.float32)
    f=torch.tensor([[[1.,0,0,0],[0,1,1,0]],[[0,0,1,0],[1,1,1,1]]])
    logits=fp.centred_dot(z,f)
    assert logits.shape==(2,2) and torch.allclose(logits.mean(1),torch.zeros(2))
    model=fp.torch_model(8,4,16,0.)
    assert model(torch.ones((2,8))).shape==(2,4)

def test_mass_array_fallback_is_neutral():
    shifts={'[M+H]+':(1.007276,1)}
    d=pd.DataFrame({'molecular_formula':['C2H6O',None],'precursor_mz':[47.049141,47.049141],
                    'adduct':['[M+H]+','[M+H]+']})
    m,n_formula=an.mass_array(d,shifts)
    assert n_formula==1 and abs(m[0]-m[1])<1e-4          # fallback lands in the same ppm window
    raw,_=an.mass_array(d)
    assert abs(raw[1]-m[1])>1.0                          # without shifts it is a proton off

def test_c3_pool_exclusion():
    t=pd.DataFrame({'ckey':['c1','c2','c3'],'normalized_smiles':['CCO','CCN','CCC'],
                    'precursor_mz':[46.,45.,44.],'molecular_formula':['C2H6O','C2H7N','C3H8']})
    pool=an.make_pool(t,{'c1','c2'})
    assert len(pool)==2 and 'c3' not in set(pool.ckey)

def test_screening_resume(tmp_path):
    d = pd.DataFrame({'ms2_mzs':[[10.,20.],[10.,30.]],
                      'ms2_normalized_intensities':[[1.,0.3],[1.,0.2]]})
    cfg={'screen_chunk':1,'screen_peaks':4,'screen_bin_da':0.5,'max_fragment_mz':200.,
         'analog_da':200.,'screen_k':2}
    m=np.array([46.,47.])
    a=an.screening_index_resume(d,m,cfg,tmp_path)
    b=an.screening_index_resume(d,m,cfg,tmp_path)
    assert a.shape==b.shape and a.shape[0]==2 and (a!=b).nnz==0
    candidates=an.shortlist_csr(a,m,d.iloc[0],46.,cfg)
    assert len(candidates)==2 and set(candidates)=={0,1}
