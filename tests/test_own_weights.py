"""No competition parquet/GPU needed; guards against leakage and API drift."""
import numpy as np
import pandas as pd
import pytest
from casmi import ownweights as ow,formula_model as fm,structure_decoder as sd


def test_frozen_folds_disjoint_and_canonical():
    fold=pd.DataFrame({'canonical_key':['a','b','c','d','e'],
                       'fold':[0,1,2,3,4],'novelty':['C1','C2','C3','C2','C1']})
    train=pd.DataFrame({'canonical_key':['a','a','b','c','d','e']})
    d,f=ow.select_split(fold,train)
    assert set(d[d.role=='report'].canonical_key)=={'c'}
    assert set(d[d.role=='train'].canonical_key)=={'a','b','d'}
    assert set(d[d.role=='calibration'].canonical_key)=={'e'}
    with pytest.raises(ValueError):ow.select_split(fold,train,report_fold=1)


def test_collision_energy_is_list_and_missing_explicit():
    x=ow.ce_features([20.,40.,60.])
    assert x.shape==(6,) and x[0]==1 and x[2]==pytest.approx(.4)
    assert np.all(ow.ce_features(None)==0)
    assert np.all(ow.ce_features([])==0)
    row={'adduct':'[M+H]+','instrument_type':'timsTOF','ionization_mode':'positive','collision_energy_ev':[25,35]}
    assert len(ow.metadata_features(row))==23


def test_precise_peak_view_and_empty_guard():
    m,v=ow.peak_features([20.001,20.002],[1.,.5],500.,4)
    assert m.shape==(4,17) and int(v.sum())==2
    assert not np.array_equal(m[0],m[1])
    x,mask=ow.peak_features([],[],500.,4)
    assert not mask.any() and np.all(x==0)


def test_negative_counts_no_repeats_or_positive_in_negative():
    rng=np.random.default_rng(42)
    ids,n=ow.distinct_decoys(10,[10,3,3,8,3],63,rng)
    assert n==2 and len(ids)==64
    assert set(ids[:3])=={10,3,8} and np.all(ids[3:]==-1)


def test_logits_mask_variable_length_and_bit_calibration():
    import torch
    log=ow.candidate_logits(torch.tensor([[.2,-.1]]),torch.eye(2),torch.tensor([[0,1,-1]]))
    assert log.shape==(1,3) and log[0,-1]<-1e8
    cal=ow.calibrate_temperature(np.array([[2.,-1.]]),np.array([[1.,0.]]))
    assert cal['temperature']>0 and np.isfinite(cal['ece'])


def test_torch_mlp_and_peak_encoder_forward_backprop():
    import torch
    cfg=dict(n_bins=8,hidden=16,dropout=0.,fp_bits=16,heads=4,layers=1)
    Hist,Peak=ow.torch_models(cfg)
    b={'hist':torch.rand(2,2,16),'peaks':torch.rand(2,2,8,17),
       'peak_mask':torch.ones(2,2,8,dtype=torch.bool),
       'spec_mask':torch.ones(2,2,dtype=torch.bool),
       'meta':torch.rand(2,2,23)}
    for model in (Hist(),Peak(False,False),Peak(True,True)):
        z,r=model(b)
        assert z.shape==r.shape==(2,16)
        (z.square().mean()+r.square().mean()).backward()


def test_formula_enumerator_never_inserts_answer():
    x,meta=fm.enumerate_formulas(46.041865,20.,{'C':5,'H':14,'N':0,'O':3,'S':0,'P':0,'F':0,'Cl':0,'Br':0},
                                 max_nodes=100000,max_candidates=1000)
    assert any(np.array_equal(comp,np.array([2,6,0,1,0,0,0,0,0])) for _,comp,_ in x)
    z,meta=fm.enumerate_formulas(46.041865,20.,{'C':0},10,10)
    assert not z
    assert fm.parse_formula('Xe2') is None


def test_formula_softmax_and_selection():
    import torch
    m=fm.scorer_model(8)
    z=m(torch.randn(4,17)).squeeze(-1)
    loss=fm.batch_formula_loss(z,1)
    loss.backward()
    assert float(loss.item())>=0
    items=[('CH4',np.ones(9),16),('C2H6',np.ones(9),30)]
    assert fm.pick_candidates(items,[.1,.2],1)[0]['formula']=='C2H6'


def test_decoder_tokenizer_and_noise_is_one_molecule_not_augmented_identity():
    import torch
    cfg=dict(fp_bits=16,embed=8,hidden=16,layers=1)
    m=sd.torch_decoder(cfg)
    tokens=sd.encode_smiles('CCO',10)
    logits=m(torch.tensor(tokens[None,:-1]),torch.rand(1,16),torch.rand(1,9))
    assert logits.shape==(1,9,len(sd.TOKENS))
    d=sd.decode_tokens(tokens)
    assert d=='CCO'
    fp=np.zeros(16,dtype=np.float32)
    assert sd.realistic_corruption(fp,np.ones(16),np.zeros(16),np.random.default_rng(42)).sum()==16


def test_train_only_oof_error_rates():
    a=np.array([[0.,1.],[1.,0.],[0.,1.]])
    b=np.array([[.2,.8],[.4,.7],[.8,.1]])
    fp,fn=sd.error_profile(a,b)
    assert fp.shape==fn.shape==(2,) and np.all((fp>=0)&(fn>=0))


def test_official_metric_identity():
    from casmi.metric import mrr_at_25
    z=mrr_at_25({'x':['CCO']},{'x':'CCO'},{'x':'C3'})
    assert z['C3']==z['all']==1.


def test_conflicting_fold_rows_are_rejected_before_deduplication():
    folds=pd.DataFrame({'canonical_key':['a','a'],'fold':[0,2],'novelty':['C1','C1']})
    train=pd.DataFrame({'canonical_key':['a']})
    with pytest.raises(ValueError,match='crosses folds'):
        ow.select_split(folds,train)


def test_neutral_mass_uses_multiple_adduct_observations():
    g=pd.DataFrame({'precursor_mz':[101.007276,122.989218],
                    'adduct':['[M+H]+','[M+Na]+']})
    assert ow.group_neutral_mass(g)==pytest.approx(100.0,abs=1e-6)
    assert ow.adduct_charge('[M+2H]2+')==2


def test_formula_hypotheses_have_normalized_log_priors():
    candidates=[('CH4',np.ones(9),16.),('C2H6',np.ones(9),30.)]
    chosen=fm.pick_candidates(candidates,[1.,0.],2)
    assert chosen[0]['formula']=='CH4'
    assert chosen[0]['score']>chosen[1]['score']
    assert np.exp([x['score'] for x in chosen]).sum()==pytest.approx(1.)


def test_formula_fragment_loss_scales_with_precursor_charge():
    spectra=pd.DataFrame({'ms2_mzs':[[500.-18.010565/2]],
                          'ms2_normalized_intensities':[[1.]],
                          'precursor_mz':[500.], 'adduct':['[M+2H]2+']})
    evidence=fm.fragment_evidence(spectra,np.zeros(9))
    assert evidence[0]==pytest.approx(1.)


def test_solvent_adducts_and_water_loss_have_a_usable_neutral_mass():
    """The seven-label table dropped these three test adducts; exp_024 lost 78/3000 report
    molecules to them before the vocabulary was widened (2026-10-18)."""
    assert ow.neutral_mass(147.0,'[M+CH2O2-H]-')==pytest.approx(147.0-44.998201,abs=1e-4)
    assert ow.neutral_mass(147.0,'[M+C2H4O2-H]-')==pytest.approx(147.0-59.013851,abs=1e-4)
    assert ow.neutral_mass(147.0,'[M-H2O+H]+')==pytest.approx(147.0+17.003289,abs=1e-4)


def test_parsed_adducts_match_the_listed_shifts():
    for label,(shift,charge) in ow.ADDUCT_SHIFTS.items():
        parsed=ow.parse_adduct(label)
        assert parsed is not None,label
        assert parsed[0]==pytest.approx(shift,abs=1e-4),label
        assert parsed[1]==charge and parsed[2]==1,label


def test_unparseable_and_multimer_adducts():
    assert ow.parse_adduct('[unsupported]') is None
    assert np.isnan(ow.neutral_mass(100.,'[M+X]+'))
    assert ow.neutral_mass(100.,'[2M+H]+')==pytest.approx((100.-1.007276)/2,abs=1e-4)
    assert ow.neutral_mass(100.,'[M+HCOO]-')==pytest.approx(100.-44.998201,abs=1e-4)


# ---- exp_018 v3: per-candidate spectral explanation ---------------------------------------------

V3_CFG = dict(element_bounds={'C': 60, 'H': 135, 'N': 12, 'O': 35, 'S': 4, 'P': 3,
                              'F': 5, 'Cl': 3, 'Br': 2},
              max_peaks=48, min_loss_da=1.5, max_loss_da=250., loss_tol_da=0.005,
              max_loss_matches=6, null_offset_da=0.5)


def _spectrum(mzs, intensities, precursor, adduct='[M+H]+'):
    import pandas as pd
    return pd.DataFrame([dict(ms2_mzs=list(mzs), ms2_normalized_intensities=list(intensities),
                              precursor_mz=precursor, adduct=adduct)])


def test_v3_feature_width_matches_builder():
    """The scorer's input layer and the feature matrix must agree, or training dies at step 1."""
    cands, _ = fm.enumerate_formulas(194.0803756, 20., V3_CFG['element_bounds'], 20000, 16384)
    spec = _spectrum([195.0877, 138.0662, 110.0713, 83.0604], [.3, 1., .6, .4], 195.0877)
    x = fm.candidate_features(spec, cands, 194.0803756, V3_CFG)
    assert x.shape == (len(cands), fm.feature_width())
    assert fm.feature_width() == 9 + 1 + 4 + len(fm.EXPLANATION_FEATURES) + 7
    assert len(fm.BASE_EXPLANATION_FEATURES) == 6 and len(fm.EXPLANATION_FEATURES) == 8


def test_v3_features_vary_per_candidate_with_the_spectrum():
    """v2's spectral block was identical for every candidate, so only composition discriminated.

    The explanation columns must differ across candidates of the SAME query, and must change when
    the spectrum changes while the candidate list is held fixed.
    """
    mass = 194.0803756
    cands, _ = fm.enumerate_formulas(mass, 20., V3_CFG['element_bounds'], 20000, 16384)
    lo, hi = 9 + 1 + 4, 9 + 1 + 4 + len(fm.EXPLANATION_FEATURES)
    real = fm.candidate_features(_spectrum([195.0877, 138.0662, 110.0713, 83.0604],
                                           [.3, 1., .6, .4], 195.0877), cands, mass, V3_CFG)
    other = fm.candidate_features(_spectrum([195.0877, 177.0771, 163.0614],
                                            [.3, 1., .5], 195.0877), cands, mass, V3_CFG)
    assert real[:, lo:hi].std(axis=0).max() > 0, 'explanation block is constant across candidates'
    assert not np.allclose(real[:, lo:hi], other[:, lo:hi]), 'features ignore the spectrum'


def test_v3_true_formula_outexplains_decoys_on_real_fragments():
    """Caffeine's real fragment losses must favour C8H10N4O2 over its same-mass decoys."""
    mass = 194.0803756
    cands, _ = fm.enumerate_formulas(mass, 20., V3_CFG['element_bounds'], 20000, 16384)
    truth = fm.to_formula(fm.parse_formula('C8H10N4O2'))
    idx = next(i for i, c in enumerate(cands) if c[0] == truth)
    x = fm.candidate_features(_spectrum([195.0877, 138.0662, 110.0713, 83.0604],
                                        [.3, 1., .6, .4], 195.0877), cands, mass, V3_CFG)
    contrast = fm.explanation_contrast(x, idx)
    assert contrast is not None and contrast > 0.2, contrast
    assert fm.explanation_contrast(x, None) is None


def test_v3_chance_explanation_is_near_zero_at_tight_tolerance():
    """exp_025 found ~95% chance explanation at +-0.01 Da with 3 H shifts. At 5 mDa with no H
    shift allowance the null must be far smaller, which is why the lift is worth reporting."""
    mass = 194.0803756
    cands, _ = fm.enumerate_formulas(mass, 20., V3_CFG['element_bounds'], 20000, 16384)
    comps = np.stack([np.asarray(c[1], dtype=np.int16) for c in cands])
    losses, intensities = fm.merged_peaks(
        _spectrum([195.0877, 138.0662, 110.0713, 83.0604], [.3, 1., .6, .4], 195.0877), 48, 1.5)
    table = fm.loss_table(fm.loss_limits(V3_CFG['element_bounds']), 250.)
    observed = fm.explanation_features(losses, intensities, comps, table, .005, 6)
    null = fm.explanation_features(losses + .5, intensities, comps, table, .005, 6)
    assert observed[:, 1].max() > 0.5
    assert null[:, 1].mean() < 0.1


def test_v3_loss_table_is_mass_sorted_and_label_free():
    comps, masses = fm.loss_table(fm.loss_limits(V3_CFG['element_bounds']), 250.)
    assert len(comps) == len(masses) > 1000
    assert np.all(np.diff(masses) >= -1e-9), 'loss table must be mass sorted for searchsorted'
    assert masses.max() <= 250. + 1e-9
    assert comps.min() >= 0 and comps.shape[1] == len(fm.ELEMENTS)


def test_v3_report_table_is_readable_by_formula_window():
    """v2 wrote one JSON-string column; formula_window.hypotheses() cannot read that at all."""
    cands, _ = fm.enumerate_formulas(194.0803756, 20., V3_CFG['element_bounds'], 20000, 16384)
    hyp = {'K1': fm.pick_candidates(cands, np.arange(len(cands), dtype=float), 10)}
    rec = [dict(id='K1', novelty='C2', instrument='qtof', adduct='[M+H]+', is_np=True)]
    table = fm.top_k_table(rec, hyp, 5)
    assert {'canonical_key', 'formula', 'rank'} <= set(table.columns)
    assert list(table['rank']) == [1, 2, 3, 4, 5]
    from casmi import formula_window as fw
    got = fw.hypotheses(table, 3)
    assert list(got) == ['K1'] and len(got['K1']) == 3


def test_v3_accuracy_table_reports_unconditional_and_conditional():
    """v2's gate read top-5 GIVEN the formula was enumerated, which flatters the model."""
    rows = [dict(id='a', retained=True, **{f'top{k}': k >= 2 for k in range(1, 6)}),
            dict(id='b', retained=False, **{f'top{k}': False for k in range(1, 6)})]
    table = fm.accuracy_table(rows, 5)
    at5 = table[table.k == 5].iloc[0]
    assert at5.unconditional == 0.5 and at5.conditional == 1.0 and at5.n_retained == 1
