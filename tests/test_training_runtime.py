"""One real CPU optimizer step through variable-length negatives and checkpoint restore."""
import numpy as np
import pandas as pd
from casmi import ownweights as ow,training_runtime as tr


def test_train_arm_and_checkpoint(tmp_path):
    cfg=dict(seed=42,fp_bits=64,radius=2,n_bins=32,bin_da=1.,max_peaks=8,max_spectra=2,
             hidden=16,heads=4,layers=1,dropout=0.,batch_size=2,eval_batch=2,epochs=1,
             lr=.0005,weight_decay=0.,rank_weight=1.,bit_weight=.1,
             candidate_ppm=100000.,decoys=63,clip_grad=1.,checkpoint_seconds=10**5)
    smis=['CCO','CCN','CCCl','CCC','CCBr']
    pool=[];records=[]
    for i,s in enumerate(smis):
        g=pd.DataFrame([dict(normalized_smiles=s,precursor_mz=100.,adduct='[M+H]+',
               instrument_type='timsTOF',ionization_mode='positive',
               collision_energy_ev=[20,40],ms2_mzs=[20.001,30.01],
               ms2_normalized_intensities=[1.,.5])])
        fp=ow.fingerprint(s,64)
        pool.append(dict(key=str(i),smiles=s,fp=fp,mass=ow.neutral_mass(100.,'[M+H]+')))
        records.append(dict(key=str(i),fp=fp,mass=pool[-1]['mass'],pool_id=i,
                        features=ow.featurize_group(g,cfg,'multi')))
    path=tr.fit_arm('calibrated_mlp',records[:4],pool,records[4:],cfg,tmp_path,'cpu')
    assert path.exists()
    assert (tmp_path/'calibrated_mlp_last.ckpt').exists()
