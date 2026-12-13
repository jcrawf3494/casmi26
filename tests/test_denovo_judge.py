"""CPU fixtures for the exp_202 judge and its exp_203 rescoring step (Author: J).

Nothing here needs a GPU or a real checkpoint: a two-layer model on a handful of synthetic
spectra exercises the tokenizer, the training loop's budget stop, the checkpoint round trip and
every branch of ``rescore`` that decides whether exp_201's tables are replaced or kept.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
from casmi import denovo_judge as dj                                           # noqa: E402

SMILES = ['CCO', 'CCN', 'c1ccccc1', 'CC(=O)O', 'CCOC(C)=O', 'C1CCCCC1', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C',
          'OCC1OC(O)C(O)C(O)C1O', 'CC(C)Cc1ccc(cc1)C(C)C(O)=O', 'Clc1ccccc1', 'Brc1ccccc1', 'CSC']
# dj.split holds out at most a tenth of the structures, so a training fixture needs enough of them.
STRUCTURES = SMILES + [f'C{"C" * n}O' for n in range(2, 50)]


def tiny_cfg(**extra):
    return dict(dj.DEFAULTS, d_model=32, encoder_layers=1, decoder_layers=1, heads=2,
                feedforward=64, max_peaks=16, max_smiles_tokens=40, batch_size=4, score_batch=8,
                epochs=1, val_structures=4, val_decoys=3, val_every_steps=2, val_batches=2,
                vocab_min_count=1, warmup_steps=2, amp='off', **extra)


def frame(seed=0, rows=120):
    rng = np.random.default_rng(seed)
    records = []
    for index in range(rows):
        smiles = STRUCTURES[index % len(STRUCTURES)]
        peaks = int(rng.integers(3, 12))
        records.append(dict(
            ingest_lib='gnps', inchikey14=f'KEY{index % len(STRUCTURES):011d}', normalized_smiles=smiles,
            precursor_mz=float(100 + 10 * (index % len(STRUCTURES))),
            ms2_mzs=np.sort(rng.uniform(50, 400, peaks)).astype(np.float32),
            ms2_normalized_intensities=rng.uniform(0.01, 1.0, peaks).astype(np.float32)))
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- tokenizer / spectra

def test_tokenizer_round_trips_the_structures_we_train_on():
    vocab = dj.build_vocab(SMILES, min_count=1)
    assert vocab['<pad>'] == dj.PAD and vocab['<bos>'] == dj.BOS and vocab['<eos>'] == dj.EOS
    assert dj.coverage(SMILES, vocab) == 1.0
    assert ''.join(dj.tokenize('CC(=O)O')) == 'CC(=O)O'
    assert ''.join(dj.tokenize('Clc1ccccc1')) == 'Clc1ccccc1'
    assert dj.tokenize('[C@@H](N)C')[0] == '[C@@H]'


def test_spectrum_arrays_put_the_precursor_first_and_keep_the_strongest_peaks():
    mzs, intensities = dj.spectrum_arrays([10., 20., 30.], [0.1, 1.0, 0.5], 123.4, max_peaks=3)
    assert mzs[0] == pytest.approx(123.4) and intensities[0] == dj.PRECURSOR_INTENSITY
    assert list(mzs[1:]) == [20.0, 30.0]                     # by intensity, weakest dropped
    assert intensities[1] == pytest.approx(1.0)
    empty_mz, empty_int = dj.spectrum_arrays([], [], 50.0, max_peaks=8)
    assert len(empty_mz) == 1 and empty_int[0] == dj.PRECURSOR_INTENSITY


# --------------------------------------------------------------------------- model / scoring

def test_scores_are_per_token_means_and_unreadable_candidates_are_nan():
    cfg = tiny_cfg()
    vocab = dj.build_vocab(STRUCTURES, 1)
    model = dj.build_model(cfg, len(vocab)).eval()
    spectra = [dj.spectrum_arrays([100., 200.], [1.0, 0.4], 180.0, cfg['max_peaks'])]
    table = dj.score_pairs(model, vocab, cfg, spectra, ['CCO', 'CCN', ''], 'cpu')
    assert table.shape == (1, 3)
    assert np.isfinite(table[0, :2]).all() and np.isnan(table[0, 2])
    assert (table[0, :2] <= 0).all()                          # log-probabilities
    molecule = dj.score_molecule(model, vocab, cfg, spectra * 2, ['CCO', 'CCN'], 'cpu')
    assert molecule.shape == (2,) and np.isfinite(molecule).all()
    assert dj.score_molecule(model, vocab, cfg, [], ['CCO'], 'cpu').shape == (1,)


def test_checkpoint_round_trip_reproduces_the_same_scores(tmp_path):
    cfg = tiny_cfg()
    vocab = dj.build_vocab(STRUCTURES, 1)
    model = dj.build_model(cfg, len(vocab)).eval()
    torch.nn.init.normal_(model.head.weight, std=0.05)        # a zero head scores everything alike
    spectra = [dj.spectrum_arrays([100., 200.], [1.0, 0.4], 180.0, cfg['max_peaks'])]
    before = dj.score_pairs(model, vocab, cfg, spectra, ['CCO', 'CCN'], 'cpu')
    dj.save(tmp_path / dj.CHECKPOINT, model, vocab, cfg, dict(pick_top1=0.5))
    again, again_vocab, again_cfg, metrics = dj.load(tmp_path / dj.CHECKPOINT)
    assert again_vocab == vocab and metrics['pick_top1'] == 0.5
    after = dj.score_pairs(again, again_vocab, again_cfg, spectra, ['CCO', 'CCN'], 'cpu')
    assert np.allclose(before, after, atol=1e-6)
    assert dj.locate_checkpoint([tmp_path]) == tmp_path / dj.CHECKPOINT
    assert dj.locate_checkpoint([tmp_path / 'absent']) is None


def test_training_writes_a_usable_checkpoint_and_honest_metrics(tmp_path):
    data = frame()
    train, val = dj.split(data, tiny_cfg())
    metrics = dj.train(tiny_cfg(), train, val, tmp_path, device='cpu', log=lambda *a: None)
    assert (tmp_path / dj.CHECKPOINT).is_file()
    assert metrics['held_out_lib'] == dj.HELD_OUT_LIB and metrics['steps'] > 0
    assert 0.0 <= metrics['final']['pick_top1'] <= 1.0
    assert metrics['final']['pick_mrr'] >= metrics['final']['pick_top1'] - 1e-9
    saved = json.loads((tmp_path / dj.METRICS).read_text())   # write_json refuses NaN
    assert saved['config']['token_coverage'] > 0.9
    model, vocab, cfg, _ = dj.load(tmp_path / dj.CHECKPOINT)
    spectra = [dj.spectrum_arrays([100.], [1.0], 180.0, cfg['max_peaks'])]
    assert np.isfinite(dj.score_pairs(model, vocab, cfg, spectra, ['CCO'], 'cpu')).all()


# --------------------------------------------------------------------------- exp_203 rescoring

def rescue_fixture(tmp_path, lists, proposals, base, spectra_for=('m1',)):
    cfg = tiny_cfg()
    vocab = dj.build_vocab(STRUCTURES, 1)
    model = dj.build_model(cfg, len(vocab)).eval()
    torch.nn.init.normal_(model.head.weight, std=0.05)
    dj.save(tmp_path / dj.CHECKPOINT, model, vocab, cfg, dict(pick_top1=0.2, pick_mrr=0.3))
    pd.DataFrame(dict(molecule_id=list(lists), smiles=[';'.join(v) for v in lists.values()])
                 ).to_csv(tmp_path / 'submission.csv', index=False)
    pd.DataFrame(proposals).to_parquet(tmp_path / dj.PROPOSALS, index=False)
    pd.DataFrame(base).to_parquet(tmp_path / dj.BASE_SCORES, index=False)
    rng = np.random.default_rng(0)
    test = pd.DataFrame([dict(molecule_id=mid, precursor_mz=180.0,
                              ms2_mzs=np.sort(rng.uniform(50, 300, 6)).astype(np.float32),
                              ms2_normalized_intensities=rng.uniform(0.1, 1.0, 6).astype(np.float32))
                         for mid in spectra_for])
    test.to_parquet(tmp_path / 'test.parquet', index=False)
    return tmp_path / dj.CHECKPOINT, tmp_path / 'test.parquet'


def keys_for(smiles_list):
    from casmi.metric import smiles_to_inchikey14
    return [smiles_to_inchikey14(s) for s in smiles_list]


def standard_case(tmp_path, **extra):
    listed = ['CCO', 'CCN', 'c1ccccc1']
    proposed = ['CC(=O)O', 'CCOC(C)=O']
    base = dict(molecule_id=['m1'] * 3, position=[1, 2, 3], candidate_key=keys_for(listed),
                score=[3.0, 1.0, 0.5])
    proposals = dict(molecule_id=['m1'] * 2, candidate_key=keys_for(proposed), smiles=proposed,
                     adjusted=[0.8, 0.2], judge_score=[0.8, 0.2], log_prior=[-1.0, -2.0],
                     count=[4, 1], formula=['C2H4O2', 'C4H8O2'], ppm_error=[1.0, 2.0])
    return rescue_fixture(tmp_path, {'m1': listed}, proposals, base, **extra)


def test_rescore_replaces_both_tables_and_keeps_the_pre_judge_values(tmp_path):
    checkpoint, test = standard_case(tmp_path)
    report = dj.rescore(tmp_path, dict(denovo_weight=0.5), checkpoint, test,
                        molecule_ids=['m1'], device='cpu', log=lambda *a: None)
    assert report['status'] == 'rescored' and report['molecules_rescored'] == 1
    proposals = pd.read_parquet(tmp_path / dj.PROPOSALS)
    base = pd.read_parquet(tmp_path / dj.BASE_SCORES)
    assert np.isfinite(proposals.denovo_score).all() and np.isfinite(base.denovo_score).all()
    assert (proposals.adjusted != proposals.adjusted_prejudge).any()
    kept = pd.read_parquet(tmp_path / dj.PROPOSALS_BEFORE)
    assert list(kept.adjusted_prejudge) == [0.8, 0.2]
    detail = pd.read_parquet(tmp_path / dj.DENOVO_SCORES)
    assert sorted(detail.source.unique()) == ['list', 'proposal']
    assert len(detail) == 5
    # The blend is in standardized units, so rank 1 keeps the strongest existing score.
    assert base.sort_values('score', ascending=False).candidate_key.iloc[0] == base.candidate_key.iloc[0]


def test_weight_zero_reproduces_the_existing_order_exactly(tmp_path):
    checkpoint, test = standard_case(tmp_path)
    dj.rescore(tmp_path, dict(denovo_weight=0.0), checkpoint, test, molecule_ids=['m1'],
               device='cpu', log=lambda *a: None)
    proposals = pd.read_parquet(tmp_path / dj.PROPOSALS)
    base = pd.read_parquet(tmp_path / dj.BASE_SCORES)
    assert list(proposals.sort_values('adjusted', ascending=False).candidate_key) == \
        list(proposals.sort_values('adjusted_prejudge', ascending=False).candidate_key)
    assert list(base.sort_values('score', ascending=False).candidate_key) == \
        list(base.sort_values('score_prejudge', ascending=False).candidate_key)
    # Standardized, so a proposal that was below the list's rank-2 score is still below it.
    threshold = base.loc[base.position > 1, 'score'].max()
    assert proposals.adjusted.max() < threshold


def test_a_list_the_generator_did_not_score_is_left_alone(tmp_path):
    listed = ['CCO', 'CCN', 'c1ccccc1']
    proposed = ['CC(=O)O']
    base = dict(molecule_id=['m1'] * 2, position=[1, 2], candidate_key=keys_for(listed[:2]),
                score=[3.0, 1.0])                              # rank 3 was never scored
    proposals = dict(molecule_id=['m1'], candidate_key=keys_for(proposed), smiles=proposed,
                     adjusted=[0.8], judge_score=[0.8], log_prior=[-1.0], count=[4],
                     formula=['C2H4O2'], ppm_error=[1.0])
    checkpoint, test = rescue_fixture(tmp_path, {'m1': listed}, proposals, base)
    report = dj.rescore(tmp_path, dict(denovo_weight=0.5), checkpoint, test, molecule_ids=['m1'],
                        device='cpu', log=lambda *a: None)
    assert report['status'] == 'nothing_rescored_tables_kept'
    assert report['statuses'] == {'SKIP_LIST_NOT_SCORED': 1}
    assert list(pd.read_parquet(tmp_path / dj.PROPOSALS).adjusted) == [0.8]
    assert not (tmp_path / dj.PROPOSALS_BEFORE).exists()


def test_exp201_admit_reads_the_rescored_tables_and_still_protects_rank_one(tmp_path):
    from casmi import qwen_rescue
    checkpoint, test = standard_case(tmp_path)
    dj.rescore(tmp_path, dict(denovo_weight=1.0), checkpoint, test, molecule_ids=['m1'],
               device='cpu', log=lambda *a: None)
    before = pd.read_csv(tmp_path / 'submission.csv', dtype=str)
    report = qwen_rescue.admit(tmp_path, dict(margin=0.0, max_per_list=1, mass_ppm=10.0,
                                              consensus_mode='off'), molecule_ids=['m1'])
    after = pd.read_csv(tmp_path / 'submission.csv', dtype=str)
    assert report['status'] in ('admitted', 'nothing_admitted_submission_kept')
    assert after.smiles.iloc[0].split(';')[0] == before.smiles.iloc[0].split(';')[0]
    assert len(after.smiles.iloc[0].split(';')) <= 25
