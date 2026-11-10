"""Regression coverage for real production scoring and the 075 metric failure."""
import shutil
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from casmi import sprint_inference as si, sprint_pipeline as sp, sprint_fusion as sf, sprint_io as sio
from casmi.metric import smiles_to_inchikey14
from casmi.sprint_models import Ranker
from test_reproduction_workflow import prepared, model_cfg, bounded_cpu_threads


@pytest.fixture
def production(prepared, tmp_path):
    cache, pool, queries, _ = prepared
    folders = {}
    for name in ['compact_1337', 'compact_42', 'qwen_1337', 'qwen_42']:
        backbone, seed = name.rsplit('_', 1)
        cfg = dict(model_cfg(), backbone=backbone, seed=int(seed), refit_steps=2)
        folder = tmp_path / name; folder.mkdir()
        torch.manual_seed(int(seed))
        torch.save(Ranker(cfg, backbone).state_dict(), folder / 'production.pt')
        sio.write_json(folder / 'config.json', cfg)
        sio.write_json(folder / 'training_scope.json', dict(production_refit=True))
        sio.write_json(folder / 'result.json', dict(production_refit=True, completed_steps=2))
        folders[name] = folder
    selection = dict(selected_models=list(folders), weights={n: .25 for n in folders})
    package = sf.package(selection, folders, pool.folder, tmp_path / 'package', {})
    test = pd.read_parquet(cache.folder.parent / 'train.parquet')
    test['molecule_id'] = ['m'+str(i//2) for i in range(len(test))]
    test = test.drop(columns='normalized_smiles')
    test_path = tmp_path / 'test.parquet'; test.to_parquet(test_path)
    return package, test_path, selection


def test_real_parallel_cpu_scores_equal_serial(production, tmp_path, monkeypatch):
    package, test, _ = production
    assert len(si.validate_package(package)['models']) == 4
    cfg = dict(baseline_csv=None, challenger_weight=1.)
    monkeypatch.setattr(si, 'devices', lambda cfg: ['cpu'])
    sp.infer_package(package, test, cfg, tmp_path / 'serial')
    monkeypatch.setattr(si, 'devices', lambda cfg: ['cpu', 'cpu'])
    sp.infer_package(package, test, cfg, tmp_path / 'parallel')
    for file in ['candidate_scores.parquet', 'fallbacks.parquet']:
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path/'serial'/file),
                                      pd.read_parquet(tmp_path/'parallel'/file), check_exact=True)
    assert (tmp_path/'serial/submission.csv').read_text() == (tmp_path/'parallel/submission.csv').read_text()


def test_two_device_queues_are_concurrent_and_propagate_errors():
    barrier = threading.Barrier(2)
    def run(name, device):
        if name in ('a', 'b'): barrier.wait(timeout=5)
        return device
    assert si.dispatch(['a','b','c','d'], ['cuda:0','cuda:1'], run) == {
        'a':'cuda:0','b':'cuda:1','c':'cuda:0','d':'cuda:1'}
    def fail(name, device): raise RuntimeError('worker failed')
    with pytest.raises(RuntimeError, match='worker failed'):
        si.dispatch(['a','b'], ['cuda:0','cuda:1'], fail)


def test_official_reconciliation_handles_real_nonfixed_tautomer(tmp_path):
    smi = 'O=C(O)CC1=NC(=O)C(=O)C(=O)C1c1[nH]c(O)c(O)c1CC(=O)O'
    frame = pd.DataFrame([
        dict(molecule_id='q', candidate_key='XGRQAXUOAZGIGK', smiles=smi, score=2.),
        dict(molecule_id='q', candidate_key='JMQYFTJDWNIOMZ', smiles=smi, score=1.)])
    original = frame.copy(deep=True)
    result = si.reconcile({'model':frame}, tmp_path)['model']
    sf.check_scores(result)
    assert len(result) == 1 and result.iloc[0].score == 2
    assert result.iloc[0].candidate_key == 'JMQYFTJDWNIOMZ'
    pd.testing.assert_frame_equal(frame, original)


def test_global_baseline_fusion_equals_per_molecule_fusion():
    def table(order):
        return pd.DataFrame([dict(molecule_id=mid, smiles=s,
            candidate_key=smiles_to_inchikey14(s), score=-float(rank))
            for mid in ['a','b'] for rank,s in enumerate(order)])
    base, challenger = table(['C','CC','CCC']), table(['CCC','C','CCCC'])
    weights = dict(baseline=.75, challenger=.25)
    global_result = sf.blend(dict(baseline=base, challenger=challenger), weights)
    separate = pd.concat([sf.blend(dict(baseline=base[base.molecule_id==mid],
        challenger=challenger[challenger.molecule_id==mid]), weights)
        for mid in ['a','b']], ignore_index=True)
    pd.testing.assert_frame_equal(global_result, separate, check_exact=True)


@pytest.mark.parametrize('rooted', [True, False])
def test_kaggle_zipped_directories_and_checkpoint_loading(production, tmp_path, rooted):
    package, _, selection = production
    source = tmp_path / 'input/datasets/owner/casmi26-transformer-winner'
    source.mkdir(parents=True)
    for p in package.iterdir():
        if p.is_file(): shutil.copy2(p, source / p.name)
        else:
            with zipfile.ZipFile(source / (p.name+'.zip'), 'w') as z:
                for f in p.rglob('*'):
                    if f.is_file(): z.write(f, f.relative_to(package if rooted else p).as_posix())
    restored = si.prepare_package(tmp_path / 'input', tmp_path / 'work')
    assert si.validate_package(restored)['models'] == selection['selected_models']
    for name in selection['selected_models']:
        from casmi.sprint_train import load_model
        model, _ = load_model(restored / name, device='cpu', production=True)
        assert model.backbone_name == name.rsplit('_',1)[0]


def test_zip_escape_rejected(tmp_path):
    root = tmp_path / 'input/casmi26-transformer-winner'; root.mkdir(parents=True)
    with zipfile.ZipFile(root/'pool.zip', 'w') as z: z.writestr('../escape', 'bad')
    with pytest.raises(ValueError, match='Unsafe path'):
        si.prepare_package(tmp_path/'input', tmp_path/'work')
    assert not (tmp_path/'work/escape').exists()


def test_empty_candidates_preserve_baseline_and_valid_filler(production, tmp_path, monkeypatch):
    package, test, selection = production
    frame = pd.read_parquet(test)
    frame['precursor_mz'] = 100000.
    frame.to_parquet(test)
    cfg = dict(baseline_csv=None, challenger_weight=.25)
    sp.infer_package(package, test, cfg, tmp_path/'filled')
    baseline = tmp_path/'filled/submission.csv'
    cfg['baseline_csv'] = str(baseline)
    sp.infer_package(package, test, cfg, tmp_path/'baseline_fallback')
    assert baseline.read_text() == (tmp_path/'baseline_fallback/submission.csv').read_text()
    fallbacks = pd.read_parquet(tmp_path/'baseline_fallback/fallbacks.parquet')
    assert fallbacks.challenger_empty.all() and fallbacks.pool_fillers.eq(0).all()


def test_visible_smoke_does_not_replace_setup_submission(production, tmp_path, monkeypatch):
    from casmi import sprint_baseline as baseline
    package, test, _ = production
    work = tmp_path/'working'; work.mkdir()
    inputs = tmp_path/'input'; inputs.mkdir()
    (inputs/'resolved_assets.json').write_text('{}')
    (work/'submission.csv').write_text('setup placeholder')
    monkeypatch.setattr(baseline, 'run', lambda *args: dict(verdict='SETUP_ONLY'))
    result = sp.infer_with_baseline(dict(baseline_csv=None, predicted_lb=.481,
        include_public_baseline=True, visible_smoke_molecules=2, challenger_weight=.25),
        SimpleNamespace(WORK=work), package, test, work/'run')
    assert result['verdict'] == 'SETUP_ONLY' and result['challenger_smoke']['molecules'] == 2
    assert (work/'submission.csv').read_text() == 'setup placeholder'
