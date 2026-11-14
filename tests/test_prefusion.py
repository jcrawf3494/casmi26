"""Boundary, preserved prefixes, current-input coverage and failure publication tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import prefusion as pf, prefusion_runner as runner, sprint_io as io
from casmi.metric import smiles_to_inchikey14
from casmi.submission import validate


def pool():
    return ['C'*n for n in range(1, 40)], np.arange(1, 40, dtype=float)*10


def test_actual_source_cutoff_keeps_all_upstream_computation():
    cells = pf.frozen_cells()
    plan = dict(pf.execution_plan())
    assert max(plan) == 43 and 45 not in plan
    assert set(plan) == {i for i, c in enumerate(cells[:44]) if c['cell_type'] == 'code'}
    for index in plan.keys() - {30, 32}:
        assert plan[index] == ''.join(cells[index]['source'])
    scope = {}
    exec(plan[30], scope)
    assert scope['IS_RERUN'] is True and 'SMOKE_N' not in scope
    assert 'ENGINE2_COVERAGE' not in plan[43]  # The actual unmodified source boundary.


def test_padding_preserves_order_uses_metric_dedupe_and_mass_distance():
    smis, masses = pool()
    raw = pd.DataFrame({'molecule_id': ['b', 'a'],
                        'smiles': ['CCO;CCN', 'F[C@H](Cl)Br;F[C@@H](Cl)Br;CCO']})
    out, audit = pf.complete_tails(raw, ['a', 'b'], smis, masses, {'a': 100., 'b': np.nan})
    assert out.molecule_id.tolist() == ['a', 'b']
    a, b = [s.split(';') for s in out.smiles]
    assert a[:3] == ['F[C@H](Cl)Br', 'CCO', 'C'*10]
    assert b[:3] == ['CCO', 'CCN', 'C']
    assert len(a) == len(b) == 25
    assert len({smiles_to_inchikey14(s) for s in a}) == 25
    assert audit.duplicates_removed.tolist() == [1, 0]
    assert audit.leader_preserved.all() and audit.prefix_preserved.all()
    assert audit.padding_mode.tolist() == ['nearest_observed_mass', 'pool_order_no_neutral_mass']


def test_full_lists_unchanged_and_missing_identity_rejected():
    smis, masses = pool()
    raw = pd.DataFrame({'molecule_id': ['current'], 'smiles': [';'.join(smis[:25])]})
    out, audit = pf.complete_tails(raw, ['current'], smis, masses, {})
    pd.testing.assert_frame_equal(raw, out)
    assert audit.appended.sum() == 0
    with pytest.raises(ValueError, match='current input'):
        pf.complete_tails(raw, ['hidden_other'], smis, masses, {})
    with pytest.raises(ValueError, match='Invalid core43'):
        pf.complete_tails(raw.assign(smiles='not_a_smiles'), ['current'], smis, masses, {})
    with pytest.raises(ValueError, match='fill 25'):
        pf.complete_tails(raw.assign(smiles='CCO'), ['current'], ['CC'], [30.], {})


def test_original_core43_executes_and_completed_file_keeps_its_actual_prefix(tmp_path, monkeypatch):
    """Execute the real upstream merge stage with synthetic branch outputs, not a reimplementation."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path/'out'; out.mkdir()
    comp = tmp_path/'competition'; comp.mkdir()
    ids = ['hidden-z', 'hidden-a']
    pd.DataFrame({'molecule_id': ids, 'smiles': ['CCO', 'CCO']}).to_csv(comp/'sample_submission.csv', index=False)
    smis, masses = pool()
    scope = dict(__name__='__main__', pd=pd, np=np, os=os, json=json, time=time, T0=time.time(),
        COMP=str(comp), te=pd.DataFrame({'molecule_id': ids, 'nm': [50., np.nan]}),
        BASE={'hidden-z': (['CCN', 'CCO'], ['base1', 'base2'], 1.),
              'hidden-a': (['CCC'], ['base3'], 1.)}, PC={}, LIB_TAU=.9, REL_TH=600.,
        SLOTS_GENTLE=[4, 8, 12, 16, 20], SLOTS_AGG=[2, 4, 6, 8, 10],
        CLAW_ICE_HEALTH='ICE NOT RUN', CLAW_GL_HEALTH='GL NOT RUN', n_err=0,
        MAN={'families': []}, dev='cpu', P=SimpleNamespace(smiles=smis, mass=masses))
    runner.execute([(43, dict(pf.execution_plan())[43])], scope, out, comp, tmp_path,
                   ids, None, io, pf.complete_tails, validate)
    raw = pd.read_csv(out/'prefusion_raw.csv')
    final = pd.read_csv(out/'validated_predictions.csv')
    assert raw.smiles.tolist() == ['CCN;CCO', 'CCC']
    assert final.smiles.iloc[0].startswith('CCN;CCO;')
    assert final.smiles.iloc[1].startswith('CCC;')
    assert final.smiles.str.split(';').map(len).eq(25).all()
    assert not (tmp_path/'submission.csv').exists()
    receipt = io.read_json(out/'execution_receipt.json')
    assert receipt['input_ids'] == ids and receipt['engine2_fusion_executed'] is False


def prepared(tmp_path, monkeypatch):
    work = tmp_path/'work'; work.mkdir()
    out = tmp_path/'out'; out.mkdir()
    comp = tmp_path/'input'/'competition'; comp.mkdir(parents=True)
    ids = ['new-hidden-id', 'another-current-id']
    pd.DataFrame({'molecule_id': ids, 'smiles': ['CCO']*2}).to_csv(comp/'sample_submission.csv', index=False)
    pd.DataFrame({'molecule_id': ids + ids[:1], 'spectrum_id': ['s1', 's2', 's3'],
                  'precursor_mz': [100.]*3, 'adduct': ['[M+H]+']*3,
                  'ionization_mode': ['positive']*3, 'collision_energy_ev': [20.]*3,
                  'ms2_mzs': [[30., 50.]]*3, 'ms2_normalized_intensities': [[.5, 1.]]*3
                  }).to_parquet(comp/'test.parquet')
    manifest = tmp_path/'assets.json'; io.write_json(manifest, {})
    monkeypatch.setattr(pf.io, 'require_assets', lambda value: None)
    cfg = dict(runs_on='kaggle', external_data=True, predicted_lb=.481,
               runtime_limit_seconds=60, heartbeat_seconds=1, asset_manifest=str(manifest))
    return cfg, out, comp.parent, work, ids


def test_parent_publishes_only_current_complete_child_and_does_not_cache(tmp_path, monkeypatch):
    cfg, out, inputs, work, ids = prepared(tmp_path, monkeypatch)
    def child(*args):
        frame = pd.DataFrame({'molecule_id': ids, 'smiles': [';'.join(pool()[0][:25])]*2})
        frame.to_csv(out/'validated_predictions.csv', index=False)
        io.write_json(out/'execution_receipt.json', dict(complete=True, stop_cell=43,
            input_ids=ids, all_prefixes_preserved=True, short_lists_completed=0))
    monkeypatch.setattr(pf, 'run_process', child)
    metrics = pf.run(cfg, out, inputs, work)
    assert metrics['molecules'] == 2
    validate(str(work/'submission.csv'), set(ids))
    before = (work/'submission.csv').read_bytes()
    with pytest.raises(ValueError, match='fresh Kaggle'):
        pf.run(cfg, out, inputs, work)
    assert (work/'submission.csv').read_bytes() == before


@pytest.mark.parametrize('bad', ['child_crash', 'old_receipt', 'incomplete_receipt'])
def test_failure_never_leaves_intermediate_submission(tmp_path, monkeypatch, bad):
    cfg, out, inputs, work, ids = prepared(tmp_path, monkeypatch)
    def child(*args):
        (work/'submission.csv').write_text('intermediate output')
        if bad == 'child_crash':
            raise RuntimeError('child failed after writing core43')
        io.write_json(out/'execution_receipt.json', dict(complete=bad != 'incomplete_receipt',
            stop_cell=43, input_ids=['old-id'] if bad == 'old_receipt' else ids,
            all_prefixes_preserved=True, short_lists_completed=0))
    monkeypatch.setattr(pf, 'run_process', child)
    with pytest.raises((RuntimeError, ValueError)):
        pf.run(cfg, out, inputs, work)
    assert not (work/'submission.csv').exists()
    assert io.read_json(out/'failure.json')['submission_removed'] is True


def test_real_subprocess_error_and_timeout(tmp_path):
    log = tmp_path/'child.log'
    with pytest.raises(RuntimeError, match='exited 3'):
        pf.run_process([sys.executable, '-c', "print('failure evidence');raise SystemExit(3)"],
                       log, dict(os.environ), tmp_path, 15, .05)
    assert 'failure evidence' in log.read_text()
    with pytest.raises(TimeoutError):
        pf.run_process([sys.executable, '-c', 'import time;time.sleep(30)'],
                       log, dict(os.environ), tmp_path, .2, .05)


def test_missing_query_schema_rejected_before_child(tmp_path, monkeypatch):
    cfg, out, inputs, work, ids = prepared(tmp_path, monkeypatch)
    pd.DataFrame({'molecule_id': ids}).to_parquet(inputs/'competition/test.parquet')
    monkeypatch.setattr(pf, 'run_process', lambda *args: pytest.fail('Child must not start'))
    with pytest.raises(ValueError, match='query measurements missing'):
        pf.run(cfg, out, inputs, work)
    assert not (work/'submission.csv').exists()


def test_child_namespace_swap_keeps_our_official_identity_function(tmp_path):
    """Real subprocess verifies the own/foreign casmi conflict that broke earlier audits."""
    script = """
import sys,types
from casmi.prefusion import complete_tails
from casmi.submission import validate
import pandas as pd,numpy as np
for name in list(sys.modules):
    if name=='casmi' or name.startswith('casmi.'):sys.modules.pop(name)
sys.modules['casmi']=types.ModuleType('casmi')
frame=pd.DataFrame({'molecule_id':['fresh'],'smiles':['CCO;CCN']})
result,_=complete_tails(frame,['fresh'],['C'*n for n in range(1,30)],np.arange(1,30),{})
result.to_csv('checked.csv',index=False)
validate('checked.csv',{'fresh'})
"""
    env = dict(os.environ, PYTHONPATH=str(Path(pf.__file__).resolve().parents[1]))
    done = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
