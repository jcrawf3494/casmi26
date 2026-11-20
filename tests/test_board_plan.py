"""exp_124-127: catalogue coverage, board reads, union reranker, FPNet recipe inventory."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import board_reads as br, catalogue_coverage as cc, fpnet_recipe as fr, union_reranker as ur
from casmi.metric import smiles_to_inchikey14


# ---------- exp_125 board reads ----------

def test_decoys_are_light_distinct_and_fill_every_list():
    keys = br.decoy_keys()
    assert len(set(keys.values())) == len(keys) >= 24
    frame = pd.DataFrame(dict(molecule_id=['a', 'b', 'c'], smiles=['CCCCCCCCCCO;c1ccccc1O;CCCCCCCCN;CCCCCCCCCCC', 'CCCCCCCCCC', 'CCO;CCCCCCCCCN']))
    for k in (1, 3, 10):
        out = br.cut(frame, k, keys)
        for original, row in zip(frame.smiles, out.smiles):
            items = row.split(';'); head = [s for s in original.split(';')][:k]
            assert items[:len(head)] == head and len(items) == 25
            ks = [smiles_to_inchikey14(s) for s in items]
            assert None not in ks and len(set(ks)) == 25
    # 'CCO' is a decoy too: it must not be repeated as a filler when it is a real guess.
    assert br.cut(frame, 3, keys).smiles[2].split(';').count('CCO') == 1


def test_decoys_refuse_a_light_test_precursor():
    with pytest.raises(ValueError, match='within'):
        br.check_decoys_impossible(pd.DataFrame(dict(precursor_mz=[140.0, 400.0])), 60.0)
    assert br.check_decoys_impossible(pd.DataFrame(dict(precursor_mz=[180.0, 400.0])), 60.0) == 180.0


def test_every_arm_declares_its_read_and_known_switches():
    supplied = json.loads(Path('src/casmi/resources/gold_apex_supplied.ipynb').read_text(encoding='utf-8'))
    config_cell = next(''.join(c['source']) for c in supplied['cells'] if "VARIANT = 'CUSTOM'" in ''.join(c['source']))
    for name, arm in br.ARMS.items():
        assert arm['read']
        for switch in arm.get('overrides', {}):
            assert f'{switch} =' in config_cell or f'{switch},' in config_cell, (name, switch)


def _fake_supplied(tmp_path):
    cells = ["VARIANT = 'CUSTOM'\nPHYSICAL = True\nPOP_W, SPEC_W, NP_W = 0.10, 0.10, 0.12",
             "SEEN = dict(PHYSICAL=PHYSICAL, POP_W=POP_W, VARIANT=VARIANT)"]
    ref = tmp_path / 'ref.ipynb'; ref.write_text(json.dumps(dict(cells=[dict(cell_type='code', source=c) for c in cells])))
    return ref


def _patch_baseline(monkeypatch, sb, ref, seen):
    real_exec = exec

    def spy(code, ns):
        real_exec(code, ns); seen.update(ns)
    monkeypatch.setattr(sb, 'REFERENCE', ref)
    monkeypatch.setattr(sb.sio, 'read_json', lambda p: {})
    monkeypatch.setattr(sb.sio, 'require_assets', lambda m: None)
    monkeypatch.setattr(sb, 'input_inventory', lambda root: {'config_used.json': ['x']})
    monkeypatch.setattr(sb, 'resolve_competition', lambda root: (_ for _ in ()).throw(RuntimeError('stop after cells')))
    monkeypatch.setattr(sb, 'exec', spy, raising=False)


def test_config_overrides_reach_the_stages_and_unknown_switches_fail(tmp_path, monkeypatch):
    from casmi import sprint_baseline as sb
    seen = {}
    _patch_baseline(monkeypatch, sb, _fake_supplied(tmp_path), seen)
    cfg = dict(asset_manifest='m', baseline_mode='reproduce', config_overrides=br.ARMS['no_doc_prior']['overrides'] | {'PHYSICAL': False})
    with pytest.raises(RuntimeError, match='stop after cells'):
        sb.run(cfg, tmp_path / 'out', tmp_path, tmp_path / 'work')
    assert seen['SEEN'] == dict(PHYSICAL=False, POP_W=0.0, VARIANT='CUSTOM')
    with pytest.raises(KeyError, match='NOT_A_SWITCH'):
        sb.run(dict(cfg, config_overrides={'NOT_A_SWITCH': 1}), tmp_path / 'out2', tmp_path, tmp_path / 'work')


def test_no_overrides_leave_the_supplied_values(tmp_path, monkeypatch):
    from casmi import sprint_baseline as sb
    seen = {}
    _patch_baseline(monkeypatch, sb, _fake_supplied(tmp_path), seen)
    with pytest.raises(RuntimeError, match='stop after cells'):
        sb.run(dict(asset_manifest='m', baseline_mode='reproduce'), tmp_path / 'out', tmp_path, tmp_path / 'work')
    assert seen['SEEN'] == dict(PHYSICAL=True, POP_W=0.10, VARIANT='CUSTOM')


# ---------- exp_124 catalogue coverage ----------

def _train():
    rows = [('enveda-np-examples', 'CCO'), ('enveda-np-examples', 'c1ccccc1O'), ('enveda-np-examples', 'CCCCCCCCCCO'),
            ('enveda-180', 'CCCCCCCCN'), ('enveda-180', 'CCCCCCCCCN'), ('enveda-180', 'CCCCCCCCCCN'), ('enveda-180', 'CCO'),
            ('gnps', 'CCCCCCCCN')]
    f = pd.DataFrame(rows, columns=['ingest_lib', 'normalized_smiles'])
    f['canonical_key'] = f.normalized_smiles.map(smiles_to_inchikey14)
    return f


def test_cohort_coverage_and_the_vendor_mechanism_read(tmp_path):
    train = _train()
    coconut = {smiles_to_inchikey14('c1ccccc1O')}
    frame = cc.cohort_table(train, coconut, {'C10H22O'}, ['enveda-np-examples', 'enveda-180'])
    s = cc.summarise(frame)
    assert s['enveda-np-examples']['in_pool'] == 1 and s['enveda-np-examples']['pool_absent'] == 2
    # CCO in both cohorts is NOT covered by the other cohort; CCCCCCCCN is covered by gnps.
    assert s['enveda-180']['in_other_library'] == 1 and s['enveda-180']['pool_absent'] == 3
    assert s['enveda-np-examples']['absent_with_formula_in_coconut'] == 1   # decanol's formula
    vendor = tmp_path / 'vendor.smi'; vendor.write_text('CCCCCCCCCN id1\nCCCCCCCCCCN id2\nNOT_A_SMILES x\nCCCCCCCCCCCCO y\n')
    keys, parse = cc.key_structures(cc.read_structures(vendor), 'v')
    assert parse == dict(rows=4, parsed=3, unique_keys=3)
    pool = coconut | set(train.canonical_key)
    o = cc.vendor_overlap(frame, keys, pool, ['enveda-np-examples', 'enveda-180'])
    assert o['vendor_novel'] == 1 and o['enveda-180']['pool_absent_in_vendor'] == 2
    cfg = dict(mechanism_cohort='enveda-180', lead_bar=0.10, min_absent=3)
    assert cc.decide(o, cfg) in ('CATALOGUE_LEAD', 'INCONCLUSIVE')
    assert cc.decide(None, cfg) == 'POOL_COVERAGE_ONLY'
    assert cc.decide(dict(o, **{'enveda-180': dict(o['enveda-180'], pool_absent=200, pool_absent_in_vendor=0,
                                                   pool_absent_in_vendor_ci95=cc.wilson(0, 200))}), cfg) == 'NO_LEAD'


def test_vendor_csv_needs_a_smiles_column(tmp_path):
    good = tmp_path / 'a.csv'; pd.DataFrame(dict(SMILES=['CCO'], name=['x'])).to_csv(good, index=False)
    assert cc.read_structures(good) == ['CCO']
    bad = tmp_path / 'b.csv'; pd.DataFrame(dict(structure=['CCO'])).to_csv(bad, index=False)
    with pytest.raises(ValueError, match='no SMILES column'):
        cc.read_structures(bad)


# ---------- exp_126 union reranker ----------

def _union_run(tmp_path, n=60, per=30, seed=0):
    rng = np.random.default_rng(seed)
    smiles = [('C' * i) + 'O' for i in range(1, per + 1)]
    q, rows = [], []
    for m in range(n):
        mid = f'm{m}'; role = ['train', 'train', 'calibration', 'report'][m % 4]
        answer = int(rng.integers(per))
        q.append(dict(molecule_id=mid, role=role, answer_key=smiles_to_inchikey14(smiles[answer]),
                      novelty_proxy='C2', in_database=True, in_window=True, neutral_mass=300.0))
        base_order = list(rng.permutation(per))
        if rng.random() < .5:   # the baseline leader is right half the time
            base_order.remove(answer); base_order.insert(0, answer)
        for j, s in enumerate(smiles):
            good = j == answer
            rows.append(dict(molecule_id=mid, candidate_key=smiles_to_inchikey14(s), smiles=s, mass=300.0, formula=f'F{j % 5}',
                             baseline_rank=(base_order.index(j) + 1) if base_order.index(j) < 25 else 0,
                             mass_source=int(base_order.index(j) >= 5), mass_error_ppm=float(rng.normal(0, 3)),
                             own_a=float(rng.normal(2.0 if good else 0, 1)), own_b=float(rng.normal(1.5 if good else 0, 1)),
                             neural_x=float(rng.normal(1.0 if good else 0, 1))))
    f = pd.DataFrame(rows); f['baseline_rr'] = np.where(f.baseline_rank.gt(0), 1 / (3 + f.baseline_rank), 0.)
    run = tmp_path / 'union'; run.mkdir()
    pd.DataFrame(q).to_parquet(run / 'queries.parquet'); f.to_parquet(run / 'features.parquet')
    (run / 'inputs.json').write_text(json.dumps(dict(scopes=dict(own_a='identity_disjoint', own_b='identity_disjoint', pub='overlap'))))
    return run


def test_union_reranker_end_to_end(tmp_path):
    run = _union_run(tmp_path)
    out = tmp_path / 'out'; out.mkdir()
    cfg = dict(union_run=str(run), include_legacy=False, arms=['clean', 'public'], seeds=[1, 2], rounds_grid=[20, 40],
               tau_grid=[0.0, 1.0, 'inf'], num_leaves=7, learning_rate=0.1, feature_fraction=0.9, bagging_fraction=0.9,
               cpu_threads=1, seed=42, bootstrap_draws=200, bar_delta=0.005, tims_offset_mda=0.707,
               density_fractions=[0.125, 0.25, 0.5, 1.0])
    paths = SimpleNamespace(WORK=tmp_path)
    m = ur.run(cfg, paths, out)
    assert set(m['verdicts']) == {'clean', 'public'}
    for arm in ('clean', 'public'):
        r = m['results'][arm]
        assert r['metrics']['all']['n'] == 15 and r['paired']['n'] == 15
        assert (out / f'exp126_{arm}_model' / f'exp126_{arm}_model.json').exists()
    model = json.loads((out / 'exp126_clean_model' / 'exp126_clean_model.json').read_text())
    assert not any(c.startswith(('neural_', 'baseline_')) for c in model['columns'])
    d = pd.read_parquet(out / 'exp126_density.parquet')
    assert set(d.scorer) == {'clean', 'public', 'own_mean_z'}
    assert d.groupby('fraction').median_window.first().is_monotonic_increasing
    json.dumps(m, allow_nan=False)
    assert all(v is not None for v in m['density']['slope_per_doubling'].values())


def test_leader_rule_protects_and_opens():
    frame = pd.DataFrame(dict(molecule_id=['a'] * 3, candidate_key=['x', 'y', 'z'], baseline_rank=[1, 2, 0]))
    score = np.array([0.0, 5.0, 1.0])
    open_ = ur.apply_leader_rule(frame, score, float('-inf')).sort_values('score', ascending=False)
    closed = ur.apply_leader_rule(frame, score, float('inf')).sort_values('score', ascending=False)
    loose = ur.apply_leader_rule(frame, score, 100.0).sort_values('score', ascending=False)
    assert open_.candidate_key.iloc[0] == 'y' and closed.candidate_key.iloc[0] == 'x' and loose.candidate_key.iloc[0] == 'x'
    assert ur.apply_leader_rule(frame, score, 0.0).sort_values('score', ascending=False).candidate_key.iloc[0] == 'y'


# ---------- exp_127 FPNet recipe ----------

def test_recipe_inventory_copies_text_and_never_weights(tmp_path):
    src = tmp_path / 'input' / 'casmi26-fold-safe-fpnet'; (src / 'scripts').mkdir(parents=True)
    (src / 'scripts' / 'train_fpnet.py').write_text(
        "import argparse, torch.nn as nn\nclass FPNet(nn.Module):\n    pass\n"
        "if __name__ == '__main__':\n    p = argparse.ArgumentParser(); p.add_argument('--epochs'); p.add_argument('--n_bits')\n"
        "    # trained on MassSpecGym and train.parquet, Morgan radius 2, AdamW lr\n")
    (src / 'LICENSE').write_text('Apache License 2.0')
    (src / 'fold0.pt').write_bytes(b'\x00' * 64)
    work = tmp_path / 'working'; work.mkdir(); out = tmp_path / 'out'; out.mkdir()
    m = fr.run(dict(sources=['casmi26-fold-safe-fpnet'], max_text_bytes=1_000_000), SimpleNamespace(WORK=work), out)
    assert m['verdict'] == 'RECIPE_FOUND'
    s = m['summary']
    assert s['weight_files'] == 1 and s['entry_points'] == ['scripts/train_fpnet.py'] and s['model_classes'] == ['FPNet']
    assert '--epochs' in s['arguments'] and 'massspecgym' in s['public_spectra'] and s['licences'] == ['LICENSE']
    copied = {p.name for p in (out / 'exp127_recipe_files').rglob('*') if p.is_file()}
    assert 'fold0.pt' not in copied and 'train_fpnet.py' in copied
    (src / 'scripts' / 'data.py').write_text("PATH = 'nist20/mainlib.msp'\n")
    out2 = tmp_path / 'out2'; out2.mkdir()
    assert fr.run(dict(sources=['casmi26-fold-safe-fpnet'], max_text_bytes=1_000_000), SimpleNamespace(WORK=work), out2)['verdict'] == 'NIST_MENTIONED'
