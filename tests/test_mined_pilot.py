"""exp_128/129: mined edits on the 0.481 baseline (analyses, package, Kaggle proposer path)."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import pytest

import test_class3 as base
from test_class3_round2 import MINED, staged  # noqa: F401  (module fixture: tiny benchmark, judge, exp_101 edits)
from test_class3 import world  # noqa: F401
from casmi import mined_edits as me, mined_pilot as mp, sprint_data as sd


def test_homolog_classes():
    assert mp.step_kind('C[*:1]', 'CCC[*:1]') == 'chain_length'
    assert mp.step_kind('[*:1][H]', 'C[*:1]') == 'methyl_for_h'
    assert mp.step_kind('[*:1][H]', 'CC(C)[*:1]') == 'alkyl_for_h'
    assert mp.step_kind('O[*:1]', '[*:1][H]') == 'hydroxyl_for_h'
    assert mp.step_kind('[*:1][H]', 'CO[*:1]') == 'methoxy_for_h'
    assert mp.step_kind('O[*:1]', 'CO[*:1]') == 'o_methylation'
    assert mp.step_kind('[*:1][H]', 'OCC1OC([*:1])C(O)C(O)C1O') == 'other'
    assert mp.step_kind('C[*:1]', 'C1CC1[*:1]') == 'other'          # a ring is not a chain
    assert mp.step_kind('[*:1][H]', 'Cl[*:1]') == 'other'
    assert mp.classify('C:C[*:1]>CC[*:1]')['homolog']
    two = mp.classify('c:[*:1][H]>CO[*:1] | C:[*:1][H]>C(=O)[*:1]')
    assert two['steps'] == 2 and not two['homolog'] and two['step_kinds'] == 'methoxy_for_h+other'
    assert mp.generic_scaffold('COc1ccc(O)cc1') == mp.generic_scaffold('Oc1ccccc1')


def test_homolog_split_rederives_the_plan_of_each_reached_answer():
    pool = ['Oc1ccc(O)cc1', 'COc1ccc(O)cc1', 'Oc1ccccc1', 'COc1ccccc1', 'OCC1OC(Oc2ccccc2)C(O)C(O)C1O',
            'Oc1ccc(Cl)cc1', 'OCC1OC(Oc2ccc(O)cc2)C(O)C(O)C1O']
    lib, _ = me.mine(pool, MINED)
    cfg = dict({k: MINED[k] for k in mp.MINED_KEYS}, workers=1)
    answers = {'a1': ('COc1ccc(Cl)cc1', 'Oc1ccc(Cl)cc1', 'report'), 'a2': ('OCC1OC(Oc2ccc(Cl)cc2)C(O)C(O)C1O', 'Oc1ccc(Cl)cc1', 'calibration')}

    masses = {m: sd.chemistry(a)[2] for m, (a, _, _) in answers.items()}

    class Bench:
        mass = masses

        def answers(self):
            return pd.DataFrame([dict(molecule_id=m, answer_key=sd.chemistry(a)[0], smiles=a, role=r, cohort='absent', novelty_proxy='C3')
                                 for m, (a, _, r) in answers.items()])

    class Judge:
        def relatives(self, m, limit=None):
            return pd.DataFrame(dict(smiles=[answers[m][1]]))
    props = pd.DataFrame([dict(molecule_id=m, candidate_key=sd.chemistry(a)[0], smiles=a, proposer_rank=3) for m, (a, _, _) in answers.items()])
    table, split = mp.homolog_split(Bench(), Judge(), props, {'a1': 1}, me.Library(lib, cfg['two_step_top']), cfg)
    t = table.set_index('molecule_id')
    assert t.at['a1', 'homolog'] and t.at['a1', 'step_kinds'] in mp.HOMOLOG_STEPS and t.at['a1', 'same_scaffold']
    assert not t.at['a2', 'homolog'] and t.at['a2', 'step_kinds'] == 'other'
    whole = split['all_roles_any_rank']
    assert (whole['n'], whole['reproduced'], whole['homolog'], whole['other'], whole['same_generic_scaffold']) == (2, 2, 1, 1, 1)
    assert split['report_merged_rank1']['homolog'] == 1


def test_rank_moves_and_canary():
    assert mp.rank_moves(list('abc'), list('abc')) == (0, 0, 0)
    moved, shift, out = mp.rank_moves(list('abc'), list('xab'))
    assert (moved, out) == (3, 1) and shift == 1 + 1 + 1
    cfg = dict(min_proposed_fraction=.5, min_changed_fraction=.05)
    ok = dict(molecules=400, proposed_molecules=380, proposed_fraction=.95, changed_lists=60, fallback_counts={}, errors={})
    mp.canary(ok, cfg)
    with pytest.raises(RuntimeError, match='NOT WORTH A SLOT.*changed only 3'):
        mp.canary(dict(ok, changed_lists=3), cfg)
    with pytest.raises(RuntimeError, match='NOT WORTH A SLOT.*proposer ran for only'):
        mp.canary(dict(ok, proposed_molecules=10, proposed_fraction=.025), cfg)


def test_spawned_proposer_matches_in_process_and_honours_deadline():
    pool = ['Oc1ccc(O)cc1', 'COc1ccc(O)cc1', 'Oc1ccccc1', 'COc1ccccc1', 'Oc1ccc(Cl)cc1', 'COc1ccc(Cl)cc1']
    lib, _ = me.mine(pool, MINED)
    cfg = {k: MINED[k] for k in mp.MINED_KEYS}
    target = sd.chemistry('COc1ccc(O)cc1')[2]
    items = [('m1', target, ['Oc1ccc(O)cc1']), ('m2', sd.chemistry('COc1ccc(Cl)cc1')[2], ['Oc1ccc(Cl)cc1'])]
    done, stopped = mp.propose_all(items, lib, cfg, 2, time.monotonic() + 600)
    assert not stopped and set(done) == {'m1', 'm2'}
    expect = {sd.chemistry(p['smiles'])[0] for p in me.propose(['Oc1ccc(O)cc1'], target, me.Library(lib, cfg['two_step_top']), cfg)}
    assert {r[1] for r in done['m1'][1]} == expect and sd.chemistry('COc1ccc(O)cc1')[0] in expect
    assert all(len(r[3]) == 256 for r in done['m1'][1])          # packed 2048-bit fingerprints
    done, stopped = mp.propose_all(items, lib, cfg, 1, time.monotonic() - 1)
    assert stopped and len(done) <= 1


def test_analysis_and_package_end_to_end(staged, monkeypatch):  # noqa: F811
    paths = staged.paths; root = staged.root
    mout = root / 'me128'; mout.mkdir()
    run_cfg = dict(MINED, exp_id='exp_121', **base.EVAL)
    me.run(run_cfg, paths, mout)
    (mout / 'config.json').write_text(json.dumps(run_cfg))
    out = root / 'p128'; out.mkdir()
    cfg = dict(exp_id='exp_128', seed=42, workers=1, formula_floor=-10., delta_grid=[0., 2.], lambda_grid=[0., 1.],
               bootstrap_draws=50, publish=False, package_dataset='casmi26-mined-edits-v1', predicted_lb=0.488)
    m = mp.package(cfg, paths, out, dict(commit='test'))
    pair = m['paired']['mined_minus_edit020']
    assert pair['n'] > 0 and len(pair['ci95']) == 2
    assert set(m['tail_replay']) == {'protect_leader_True', 'protect_leader_False'}
    assert m['tail_replay']['protect_leader_True']['rank1_lost'] == 0     # the leader is protected
    hits = pd.read_parquet(out / 'exp128_absent_hits.parquet')
    split = m['homolog_split']['all_roles_any_rank']
    assert split['n'] == len(hits) and split['reproduced'] == split['homolog'] + split['other']
    assert hits.step_kinds.ne('not_reproduced').all()                     # every hit's plan is re-derived
    folder = Path(m['package'])
    manifest = mp.validate_package(folder)
    assert manifest['mined'] == {k: run_cfg[k] for k in mp.MINED_KEYS}
    assert len(pd.read_parquet(folder / mp.LIBRARY)) == manifest['library_rows']
    assert m['publication']['verdict'] == 'NOT_PUBLISHED'


def test_exp128_exp129_notebooks_registered():
    root = Path(__file__).resolve().parents[1]
    for name, platform in (('exp_128_mined-edits-package.ipynb', 'colab'), ('exp_129_mined-edits-submission_v2.ipynb', 'kaggle')):
        nb = json.loads((root / 'notebooks' / name).read_text())
        header = ''.join(nb['cells'][0]['source'])
        assert '**Author:** J' in header and f'**Runs on:** {platform}' in header
        source = '\n'.join(''.join(c['source']) for c in nb['cells'][1:])
        assert 'mined_pilot' in source and 'hashlib' not in source
    cfg = json.loads((root / 'configs/exp_129.json').read_text())
    assert cfg['protect_leader'] is True and cfg['revision'] == 'v2'          # v1 opened the leader and scored 0.463
    assert cfg['min_changed_fraction'] > 0 and cfg['predicted_lb']
    assert not (root / 'notebooks/exp_129_mined-edits-submission.ipynb').exists()


def tiny_mined(tmp_path, delta):
    pool = ['C' * i for i in range(1, 8)] + ['C' * i + 'O' for i in range(1, 6)]
    lib, _ = me.mine(pool, MINED)
    folder = tmp_path / 'mined'; folder.mkdir()
    lib.to_parquet(folder / mp.LIBRARY, index=False)
    rule = dict(delta=delta, lam=0., formula_floor=-10.)
    (folder / mp.MANIFEST).write_text(json.dumps(dict(complete=True, revision=mp.REVISION, rdkit='2026.03.3', proposer=mp.PROPOSER,
        mined={k: MINED[k] for k in mp.MINED_KEYS}, policy={'protect_leader_True': rule, 'protect_leader_False': rule},
        library_rows=len(lib))))
    return folder


@pytest.mark.parametrize('delta,protect', [(-100., False), (100., False), (-100., True)])
def test_kaggle_apply_changes_lists_reports_moves_and_canary_reads_it(tmp_path, delta, protect):
    import torch
    from test_edit_pilot import tiny_package
    torch.set_num_threads(1)
    edits = tiny_package(tmp_path); mined = tiny_mined(tmp_path, delta)
    good = dict(molecule_id='m', precursor_mz=45.069876, adduct='[M+H]+', instrument_type='timsTOF', collision_energy_ev=[20.],
                ms2_mzs=[15., 20., 30.], ms2_normalized_intensities=[1., .8, .5])
    test = pd.DataFrame([good, dict(good, ms2_mzs=[16., 21., 29.]), dict(good, molecule_id='bad', ms2_mzs=[], ms2_normalized_intensities=[])])
    control = ['C' * i + 'O' for i in range(1, 26)]
    baseline = pd.DataFrame([dict(molecule_id=m, smiles=';'.join(control)) for m in ['m', 'bad']])
    out = tmp_path / 'out'; out.mkdir()
    cfg = dict(exp_id='exp_129', device='cpu', pool_batch=16, workers=1, reserve_seconds=0, protect_leader=protect)
    started = time.monotonic()
    final, report = mp.apply_to_baseline(edits, mined, baseline, test, cfg, out, started, started + 600)
    assert len(final) == 2 and final.smiles.str.split(';').map(len).eq(25).all()
    assert report['fallback_counts'] == {'NO_ACCEPTED_SPECTRA': 1} and report['proposed_molecules'] == 1
    ex = pd.read_parquet(out / 'exp129_mined_execution.parquet').set_index('molecule_id')
    assert ex.at['m', 'status'] == 'COMPLETE' and ex.at['m', 'proposals'] > 0 and ex.at['m', 'seeds'] > 0
    bad = final.set_index('molecule_id').smiles['bad'].split(';')
    assert bad == control                                           # no spectra: baseline kept as is
    gate = dict(min_proposed_fraction=.4, min_changed_fraction=.25)
    if delta < 0:                                                   # everything beats the margin
        kept = final.set_index('molecule_id').smiles['m'].split(';')[0] == control[0]
        assert kept is protect                                      # v2 keeps the leader; v1 opened it
        assert report['changed_lists'] == 1 and report['changed_leaders'] == int(not protect) and report['ranks_moved'] > 0
        assert ex.at['m', 'pushed_out'] == ex.at['m', 'inserted'] > 0
        mp.canary(report, gate)
        mp.print_report(report, 60., started, dict(maximum_seconds=28800, **gate))
    else:                                                           # nothing passes: same lists, the canary refuses
        assert report['changed_lists'] == 0 and report['inserted'] == 0
        with pytest.raises(RuntimeError, match='NOT WORTH A SLOT'):
            mp.canary(report, gate)


@pytest.mark.parametrize('changed', [0, 1])
def test_submission_csv_only_written_when_lists_changed(tmp_path, monkeypatch, changed):
    import sys
    import torch
    from types import SimpleNamespace
    from casmi import sprint_baseline as baseline, edit_pilot
    from test_edit_pilot import base
    work = tmp_path / 'working'; work.mkdir(); inputs = tmp_path / 'input'; inputs.mkdir()
    edits = inputs / 'casmi26-edit-pilot-v1'; edits.mkdir()
    (inputs / 'resolved_assets.json').write_text('{}')
    (edits / 'offline_target.json').write_text(json.dumps({'target_python': f'{sys.version_info.major}.{sys.version_info.minor}'}))
    comp = inputs / 'competition'; comp.mkdir(); pd.DataFrame({'molecule_id': ['m']}).to_parquet(comp / 'test.parquet')
    frame = pd.DataFrame([dict(molecule_id='m', smiles=';'.join(base().smiles))])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True); monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(edit_pilot, 'validate_package', lambda _: {}); monkeypatch.setattr(mp, 'validate_package', lambda _: {})

    def run(*args):
        frame.to_csv(work / 'submission.csv', index=False)
        return dict(verdict='READY_FOR_SCORING', hidden_rerun=True)
    monkeypatch.setattr(baseline, 'run', run); monkeypatch.setattr(baseline, 'resolve_competition', lambda _: comp)
    report = dict(molecules=1, proposed_molecules=1, proposed_fraction=1., changed_lists=changed, changed_leaders=0, inserted=changed,
                  molecules_with_insertions=changed, ranks_moved=changed, rank_shift=changed, pushed_out=changed, fallback_counts={},
                  errors={}, load_seconds=1., judge_seconds=1., propose_seconds=1., score_seconds=1., workers=4,
                  seconds_per_proposed_molecule=10.)
    monkeypatch.setattr(mp, 'apply_to_baseline', lambda *a: (frame, report))
    cfg = dict(exp_id='exp_129', package_dataset=edits.name, predicted_lb=.487, maximum_seconds=100., min_proposed_fraction=.5,
               min_changed_fraction=.05)
    out = tmp_path / 'out'; out.mkdir()
    if not changed:
        with pytest.raises(RuntimeError, match='NOT WORTH A SLOT'):
            mp.infer(cfg, SimpleNamespace(WORK=work), out, edits, tmp_path)
        assert not (work / 'submission.csv').exists() and (out / 'exp129_baseline_submission.csv').exists()
        return
    result = mp.infer(cfg, SimpleNamespace(WORK=work), out, edits, tmp_path)
    assert result['verdict'] == 'MINED_EDITS_FULL_INFERENCE' and (work / 'submission.csv').exists()
    assert (out / 'exp129_submission_manifest.json').exists()
