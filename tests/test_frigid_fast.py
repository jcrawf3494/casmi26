"""exp_130 gated FRIGID sweep and exp_131 package helpers, without FRIGID itself."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from casmi import frigid_fast as ff
from casmi import frigid_package as fp
from casmi import nothing_fits as nf
from test_nothing_fits import synthetic


def labelled(n=120, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for i in range(n):
        c3 = i % 2 == 1
        r = {f: float(rng.normal()) for f in nf.BASE_FEATURES}
        r['top1'] = float(rng.normal(2 if c3 else 6, 1)); r['gap12'] = np.nan if i % 7 == 0 else float(rng.normal())
        rows.append(dict(r, molecule_id=f'm{i:04d}', role='calibration' if i < n // 2 else 'report', nothing_fits=float(c3)))
    return pd.DataFrame(rows)


def test_gate_record_reproduces_the_fitted_detector():
    frame = labelled(); cfg = dict(l2_grid=[.1, 1.], folds=4, seed=42, gate_share=.5)
    p, record = ff.gate(frame, cfg)
    rep = frame[frame.role.eq('report')]
    assert np.allclose(ff.apply_gate(record, rep), p[rep.molecule_id].to_numpy())
    assert record['report_auc'] > .9 and record['report_c3_captured'] > .8
    cal = frame[frame.role.eq('calibration')]
    assert abs((p[cal.molecule_id] >= record['threshold']).mean() - .5) < .05
    json.dumps(record)
    _, everything = ff.gate(frame, dict(cfg, gate_share=1.))
    assert everything['threshold'] == -np.inf


def test_arms_timing_projection_and_choice():
    cfg = dict(arms={'a': dict(hypotheses=1), 'bad': dict(nope=1)}, tier='Good', tier_arms={'Good': ['a'], 'Best': ['a', 'x']},
               hidden_molecules=400, gate_share=.5, t4_slowdown=2., budget_seconds=1000)
    assert ff.arm_config(cfg, 'a')['hypotheses'] == 1 and ff.arm_config(cfg, 'a')['levels'] == [3]
    with pytest.raises(KeyError):
        ff.arm_config(cfg, 'bad')
    assert ff.arms_for_tier(cfg) == ['a']
    with pytest.raises(KeyError):
        ff.arms_for_tier(dict(cfg, tier='Best'))
    t = ff.timing([dict(molecule_id='m', seconds=2.), dict(molecule_id='m', seconds=4.), dict(molecule_id='n', seconds=6.)])
    assert t['seconds_per_molecule'] == 6. and t['seconds_per_job'] == 4.
    assert ff.projected_seconds(t, cfg) == 400 * .5 * 6. * 2.
    assert ff.timing([])['seconds_per_molecule'] is None
    assert ff.gated_jobs([dict(molecule_id='m'), dict(molecule_id='z')], {'m'}) == [dict(molecule_id='m')]

    def arm(cal, tau, seconds, lower):
        return dict(projected_hidden_seconds=seconds, promotion=dict(
            rule=dict(calibration_mrr25=cal, tau=tau, slot=1), report=dict(paired=dict(ci95=[lower, .1]), rank1_lost=0)))
    # The slower arm has the better calibration score but does not fit the budget.
    name, verdict = ff.choose({'fast': arm(.5, .7, 900, .01), 'slow': arm(.6, .7, 5000, .02)}, cfg)
    assert (name, verdict) == ('fast', 'SUPPORTED')
    assert ff.choose({'fast': arm(.5, .7, 900, -.01)}, cfg) == ('fast', 'NOT_SUPPORTED')
    assert ff.choose({'fast': arm(.5, None, 900, .01)}, cfg)[1] == 'CALIBRATION_PROMOTES_NOTHING'
    assert ff.choose({'slow': arm(.6, .7, 5000, .02)}, cfg) == (None, 'NO_ARM_FITS_BUDGET')


def test_end_to_end_reference_arm(tmp_path, monkeypatch, capsys):
    from casmi import class3_bench, class3_judge
    bench, judge, edits = synthetic(tmp_path)
    (edits / 'proposers.json').write_text(json.dumps({'edit020': dict(seconds=50., molecules=10)}))
    answers = bench.answers(); truth = dict(zip(answers.molecule_id, answers.smiles))
    ref = tmp_path / 'exp104'; ref.mkdir(); (ref / 'mist_adapted.pt').write_text('')
    rows = [dict(molecule_id=m, level=3, formula='C2H6O', weight=1., seconds=3.,
                 smiles=[truth[m] if m.endswith(tuple('13579')) else 'CCCCCCCCCCO', 'CCCCCCCCCCCCN'], similarities=[.6, .4])
            for m in answers.molecule_id]
    rows.append(dict(rows[0], level=2))
    (ref / 'generated.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    class FakeJudge:
        def __init__(self, folder):
            pass

        def score(self, mid, smiles):
            return np.array([12. if s == truth[mid] else -5. for s in smiles])
    monkeypatch.setattr(class3_bench, 'require_stages', lambda cfg, paths, stages: {'benchmark': tmp_path, 'judge': judge, 'frigid_adapted': ref})
    monkeypatch.setattr(class3_bench, 'Bench', lambda folder: bench)
    monkeypatch.setattr(class3_judge, 'Judge', FakeJudge)
    cfg = dict(exp_id='exp_130', seed=42, tier='Good', arms={'ref_exp104': dict(reuse_exp104=True)}, tier_arms={'Good': ['ref_exp104']},
               gate_share=.6, molecules_limit=None, l2_grid=[.1, 1.], folds=4, thresholds=[.5, .7], slots=[1, 2],
               delta_grid=[0., 2.], lambda_grid=[0.], bootstrap_draws=200, hidden_molecules=400, t4_slowdown=2.5, budget_seconds=14400,
               compare={'edits_cmp': dict(run=str(edits), proposer='edit020')})
    out = tmp_path / 'out'; out.mkdir()
    metrics = ff.run(cfg, SimpleNamespace(WORK=tmp_path, SCRATCH=tmp_path), out)
    s = metrics['summary']['ref_exp104']
    assert metrics['chosen_arm'] == 'ref_exp104' and metrics['verdict'] == 'SUPPORTED'
    assert s['rank1_lost'] == 0 and s['promotion_delta'] > 0 and s['seconds_per_molecule'] == 3.
    assert 0 < metrics['gate']['gated'] < len(answers)
    c = metrics['summary']['edits_cmp']
    assert c['seconds_per_molecule'] == 5. and c['projected_hidden_seconds'] is None and c['promotion_delta'] is not None
    for name in ('gate.json', 'arms.json', 'selection.json', 'features.parquet', 'arm_ref_exp104/exp130_ref_exp104_proposals.parquet',
                 'arm_ref_exp104/exp130_ref_exp104_policy_grid.parquet'):
        assert (out / f'exp130_{name}').exists(), name
    selection = json.loads((out / 'exp130_selection.json').read_text())
    assert selection['arm'] == 'ref_exp104' and 'weights' in selection['gate']
    props = pd.read_parquet(out / 'exp130_arm_ref_exp104' / 'exp130_ref_exp104_proposals.parquet')
    assert 0 < props.molecule_id.nunique() <= metrics['gate']['gated']
    assert 'VERDICT: SUPPORTED' in capsys.readouterr().out


def test_package_lookup_and_completeness(tmp_path):
    folder = tmp_path / 'input' / 'casmi26-frigid-v1'; folder.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        fp.find_package(tmp_path / 'input')
    (folder / fp.FILES['manifest']).write_text(json.dumps(dict(python_minor='3.10')))
    assert fp.find_package(tmp_path / 'input') == folder
    with pytest.raises(FileNotFoundError, match='exp131_wheels.tar'):
        fp.check_package(folder)
    for key in fp.REQUIRED:
        (folder / fp.FILES[key]).touch()
    (folder / fp.FILES['manifest']).write_text(json.dumps(dict(python_minor='3.10')))
    assert fp.check_package(folder)['python_minor'] == '3.10'
    assert all(name.startswith('exp131_') for name in fp.FILES.values())
