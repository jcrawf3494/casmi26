"""exp_116 contracts: the rule stays frozen, promotion is leader-only, failure keeps the baseline."""
from pathlib import Path

import pandas as pd
import pytest

from casmi import leader_gate, leader_submission as ls, sprint_baseline
from casmi.metric import smiles_to_inchikey14 as key

CFG = dict(expected_gate_revision=1, selected_rule='simulators_and_neural', library_gate=.9,
           minimum_source_votes=2, margin_gates=[0., .25, .5], spectrum_gates=[.67, .8],
           minimum_spectra=2)
# m1: the simulators and both scorers prefer the earlier leader. m2: a disagreement the
# simulators reject. m3: a disagreement with no candidate evidence at all.
EARLY = {'m1': ['CC', 'CCC'], 'm2': ['CCCC', 'CCC'], 'm3': ['CCCCC', 'CCC']}
FINAL = {'m1': ['CCC', 'CC'], 'm2': ['CCC', 'CCCC'], 'm3': ['CCC', 'CCCCC']}


def listing(source):
    return pd.DataFrame([dict(molecule_id=mid, smiles=';'.join(v)) for mid, v in source.items()])


def evidence(tmp_path, favour_early=('m1',), molecules=('m1', 'm2')):
    rows = []
    for mid in molecules:
        early_first, final_first = EARLY[mid][0], FINAL[mid][0]
        prefer = mid in favour_early
        for smi, neural, sim in [(early_first, 2. if prefer else 0., 2. if prefer else 0.),
                                 (final_first, 0. if prefer else 2., 0. if prefer else 2.),
                                 ('CCCCCC', 1., 1.)]:
            rows.append(dict(molecule_id=mid, metric_key=key(smi), smiles=smi, library_max=.95,
                             main_rank=1 if prefer else 2, engine2_rank=1, pubchem_rank=0,
                             ice=sim, gl=sim, n_spectra=2, neural_score=neural, neural_ok=True))
    frame = pd.DataFrame(rows)
    for name in ls.GATE_EVIDENCE:
        frame.to_parquet(tmp_path/name, index=False)
    return [tmp_path]


def test_only_a_frozen_acting_rule_is_accepted():
    assert 'simulators_and_neural' in ls.rule_family(CFG) and 'keep_final' in ls.rule_family(CFG)
    rule, family, policy = ls.frozen_rule(CFG)
    assert rule == 'simulators_and_neural' and policy is None and 'always_early_leader' in family
    with pytest.raises(ValueError, match='not an acting rule'):
        ls.frozen_rule(dict(CFG, selected_rule='keep_final'))
    with pytest.raises(ValueError, match='not an acting rule'):
        ls.frozen_rule(dict(CFG, selected_rule='leader_rule_invented_today'))
    with pytest.raises(ValueError, match='different leader_gate revision'):
        ls.frozen_rule(dict(CFG, expected_gate_revision=leader_gate.REVISION+1))


def test_saved_policy_must_agree_with_config(tmp_path):
    record = tmp_path/'selected_rule.json'
    record.write_text('{"selected_rule": "always_early_leader"}', encoding='utf-8')
    with pytest.raises(ValueError, match='differs from the saved'):
        ls.frozen_rule(dict(CFG, selected_rule_json=str(record)))
    record.write_text('{"selected_rule": "simulators_and_neural"}', encoding='utf-8')
    assert ls.frozen_rule(dict(CFG, selected_rule_json=str(record)))[2]['selected_rule'] == CFG['selected_rule']


def test_promotion_is_leader_only_and_untouched_elsewhere(tmp_path):
    gated, report = ls.decide(listing(EARLY), listing(FINAL), evidence(tmp_path), CFG['selected_rule'],
                              CFG, tmp_path/'out')
    published = dict(zip(gated.molecule_id, gated.smiles))
    assert report['promoted'] == 1 and report['promoted_molecules'] == ['m1']
    assert report['disagreements'] == 2 and report['excluded_from_gate'] == 1
    # The promoted molecule leads with the earlier leader; the final tail keeps its order.
    assert published['m1'] == 'CC;CCC'
    # A rejected disagreement and an evidence-less molecule publish the final list unchanged.
    assert published['m2'] == ';'.join(FINAL['m2']) and published['m3'] == ';'.join(FINAL['m3'])
    assert ls.verify(listing(FINAL), gated, report)['changed_lists'] == 1
    assert (tmp_path/'out'/'exp116_leader_decisions.parquet').is_file()
    assert (tmp_path/'out'/'exp116_gate_report.json').is_file()


def test_rule_choice_changes_only_which_disagreements_fire(tmp_path):
    roots = evidence(tmp_path)
    gated, report = ls.decide(listing(EARLY), listing(FINAL), roots, 'always_early_leader', CFG,
                              tmp_path/'out2')
    published = dict(zip(gated.molecule_id, gated.smiles))
    assert report['promoted'] == 2 and published['m2'] == 'CCCC;CCC'
    assert published['m3'] == ';'.join(FINAL['m3'])     # still excluded: no evidence
    assert ls.verify(listing(FINAL), gated, report)['changed_lists'] == 2


def test_missing_evidence_and_unusable_lists_never_lose_the_submission(tmp_path):
    with pytest.raises(FileNotFoundError, match='gate evidence'):
        ls.decide(listing(EARLY), listing(FINAL), [tmp_path/'empty'], CFG['selected_rule'], CFG, tmp_path/'o')
    roots = evidence(tmp_path)
    early = listing(dict(EARLY, m1=['not a molecule at all']))
    gated, report = ls.decide(early, listing(FINAL), roots, CFG['selected_rule'], CFG, tmp_path/'o2')
    assert report['unusable_early_lists'] == 1 and report['promoted'] == 0
    assert dict(zip(gated.molecule_id, gated.smiles))['m1'] == ';'.join(FINAL['m1'])


def test_verify_rejects_a_changed_tail_or_an_unannounced_change(tmp_path):
    gated, report = ls.decide(listing(EARLY), listing(FINAL), evidence(tmp_path), CFG['selected_rule'],
                              CFG, tmp_path/'out3')
    disturbed = gated.copy()
    disturbed.loc[disturbed.molecule_id.eq('m1'), 'smiles'] = 'CC;CCCCCC'
    with pytest.raises(ValueError, match='disturbed the final tail'):
        ls.verify(listing(FINAL), disturbed, report)
    silent = gated.copy()
    silent.loc[silent.molecule_id.eq('m2'), 'smiles'] = 'CCCC;CCC'
    with pytest.raises(ValueError, match='without the rule firing'):
        ls.verify(listing(FINAL), silent, report)
    short = gated.copy()
    short.loc[short.molecule_id.eq('m1'), 'smiles'] = ''
    with pytest.raises(ValueError, match='1-25 unique parseable'):
        ls.verify(listing(FINAL), short, report)


def test_promotion_caps_at_twenty_five_slots(tmp_path):
    full = {'m1': ['C'*n for n in range(1, 26)]}
    early = {'m1': ['CC(C)CC(C)(C)C'] + full['m1'][:3]}
    rows = []
    for smi, neural, sim in [(early['m1'][0], 2., 2.), (full['m1'][0], 0., 0.), ('CCCCCC', 1., 1.)]:
        rows.append(dict(molecule_id='m1', metric_key=key(smi), library_max=.95, main_rank=1,
                         engine2_rank=1, pubchem_rank=0, ice=sim, gl=sim, n_spectra=2,
                         neural_score=neural, neural_ok=True))
    for name in ls.GATE_EVIDENCE:
        pd.DataFrame(rows).to_parquet(tmp_path/name, index=False)
    gated, report = ls.decide(listing(early), listing(full), [tmp_path], CFG['selected_rule'], CFG,
                              tmp_path/'out4')
    values = gated.smiles.iloc[0].split(';')
    assert report['promoted'] == 1 and len(values) == 25
    assert values == [early['m1'][0]] + full['m1'][:24]
    assert ls.verify(listing(full), gated, report)['changed_lists'] == 1


def test_core43_stage_only_reroutes_the_frozen_runner():
    seen = []
    original = lambda args, log, name, quiet=None: seen.append((list(args), name)) or 'ok'
    staged = sprint_baseline.core43_stage(original, '/out/exp116_core43_predictions.csv')
    assert staged([  'python', '/code/runner.py', 'marker', '/work'], 'log', 'baseline') == 'ok'
    assert staged(['python', '/code/eng_runner.py', '/work'], 'log', 'engine') == 'ok'
    first, second = seen
    assert Path(first[0][1]).name == 'leader_runner.py'
    assert first[0][2:] == ['marker', '/work', '/out/exp116_core43_predictions.csv']
    assert second[0] == ['python', '/code/eng_runner.py', '/work']
    assert getattr(staged, 'casmi_core43', False)


def test_snapshot_cutoff_matches_the_scored_prefix_experiment():
    from casmi import leader_runner, prefusion
    assert leader_runner.CORE_CELL == ls.CORE_CELL == prefusion.STOP_CELL == 43


def staged_run(tmp_path, monkeypatch, *, snapshot=True):
    """Drive run() with the baseline/edit stage faked out; everything after it is the real path."""
    from types import SimpleNamespace
    from casmi import edit_pilot
    work = tmp_path/'work'
    work.mkdir()
    out = tmp_path/'out'
    out.mkdir()

    def fake_infer(cfg, paths, stage, package_folder=None):
        Path(stage).mkdir(parents=True, exist_ok=True)
        listing(FINAL).to_csv(work/'submission.csv', index=False)
        evidence(work)
        if snapshot:
            listing(EARLY).to_csv(cfg['core43_snapshot'], index=False)
        return dict(verdict='EDIT_PILOT_FULL_INFERENCE', hidden_rerun=True)

    monkeypatch.setattr(edit_pilot, 'infer', fake_infer)
    cfg = dict(CFG, exp_id='exp_116', predicted_lb=.481, maximum_seconds=28800,
               gate_reserve_seconds=1200)
    metrics = ls.run(cfg, SimpleNamespace(WORK=work), out)
    published = pd.read_csv(work/'submission.csv', dtype=str, keep_default_na=False)
    return metrics, published, out, work


def test_run_publishes_the_gated_file_and_keeps_the_baseline_copy(tmp_path, monkeypatch):
    metrics, published, out, _ = staged_run(tmp_path, monkeypatch)
    assert metrics['verdict'] == 'LEADER_GATE_APPLIED' and metrics['gate']['promoted'] == 1
    assert dict(zip(published.molecule_id, published.smiles))['m1'] == 'CC;CCC'
    assert pd.read_csv(out/'exp116_baseline_submission.csv', dtype=str).smiles.tolist() == \
        [';'.join(v) for v in FINAL.values()]
    assert (out/'exp116_gated_predictions.csv').is_file()
    assert metrics['gate_skipped_reason'] is None


def test_a_missing_snapshot_publishes_the_baseline_submission_unchanged(tmp_path, monkeypatch):
    metrics, published, out, _ = staged_run(tmp_path, monkeypatch, snapshot=False)
    assert metrics['verdict'] == 'LEADER_GATE_NOT_APPLIED' and 'core43 snapshot' in metrics['gate_skipped_reason']
    assert published.smiles.tolist() == [';'.join(v) for v in FINAL.values()]
    assert not (out/'exp116_gated_predictions.csv').exists()


def test_an_exhausted_budget_skips_the_gate_rather_than_failing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from casmi import edit_pilot
    work = tmp_path/'w'; work.mkdir(); out = tmp_path/'o'; out.mkdir()
    monkeypatch.setattr(edit_pilot, 'infer', lambda cfg, paths, stage, package_folder=None: (
        Path(stage).mkdir(parents=True, exist_ok=True), listing(FINAL).to_csv(work/'submission.csv', index=False),
        dict(verdict='EDIT_PILOT_PARTIAL_INFERENCE'))[-1])
    metrics = ls.run(dict(CFG, exp_id='exp_116', predicted_lb=.481, maximum_seconds=1,
                          gate_reserve_seconds=1200), SimpleNamespace(WORK=work), out)
    assert metrics['verdict'] == 'LEADER_GATE_NOT_APPLIED' and 'budget' in metrics['gate_skipped_reason']
    assert (work/'submission.csv').is_file() and metrics['budget_exceeded'] is False


def test_a_short_or_placeholder_hidden_baseline_row_is_republished_verbatim(tmp_path):
    # exp_113 v3 can publish a short list, and an empty supplied row keeps a placeholder. Neither
    # may be rewritten by the gate, and neither may cost the whole intervention.
    quirky = dict(FINAL, m2=['CCC'], m3=[''])
    gated, report = ls.decide(listing(EARLY), listing(quirky), evidence(tmp_path),
                              CFG['selected_rule'], CFG, tmp_path/'out5')
    published = dict(zip(gated.molecule_id, gated.smiles))
    assert report['promoted'] == 1 and report['unusable_baseline_lists'] == 1
    assert published['m1'] == 'CC;CCC'
    assert published['m2'] == 'CCC' and published['m3'] == ''
    check = ls.verify(listing(quirky), gated, report)
    assert check['changed_lists'] == 1


def test_an_unusable_baseline_row_is_recorded_and_left_alone(tmp_path):
    broken = dict(FINAL, m2=['not a molecule at all'])
    gated, report = ls.decide(listing(EARLY), listing(broken), evidence(tmp_path),
                              CFG['selected_rule'], CFG, tmp_path/'out6')
    assert report['unusable_baseline_lists'] == 1 and report['promoted'] == 1
    assert dict(zip(gated.molecule_id, gated.smiles))['m2'] == 'not a molecule at all'
