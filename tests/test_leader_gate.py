"""Focused leader-only and calibration isolation contracts."""
import pandas as pd
import pytest

from casmi import leader_gate as gate
from casmi.metric import smiles_to_inchikey14 as key


def fixture():
    early = pd.DataFrame({'molecule_id': ['m'], 'smiles': ['CC;CCC;CCCC']})
    final = pd.DataFrame({'molecule_id': ['m'], 'smiles': ['CCC;CCCC;CC']})
    neural = pd.DataFrame([dict(molecule_id='m', metric_key=key(s), library_max=.95,
        main_rank=1 if s == 'CC' else 2, engine2_rank=1 if s == 'CC' else 0,
        pubchem_rank=0, ice=v, gl=v, neural_ok=True, neural_score=v, n_spectra=2)
        for s, v in [('CC', 2.), ('CCC', 0.), ('CCCC', 1.)]])
    spectra = pd.DataFrame([dict(molecule_id='m', model=model, spectrum_id=sid,
        candidate_key=key(s), score=v) for model in ['public', 'v80']
        for sid in [1, 2] for s, v in [('CC', 2.), ('CCC', 0.), ('CCCC', 1.)]])
    return early, final, neural, spectra


def test_leader_promotion_preserves_other_order_and_missing_candidate_cap():
    early, final, _, _ = fixture()
    assert gate.promote(early, final, {'m'}).smiles.iloc[0] == 'CC;CCC;CCCC'
    assert gate.promote(early, final, set()).equals(final)
    final.smiles = [';'.join('C' * n for n in range(3, 28))]
    values = gate.promote(early, final, {'m'}).smiles.iloc[0].split(';')
    assert len(values) == 25 and values == ['CC'] + final.smiles.iloc[0].split(';')[:24]


def test_features_are_candidate_paired_and_require_complete_spectral_pairs():
    early, final, neural, spectra = fixture()
    stats = gate.features(early, final, neural, neural, neural, spectra)
    assert stats.pair_scored.iloc[0] and stats.public_margin.iloc[0] > 0
    assert stats.complete_spectrum_pairs.iloc[0] and stats.spectrum_preference.iloc[0] == 1
    # One missing candidate score must not look like agreement from all spectra.
    stats = gate.features(early, final, neural, neural, neural, spectra.iloc[1:])
    assert not stats.complete_spectrum_pairs.iloc[0]
    missing = neural[neural.metric_key.ne(key('CC'))]
    stats = gate.features(early, final, neural, missing, neural, spectra)
    assert not stats.pair_scored.iloc[0]


def test_wrong_cohort_or_duplicate_trace_stops():
    early, final, neural, spectra = fixture()
    final.molecule_id = ['other']
    with pytest.raises(ValueError, match='cohorts differ'):
        gate.features(early, final, neural, neural, neural, spectra)
    trace = pd.DataFrame([dict(molecule_id='m', rank=1, smiles='CC', candidate_key=key('CC'))] * 2)
    with pytest.raises(ValueError, match='Duplicate'):
        gate.trace_predictions(trace)


def test_report_outcomes_never_select_policy_and_ties_keep_final():
    labels = pd.DataFrame(dict(molecule_id=['cal', 'rep'], role=['calibration', 'report'], scaffold=['a', 'b']))
    base = pd.DataFrame(dict(molecule_id=['cal', 'rep'], rr=[0., 1.], top1=[False, True]))
    alt = pd.DataFrame(dict(molecule_id=['cal', 'rep'], rr=[1., 0.], top1=[True, False]))
    cfg = dict(seed=42, bootstrap_draws=32, minimum_calibration_changes=1, maximum_calibration_leader_losses=0)
    scores = {'keep_final': base, 'rule': alt}
    assert gate.select_rule(scores, base, labels, {'keep_final': 0, 'rule': 1}, cfg)[0] == 'rule'
    alt.loc[1, ['rr', 'top1']] = [1., True]
    assert gate.select_rule(scores, base, labels, {'keep_final': 0, 'rule': 1}, cfg)[0] == 'rule'
    assert gate.select_rule({'keep_final': base, 'rule': base}, base, labels,
                            {'keep_final': 0, 'rule': 1}, cfg)[0] == 'keep_final'


def test_complete_cached_workflow_writes_frozen_diagnostic_policy(tmp_path):
    import json
    early, final, neural, spectra = fixture()
    root, out = tmp_path / 'evidence', tmp_path / 'out'
    (root / 'trace').mkdir(parents=True)
    (root / 'evidence.json').write_text(json.dumps(dict(schema=1, complete=True)))
    (root / 'config.json').write_text(json.dumps(dict(exp_id='exp_088')))
    labels = pd.DataFrame(dict(molecule_id=['cal', 'rep'], role=['calibration', 'report'],
        scaffold=['a', 'b'], answer_key=[key('CC')] * 2, novelty_proxy=['C2'] * 2))
    labels.to_parquet(root / 'labels.parquet', index=False)
    copies = lambda frame: pd.concat([frame.assign(molecule_id=mid) for mid in ['cal', 'rep']], ignore_index=True)
    copies(final).to_csv(root / 'final.csv', index=False)
    trace = pd.DataFrame([dict(molecule_id='m', rank=i, smiles=s, candidate_key=key(s))
                          for i, s in enumerate(early.smiles.iloc[0].split(';'), 1)])
    copies(trace).to_parquet(root / 'trace/baseline_core_43.parquet', index=False)
    for name in ['neural_candidate_features', 'neural_public', 'neural_ours']:
        copies(neural).to_parquet(root / f'{name}.parquet', index=False)
    copies(spectra).to_parquet(root / 'spectrum_scores.parquet', index=False)
    cfg = dict(seed=42, bootstrap_draws=32, expected_evidence_exp_id='exp_088',
        minimum_calibration_changes=1, maximum_calibration_leader_losses=0,
        minimum_report_delta=.005, maximum_report_leader_losses=0,
        minimum_source_votes=2, library_gate=.9, margin_gates=[0.], spectrum_gates=[.8], minimum_spectra=2)
    result = gate.run(root, out, cfg)
    assert result['verdict'] == 'DEVELOPMENT_SIGNAL_ONLY' and not result['deployable']
    assert result['arms'][result['selected_rule']]['report_metrics']['all']['mrr25'] == 1.
    assert json.loads((out / 'selected_rule.json').read_text())['selection_role'] == 'calibration'
    assert not (out / 'submission.csv').exists()
    with pytest.raises(ValueError, match='already selected'):
        gate.run(root, out, cfg)
