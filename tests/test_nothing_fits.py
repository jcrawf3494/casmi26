"""exp_119 / idea_189 detector: model math, promotion, and an end-to-end synthetic benchmark."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from casmi import nothing_fits as nf
from casmi import sprint_data as sd


def test_logistic_auc_and_scaler():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)); y = (x[:, 0] - .5 * x[:, 1] + rng.normal(scale=.5, size=400) > 0).astype(float)
    w = nf.fit_logistic(x, y, 1.)
    assert w[1] > 0 > w[2] and abs(w[3]) < abs(w[1]) / 3
    assert nf.auc(y, nf.predict(w, x)) > .9
    assert nf.auc(np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4])) == 1.
    assert nf.auc(np.array([0, 1]), np.array([.5, .5])) == .5 and nf.auc(np.ones(3), np.arange(3)) is None
    frame = pd.DataFrame(dict(a=[1., np.nan, 3., 5.], b=[1., 1., 1., 1.]))
    s = nf.Scaler(frame, ['a', 'b'])
    z = s(frame)
    assert s.columns() == ['a', 'b', 'a_missing'] and np.isfinite(z).all() and z.shape == (4, 3)
    assert s.fill[0] == 3. and np.allclose(z[:, 1], 0.)


def test_promotion_moves_one_proposal_and_keeps_the_rest_in_order():
    base = pd.DataFrame(dict(molecule_id=['m'] * 3 + ['n'] * 2, candidate_key=['A', 'B', 'C', 'D', 'E'], rank=[1, 2, 3, 1, 2]))
    table = nf.promote(base, {'m': 'X', 'n': 'Y'}, {'m'}, 1, ['m', 'n', 'o'])
    assert table[table.molecule_id.eq('m')].candidate_key.tolist() == ['X', 'A', 'B', 'C']
    assert table[table.molecule_id.eq('n')].candidate_key.tolist() == ['D', 'E']
    keep = nf.promote(base, {'m': 'C'}, {'m'}, 2, ['m'])
    assert keep.candidate_key.tolist() == ['A', 'C', 'B'] and keep['rank'].tolist() == [1, 2, 3]
    best = pd.DataFrame(dict(molecule_id=['m', 'm', 'n'], source=['e', 'q', 'q'], candidate_key=['K1', 'K2', 'K3'],
                             smiles='C', judge_score=[1., 2., 0.]))
    picks = nf.choices(best, ['e', 'q'])
    assert picks['e'] == {'m': 'K1'} and picks['q'] == {'m': 'K2', 'n': 'K3'} and picks['any'] == {'m': 'K2', 'n': 'K3'}


def synthetic(tmp_path, n=80, seed=0):
    """C2 molecules: the answer leads a confident judge list. C3: a weak list and a strong proposal."""
    rng = np.random.default_rng(seed)
    pool = ['C' * k + tail for k in range(1, 9) for tail in ('', 'O', 'N', 'Cl')]
    chem = {s: sd.chemistry(s) for s in pool}
    queries, answers, base, rel, props, hyp = [], [], [], [], [], []
    for i in range(n):
        mid = f'c3_{i:05d}'; c3 = i % 2 == 1; role = 'calibration' if i < n // 2 else 'report'
        order = list(rng.permutation(len(pool))[:12]); answer = pool[order[0]]
        scores = np.sort(rng.normal(2 if c3 else 6, 1, 11))[::-1]
        listed = order[1:] if c3 else order[:11]
        base += [dict(molecule_id=mid, candidate_key=chem[pool[j]][0], smiles=pool[j], score=float(s), rank=r + 1)
                 for r, (j, s) in enumerate(zip(listed, scores))]
        rel.append(dict(molecule_id=mid, relative_rank=1, candidate_key='R', smiles='CCO', score=float(scores[0] + (3 if c3 else 0)), mass=50.))
        props.append(dict(molecule_id=mid, smiles=answer if c3 else 'CCCCCCCCCCO', candidate_key=chem[answer][0] if c3 else 'Z' * 14,
                          proposer='edit020', proposer_rank=1, proposer_score=0., judge_score=float(scores[0] + rng.normal(1, .3))))
        hyp.append(dict(molecule_id=mid, rank=1, formula=chem[pool[listed[0]]][3], log_prior=-.5))
        queries.append(dict(molecule_id=mid, role=role, cohort='absent' if c3 else 'present', neutral_mass=float(chem[answer][2]),
                            ionization='positive', n_spectra=2, spectrum_rows=[0]))
        answers.append(dict(molecule_id=mid, role=role, cohort='absent' if c3 else 'present', novelty_proxy='C3' if c3 else 'C2',
                            answer_key=chem[answer][0], smiles=answer))
    judge = tmp_path / 'judge'; judge.mkdir(); edits = tmp_path / 'edits'; edits.mkdir()
    pd.DataFrame(base).to_parquet(judge / 'baseline.parquet'); pd.DataFrame(rel).to_parquet(judge / 'relatives.parquet')
    pd.DataFrame(dict(molecule_id=[q['molecule_id'] for q in queries], row=np.arange(n))).to_parquet(judge / 'index.parquet')
    np.save(judge / 'fingerprints.npy', rng.random((n, 2048)).astype(np.float16))
    pd.DataFrame(props).to_parquet(edits / 'proposals.parquet')
    answers = pd.DataFrame(answers)
    bench = SimpleNamespace(queries=pd.DataFrame(queries), hypotheses=pd.DataFrame(hyp), answers=lambda: answers)
    return bench, judge, edits


def test_end_to_end_detector_and_frozen_promotion(tmp_path, monkeypatch, capsys):
    from casmi import class3_bench
    bench, judge, edits = synthetic(tmp_path)
    monkeypatch.setattr(class3_bench, 'require_stages', lambda cfg, paths, stages: {'benchmark': tmp_path, 'judge': judge})
    monkeypatch.setattr(class3_bench, 'Bench', lambda folder: bench)
    cfg = dict(exp_id='exp_119', seed=42, proposers={'edits': 'edit020', 'qwen': 'qwen_L3'}, allow_missing_stages=True,
               edits_run=str(edits), qwen_run=str(tmp_path / 'missing'), l2_grid=[.1, 1.], folds=4,
               thresholds=[.5, .7, .9], slots=[1, 2], bootstrap_draws=200)
    out = tmp_path / 'out'; out.mkdir()
    metrics = nf.run(cfg, SimpleNamespace(WORK=tmp_path), out)
    assert metrics['proposers'] == ['edit020'] and metrics['skipped_stages']
    assert metrics['detector']['report_auc'] > .9
    assert metrics['selected_rule']['tau'] is not None and metrics['report']['rank1_lost'] == 0
    assert metrics['verdict'].startswith('PROMOTION_SUPPORTED')
    assert metrics['diagnostics']['oracle_c3_only']['new']['all']['mrr25'] >= metrics['report']['new']['all']['mrr25'] - 1e-9
    for name in ('detector.json', 'policy_grid.parquet', 'per_molecule.parquet', 'features.parquet', 'evaluation.json'):
        assert (out / f'exp119_{name}').exists()
    features = pd.read_parquet(out / 'exp119_features.parquet')
    assert not {'novelty_proxy', 'cohort', 'nothing_fits'} & set(features.columns)
    assert 'Detector: report AUC' in capsys.readouterr().out
    cfg['allow_missing_stages'] = False
    with pytest.raises(FileNotFoundError):
        nf.run(cfg, SimpleNamespace(WORK=tmp_path), out)
