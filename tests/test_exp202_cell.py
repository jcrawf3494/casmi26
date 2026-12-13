"""exp_202: the notebook cell runs end to end in a fake Kaggle layout and fails safe."""
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip('rdkit')
pytest.importorskip('pyarrow')

CELL = Path(__file__).resolve().parents[1] / 'notebooks' / 'exp202_tail_portfolio_cell.py'

CAFFEINE = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'          # C8H10N4O2
PARAXANTHINE = 'Cn1cnc2c1c(=O)[nH]c(=O)n2C'       # C7H8N4O2
THEOBROMINE = 'Cn1cnc2[nH]c(=O)n(C)c(=O)c12'      # C7H8N4O2
THEOPHYLLINE = 'Cn1c(=O)c2[nH]cnc2n(C)c1=O'       # C7H8N4O2
PHENOL = 'Oc1ccccc1'
ANILINE = 'Nc1ccccc1'
BENZOIC = 'OC(=O)c1ccccc1'
TOLUENE = 'Cc1ccccc1'


def layout(tmp_path, lists, pool_rows, weak, generated=None):
    """Write a fake /kaggle/working and one attached pool; return the globals for the cell."""
    root = tmp_path / 'working'
    root.mkdir()
    pd.DataFrame([(m, ';'.join(v)) for m, v in lists.items()],
                 columns=['molecule_id', 'smiles']).to_csv(root / 'submission.csv', index=False)
    pool_dir = tmp_path / 'input' / 'pool'
    pool_dir.mkdir(parents=True)
    pd.DataFrame(pool_rows, columns=['smiles', 'formula']).to_parquet(pool_dir / 'pool.parquet')
    if generated is not None:
        (root / 'exp201_proposals.json').write_text(json.dumps(generated), encoding='utf-8')
    return {'ROOT': root, '_weak_group': lambda: list(weak), '__name__': 'exp202_cell'}


def run(scope, monkeypatch, tmp_path, formula_column=True):
    from casmi import tail_flood
    found = lambda *a, **k: [str(p) for p in sorted((tmp_path / 'input').rglob('*.parquet'))]
    monkeypatch.setattr(tail_flood, 'discover_formula_pools',
                        found if formula_column else (lambda *a, **k: []))
    monkeypatch.setattr(tail_flood, 'discover_structure_pools', found)
    source = CELL.read_text()
    exec(compile(source, str(CELL), 'exec'), scope)
    return scope['EXP202_RESULT']


def lists_of(root):
    frame = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    return {str(m): s.split(';') for m, s in zip(frame.molecule_id, frame.smiles)}


def test_cell_fills_the_weak_tail_and_leaves_rank1_alone(tmp_path, monkeypatch):
    scope = layout(
        tmp_path,
        {'m1': [PARAXANTHINE, PHENOL], 'm2': [PHENOL, ANILINE]},
        [(THEOBROMINE, 'C7H8N4O2'), (THEOPHYLLINE, 'C7H8N4O2'), (CAFFEINE, 'C8H10N4O2'),
         (TOLUENE, 'C7H8'), (BENZOIC, 'C7H6O2')],
        weak=['m1'])
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'applied', result
    out = lists_of(scope['ROOT'])
    assert out['m1'][0] == PARAXANTHINE
    assert out['m2'] == [PHENOL, ANILINE]          # strong molecule untouched
    assert THEOBROMINE in out['m1'] and THEOPHYLLINE in out['m1']
    assert result['rank1_changed'] == 0
    assert result['filled'] == 1


def test_cell_hedges_across_two_formula_hypotheses(tmp_path, monkeypatch):
    scope = layout(
        tmp_path,
        {'m1': [PARAXANTHINE, CAFFEINE, PHENOL]},
        [(THEOBROMINE, 'C7H8N4O2'), (TOLUENE, 'C8H10N4O2')],
        weak=['m1'])
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'applied', result
    out = lists_of(scope['ROOT'])
    assert THEOBROMINE in out['m1']
    assert out['m1'][0] == PARAXANTHINE
    assert result['by_stream'].get('isomers_1', 0) >= 1


def test_cell_adds_generator_proposals_as_their_own_stream(tmp_path, monkeypatch):
    scope = layout(
        tmp_path,
        {'m1': [PARAXANTHINE, PHENOL]},
        [(THEOBROMINE, 'C7H8N4O2')],
        weak=['m1'],
        generated={'m1': [BENZOIC]})
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'applied', result
    out = lists_of(scope['ROOT'])
    assert BENZOIC in out['m1']
    assert result['by_stream'].get('generator', 0) == 1


def test_cell_keeps_the_requested_original_entries(tmp_path, monkeypatch):
    scope = layout(
        tmp_path,
        {'m1': [PARAXANTHINE, PHENOL, ANILINE, BENZOIC]},
        [(THEOBROMINE, 'C7H8N4O2')],
        weak=['m1'])
    run(scope, monkeypatch, tmp_path)
    out = lists_of(scope['ROOT'])
    assert out['m1'][:3] == [PARAXANTHINE, PHENOL, ANILINE]   # keep = 2


def test_cell_keeps_the_submission_when_no_pool_is_attached(tmp_path, monkeypatch):
    scope = layout(tmp_path, {'m1': [PARAXANTHINE, PHENOL]}, [(TOLUENE, 'C7H8')], weak=['m1'])
    for parquet in (tmp_path / 'input').rglob('*.parquet'):
        parquet.unlink()
    before = lists_of(scope['ROOT'])
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'error_submission_kept'
    assert lists_of(scope['ROOT']) == before


def test_cell_keeps_the_submission_when_the_weak_group_helper_raises(tmp_path, monkeypatch):
    scope = layout(tmp_path, {'m1': [PARAXANTHINE]}, [(THEOBROMINE, 'C7H8N4O2')], weak=['m1'])

    def boom():
        raise RuntimeError('helper exploded')

    scope['_weak_group'] = boom
    before = lists_of(scope['ROOT'])
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'error_submission_kept'
    assert 'helper exploded' in result['error']
    assert lists_of(scope['ROOT']) == before


def test_cell_writes_its_audit_either_way(tmp_path, monkeypatch):
    scope = layout(tmp_path, {'m1': [PARAXANTHINE]}, [(THEOBROMINE, 'C7H8N4O2')], weak=['m1'])
    run(scope, monkeypatch, tmp_path)
    audit = json.loads((scope['ROOT'] / 'exp202_tail_portfolio_audit.json').read_text())
    assert audit['config']['keep'] == 2
    assert audit['result']['status'] in ('applied', 'error_submission_kept')


def test_cell_never_produces_a_duplicate_metric_identity(tmp_path, monkeypatch):
    """Caffeine is already listed; the pool offers it again under the same formula."""
    scope = layout(
        tmp_path,
        {'m1': [CAFFEINE, PHENOL]},
        [(CAFFEINE, 'C8H10N4O2'), (PARAXANTHINE, 'C8H10N4O2')],
        weak=['m1'])
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'applied', result
    out = lists_of(scope['ROOT'])
    from casmi.metric import smiles_to_inchikey14
    keys = [smiles_to_inchikey14(s) for s in out['m1']]
    assert len(set(keys)) == len(keys)
    assert out['m1'][0] == CAFFEINE


def test_cell_respects_a_disabled_config(tmp_path, monkeypatch):
    scope = layout(tmp_path, {'m1': [PARAXANTHINE]}, [(THEOBROMINE, 'C7H8N4O2')], weak=['m1'])
    before = lists_of(scope['ROOT'])
    source = CELL.read_text().replace("'enabled': True", "'enabled': False")
    from casmi import tail_flood
    monkeypatch.setattr(tail_flood, 'discover_formula_pools', lambda *a, **k: [])
    exec(compile(source, str(CELL), 'exec'), scope)
    assert scope['EXP202_RESULT']['status'] == 'error_submission_kept'
    assert lists_of(scope['ROOT']) == before


def test_discovery_finds_an_attached_pool_and_skips_other_parquets(tmp_path):
    """The real discovery, not the monkeypatched one."""
    from casmi import tail_flood
    root = tmp_path / 'input'
    (root / 'pool').mkdir(parents=True)
    pd.DataFrame([(CAFFEINE, 'C8H10N4O2')],
                 columns=['smiles', 'formula']).to_parquet(root / 'pool' / 'pool.parquet')
    pd.DataFrame([(1, 2)], columns=['mz', 'intensity']).to_parquet(root / 'pool' / 'spectra.parquet')
    found = tail_flood.discover_formula_pools(str(root))
    assert [Path(p).name for p in found] == ['pool.parquet']
    assert tail_flood.load_formula_pool(found) == {'C8H10N4O2': [CAFFEINE]}


def test_cell_indexes_a_pool_that_has_no_formula_column(tmp_path, monkeypatch):
    """The pool carries only SMILES; RDKit supplies the formulas for the wanted ones."""
    root = tmp_path / 'working'
    root.mkdir()
    pd.DataFrame([('m1', ';'.join([PARAXANTHINE, PHENOL]))],
                 columns=['molecule_id', 'smiles']).to_csv(root / 'submission.csv', index=False)
    pool_dir = tmp_path / 'input' / 'pool'
    pool_dir.mkdir(parents=True)
    pd.DataFrame({'smiles': [THEOBROMINE, THEOPHYLLINE, TOLUENE]}).to_parquet(
        pool_dir / 'structures.parquet')
    scope = {'ROOT': root, '_weak_group': lambda: ['m1'], '__name__': 'exp202_cell'}
    result = run(scope, monkeypatch, tmp_path, formula_column=False)
    assert result['status'] == 'applied', result
    assert result['pool_indexed_with_rdkit'] is True
    out = lists_of(root)
    assert out['m1'][0] == PARAXANTHINE
    assert THEOBROMINE in out['m1'] and THEOPHYLLINE in out['m1']
    assert TOLUENE not in out['m1']          # wrong formula, never indexed


def test_cell_orders_each_stream_by_the_similarity_scorer(tmp_path, monkeypatch):
    """The cell owns the wiring: whatever similarity_to returns decides the order."""
    scope = layout(
        tmp_path,
        {'m1': [PARAXANTHINE, PHENOL]},
        [(THEOBROMINE, 'C7H8N4O2'), (THEOPHYLLINE, 'C7H8N4O2')],
        weak=['m1'])
    from casmi import tail_flood
    monkeypatch.setattr(tail_flood, 'similarity_to',
                        lambda leader, **k: (lambda a, b: 1.0 if b == THEOPHYLLINE else 0.0))
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] == 'applied', result
    out = lists_of(scope['ROOT'])
    assert out['m1'][0] == PARAXANTHINE
    assert out['m1'].index(THEOPHYLLINE) < out['m1'].index(THEOBROMINE)


def test_cell_falls_back_to_source_priority_when_similarity_is_off(tmp_path, monkeypatch):
    scope = layout(
        tmp_path,
        {'m1': [PARAXANTHINE, PHENOL]},
        [(THEOBROMINE, 'C7H8N4O2'), (THEOPHYLLINE, 'C7H8N4O2')],
        weak=['m1'])
    from casmi import tail_flood

    def refuse(*a, **k):
        raise AssertionError('similarity_to must not be called when the switch is off')

    monkeypatch.setattr(tail_flood, 'similarity_to', refuse)
    monkeypatch.setattr(tail_flood, 'discover_formula_pools',
                        lambda *a, **k: [str(p) for p in
                                         sorted((tmp_path / 'input').rglob('*.parquet'))])
    source = CELL.read_text().replace("'order_by_similarity': True", "'order_by_similarity': False")
    exec(compile(source, str(CELL), 'exec'), scope)
    assert scope['EXP202_RESULT']['status'] == 'applied', scope['EXP202_RESULT']
    out = lists_of(scope['ROOT'])
    assert out['m1'].index(THEOBROMINE) < out['m1'].index(THEOPHYLLINE)


def test_cell_survives_an_unparseable_leader(tmp_path, monkeypatch):
    """similarity_to returns None there; the stream keeps source priority and nothing raises."""
    scope = layout(
        tmp_path,
        {'m1': ['not a molecule [[[', PHENOL]},
        [(THEOBROMINE, 'C7H8N4O2')],
        weak=['m1'])
    result = run(scope, monkeypatch, tmp_path)
    assert result['status'] in ('applied', 'error_submission_kept'), result
    out = lists_of(scope['ROOT'])
    assert out['m1'][0] == 'not a molecule [[['
