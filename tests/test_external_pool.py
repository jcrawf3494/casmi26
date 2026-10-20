"""External pool (path B) and the external-data switch both paths obey (2026-10-18)."""
import numpy as np
import pandas as pd
import pytest

from casmi import external_pool as xp
from casmi.metric import smiles_to_inchikey14


def test_policy_requires_the_flag():
    with pytest.raises(ValueError, match='external_data'):
        xp.check_external_policy({})


def test_competition_only_path_refuses_named_assets():
    with pytest.raises(ValueError, match='must not touch'):
        xp.check_external_policy({'external_data': False, 'external_assets': ['coconut']})


def test_competition_only_path_refuses_foreign_kaggle_inputs():
    cfg = {'external_data': False}
    assert xp.check_external_policy(cfg, attached=['casmi26-wheels'])['external_data'] is False
    with pytest.raises(ValueError, match='attached'):
        xp.check_external_policy(cfg, attached=['casmi26-wheels', 'casmi26-coconut-pool'])
    ok = xp.check_external_policy(dict(cfg, own_datasets=['casmi26-ranker-a']),
                                  attached=['casmi26-ranker-a'])
    assert ok['attached'] == ['casmi26-ranker-a']


def test_competition_only_path_ignores_our_unread_datasets():
    cfg = {'external_data': False}
    rec = xp.check_external_policy(cfg, attached=['casmi26-wheels', 'casmi26-repo'])
    assert rec['ignored'] == ['casmi26-repo']
    for bad in ('casmi26-ranker-b', 'someone-elses-weights'):
        with pytest.raises(ValueError, match='attached'):
            xp.check_external_policy(cfg, attached=['casmi26-repo', bad])


def test_external_path_needs_registered_assets():
    rec = xp.check_external_policy({'external_data': True, 'external_assets': ['COCONUT']})
    assert rec['external_assets'] == ['coconut'] and 'coconut' in rec['registered']
    with pytest.raises(ValueError, match='unregistered'):
        xp.check_external_policy({'external_data': True, 'external_assets': ['nist20']})


def test_discover_url_picks_newest_release():
    page = ('<a href="https://x.org/coconut_csv_lite-09-2026.zip">'
            '<a href="https://x.org/coconut_csv_lite-12-2025.zip">'
            '<a href="https://x.org/coconut_csv_lite-10-2026.zip">')
    pattern = r'https://[^"\'\s]+coconut_csv_lite-\d{2}-\d{4}\.zip'
    assert xp.discover_url(page, pattern).endswith('10-2026.zip')
    assert xp.discover_url('nothing here', pattern) is None


def test_resolve_columns_is_case_insensitive():
    got = xp.resolve_columns(['Identifier', 'CANONICAL_SMILES'],
                             {'source_id': ['identifier'], 'smiles': ['canonical_smiles'],
                              'mass': ['exact_mass']})
    assert got == {'source_id': 'Identifier', 'smiles': 'CANONICAL_SMILES', 'mass': None}


def test_key_shard_uses_the_metric_key_and_flags_bad_smiles():
    frame = pd.DataFrame({'source_id': ['a', 'b'], 'smiles': ['C[C@H](N)C(=O)O', 'not-a-smiles']})
    out = xp.key_shard(frame, workers=1)
    assert out.canonical_key.iloc[0] == smiles_to_inchikey14('CC(N)C(=O)O')
    assert pd.isna(out.canonical_key.iloc[1]) and np.isnan(out.mass.iloc[1])
    assert out.formula.iloc[0] == 'C3H7NO2'


def test_build_pool_dedupes_stereo_variants_and_slices_mass():
    frame = pd.DataFrame({'source_id': ['a', 'b', 'c', 'd'],
                          'smiles': ['C[C@H](N)C(=O)O', 'C[C@@H](N)C(=O)O', 'CCO', 'bad']})
    pool, counts = xp.build_pool([xp.key_shard(frame, workers=1)], 50.0, 1200.0, 'coconut')
    assert len(pool) == 1                     # ethanol (46 Da) is below the slice
    assert pool.source_rows.iloc[0] == 2      # both alanine enantiomers collapse to one key
    assert counts == dict(rows=4, unparsed=1, in_slice=2, unique_keys=1)
    assert pool.mass.is_monotonic_increasing


def test_coverage_counts_structures_not_spectra():
    frame = pd.DataFrame({'ingest_lib': ['L1', 'L1', 'L1', 'L2'],
                          'canonical_key': ['K1', 'K1', 'K2', 'K1']})
    table = xp.coverage_by_library(frame, {'K1'}).set_index('ingest_lib')
    assert table.loc['L1', 'structures'] == 2 and table.loc['L1', 'share'] == 0.5
    assert table.loc['ALL', 'structures'] == 2 and table.loc['ALL', 'in_pool'] == 1


def test_decide_coverage_bar():
    def table(hits, n):
        frame = pd.DataFrame({'ingest_lib': ['dev'] * n,
                              'canonical_key': [f'K{i}' for i in range(n)]})
        return xp.coverage_by_library(frame, {f'K{i}' for i in range(hits)})
    cfg = dict(coverage_bar=0.8, decision_min_structures=100, tier='Better')
    assert xp.decide_coverage(table(240, 250), 'dev', cfg)['verdict'] == 'SUPPORTED'
    assert xp.decide_coverage(table(150, 250), 'dev', cfg)['verdict'] == 'REJECTED'
    assert xp.decide_coverage(table(200, 250), 'dev', cfg)['verdict'] == 'INCONCLUSIVE'
    assert xp.decide_coverage(table(240, 250), 'dev', dict(cfg, tier='Good'))['verdict'] == 'INCONCLUSIVE'


def test_window_density_counts_and_hits():
    pool = pd.DataFrame({'canonical_key': ['A', 'B', 'C'], 'mass': [300.0, 300.0025, 310.0]})
    rows = [dict(key='A', mass=300.0005), dict(key='Z', mass=310.0)]
    d = xp.window_density(rows, {'p': pool}, [5.0, 10.0])
    a5 = d[(d.key == 'A') & (d.ppm == 5.0)].iloc[0]
    assert a5.n_window == 1 and a5.hit and a5.in_pool
    assert d[(d.key == 'A') & (d.ppm == 10.0)].iloc[0].n_window == 2
    z = d[(d.key == 'Z') & (d.ppm == 5.0)].iloc[0]
    assert z.n_window == 1 and not z.in_pool and not z.hit
    summary = xp.summarize_density(d)
    assert set(summary.columns) >= {'median_window', 'hit_given_in_pool'}


def test_pool_round_trip_checks_fingerprint(tmp_path):
    pool = pd.DataFrame({'canonical_key': ['A'], 'smiles': ['C'], 'mass': [16.0]})
    xp.write_pool(pool, {'key_fingerprint': 'abc'}, tmp_path)
    got, meta = xp.load_pool(tmp_path / 'coconut_pool.parquet', 'abc')
    assert meta['key_fingerprint'] == 'abc' and len(got) == 1
    with pytest.raises(ValueError, match='fingerprint'):
        xp.load_pool(tmp_path / 'coconut_pool.parquet', 'xyz')


def test_kaggle_attached_descends_grouped_mounts(tmp_path):
    for d in ('flat-ds', 'datasets/jcrawf/casmi26-wheels', 'competitions/enveda-casmi26-x',
              'datasets/jcrawf/casmi26-ranker-a'):
        (tmp_path / d).mkdir(parents=True)
    assert xp.kaggle_attached(tmp_path) == ['casmi26-ranker-a', 'casmi26-wheels',
                                            'enveda-casmi26-x', 'flat-ds']
    assert xp.kaggle_attached(tmp_path / 'missing') == []
