"""PubChem natural-product slice (exp_033, idea_081)."""
import gzip

import numpy as np
import pandas as pd
import pytest

from casmi import external_pool as xp, pubchem_slice as ps
from casmi.metric import smiles_to_inchikey14


class Bar:
    def __init__(self):
        self.n = 0

    def update(self, k):
        self.n += k

    def refresh(self):
        pass


def write_gz(path, lines):
    with gzip.open(path, 'wt', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


SID_MAP = ['1\tLOTUS - the natural products occurrence database\tLTS1\t10',
           '2\tLOTUS - the natural products occurrence database\tLTS2\t',
           '3\tSome "Vendor" Inc\tV1\t11',
           '4\tNPASS\tNPC1\t12',
           '5\tNPASS\tNPC2\t10',
           '6\tDrugBank natural derivatives\tDB1\t13']
SMILES = ['10\tCC(=O)Oc1ccccc1C(=O)O', '11\tc1ccccc1', '12\tOC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O',
          '13\tCCO', '14\tCCN']


def test_scan_tsv_reads_unquoted_tabs_and_tracks_bytes(tmp_path):
    path = tmp_path / 'sid.gz'
    write_gz(path, SID_MAP)
    bar = Bar()
    chunks = list(ps.scan_tsv(path, ps.SID_MAP_COLUMNS, 2, bar))
    assert sum(len(c) for c in chunks) == 6
    assert chunks[1].source.iloc[0] == 'Some "Vendor" Inc'      # quote does not swallow lines
    assert bar.n == path.stat().st_size


def test_match_sources_is_case_insensitive_with_excludes():
    names = ['LOTUS - the natural products occurrence database', 'NPASS', 'DrugBank natural derivatives']
    assert ps.match_sources(names, ['lotus', 'NATURAL']) == sorted(names[::2])
    assert ps.match_sources(names, ['natural', 'npass'], exclude=['drugbank']) == sorted(names[:2])


def test_scan_sid_map_keeps_matched_cids_and_counts_every_source(tmp_path):
    path = tmp_path / 'sid.gz'
    write_gz(path, SID_MAP)
    rows, counts = ps.scan_sid_map(ps.scan_tsv(path, ps.SID_MAP_COLUMNS, 2, Bar()),
                                   ['lotus', 'npass'], exclude=['drugbank'])
    assert rows.sid.tolist() == [1, 2, 4, 5]
    members = ps.slice_cids(rows)
    assert members.cid.tolist() == [10, 10, 12]                 # the CID-less SID is dropped
    assert set(members.source) == {'NPASS', 'LOTUS - the natural products occurrence database'}
    lotus = counts.set_index('source').loc['LOTUS - the natural products occurrence database']
    assert (lotus.substances, lotus.with_cid, lotus.matched) == (2, 1, True)
    assert not counts.set_index('source').loc['Some "Vendor" Inc'].matched
    assert len(counts) == 4


def test_filter_smiles_keeps_only_wanted_cids(tmp_path):
    path = tmp_path / 'smi.gz'
    write_gz(path, SMILES)
    got = ps.filter_smiles(ps.scan_tsv(path, ps.SMILES_COLUMNS, 2, Bar()), [12, 10, 10, 99])
    assert got.cid.tolist() == [10, 12]


def test_prekey_and_connectivity_dedupe_collapse_stereo_and_drop_mixtures():
    frame = pd.DataFrame({'cid': [1, 2, 3, 4, 5],
                          'smiles': ['C[C@H](N)C(=O)O', 'C[C@@H](N)C(=O)O', 'CC(N)C(=O)O.Cl',
                                     'not a smiles', 'CCCCCCCCCCCCCCCCO']})
    pre = ps.prekey_shard(frame, workers=1)
    assert pre.ik14.iloc[0] == pre.ik14.iloc[1]                 # enantiomers share the first block
    assert pre.fragments.iloc[2] == 2 and pd.isna(pre.ik14.iloc[3])
    out, counts = ps.connectivity_dedupe(pre, 50, 1200)
    assert set(out.cid) == {1, 5}                               # smallest CID wins; mixture dropped
    assert counts['unparsed'] == 1 and counts['mixtures'] == 1 and counts['connectivities'] == 2
    out, _ = ps.connectivity_dedupe(pre, 50, 200)
    assert set(out.cid) == {1}                                  # mass slice applies


def test_reference_lookup_drops_ambiguous_connectivities():
    pairs = [('K1', 'IKA'), ('K1', 'IKA'), ('K2', 'IKB'), ('K3', 'IKB'), ('K4', None)]
    lookup, n_amb = ps.reference_lookup(pairs)
    assert lookup == {'IKA': 'K1'} and n_amb == 1


def test_reused_keys_match_the_metric_key_for_real_molecules():
    smiles = ['Oc1ccccn1', 'O=c1cccc[nH]1', 'CC(=O)CC(C)=O', 'C[C@H](N)C(=O)O']
    ref = ps.parallel_map(ps.ik14_record, [(smiles_to_inchikey14(s), s) for s in smiles], workers=1)
    lookup, _ = ps.reference_lookup(ref)
    frame = pd.DataFrame({'cid': range(len(smiles)), 'smiles': smiles})
    frame['ik14'] = [r[1] for r in ref]
    frame['canonical_key'] = frame.ik14.map(lookup)
    rec = ps.reuse_audit(frame.dropna(), lambda f: xp.key_shard(f, workers=1), n=10)
    assert rec['ok'] and rec['agree'] == 1.0


def test_reuse_audit_refuses_disagreeing_keys():
    frame = pd.DataFrame({'cid': [1, 2], 'smiles': ['CCO', 'CCN'], 'canonical_key': ['WRONG', 'WRONG']})
    with pytest.raises(ValueError, match='reuse_keys'):
        ps.reuse_audit(frame, lambda f: xp.key_shard(f, workers=1), n=2)


def test_run_shards_resumes_without_recomputing(tmp_path):
    frame = pd.DataFrame({'x': range(10)})
    calls = []

    def fn(part):
        calls.append(len(part))
        return part.assign(y=part.x * 2)
    paths = ps.run_shards(frame, 4, tmp_path, fn)
    assert len(paths) == 3 and calls == [4, 4, 2]
    paths[1].unlink()
    ps.run_shards(frame, 4, tmp_path, fn)
    assert calls == [4, 4, 2, 4]
    got = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    assert got.y.tolist() == [2 * i for i in range(10)]


def test_coverage_table_and_gain_hits():
    train = pd.DataFrame({'ingest_lib': ['a', 'a', 'b', 'enveda-180', 'enveda-180'],
                          'canonical_key': ['K1', 'K2', 'K3', 'K4', 'K1']})
    table = ps.coverage_table(train, {'coconut': {'K1'}, 'union': {'K1', 'K3', 'K4'}}, ['enveda-180'])
    t = table.set_index('ingest_lib')
    assert t.loc['NP', 'structures'] == 3 and t.loc['ALL', 'structures'] == 4
    assert t.loc['NP', 'union'] == pytest.approx(2 / 3)
    assert t.loc['enveda-180', 'coconut'] == pytest.approx(0.5)
    keys, hits = ps.gain_hits(train, {'K1'}, {'K1', 'K3', 'K4'}, ['enveda-180'])
    assert dict(zip(keys, hits)) == {'K1': 0, 'K2': 0, 'K3': 1}


def test_source_attribution_counts_each_depositor():
    np_rows = pd.DataFrame({'cid': [1, 1, 2, 3], 'source': ['L', 'N', 'L', 'N']})
    slice_frame = pd.DataFrame({'cid': [1, 2, 3], 'canonical_key': ['K1', 'K2', 'K3']})
    got = ps.source_attribution(np_rows, slice_frame, base_keys={'K1'}, gained_keys={'K2'})
    g = got.set_index('source')
    assert g.loc['L'].tolist() == [2, 1, 1] and g.loc['N'].tolist() == [2, 1, 0]


def test_decide_slice_bar_and_density_cap():
    cfg = dict(tier='Better', gain_bar=0.03, max_median_slate=150)
    good = dict(n=1000, rate=0.06, ci95=[0.045, 0.075])
    assert ps.decide_slice(good, 80, cfg)['verdict'] == 'SUPPORTED'
    assert ps.decide_slice(good, 400, cfg)['verdict'] == 'REJECTED'
    assert ps.decide_slice(dict(good, ci95=[0.01, 0.02]), 80, cfg)['verdict'] == 'REJECTED'
    assert ps.decide_slice(dict(good, ci95=[0.02, 0.04]), 80, cfg)['verdict'] == 'INCONCLUSIVE'
    assert ps.decide_slice(good, 80, dict(cfg, tier='Good'))['verdict'] == 'INCONCLUSIVE'


def test_path_a_refuses_the_slice_dataset():
    with pytest.raises(ValueError, match='attached'):
        xp.check_external_policy({'external_data': False}, attached=['casmi26-pubchem-np'])


def test_download_reuses_complete_file(tmp_path):
    dest = tmp_path / 'f.gz'
    dest.write_bytes(b'x' * 10)
    bar = Bar()
    assert ps.download_resumable('http://unused.invalid/f.gz', dest, 10, bar) == dest
    assert bar.n == 10


def test_write_package_round_trip(tmp_path):
    pool = pd.DataFrame({'canonical_key': ['K1'], 'smiles': ['CCO'], 'mass': [46.04]})
    out = ps.write_package(pool, np.zeros((1, 256), dtype=np.uint8), {'n': 1, 'x': float('nan')}, tmp_path)
    assert sorted(p.name for p in out.iterdir()) == ['pubchem_np_fps.npy', 'pubchem_np_pool.meta.json',
                                                     'pubchem_np_pool.parquet']


def test_map_sids_fills_missing_cids_from_cid_sid(tmp_path):
    sid_path, map_path = tmp_path / 'sid.gz', tmp_path / 'cidsid.gz'
    write_gz(sid_path, ['1\tNPASS\tA', '2\tNPASS\tB', '3\tVendor\tC'])   # a release with no CID column
    rows, counts = ps.scan_sid_map(ps.scan_tsv(sid_path, ps.SID_MAP_COLUMNS, 2, Bar()), ['npass'])
    assert rows.cid.isna().all() and counts.with_cid.sum() == 0
    write_gz(map_path, ['7\t1\t1', '8\t1\t2', '9\t2\t1', '9\t3\t1'])
    rows = ps.map_sids(ps.scan_tsv(map_path, ps.CID_SID_COLUMNS, 2, Bar()), rows)
    assert ps.slice_cids(rows).cid.tolist() == [7, 9]          # type 2 (component) ignored
