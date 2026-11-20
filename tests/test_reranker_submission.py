"""exp_134/135: the exp_126 public-arm reranker package and its Kaggle rerank, on a synthetic union."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import post079_data as data, reranker_submission as rs, sprint_data as sd, union_reranker as ur
from casmi.metric import smiles_to_inchikey14

# Two isomer families: every member of a family shares one exact mass, so a 10 ppm window holds them all.
FAMILIES = [
    ['CCCCCO', 'CCCC(C)O', 'CCC(O)CC', 'CCC(C)CO', 'CC(C)CCO', 'CCC(C)(C)O', 'CC(C)C(C)O', 'CC(C)(C)CO',
     'CCCCOC', 'CCC(C)OC', 'CC(C)COC', 'COC(C)(C)C', 'CCCOCC', 'CCOC(C)C'],
    ['CCCCCCO', 'CCCCC(C)O', 'CCCC(O)CC', 'CCCC(C)CO', 'CCC(C)CCO', 'CC(C)CCCO', 'CCCCOCC', 'CCCOCCC',
     'CCCCCOC', 'CC(C)OC(C)C', 'CCCC(C)(C)O', 'CC(C)(C)CCO', 'CC(C)C(C)CO', 'CCC(C)(C)CO'],
]
DECOYS = ['CCCCCCCCO', 'CCCCCCCCCO', 'c1ccccc1O', 'CC(=O)O']
WAIVER = 'J 2026-11-20 (test)'


def mass(smiles):
    return sd.chemistry(smiles)[2]


def write_pool(folder):
    rows = [dict(key=smiles_to_inchikey14(s), smiles=s, mass=mass(s)) for fam in FAMILIES for s in fam] + \
           [dict(key=smiles_to_inchikey14(s), smiles=s, mass=mass(s)) for s in DECOYS]
    pool = pd.DataFrame(rows).sort_values(['mass', 'key'], kind='stable').reset_index(drop=True)
    folder.mkdir(parents=True); pool.to_parquet(folder / 'pool.parquet', index=False)
    return folder


def cohort(n, seed, prefix):
    """Molecules with a family, an answer and an 8-candidate baseline list."""
    rng = np.random.default_rng(seed); mols = []
    for i in range(n):
        fam = FAMILIES[i % 2]; answer = fam[int(rng.integers(len(fam)))]
        others = [s for s in fam if s != answer]; rng.shuffle(others)
        shortlist = others[:7]
        if rng.random() < .85:
            shortlist.insert(0 if rng.random() < .45 else int(rng.integers(1, 8)), answer)
        mols.append(dict(molecule_id=f'{prefix}{i:03d}', family=i % 2, answer=answer, shortlist=shortlist[:8],
                         neutral_mass=mass(fam[0]) * (1 + 2e-6)))
    return mols


def neural_files(folder, mols, seed):
    rng = np.random.default_rng(seed); a, b = [], []
    for m in mols:
        for s in m['shortlist']:
            good = s == m['answer']
            a.append(dict(molecule_id=m['molecule_id'], smiles=s, neural_score=float(rng.normal(2. if good else 0., .7)), neural_ok=True))
            b.append(dict(molecule_id=m['molecule_id'], smiles=s, neural_x=float(rng.normal(1. if good else 0., 1.))))
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(a).to_parquet(folder / 'neural_candidate_features.parquet', index=False)
    pd.DataFrame(b).to_parquet(folder / 'outsider_neural_features.parquet', index=False)
    return folder


def baseline_frame(mols):
    return pd.DataFrame(dict(molecule_id=[m['molecule_id'] for m in mols], smiles=[';'.join(m['shortlist']) for m in mols]))


@pytest.fixture
def world(tmp_path):
    """An exp_089 union run and an exp_126 run made from it, as on Drive."""
    pool_dir = write_pool(tmp_path / 'pool')
    cache = tmp_path / 'cache'; cache.mkdir(); (cache / 'contract.json').write_text(json.dumps(dict(max_peaks=16, min_peaks=1)))
    bench = tmp_path / 'bench'; bench.mkdir()
    (bench / 'benchmark.json').write_text(json.dumps(dict(pool=str(pool_dir), cache=str(cache))))
    mols = cohort(64, 0, 'm'); evidence = neural_files(tmp_path / 'evidence', mols, 1)
    roles = ['train', 'train', 'calibration', 'report']
    q = pd.DataFrame([dict(molecule_id=m['molecule_id'], answer_key=smiles_to_inchikey14(m['answer']), role=roles[i % 4],
                           novelty_proxy='C2', in_database=True, in_window=True, neutral_mass=m['neutral_mass'])
                      for i, m in enumerate(mols)])
    union = tmp_path / 'union'; union.mkdir()
    base = baseline_frame(mols); base.to_csv(union / 'baseline.csv', index=False)
    settings = dict(candidate_ppm=10.0)
    slates = data.candidate_union(q, rs.MassPool(pool_dir / 'pool.parquet'), base, settings)
    features = data.neural_features(rs.base_features(slates, q), [evidence])
    features['compact_42'] = np.random.default_rng(2).normal(size=len(features))   # an exposed 076 score, unused
    q.to_parquet(union / 'queries.parquet', index=False); features.to_parquet(union / 'features.parquet', index=False)
    (union / 'inputs.json').write_text(json.dumps(dict(benchmark=str(bench), baseline=str(evidence), scopes={'compact_42': 'overlap'})))
    run = tmp_path / 'exp126'; run.mkdir()
    cfg126 = dict(union_run=str(union), include_legacy=False, arms=['public'], seeds=[1, 2], rounds_grid=[30], tau_grid=[0.5],
                  num_leaves=7, learning_rate=0.1, feature_fraction=0.9, bagging_fraction=0.9, cpu_threads=1, seed=42,
                  bootstrap_draws=100, bar_delta=0.005, tims_offset_mda=0.707, density_fractions=[0.5, 1.0])
    paths = SimpleNamespace(WORK=tmp_path)
    metrics = ur.run(cfg126, paths, run)
    (run / 'config.json').write_text(json.dumps(cfg126)); (run / 'exp126_metrics.json').write_text(json.dumps(metrics, default=str))
    cfg = dict(exp_id='exp_134', runs_on='colab', public_arm=rs.LABEL, public_arm_waiver=WAIVER, union_run=str(union),
               reranker_run=str(run), baseline_evidence='workflow/none.zip', candidate_ppm=10.0, cpu_threads=1, publish=False,
               package_dataset='casmi26-union-reranker-public-v1', predicted_lb=0.47)
    return SimpleNamespace(tmp=tmp_path, paths=paths, cfg=cfg, union=union, run=run, pool=pool_dir, metrics=metrics)


def test_waiver_is_required():
    with pytest.raises(PermissionError, match='PUBLIC ARM'):
        rs.require_waiver(dict(public_arm=rs.LABEL))
    with pytest.raises(PermissionError):
        rs.require_waiver(dict(public_arm='public', public_arm_waiver=WAIVER))
    rs.require_waiver(dict(public_arm=rs.LABEL, public_arm_waiver=WAIVER))


def test_mass_pool_window_matches_sprint_pool(tmp_path):
    folder = write_pool(tmp_path / 'p')
    pool = rs.MassPool(folder / 'pool.parquet')
    m = mass(FAMILIES[0][0])
    ids = pool.window(m, 10.)
    assert len(ids) == len(FAMILIES[0]) and pool.window(float('nan'), 10.).size == 0
    expected = np.flatnonzero((pool.mass >= m * (1 - 1e-5)) & (pool.mass <= m * (1 + 1e-5)))
    assert ids.tolist() == expected.tolist()


def test_package_reproduces_exp089_and_exp126_then_refits(world):
    out = world.tmp / 'out134'; out.mkdir()
    m = rs.package(world.cfg, world.paths, out, code={'version': 'test'})
    assert m['verdict'] == 'PUBLIC_ARM_PACKAGED' and m['publication']['verdict'] == 'NOT_PUBLISHED'
    assert m['reproduction']['rows'] == len(pd.read_parquet(world.union / 'features.parquet'))
    assert np.isclose(m['report']['mrr25'], world.metrics['results']['public']['metrics']['all']['mrr25'])
    folder = Path(m['package']); manifest = rs.validate_package(folder)
    assert manifest['label'] == rs.LABEL and manifest['waiver'] == WAIVER and manifest['spectrum'] == dict(max_peaks=16, min_peaks=1)
    assert set(manifest['models']) == set(rs.MODELS) and all(len(v) == 2 for v in manifest['models'].values())
    assert all(p.name.startswith('exp134_') for p in folder.iterdir())
    assert 0 < manifest['expected']['changed_lists_fraction'] <= 1 and manifest['coverage']
    assert 'compact_42' not in manifest['columns'] and any(c.startswith('outsider_') for c in manifest['columns'])
    json.dumps(m, allow_nan=False, default=str)


def test_package_refuses_a_union_it_cannot_rebuild(world):
    f = pd.read_parquet(world.union / 'features.parquet')
    col = next(c for c in f if c.startswith('neural_candidate_features_'))
    f.loc[f[col].notna().idxmax(), col] += 1.0
    f.to_parquet(world.union / 'features.parquet', index=False)
    with pytest.raises(ValueError, match='differ from exp_089'):
        rs.package(world.cfg, world.paths, world.tmp / 'bad', code={})


def hidden_test(mols, bad=None):
    rows = []
    for m in mols:
        for k in range(2):
            rows.append(dict(molecule_id=m['molecule_id'], precursor_mz=m['neutral_mass'] + 1.007276, adduct='[M+H]+',
                             instrument_type='timsTOF', collision_energy_ev=[20.], ms2_mzs=[31. + k, 45., 59.],
                             ms2_normalized_intensities=[1., .6, .3]))
    if bad:
        rows.append(dict(rows[0], molecule_id=bad, ms2_mzs=[], ms2_normalized_intensities=[]))
    return pd.DataFrame(rows)


@pytest.fixture
def packaged(world):
    out = world.tmp / 'out134'; out.mkdir()
    folder = Path(rs.package(world.cfg, world.paths, out, code={})['package'])
    mols = cohort(30, 7, 'h'); roots = neural_files(world.tmp / 'hidden_evidence', mols, 8)
    bad = dict(molecule_id='hbad', shortlist=FAMILIES[0][:8])
    frame = baseline_frame(mols + [bad])
    cfg = dict(exp_id='exp_135', model='refit', tau=None, coverage_tolerance=0.15, min_reranked_fraction=0.5, min_changed_ratio=0.5,
               max_leader_ratio=3.0, max_leader_floor=0.3, maximum_seconds=28800)
    return SimpleNamespace(folder=folder, manifest=rs.validate_package(folder), frame=frame, test=hidden_test(mols, 'hbad'),
                           roots=[roots], cfg=cfg, mols=mols, tmp=world.tmp)


@pytest.mark.parametrize('model', ['refit', 'evaluated'])
def test_hidden_rerank_changes_lists_and_keeps_fallbacks(packaged, model):
    from casmi.edit_pilot import metric_clean
    out = packaged.tmp / f'out135_{model}'; out.mkdir()
    q = rs.hidden_queries(packaged.test, packaged.manifest['spectrum']).set_index('molecule_id')
    assert np.isnan(q.neutral_mass['hbad']) and np.isclose(q.neutral_mass['h000'], packaged.mols[0]['neutral_mass'])
    final, report = rs.rerank_hidden(packaged.folder, packaged.manifest, packaged.frame, packaged.test, packaged.roots,
                                     dict(packaged.cfg, model=model), out)
    assert len(final) == 31 and report['reranked'] == 30 and report['fallback_counts'] == {'NO_NEUTRAL_MASS': 1}
    assert report['problems'] == [] and report['changed_lists'] > 0 and report['window_rows'] > 0
    by = final.set_index('molecule_id').smiles
    assert by['hbad'].split(';') == metric_clean(FAMILIES[0][:8])
    for m in packaged.mols:                                         # baseline 8 + the window: the family's 14 isomers
        keys = [smiles_to_inchikey14(s) for s in by[m['molecule_id']].split(';')]
        assert len(keys) == len(set(keys)) == len(FAMILIES[0])
    rs.canary(report, packaged.cfg)
    rs.print_report(report, 60., 0., packaged.cfg)
    ex = pd.read_parquet(out / 'exp135_rerank_execution.parquet')
    assert set(ex.status) == {'RERANKED', 'NO_NEUTRAL_MASS'} and (out / 'exp135_rerank_report.json').exists()


def test_missing_export_or_coverage_drop_refuses_a_slot(packaged):
    only = packaged.tmp / 'only_neural'; only.mkdir()
    (packaged.roots[0] / 'neural_candidate_features.parquet').rename(only / 'neural_candidate_features.parquet')
    out = packaged.tmp / 'out_missing'; out.mkdir()
    final, report = rs.rerank_hidden(packaged.folder, packaged.manifest, packaged.frame, packaged.test, [only], packaged.cfg, out)
    assert report['problems'] and 'did not export' in report['problems'][0] and report['reranked'] == 0
    assert final.smiles.tolist() == packaged.frame.smiles.tolist()
    with pytest.raises(RuntimeError, match='NOT WORTH A SLOT'):
        rs.canary(report, packaged.cfg)
    # Half the baseline candidates lose their neural values: coverage drift.
    f = pd.read_parquet(only / 'neural_candidate_features.parquet')
    f.iloc[::2].to_parquet(only / 'neural_candidate_features.parquet', index=False)
    (packaged.roots[0] / 'outsider_neural_features.parquet').rename(only / 'outsider_neural_features.parquet')
    _, report = rs.rerank_hidden(packaged.folder, packaged.manifest, packaged.frame, packaged.test, [only], packaged.cfg, out)
    assert any('coverage' in p for p in report['problems'])
    with pytest.raises(RuntimeError, match='coverage'):
        rs.canary(report, packaged.cfg)


def test_canary_reads_the_changed_shares():
    report = dict(problems=[], reranked=100, molecules=100, reranked_fraction=1., fallback_counts={}, errors={},
                  changed_lists_fraction=.9, changed_leaders_fraction=.1,
                  expected=dict(changed_lists_fraction=.95, changed_leaders_fraction=.08))
    cfg = dict(min_reranked_fraction=.9, min_changed_ratio=.5, max_leader_ratio=3., max_leader_floor=.3)
    rs.canary(report, cfg)
    with pytest.raises(RuntimeError, match='lists changed'):
        rs.canary(dict(report, changed_lists_fraction=.2), cfg)
    with pytest.raises(RuntimeError, match='misaligned'):
        rs.canary(dict(report, changed_leaders_fraction=.5), cfg)
    with pytest.raises(RuntimeError, match='reranked'):
        rs.canary(dict(report, reranked=50, reranked_fraction=.5), cfg)


def test_exp134_exp135_notebooks_carry_the_public_arm_label():
    root = Path(__file__).resolve().parents[1]
    for name, platform in (('exp_134_public-reranker-package.ipynb', 'colab'), ('exp_135_public-reranker-submission.ipynb', 'kaggle')):
        nb = json.loads((root / 'notebooks' / name).read_text())
        header = ''.join(nb['cells'][0]['source'])
        assert '**Author:** J' in header and f'**Runs on:** {platform}' in header and 'PUBLIC ARM' in header
        source = '\n'.join(''.join(c['source']) for c in nb['cells'][1:])
        assert 'reranker_submission' in source and 'hashlib' not in source
    for exp in ('exp_134', 'exp_135'):
        cfg = json.loads((root / f'configs/{exp}.json').read_text())
        assert cfg['public_arm'] == rs.LABEL and cfg['public_arm_waiver'] and cfg['predicted_lb']
