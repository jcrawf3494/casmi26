"""exp_153: the mined-edit row set for the public notebook's virtual NP tier (layout, window, selection, waiver)."""
import numpy as np
import pandas as pd
import pytest

from casmi import vt_mined_tier as vt


def _contract_window(folder, target, lo=-3.0, hi=4.6):
    """The row-set contract as the tier documents it, written independently of the module:
    rows with lo <= (target - m) / m * 1e6 <= hi, SMILES sliced from the byte blob by n + 1 offsets."""
    mass = np.load(folder / 'mt_mass.npy'); off = np.load(folder / 'mt_off.npy'); blob = np.load(folder / 'mt_smiles.npy')
    out = []
    for i, m in enumerate(mass):
        if lo <= (target - m) / m * 1e6 <= hi:
            out.append(bytes(blob[off[i]:off[i + 1]]).decode('ascii'))
    return out


def test_layout_sorted_deduplicated_and_typed(tmp_path):
    path, n = vt.write_tier(tmp_path / 't', ['CCO', 'c1ccccc1O', 'CCO', 'CCCC'], [46.04, 94.04, 46.04, 58.08])
    assert path.name == 'mt_mass.npy' and n == 3
    t = vt.read_tier(path)
    assert t['mass'].dtype == np.float64 and list(t['mass']) == sorted(t['mass'])
    assert t['off'].dtype == np.int64 and len(t['off']) == n + 1 and t['off'][0] == 0
    assert t['smiles'].dtype == np.uint8 and t['off'][-1] == len(t['smiles'])
    assert t['pc'].dtype == np.int8 and not t['pc'].any() and len(t['pc']) == n
    names = [bytes(t['smiles'][t['off'][i]:t['off'][i + 1]]).decode() for i in range(n)]
    assert names == ['CCO', 'CCCC', 'c1ccccc1O']


def test_window_matches_the_documented_contract(tmp_path):
    rng = np.random.default_rng(0)
    masses = np.sort(rng.uniform(300, 302, 400)); smiles = [f'C{"C" * (i % 7)}O{i}' for i in range(400)]
    path, _ = vt.write_tier(tmp_path / 't', smiles, masses)
    tier = vt.read_tier(path)
    for target in (300.5, 301.0, 301.7, 299.0, 303.0):
        assert sorted(vt.window_smiles(tier, target)) == sorted(_contract_window(tmp_path / 't', target))


def test_window_edges_are_inclusive(tmp_path):
    target = 500.0
    m_hi = target / (1 + 4.6e-6); m_lo = target / (1 - 3.0e-6)
    path, _ = vt.write_tier(tmp_path / 't', ['A', 'B', 'C', 'D'], [m_hi * (1 - 1e-9), m_hi, m_lo, m_lo * (1 + 1e-9)])
    got = set(vt.window_smiles(vt.read_tier(path), target))
    assert got == {'B', 'C'}


def test_select_rows_keeps_window_plus_margin_and_limit():
    targets = {'m1': 400.0, 'm2': 300.0}
    def at(target, ppm):          # mass whose tier error is `ppm`
        return target / (1 + ppm * 1e-6)
    rows = pd.DataFrame(dict(molecule_id=['m1'] * 5 + ['m2'] * 2,
                             smiles=list('abcde') + ['f', 'g'],
                             mass=[at(400, 0), at(400, 4.0), at(400, 5.4), at(400, -3.9), at(400, 9.0), at(300, 1.0), at(300, -8.0)]))
    out = vt.select_rows(rows, targets, limit=10, margin_ppm=1.0)
    assert out.smiles.tolist() == ['a', 'b', 'c', 'd', 'f']
    out = vt.select_rows(rows, targets, limit=2, margin_ppm=1.0)
    assert out.smiles.tolist() == ['a', 'b', 'f']


def test_window_check_counts_strict_window_rows_only(tmp_path):
    targets = {'m1': 400.0}
    rows = pd.DataFrame(dict(molecule_id=['m1', 'm1'], smiles=['a', 'b'],
                             mass=[400.0 / (1 + 1e-6), 400.0 / (1 + 5.2e-6)]))   # 1 ppm inside, 5.2 ppm in the margin only
    path, _ = vt.write_tier(tmp_path / 't', rows.smiles, rows.mass)
    assert vt.window_check(vt.read_tier(path), rows, targets) == (1, 1)


def test_real_mined_product_lands_in_its_window(tmp_path):
    pytest.importorskip('rdkit')
    from casmi import mined_edits as me
    from casmi.sprint_data import chemistry
    seed = 'Oc1ccc(cc1)C=Cc1cc(O)cc(O)c1'           # resveratrol; a methoxy-for-hydroxy edit gives a known NP shape
    lib = pd.DataFrame(dict(env=['c'], sub_a=['O[*:1]'], sub_b=['CO[*:1]'], support=[50], delta=[14.01565]))
    library = me.Library(lib, two_step_top=0)
    target = chemistry(seed)[2] + 14.01565
    cfg = dict(ppm=10.0, max_sub_atoms=12, min_context_atoms=4, two_step_top=0, max_products_per_seed=2000)
    found = me.products(seed, target, library, cfg, two_step=False)
    assert found
    chem = [chemistry(s) for s in found]
    rows = pd.DataFrame(dict(molecule_id='q', smiles=[c[1] for c in chem], mass=[c[2] for c in chem]))
    chosen = vt.select_rows(rows, {'q': target}, limit=300, margin_ppm=1.0)
    path, n = vt.write_tier(tmp_path / 't', chosen.smiles, chosen.mass)
    assert n >= 1 and set(chosen.smiles) <= set(vt.window_smiles(vt.read_tier(path), target))


def test_waiver_required():
    with pytest.raises(PermissionError):
        vt.require_waiver({})
    with pytest.raises(PermissionError):
        vt.require_waiver(dict(public_base=vt.LABEL, public_base_waiver='  '))
    with pytest.raises(PermissionError):
        vt.require_waiver(dict(public_base='PUBLIC ARM', public_base_waiver='J'))
    vt.require_waiver(dict(public_base=vt.LABEL, public_base_waiver='J, 2026-12-02: waiver line'))


def test_extra_pattern_resolves_through_the_tier_finder(tmp_path):
    inp = tmp_path / 'input'; (inp / 'datasets' / 'x' / 'y').mkdir(parents=True)
    path, _ = vt.write_tier(tmp_path / 'working' / 'exp153' / 'exp153_tier', ['CCO'], [46.04])
    rel = vt.extra_pattern(path, inp)
    assert rel == '../working/exp153/exp153_tier/mt_mass.npy'
    import glob, os
    hits = sorted(glob.glob(str(inp) + '/**/' + rel, recursive=True), key=len)   # the finder's rule
    assert os.path.realpath(hits[0]) == os.path.realpath(path)
    with pytest.raises(RuntimeError):
        vt.extra_pattern(tmp_path / 'working' / 'missing' / 'mt_mass.npy', inp)


def test_participation_counts_only_rows_the_tier_placed(tmp_path):
    pd.DataFrame(dict(molecule_id=['a', 'b', 'c'], smiles=['X;Y;Z', 'P;Q', 'R'])).to_csv(tmp_path / 'before.csv', index=False)
    pd.DataFrame(dict(molecule_id=['a', 'b', 'c'], smiles=['N1;X;Y', 'P;N2;Q;N3', 'R'])).to_csv(tmp_path / 'after.csv', index=False)
    pd.DataFrame(dict(smiles=['N1', 'N2', 'N3', 'R'])).to_parquet(tmp_path / 'rows.parquet')
    r = vt.participation(tmp_path / 'before.csv', tmp_path / 'after.csv', tmp_path / 'rows.parquet')
    assert r['lists_changed_by_tier'] == 2 and r['lists_with_our_rows'] == 2 and r['our_rows_placed'] == 3
    assert r['our_leaders'] == 1 and r['our_rank_histogram'] == {1: 1, 2: 1, 4: 1}


def test_module_loads_standalone_without_the_package(tmp_path):
    """The public notebook's kernel has its own `casmi` package, so cell A loads this file by path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('exp153_vt_mined_tier', vt.__file__)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.LABEL == vt.LABEL and callable(mod.extra_pattern) and callable(mod.participation)


def test_exact_masses_match_chemistry_and_flag_bad_smiles():
    pytest.importorskip('rdkit')
    from casmi.sprint_data import chemistry
    m = vt.exact_masses(['Oc1ccccc1', 'not a smiles', 'OC1=CC=CC=C1'])
    assert m[0] == pytest.approx(chemistry('Oc1ccccc1')[2]) and np.isnan(m[1]) and m[2] == pytest.approx(m[0])


def test_build_end_to_end_with_tiny_packages(tmp_path):
    """Judge relatives -> mined proposals -> tier rows, through the real exp_112/exp_128 package readers."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('rdkit')
    from test_edit_pilot import tiny_package
    from test_mined_pilot import tiny_mined
    torch.set_num_threads(1)
    edits = tiny_package(tmp_path); mined = tiny_mined(tmp_path, 0.)
    good = dict(molecule_id='m', precursor_mz=45.069876, adduct='[M+H]+', instrument_type='timsTOF', collision_energy_ev=[20.],
                ms2_mzs=[15., 20., 30.], ms2_normalized_intensities=[1., .8, .5])
    test = pd.DataFrame([good, dict(good, ms2_mzs=[16., 21., 29.]), dict(good, molecule_id='bad', ms2_mzs=[], ms2_normalized_intensities=[])])
    test.to_parquet(tmp_path / 'test.parquet')
    cfg = dict(public_base=vt.LABEL, public_base_waiver='J, test', test_path=str(tmp_path / 'test.parquet'),
               edit_pilot_dir=str(edits), mined_dir=str(mined), work=str(tmp_path / 'work'), seconds=600,
               device='cpu', pool_batch=16, workers=1, min_rows=1, window_margin_ppm=1.0)
    with pytest.raises(PermissionError):
        vt.build(dict(cfg, public_base_waiver=''), tmp_path / 'nope')
    r = vt.build(cfg, tmp_path / 'work')
    assert r['molecules'] == 2 and r['seeded'] == 1 and r['proposed'] == 1
    assert r['status_counts'].get('NO_ACCEPTED_SPECTRA') == 1
    assert r['tier_rows'] >= 1 and r['rows_found_by_window'] == r['rows_in_window'] and r['usable']
    tier = vt.read_tier(r['tier_mass_path'])
    rows = pd.read_parquet(tmp_path / 'work' / vt.ROWS)
    assert set(rows.smiles) == {bytes(tier['smiles'][tier['off'][i]:tier['off'][i + 1]]).decode() for i in range(len(tier['mass']))}
    assert (tmp_path / 'work' / vt.REPORT).is_file()


def test_exp153_notebook_matches_config_and_rules():
    import ast, json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / 'notebooks/exp_153_public-base-mined-tier.ipynb').read_text())
    header = ''.join(nb['cells'][0]['source']); a = ''.join(nb['cells'][1]['source']); b = ''.join(nb['cells'][2]['source'])
    assert '**Author:** J' in header and '**Runs on:** kaggle' in header and 'PUBLIC BASE' in header
    assert 'Attach on Kaggle:** casmi26-code, casmi26-edit-pilot-v1, casmi26-mined-edits-v1, casmi26-wheels' in header
    node = next(n for n in ast.parse(a).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'EXP153')
    cell_cfg = {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}
    cfg = json.loads((root / 'configs/exp_153.json').read_text())
    assert {k: v for k, v in cfg.items() if k != 'predicted_lb'} == cell_cfg
    assert cell_cfg['public_base'] == vt.LABEL and 'exp_153 PUBLIC BASE board read only' in cell_cfg['public_base_waiver']
    vt.require_waiver(cell_cfg)
    for src in (a, b):
        assert 'hashlib' not in src and 'sha256' not in src.lower() and 'import casmi' not in src and 'from casmi' not in src
    assert "VT_CFG['EXTRA']" in a and 'extra_pattern' in a and 'participation' in b
