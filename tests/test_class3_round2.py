"""exp_120–123: class 3 reach diagnostic, mined edits, timsTOF formula arms and the scaled Qwen generator."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

import test_class3 as base
from test_class3 import world  # noqa: F401  (module fixture: tiny cache, pool and judge models)
from casmi import sprint_data as sd
from casmi import mined_edits as me, class3_reach as reach, formula_v2 as fv, qwen_scaled as qs

MINED = dict(max_sub_atoms=12, min_context_atoms=2, chunk=8, workers=2, max_subs_per_context=20, min_support=1, ppm=10.,
             two_step_top=20, two_step_penalty=1., max_products_per_seed=200, two_step_seeds=3, seed_rank_weight=.1, limit=200,
             seeds=5, propose_chunk=4, print_top=5, mining_molecules=0, max_mining_smiles_chars=200, seed=42,
             virtual_structures=50, virtual_oversample=3, virtual_two_step_rate=.3, virtual_max_smiles_chars=200)
FORMULA = dict(element_bounds={'C': 20, 'H': 40, 'N': 3, 'O': 12, 'Cl': 1}, formula_ppm=20., max_nodes=2000, max_train_candidates=64,
               formula_infer_candidates=64, max_peaks=16, min_loss_da=1.5, max_loss_da=250., loss_tol_da=.005, max_loss_matches=6,
               null_offset_da=.5, formula_hidden=16, formula_lr=1e-3, formula_weight_decay=0., formula_epochs=1, formula_batch=4,
               formula_train_molecules=40, formula_top_k=3, tims_precursor_offset_mda={'positive': .707, 'negative': .204},
               isotope_min_intensity=.05, isotope_tol_da=.003, precursor_tol_da=.01, min_fragment_satellites=2, fragment_quantile=.9,
               selection_scope='timsTOF', min_selection_molecules=1, seed=42, bootstrap_draws=50)


@pytest.fixture(scope='module')
def staged(world):  # noqa: F811
    """Benchmark, judge and exp_101 edits on the tiny world (the same settings as test_class3)."""
    from casmi import class3_bench as bench_mod, class3_judge as cj, class3_proposers as props
    paths, root = world.paths, world.root
    if not (Path(paths.WORK) / 'workflow/class3/edits.json').exists():
        mol = world.cache.mol
        cfg = dict(FORMULA, cache='cache', pool='pool', train_path=None, absent_fraction=.5, relative_threshold=.7,
                   molecules_per_role={r: int(mol.role.eq(r).sum()) for r in ('calibration', 'report')},
                   frigid_exclusions_url=str(root / 'exclude.csv'))
        for name in ('b', 'j', 'e'):
            (root / name).mkdir(exist_ok=True)
        bench_mod.benchmark(cfg, paths, root / 'b')
        cj.judge(dict(seed=42, pair_run=str(root / 'pair'), models=['m1', 'm2'], candidate_ppm=10., baseline_keep=50, relatives=5,
                      relative_band_da=500., adaptation_molecules=5), paths, root / 'j')
        props.edit_baseline(dict(seeds=2, ppm=10., limit=50, **base.EVAL), paths, root / 'e')
    return world


def test_library_mines_glycoside_and_methyl_and_proposes_them():
    pool = ['Oc1ccc(O)cc1', 'COc1ccc(O)cc1', 'OCC1OC(Oc2ccc(O)cc2)C(O)C(O)C1O', 'Oc1ccccc1', 'COc1ccccc1',
            'OCC1OC(Oc2ccccc2)C(O)C(O)C1O', 'Oc1ccc(Cl)cc1', 'COc1ccc(Cl)cc1']
    lib, stats = me.mine(pool, MINED)
    assert list(lib.columns) == me.LIBRARY_COLUMNS and stats['transformations'] == len(lib) > 0
    library = me.Library(lib, MINED['two_step_top'])
    target = sd.chemistry('COc1ccc(O)cc1')[2]
    keys = {sd.chemistry(p['smiles'])[0] for p in me.propose(['Oc1ccc(O)cc1'], target, library, MINED)}
    assert sd.chemistry('COc1ccc(O)cc1')[0] in keys
    glyco = sd.chemistry('OCC1OC(Oc2ccc(Cl)cc2)C(O)C(O)C1O')
    keys = {sd.chemistry(p['smiles'])[0] for p in me.propose(['Oc1ccc(Cl)cc1'], glyco[2], library, MINED)}
    assert glyco[0] in keys


def test_formula_delta_and_buckets():
    assert reach.formula_delta('C12H22O11', 'C6H12O6') == '+C6H10O5'
    assert reach.formula_delta('C7H8O', 'C6H6O') == '+CH2' and reach.formula_delta('C6H6O', 'C6H6O') == '='
    assert reach.formula_delta('C6H5Cl', 'C6H6') == '+Cl-H'
    row = dict(generated=False, merged_position=10 ** 6, judge_rank_if_proposed=3, pool_relative_similarity=.8,
               judge_relative_similarity=.9, mcs_atom_change=2)
    assert reach.bucket(row, .7, 4) == 'close_relative_small_change'
    assert reach.bucket(dict(row, mcs_atom_change=9), .7, 4) == 'close_relative_large_change'
    assert reach.bucket(dict(row, judge_relative_similarity=.5), .7, 4) == 'relative_not_retrieved'
    assert reach.bucket(dict(row, pool_relative_similarity=.5), .7, 4) == 'no_close_relative_in_pool'
    assert reach.bucket(dict(row, judge_rank_if_proposed=40), .7, 4) == 'judge_would_rank_out'
    assert reach.bucket(dict(row, generated=True, merged_position=30), .7, 4) == 'generated_ranked_out'
    assert reach.bucket(dict(row, generated=True, merged_position=1), .7, 4) == 'recovered_top25'
    change, _ = reach.mcs_change('Oc1ccccc1', 'COc1ccccc1', 5)
    assert change == 1


def test_isotope_features_read_carbon_satellites():
    frame = pd.DataFrame([dict(ms2_mzs=[100., 101.003355, 200.1, 201.103355], ms2_normalized_intensities=[1., .065, .8, .08],
                               precursor_mz=200.1)])
    comps = np.array([[6, 6, 0, 1, 0, 0, 0, 0, 0], [12, 10, 0, 1, 0, 0, 0, 0, 0]], float)
    x = fv.isotope_features(frame, comps, dict(FORMULA, min_fragment_satellites=1))
    assert x.shape == (2, len(fv.ISOTOPE_COLUMNS)) and x[0, 0] == 1 and x[0, 2] == 1
    assert x[0, 1] > x[1, 1]           # 10% M+1 fits 12 carbons better than 6
    assert x[0, 3] > 0 > x[1, 3] or x[0, 3] > x[1, 3]
    none = fv.isotope_features(frame.assign(ms2_normalized_intensities=[[1., 0., .8, 0.]]), comps, FORMULA)
    assert not none.any()


def test_lr_schedule_warms_up_and_decays():
    cfg = dict(lr=1e-3, warmup_steps=10, min_lr_fraction=.1)
    assert qs.lr_at(0, None, cfg) == 0 and qs.lr_at(5, None, cfg) == pytest.approx(5e-4)
    assert qs.lr_at(10, 100, cfg) > qs.lr_at(60, 100, cfg) > qs.lr_at(100, 100, cfg) == pytest.approx(1e-4)


def test_mined_edits_reach_and_formula_stages_end_to_end(staged):
    paths = staged.paths; root = staged.root
    mout = root / 'me'; mout.mkdir()
    m = me.run(dict(MINED, exp_id='exp_121', **base.EVAL), paths, mout)
    assert m['verdict'] == 'MEASURED'
    record = json.loads((mout / 'complete.json').read_text())['metrics']
    virtual = pd.read_parquet(mout / record['virtual_file'])
    pool_keys = set(pd.read_parquet(root / 'pool/pool.parquet').key)
    assert not set(virtual.key) & pool_keys     # never a pool structure, so never a blocked answer
    rout = root / 'r'; rout.mkdir()
    r = reach.run(dict(exp_id='exp_120', stages=['edits', 'mined_edits'], deployable_only=True, relatives=5, mcs_timeout=2,
                       relative_threshold=.7, small_change_atoms=4, top_deltas=5), paths, rout)
    table = pd.read_parquet(rout / 'exp120_reach.parquet')
    assert r['absent_molecules'] == len(table) > 0 and set(table.bucket) <= set(reach.BUCKETS)
    assert abs(sum(r['buckets'][b] for b in reach.BUCKETS) - 1) < 1e-9
    fout = root / 'f'; fout.mkdir()
    f = fv.run(dict(FORMULA, exp_id='exp_122'), paths, fout)
    assert f['chosen_arm'] in fv.ARMS and (fout / 'exp122_formula_hypotheses.parquet').exists()
    settings = json.loads((fout / 'exp122_formula_config.json').read_text())['settings']
    assert set(settings) == set(fv.SETTINGS)
    from casmi.class3_bench import Bench, upstream
    bench = Bench(upstream({}, paths, 'benchmark'))
    swapped, source = fv.override(bench, dict(use_formula_v2=True), paths)
    assert source.startswith('exp_122') and len(swapped.hypotheses)
    table, info = qs.training_table(bench, dict(max_smiles_chars=200, virtual_structures=20, seed=42), paths)
    assert info['virtual'] <= 20 and info['virtual_matching_absent_answers'] == 0
    bench.assert_disjoint(table.key, 'stage-1 structures')


def test_round2_notebooks_are_thin_and_registered():
    root = Path(__file__).resolve().parents[1]
    from casmi.external_pool import REGISTERED_ASSETS
    for n in (120, 121, 122, 123):
        nb = next((root / 'notebooks').glob(f'exp_{n:03d}_*.ipynb'))
        cells = json.loads(nb.read_text())['cells']
        assert '**Author:** J' in ''.join(cells[0]['source'])
        cfg = json.loads((root / 'configs' / f'exp_{n:03d}.json').read_text())
        assert set(cfg['external_assets']) <= set(REGISTERED_ASSETS)
        body = ''.join(cells[4]['source']); assert body.count('\n') <= 4
    gate = json.loads(next((root / 'notebooks').glob('exp_107_*_v2.ipynb')).read_text())
    assert 'Changelog' in ''.join(gate['cells'][0]['source'])
    cfg = json.loads((root / 'configs/exp_107.yaml').read_text())
    assert {'mined_edits', 'qwen_scaled'} <= set(cfg['stages']) and cfg['allow_missing_stages']


class FakeGen:
    """Stands in for qwen_generator.Generator: one weight, a quadratic loss."""

    def __init__(self):
        import torch
        self.torch = torch; self.device = 'cpu'; self.w = torch.nn.Parameter(torch.ones(1))
        self.base = self.prefix = torch.nn.Module()

    def parameters(self):
        return [self.w]

    def loss(self, batch):
        return (self.w ** 2).sum() * len(batch) / len(batch)

    def state(self):
        return dict(w=self.w.detach().clone())

    def load(self, state):
        with self.torch.no_grad():
            self.w.copy_(state['w'])


class FakeData:
    table = pd.DataFrame(dict(key=list('abcd')))

    def item(self, i, profile, rng):
        return i


def test_stage1_resumes_from_checkpoint_and_kill_check_stops(tmp_path):
    pytest.importorskip('torch')
    cfg = dict(exp_id='exp_123', lr=.01, weight_decay=0., seed=1, stage1_hours=10., batch=2, timing_steps=5, validate_every=5,
               kill_check_hours=0., kill_min_recall=.1, checkpoint_minutes=0., warmup_steps=1, min_lr_fraction=.1)
    calls = []
    state = qs.stage1(FakeGen(), FakeData(), None, [0, 1], cfg, tmp_path, lambda g: calls.append(1) or dict(recall_any=0.))
    assert state['killed'] and len(calls) == 1 and (tmp_path / 'exp123_stage1_checkpoint.pt').exists()
    again = qs.stage1(FakeGen(), FakeData(), None, [0, 1], cfg, tmp_path, lambda g: calls.append(1) or dict(recall_any=1.))
    assert again['killed'] and again['step'] == state['step'] and again['sessions'] == 2 and len(calls) == 1
    other = tmp_path / 'b'; other.mkdir()
    done = qs.stage1(FakeGen(), FakeData(), None, [0, 1], dict(cfg, stage1_hours=1e-4), other, lambda g: dict(recall_any=1.))
    assert not done['killed'] and done['planned'] and done['step'] >= cfg['timing_steps']
    assert (other / 'exp123_stage1_best.pt').exists()


def test_exp122_scorer_loads_for_kaggle_and_offset_is_removed_on_timstof(tmp_path):
    torch = pytest.importorskip('torch')
    from casmi import formula_model as fm
    from casmi.sprint_pipeline import QueryCache
    model = fm.scorer_model(8, fm.feature_width())
    torch.save(dict(state=model.state_dict(), columns=list(range(fm.feature_width())), arm='offset', hidden=8),
               tmp_path / 'exp122_formula_scorer.pt')
    (tmp_path / 'exp122_formula_config.json').write_text(json.dumps(dict(arm='offset', settings={k: FORMULA[k] for k in fv.SETTINGS})))
    loaded, settings, source = fv.load_scorer(tmp_path, 'cpu')
    assert source == 'exp_122 offset' and settings['tims_precursor_offset_mda']['positive'] == .707
    row = dict(molecule_id='m', precursor_mz=301.0, adduct='[M+H]+', ms2_mzs=[100., 200.], ms2_normalized_intensities=[1., .5],
               collision_energy_ev=[20.], ionization_mode='positive')
    view = QueryCache(pd.DataFrame([dict(row, instrument_type='timsTOF'), dict(row, instrument_type='Orbitrap')]), dict(max_peaks=8, min_peaks=1))
    plain = float(view.spec.neutral_mass.iloc[0])
    assert fv.corrected_mass(view, [0], settings) == pytest.approx(plain - .000707, abs=1e-9)
    assert fv.corrected_mass(view, [1], settings) == pytest.approx(plain, abs=1e-9)
    (tmp_path / 'exp122_formula_config.json').write_text(json.dumps(dict(arm='offset_isotope', settings={})))
    with pytest.raises(ValueError):
        fv.load_scorer(tmp_path, 'cpu')
