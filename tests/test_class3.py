"""exp_099–111: class 3 benchmark, judge, proposers, gate, bridges and Track A checks."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import pytest

from casmi import sprint_data as sd, sprint_io as io
from casmi import class3_bench as bench_mod, class3_eval as ev, class3_proposers as props
from casmi import frigid_bridge as fb, track_a_checks as ta, exp019_audit as audit

SMILES = ['Oc1ccccc1', 'COc1ccccc1', 'Oc1ccc(O)cc1', 'CC(=O)Oc1ccccc1', 'OCC(O)CO', 'CCO', 'CCCO', 'CCCCO', 'OC1CCCCC1',
    'Oc1ccc2ccccc2c1', 'CC(C)=CCc1ccc(O)cc1', 'O=C(O)c1ccccc1O', 'COc1cc(C=O)ccc1O', 'Oc1cccc(O)c1', 'CC(O)C(=O)O',
    'O=C(O)CC(O)(CC(=O)O)C(=O)O', 'NCCc1ccc(O)cc1', 'CNCCc1ccc(O)cc1', 'CN(C)CCc1ccccc1', 'Oc1ccc(cc1)C=Cc1cc(O)cc(O)c1',
    'OCC1OC(Oc2ccccc2)C(O)C(O)C1O', 'C=CC(=O)O', 'CC=CC(=O)O', 'OCc1ccccc1', 'Oc1ccc(Cl)cc1', 'CCOC(=O)C', 'CCCCCC(=O)O',
    'OC(=O)CCc1ccccc1', 'Cc1ccc(O)cc1', 'CC(C)O', 'OCCO', 'NC(=O)c1ccccc1', 'O=Cc1ccccc1', 'CC(=O)c1ccccc1', 'OC1CCCC1',
    'CC1=CC(=O)CC1', 'COC(=O)c1ccccc1', 'Oc1ccncc1', 'c1ccc2[nH]ccc2c1', 'OCCc1c[nH]c2ccccc12']


def write_train(path):
    rng = np.random.default_rng(0); rows = []
    for s in SMILES:
        key, smi, mass, formula, _, _ = sd.chemistry(s)
        for j in range(2):
            mz = np.sort(rng.uniform(20, mass, 6)).tolist()
            rows.append(dict(normalized_smiles=s, inchikey14=key, molecular_formula=formula, ms2_mzs=mz,
                ms2_normalized_intensities=rng.uniform(.1, 1, 6).tolist(), precursor_mz=mass + 1.007276, adduct='[M+H]+',
                collision_energy_ev=[20.], instrument_type='Orbitrap', ingest_lib='lib' + str(j), ionization_mode='positive'))
    pd.DataFrame(rows).to_parquet(path)


def make_model(folder, cfg, keys):
    import torch
    from casmi.sprint_models import Ranker
    torch.manual_seed(len(str(folder)))
    folder.mkdir(parents=True); model = Ranker(cfg, 'compact')
    torch.save(model.state_dict(), folder / 'best.pt'); io.write_json(folder / 'config.json', cfg)
    io.write_json(folder / 'training_scope.json', dict(training_keys=sorted(keys)))


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    pytest.importorskip('torch')
    root = tmp_path_factory.mktemp('class3'); train = root / 'train.parquet'; write_train(train)
    paths = SimpleNamespace(WORK=root, CKPTS=root / 'ckpts', SCRATCH=root / 'scratch', TRAIN_PARQUET=train, TEST_PARQUET=train)
    cache = sd.Cache(sd.prepare(train, root / 'cache', dict(max_peaks=8, min_peaks=1, seed=3, split_mode='key', batch_rows=1000, max_input_rows=0)))
    sd.build_pool(cache, None, root / 'pool')
    mcfg = dict(width=24, layers=1, heads=3, frequencies=2, dropout=0., min_wavelength=.01, max_wavelength=1000., temperature=.1,
        spectrum_batch=8, candidate_batch=64, backbone='compact', max_peaks=8)
    train_keys = cache.mol.loc[cache.mol.role.eq('train'), 'key']
    for name in ('m1', 'm2'):
        make_model(root / 'pair' / name, mcfg, train_keys)
    pd.DataFrame(dict(inchi=[sd.chemistry('CCO')[0], 'NOTAKEY0000000'])).to_csv(root / 'exclude.csv', index=False)
    return SimpleNamespace(root=root, paths=paths, cache=cache)


EVAL = dict(seed=42, delta_grid=[0., 2.], lambda_grid=[0., 1.], bootstrap_draws=50)


def test_end_to_end_benchmark_judge_proposers_gate(world):
    paths = world.paths; root = world.root
    n_cal = int(world.cache.mol.role.eq('calibration').sum()); n_rep = int(world.cache.mol.role.eq('report').sum())
    cfg = dict(seed=42, tier='Good', cache='cache', pool='pool', train_path=None, molecules_per_role={'calibration': n_cal, 'report': n_rep},
        absent_fraction=.5, relative_threshold=.7, frigid_exclusions_url=str(root / 'exclude.csv'),
        element_bounds={'C': 20, 'H': 40, 'N': 3, 'O': 12, 'Cl': 1}, formula_ppm=20., max_nodes=2000, max_train_candidates=64,
        formula_infer_candidates=64, max_peaks=16, min_loss_da=1.5, max_loss_da=250., loss_tol_da=.005, max_loss_matches=6, null_offset_da=.5,
        formula_hidden=16, formula_lr=1e-3, formula_weight_decay=0., formula_epochs=1, formula_batch=4, formula_train_molecules=40, formula_top_k=3)
    out = root / 'b'; out.mkdir()
    m = bench_mod.benchmark(cfg, paths, out)
    assert m['verdict'] == 'BENCHMARK_FROZEN'
    q = pd.read_parquet(out / 'queries.parquet'); ans = pd.read_parquet(out / 'answers.parquet')
    assert not {'answer_key', 'smiles', 'formula'} & set(q.columns)          # proposers never see labels
    assert q.molecule_id.str.startswith('c3_').all()                           # ids are opaque
    b = bench_mod.Bench(out)
    for r in ans[ans.cohort.eq('absent')].itertuples():                        # absent answers are out of every window
        assert world.cache.mol.set_index('key').loc[r.answer_key, 'role'] in ('calibration', 'report')
        assert all(b.pool.keys[i] != r.answer_key for i in b.window(b.mass[r.molecule_id], 50.))
    jout = root / 'j'; jout.mkdir()
    from casmi import class3_judge as cj
    jm = cj.judge(dict(seed=42, pair_run=str(root / 'pair'), models=['m1', 'm2'], candidate_ppm=10., baseline_keep=50, relatives=5,
        relative_band_da=500., adaptation_molecules=5), paths, jout)
    assert jm['verdict'] == 'JUDGE_READY' and all(s['overlap'] == 0 for s in jm['scopes'].values())
    rel = pd.read_parquet(jout / 'relatives.parquet'); assert not rel.candidate_key.isin(b.blocked_keys).any()
    judge = cj.Judge(jout); s = judge.score(q.molecule_id.iloc[0], ['CCO', 'not a smiles'])
    assert np.isfinite(s[0]) and np.isnan(s[1])
    eout = root / 'e'; eout.mkdir(); dout = root / 'd'; dout.mkdir()
    em = props.edit_baseline(dict(seeds=2, ppm=10., limit=50, **EVAL), paths, eout)
    dm = props.derivative_proposer(dict(seeds=3, ppm=10., depth=1, max_products=50, limit=50, **EVAL), paths, dout)
    assert em['verdict'] == dm['verdict'] == 'MEASURED'
    p = pd.read_parquet(eout / 'proposals.parquet'); assert set(ev.PROPOSAL_COLUMNS + ['judge_score']) <= set(p.columns)
    assert len(p) and len(pd.read_parquet(dout / 'proposals.parquet')) and p.judge_score.notna().all()
    from casmi import class3_gate as gate
    gout = root / 'g'; gout.mkdir()
    gm = gate.gate(dict(stages=['edits', 'derivatives'], allow_missing_stages=False, reference_proposer='edit020', min_recall_gain=.02,
        max_rank1_lost_fraction=.01, max_seconds_per_molecule=20., **EVAL), paths, gout)
    assert set(gm['verdicts']) >= {'edit020', 'derivative', 'union_deployable'}
    assert gm['verdict'] in ('GATE1_PASS', 'GATE1_NO_PASS') and gm['verdicts']['edit020'] == 'REFERENCE'
    assert gm['verdicts']['derivative'].startswith('FAIL') or gm['verdicts']['derivative'] == 'PASS'


def test_retrieval_proposer_may_not_return_blocked_structure(tmp_path):
    frame = pd.DataFrame(dict(molecule_id=['a'], smiles=['CCO'], candidate_key=['K'], proposer=['r'], proposer_rank=[1], proposer_score=[0.], judge_score=[0.]))
    bench = SimpleNamespace(blocked_keys={'K'})
    with pytest.raises(AssertionError):
        ev.write_stage(tmp_path, frame, dict(r=dict(kind='retrieval', deployable=True, uses_labels=False, seconds=0, molecules=1)), bench)
    ev.write_stage(tmp_path, frame.assign(proposer='g'), dict(g=dict(kind='generator', deployable=True, uses_labels=False, seconds=0, molecules=1)), bench)


def test_merge_leaves_baseline_alone_without_evidence_and_admits_strong_proposals():
    base = pd.DataFrame(dict(molecule_id=['a'] * 3, candidate_key=['x', 'y', 'z'], score=[3., 2., 1.]))
    props_ = pd.DataFrame(dict(molecule_id=['a'], candidate_key=['t'], judge_score=[5.], formula=['C2H6O'], proposer=['p'], proposer_rank=[1]))
    hyp = pd.DataFrame(dict(molecule_id=['a'], formula=['C2H6O'], log_prior=[0.]))
    assert ev.merged(base, props_, hyp, None, 0.).candidate_key.tolist() == ['x', 'y', 'z']
    assert ev.merged(base, props_, hyp, 1., 0.).candidate_key.tolist()[0] == 't'
    assert ev.merged(base, props_, hyp, 4., 0.).candidate_key.tolist()[0] == 'x'
    answers = pd.DataFrame(dict(molecule_id=['a', 'b'], answer_key=['t', 'q'], role=['calibration', 'report'], cohort=['absent'] * 2))
    r = ev.evaluate(base, props_, answers, hyp, dict(EVAL))
    assert r['selected']['delta'] is not None and r['damage']['n'] == 1
    tie = ev.evaluate(base, props_.assign(candidate_key='nothing'), answers, hyp, dict(EVAL))
    assert tie['selected']['delta'] is None                                     # conservative tie-break


def test_tanimoto_matches_rdkit():
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import Chem
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    a, b = 'Oc1ccccc1', 'COc1ccccc1'
    packed = np.stack([sd.chemistry(a)[-1], sd.chemistry(b)[-1]])
    ours = bench_mod.tanimoto(packed[0], packed)
    ref = DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(a)), gen.GetFingerprint(Chem.MolFromSmiles(b)))
    assert ours[0] == pytest.approx(1.) and ours[1] == pytest.approx(ref, abs=1e-6)


def test_derivatives_reach_glycoside_methyl_and_reverse():
    from rdkit.Chem import Descriptors
    from rdkit import Chem
    cfg = dict(ppm=10., depth=2, max_products=200)
    mass = lambda s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
    key = lambda s: sd.chemistry(s)[0]
    glc = 'OCC1OC(Oc2ccccc2)C(O)C(O)C1O'
    assert key(glc) in {key(s) for s in props.derivatives('Oc1ccccc1', mass(glc), cfg)}
    assert key('COc1ccccc1') in {key(s) for s in props.derivatives('Oc1ccccc1', mass('COc1ccccc1'), cfg)}
    assert key('Oc1ccccc1') in {key(s) for s in props.derivatives(glc, mass('Oc1ccccc1'), cfg)}
    both = 'COc1ccc(O)cc1'  # hydroxylation + methylation, two steps
    assert key(both) in {key(s) for s in props.derivatives('Oc1ccccc1', mass(both), cfg)}
    assert props.plans(0.5, .001, 2) == []


def test_frigid_payload_jobs_and_proposals():
    frame = pd.DataFrame(dict(ms2_mzs=[[50., 60.], [70.]], ms2_normalized_intensities=[[1., .5], [1.]], adduct=['[M+NH4]+', '[M-H]-'],
        instrument=['tof', 'other']))
    cfg = dict(instrument_map={'tof': 'Q-ToF (LCMS)'}, max_spectra=4)
    payload = fb.spectra_payload(frame, cfg)
    assert len(payload) == 1 and payload[0]['ion'] == '[M+H3N+H]+' and payload[0]['instrument'] == 'Q-ToF (LCMS)'
    rows = [dict(molecule_id='a', level=3, formula='C2H6O', weight=.7, smiles=['CCO', 'COC'], similarities=[.2, .9]),
            dict(molecule_id='a', level=3, formula='C3H8O', weight=.3, smiles=['CCCO'], similarities=[.95])]
    p = fb.to_proposals(rows, 'frigid')
    assert p.proposer.unique().tolist() == ['frigid_L3'] and p.sort_values('proposer_rank').smiles.iloc[0] == 'COC'


def test_frigid_driver_is_standalone():
    import ast
    tree = ast.parse(Path(fb.__file__).with_name('frigid_driver.py').read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split('.')[0] for n in top for a in getattr(n, 'names', [])} | {getattr(n, 'module', '') or '' for n in top}
    assert not names & {'casmi', 'torch', 'numpy', 'mist', 'dlm'}


def test_mz_offset_residuals_detect_half_mda():
    key, smi, mass, formula, _, _ = sd.chemistry('Oc1ccccc1')
    from casmi import formula_model as fm
    frag = float(fm.parse_formula('C6H5') @ fm.MASS) + ta.PROTON
    row = SimpleNamespace(molecular_formula=formula, adduct='[M+H]+', precursor_mz=mass + ta.PROTON + .0005,
        ms2_mzs=[frag + .0005, frag + 1.003355 + .0005], ms2_normalized_intensities=[1., .07])
    r = ta.residuals(row, dict(max_subformulae=100000, match_ppm=10., isotope_min_intensity=.05, isotope_tol_da=.003))
    assert r['precursor_mDa'] == pytest.approx(.5, abs=1e-3) and r['fragment_mDa'] == pytest.approx(.5, abs=.05)
    assert r['satellite_rate'] == 1. and r['satellite_ratio_vs_expected'] == pytest.approx(.07 / (.0107 * 6), rel=.05)


def test_clean_key_strips_salt_and_charge():
    assert ta.clean_key('CC(=O)[O-].[Na+]') == sd.chemistry('CC(=O)O')[0]


def test_exp019_audit_flags_stereo_and_noncanonical():
    r = audit.audit_row('C[C@H](O)CC', 'XXXX', 'C4H10O', dict(seed=1, max_len=256))
    assert r['stereo_in_target'] and not r['target_is_metric_canonical'] and r['formula_matches_rdkit']
    assert r['prefix_first_rejected_at'] is None


def test_qwen_generator_masks_prompt_and_samples():
    torch = pytest.importorskip('torch'); pytest.importorskip('peft')
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from peft import LoraConfig, get_peft_model
    from casmi import qwen_generator as qg

    class Tok:
        vocab = ['<pad>', '<eos>'] + [chr(i) for i in range(32, 127)] + ['\n']
        pad_token_id, eos_token_id = 0, 1
        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[self.vocab.index(c) for c in text])
        def batch_decode(self, rows, skip_special_tokens=True):
            return [''.join(self.vocab[i] for i in r.tolist() if i > 1) for r in rows]
    tok = Tok(); torch.manual_seed(0)
    base = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok.vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16))
    base = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    cfg = dict(prefix_tokens=2, prefix_hidden=16, temperature=1., top_p=.95, max_new_tokens=5)
    gen = qg.Generator(base, tok, cfg, 'cpu')
    items = [(np.zeros(2048, np.float32), 'C2H6O', None, 'CCO'), (np.ones(2048, np.float32), 'CH4', 'C', 'C')]
    fp, ids, mask, lab = gen.batch(items)
    p = len(tok(qg.prompt('C2H6O', None)).input_ids)
    assert (lab[0, :p] == -100).all() and lab[0, p] != -100 and (lab[1][mask[1] == 0] == -100).all()
    loss = gen.loss(items); loss.backward(); assert torch.isfinite(loss)
    assert any(q.grad is not None for q in gen.prefix.parameters())
    assert len(gen.sample(np.zeros(2048, np.float32), 'C2H6O', None, 3)) == 3
    state = gen.state(); gen.load(state)


def test_qwen_refuses_without_provenance_assumption():
    from casmi import qwen_generator as qg
    with pytest.raises(ValueError, match='provenance'):
        qg.base_model(dict(provenance_working_assumption=None), SimpleNamespace(WORK=Path('.')), 'cpu')


def test_notebooks_are_thin_and_registered():
    root = Path(__file__).resolve().parents[1]
    from casmi.external_pool import REGISTERED_ASSETS
    for n in range(99, 112):
        nb = next((root / 'notebooks').glob(f'exp_{n:03d}_*.ipynb'))
        cells = json.loads(nb.read_text())['cells']
        assert '**Author:** J' in ''.join(cells[0]['source'])
        cfg = json.loads((root / 'configs' / f'exp_{n:03d}.yaml').read_text())
        assert set(cfg['external_assets']) <= set(REGISTERED_ASSETS)
        body = ''.join(cells[4]['source']); assert body.count('\n') <= 4
