"""exp_201: the weak-group port, the rank-2 admission and the two notebook cells."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from casmi import qwen_rescue as qr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

CAFFEINE = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'
THEOPHYLLINE = 'Cn1c(=O)c2[nH]cnc2n(C)c1=O'
PARAXANTHINE = 'Cn1cnc2c1c(=O)[nH]c(=O)n2C'
THEOBROMINE = 'Cn1cnc2[nH]c(=O)n(C)c(=O)c12'
GLUCOSE = 'OCC1OC(O)C(O)C(O)C1O'
PHENOL = 'Oc1ccccc1'
ANILINE = 'Nc1ccccc1'


def lists(frame):
    return {str(m): qr.list_of(s) for m, s in zip(frame.molecule_id, frame.smiles)}


def write_submission(work, rows):
    frame = pd.DataFrame([dict(molecule_id=m, smiles=';'.join(v)) for m, v in rows.items()])
    frame.to_csv(work / 'submission.csv', index=False)
    return frame


def scores_frame(rows):
    out = []
    for mid, entries in rows.items():
        for position, (smiles, score) in enumerate(entries, start=1):
            out.append(dict(molecule_id=mid, position=position, smiles=smiles,
                            candidate_key=qr.candidate_keys([smiles])[0], score=score))
    return pd.DataFrame(out)


def proposals_frame(rows):
    out = []
    for mid, entries in rows.items():
        for smiles, adjusted, formula in entries:
            out.append(dict(molecule_id=mid, smiles=smiles, chem_key='', formula=formula, weight=1.0,
                            count=1, proposer_rank=1, candidate_key=qr.candidate_keys([smiles])[0],
                            log_prior=-1.0, judge_score=adjusted, adjusted=adjusted, neutral_mass=194.08))
    return pd.DataFrame(out)


def stage(work, submission, scores, proposals):
    write_submission(work, submission)
    scores_frame(scores).to_parquet(work / qr.BASE_SCORES, index=False)
    proposals_frame(proposals).to_parquet(work / qr.PROPOSALS, index=False)


# --------------------------------------------------------------------------- helpers

def test_consensus_formula_needs_a_majority():
    # Theophylline and paraxanthine are both C7H8N4O2; caffeine is C8H10N4O2.
    assert qr.consensus_formula([CAFFEINE, THEOPHYLLINE, PARAXANTHINE, GLUCOSE], 5, 2) == 'C7H8N4O2'
    assert qr.consensus_formula([CAFFEINE, THEOPHYLLINE, PARAXANTHINE, GLUCOSE], 5, 3) == ''
    assert qr.consensus_formula([CAFFEINE, GLUCOSE, PHENOL, ANILINE], 5, 3) == ''
    assert qr.consensus_formula(['not a molecule'], 5, 1) == ''


def test_candidate_keys_mark_the_unparseable():
    keys = qr.candidate_keys([CAFFEINE, 'not a molecule'])
    assert keys[0] and len(keys[0]) == 14 and keys[1] is None


def test_weak_group_matches_the_notebook_helper(tmp_path):
    work = tmp_path
    write_submission(work, {'m1': [CAFFEINE, PHENOL], 'm2': [PHENOL], 'm3': [ANILINE], 'm4': [GLUCOSE]})
    pd.DataFrame(dict(molecule_id=['m1', 'm2', 'm3', 'm4'],
                      library_max=[0.1, 0.9, 0.1, 0.1])).to_parquet(work / 'frozen_candidate_evidence.parquet')
    pd.DataFrame(dict(molecule_id=['m1', 'm2', 'm3', 'm4'], ionization_mode=['positive'] * 3 + ['negative'])) \
        .to_parquet(work / 'test.parquet')
    for name, leaders in (('submission_pre_apex_extlib.csv', [CAFFEINE, PHENOL, PHENOL, GLUCOSE]),
                          ('submission_pre_uniq.csv', [CAFFEINE, PHENOL, ANILINE, GLUCOSE]),
                          ('submission_before_vt.csv', [CAFFEINE, PHENOL, ANILINE, GLUCOSE])):
        pd.DataFrame(dict(molecule_id=['m1', 'm2', 'm3', 'm4'], smiles=leaders)).to_csv(work / name, index=False)
    # m2 has a library match, m3's leader moved when the external library ran, m4 is negative mode.
    assert qr.weak_group(work, work) == {'m1'}


# --------------------------------------------------------------------------- admission

def test_admit_inserts_one_proposal_at_rank_two(tmp_path):
    work = tmp_path
    stage(work,
          {'m1': [CAFFEINE, PHENOL, ANILINE], 'm2': [GLUCOSE, PHENOL]},
          {'m1': [(CAFFEINE, 2.0), (PHENOL, 0.5), (ANILINE, 0.1)], 'm2': [(GLUCOSE, 1.0), (PHENOL, 0.9)]},
          {'m1': [(THEOPHYLLINE, 1.5, 'C7H8N4O2')], 'm2': [(ANILINE, 0.2, 'C6H7N')]})
    report = qr.admit(work, dict(max_per_list=1, consensus_mode='off'))
    after = lists(pd.read_csv(work / 'submission.csv'))
    assert report['admitted'] == 1 and report['molecules_changed'] == 1
    assert after['m1'] == [CAFFEINE, THEOPHYLLINE, PHENOL, ANILINE]
    assert after['m2'] == [GLUCOSE, PHENOL]                       # 0.2 does not beat the 0.9 tail
    audit = pd.read_parquet(work / qr.ADMISSION).set_index('molecule_id')
    assert audit.at['m1', 'status'] == 'ADMITTED' and audit.at['m2', 'status'] == 'NO_PROPOSAL_CLEARS'
    assert qr.list_of(pd.read_csv(work / qr.SNAPSHOT).set_index('molecule_id').at['m1', 'smiles']) \
        == [CAFFEINE, PHENOL, ANILINE]
    assert json.loads((work / qr.REPORT).read_text())['admitted'] == 1


def test_admit_never_touches_rank_one_or_molecules_outside_the_weak_group(tmp_path):
    work = tmp_path
    stage(work,
          {'m1': [CAFFEINE, PHENOL], 'm2': [GLUCOSE, PHENOL]},
          {'m1': [(CAFFEINE, 0.0), (PHENOL, 0.0)], 'm2': [(GLUCOSE, 0.0), (PHENOL, 0.0)]},
          {'m1': [(THEOPHYLLINE, 9.0, 'C7H8N4O2')], 'm2': [(THEOPHYLLINE, 9.0, 'C7H8N4O2')]})
    report = qr.admit(work, dict(max_per_list=1, consensus_mode='off'), molecule_ids=['m1'])
    after = lists(pd.read_csv(work / 'submission.csv'))
    assert report['admitted'] == 1
    assert after['m1'] == [CAFFEINE, THEOPHYLLINE, PHENOL]        # a huge score still enters at rank 2
    assert after['m2'] == [GLUCOSE, PHENOL]


def test_admit_keeps_lists_at_25_and_drops_the_last_slot(tmp_path):
    work = tmp_path
    base = [CAFFEINE] + [f'C{"C" * i}O' for i in range(1, 25)]
    assert len(base) == 25
    stage(work, {'m1': base}, {'m1': [(s, 0.0) for s in base]},
          {'m1': [(THEOPHYLLINE, 1.0, 'C7H8N4O2')]})
    qr.admit(work, dict(max_per_list=1, consensus_mode='off'))
    after = lists(pd.read_csv(work / 'submission.csv'))['m1']
    assert len(after) == 25 and after[0] == CAFFEINE and after[1] == THEOPHYLLINE and after[-1] == base[-2]


def test_admit_can_take_more_than_one_proposal(tmp_path):
    work = tmp_path
    stage(work, {'m1': [CAFFEINE, PHENOL, ANILINE]},
          {'m1': [(CAFFEINE, 2.0), (PHENOL, 0.1), (ANILINE, 0.1)]},
          {'m1': [(THEOPHYLLINE, 1.5, 'C7H8N4O2'), (PARAXANTHINE, 1.2, 'C8H10N4O2'), (GLUCOSE, 0.05, 'C6H12O6')]})
    qr.admit(work, dict(max_per_list=2, consensus_mode='off'))
    after = lists(pd.read_csv(work / 'submission.csv'))['m1']
    assert after == [CAFFEINE, THEOPHYLLINE, PARAXANTHINE, PHENOL, ANILINE]


def test_consensus_modes_gate_and_order(tmp_path):
    # The list's top three hold two C7H8N4O2 entries, so its own consensus is C7H8N4O2. The
    # better-scoring proposal is C8H10N4O2 and the agreeing one scores lower.
    staged = ({'m1': [GLUCOSE, THEOPHYLLINE, PARAXANTHINE]},
              {'m1': [(GLUCOSE, 2.0), (THEOPHYLLINE, 0.1), (PARAXANTHINE, 0.1)]},
              {'m1': [(CAFFEINE, 1.5, 'C8H10N4O2'), (THEOBROMINE, 1.2, 'C7H8N4O2')]})
    required = Path(tmp_path) / 'require'; required.mkdir()
    stage(required, *staged)
    qr.admit(required, dict(max_per_list=1, consensus_mode='require', consensus_minimum=2))
    # The list's own top-5 formula consensus vetoes the better-scoring proposal that disagrees.
    assert lists(pd.read_csv(required / 'submission.csv'))['m1'][1] == THEOBROMINE
    preferred = Path(tmp_path) / 'prefer'; preferred.mkdir()
    stage(preferred, *staged)
    qr.admit(preferred, dict(max_per_list=1, consensus_mode='prefer', consensus_minimum=2))
    assert lists(pd.read_csv(preferred / 'submission.csv'))['m1'][1] == THEOBROMINE
    off = Path(tmp_path) / 'off'; off.mkdir()
    stage(off, *staged)
    qr.admit(off, dict(max_per_list=1, consensus_mode='off'))
    assert lists(pd.read_csv(off / 'submission.csv'))['m1'][1] == CAFFEINE


def test_admit_skips_a_list_it_did_not_score_and_a_proposal_already_present(tmp_path):
    work = tmp_path
    stage(work,
          {'m1': [CAFFEINE, PHENOL], 'm2': [GLUCOSE, PHENOL]},
          {'m1': [(CAFFEINE, 2.0), (ANILINE, 0.1)],                 # m1's list changed after scoring
           'm2': [(GLUCOSE, 1.0), (PHENOL, 0.1)]},
          {'m1': [(THEOPHYLLINE, 9.0, 'C7H8N4O2')], 'm2': [(PHENOL, 9.0, 'C6H6O')]})
    report = qr.admit(work, dict(max_per_list=1, consensus_mode='off'))
    audit = pd.read_parquet(work / qr.ADMISSION).set_index('molecule_id')
    assert audit.at['m1', 'status'] == 'SKIP_LIST_NOT_SCORED'
    assert audit.at['m2', 'status'] == 'NO_PROPOSAL_CLEARS'         # already on the list, so dropped
    assert report['admitted'] == 0 and report['status'] == 'nothing_admitted_submission_kept'
    assert lists(pd.read_csv(work / 'submission.csv')) == {'m1': [CAFFEINE, PHENOL], 'm2': [GLUCOSE, PHENOL]}


def test_admit_without_proposals_keeps_the_submission(tmp_path):
    work = tmp_path
    write_submission(work, {'m1': [CAFFEINE, PHENOL]})
    report = qr.admit(work, dict())
    assert report['status'] == 'no_proposals_submission_kept'
    assert lists(pd.read_csv(work / 'submission.csv')) == {'m1': [CAFFEINE, PHENOL]}


def test_validate_rejects_a_changed_leader_and_a_long_list():
    before = pd.DataFrame(dict(molecule_id=['m1'], smiles=[';'.join([CAFFEINE, PHENOL])]))
    with pytest.raises(ValueError, match='rank 1'):
        qr._validate(before, pd.DataFrame(dict(molecule_id=['m1'], smiles=[';'.join([PHENOL, CAFFEINE])])))
    with pytest.raises(ValueError, match='slots'):
        qr._validate(before, pd.DataFrame(dict(molecule_id=['m1'], smiles=[''])))
    with pytest.raises(ValueError, match='rows changed'):
        qr._validate(before, pd.DataFrame(dict(molecule_id=['m2'], smiles=[CAFFEINE])))
    with pytest.raises(ValueError, match='duplicate'):
        qr._validate(before, pd.DataFrame(dict(molecule_id=['m1'],
                                               smiles=[';'.join([CAFFEINE, PHENOL, PHENOL])])))


# --------------------------------------------------------------------------- the notebook cells

def base_notebook():
    return dict(cells=[
        dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
             source=["# ours: snapshot of the answer lists right before the overlay\n", "pass\n"]),
        dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
             source=["def _weak_group(work='/kaggle/working'):\n", "    return set()\n"]),
        dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
             source=["STRAT_ON = True\n", "pass\n"]),
    ], metadata={}, nbformat=4, nbformat_minor=5)


def test_builder_places_the_two_cells_around_the_base_stages():
    import qwen_rescue_notebook as builder
    cfg = json.loads((ROOT / 'configs' / 'exp_201.json').read_text())
    nb, generate, admit = builder.build(base_notebook(), cfg)
    sources = [''.join(c['source']) for c in nb['cells']]
    assert len(nb['cells']) == 5
    assert 'step 1 of 2' in sources[0] and 'snapshot of the answer lists' in sources[1]
    assert 'STRAT_ON = True' in sources[3] and 'step 2 of 2' in sources[4]
    # The generator runs before the snapshot; the admission after STRAT, and nothing else moved.
    assert 'locate_package' in generate and '_weak_group()' in admit
    assert 'submission.csv' not in generate.split('EXP201_GENERATION = exp201_rescue.generate')[1]
    for slug in builder.ATTACH:
        assert slug in generate


def test_builder_refuses_a_notebook_without_the_expected_stages():
    import qwen_rescue_notebook as builder
    cfg = json.loads((ROOT / 'configs' / 'exp_201.json').read_text())
    nb = base_notebook()
    nb['cells'] = nb['cells'][1:]
    with pytest.raises(ValueError, match='snapshot'):
        builder.build(nb, cfg)
    nb = base_notebook()
    nb['cells'] = [nb['cells'][2], nb['cells'][1], nb['cells'][0]]
    with pytest.raises(ValueError, match='before the STRAT cell'):
        builder.build(nb, cfg)


# --------------------------------------------------------------------------- the driver

FAKE_WORKER = '''
import json, sys
cfg = json.load(open(sys.argv[1]))
if cfg['worker_id'] == FAIL_WORKER:
    raise SystemExit(3)
records, per_molecule = [], {}
for mid in cfg['molecule_ids']:
    records.append(dict(molecule_id=mid, status='COMPLETE', samples=96, formula_matched=12,
                        proposals=1, hypotheses=3, relative='', neutral_mass=194.08,
                        detail='', seconds=11.5))
    per_molecule[mid] = dict(corrected_mass=194.08, relative='',
                             base={k: 0.25 for k in BASE_KEYS[mid]},
                             proposals=[dict(candidate_key='KEY' + str(mid), smiles=PROPOSAL,
                                             count=4, formula='C7H8N4O2', log_prior=-2.0, weight=1.0,
                                             exact_mass=180.065, judge_score=3.0, ppm_error=1.5,
                                             proposer_rank=1)])
json.dump(dict(worker_id=cfg['worker_id'], device='cpu', policy=dict(delta=1.0, lam=0.5, formula_floor=-10.0),
               formula_source='exp_122 offset', generator=dict(samples=96), load_seconds=4.0,
               total_seconds=30.0, records=records, per_molecule=per_molecule), open(cfg['out_json'], 'w'))
'''


def fake_worker(tmp_path, monkeypatch, base_keys, fail_worker=-1):
    root = Path(tmp_path) / 'casmi_root'
    root.mkdir(exist_ok=True)
    (root / 'fake_worker.py').write_text(
        f'FAIL_WORKER = {fail_worker}\nBASE_KEYS = {base_keys!r}\nPROPOSAL = {THEOPHYLLINE!r}\n' + FAKE_WORKER)
    monkeypatch.setattr(qr, 'BOOTSTRAP', "import sys; exec(open({root!r} + '/fake_worker.py').read())")
    return root


def driver_config():
    return dict(seed=42, pool_batch=16, qwen_dtype='float32', samples=96, min_samples=16,
                sample_batch=32, hypotheses=3)


def test_generate_merges_both_shards_and_computes_the_adjusted_score(tmp_path, monkeypatch):
    work = Path(tmp_path)
    write_submission(work, {'m1': [CAFFEINE, PHENOL], 'm2': [GLUCOSE, PHENOL]})
    base_keys = {m: qr.candidate_keys(v) for m, v in
                 (('m1', [CAFFEINE, PHENOL]), ('m2', [GLUCOSE, PHENOL]))}
    root = fake_worker(work, monkeypatch, base_keys)
    result = qr.generate(driver_config(), work, work / 'test.parquet', work / 'edits', work / 'qwen',
                         ['m1', 'm2'], root, work / 'site', 120.0, devices=2)
    assert result['workers'] == 2 and result['workers_failed'] == 0 and result['shards'] == [1, 1]
    assert result['generated_molecules'] == 2 and result['proposals'] == 2
    proposals = pd.read_parquet(work / qr.PROPOSALS)
    # judge_score - delta + lam * max(log_prior, floor) = 3.0 - 1.0 + 0.5 * -2.0
    assert set(proposals.molecule_id) == {'m1', 'm2'} and proposals.adjusted.eq(1.0).all()
    assert len(pd.read_parquet(work / qr.BASE_SCORES)) == 4
    assert json.loads((work / qr.PARTICIPATION).read_text())['formula_source'] == 'exp_122 offset'


def test_generate_keeps_the_surviving_shard_when_a_worker_dies(tmp_path, monkeypatch):
    work = Path(tmp_path)
    write_submission(work, {'m1': [CAFFEINE, PHENOL], 'm2': [GLUCOSE, PHENOL]})
    base_keys = {m: qr.candidate_keys(v) for m, v in
                 (('m1', [CAFFEINE, PHENOL]), ('m2', [GLUCOSE, PHENOL]))}
    root = fake_worker(work, monkeypatch, base_keys, fail_worker=1)
    result = qr.generate(driver_config(), work, work / 'test.parquet', work / 'edits', work / 'qwen',
                         ['m1', 'm2'], root, work / 'site', 120.0, devices=2)
    assert result['workers_failed'] == 1 and result['generated_molecules'] == 1
    assert list(pd.read_parquet(work / qr.PROPOSALS).molecule_id) == ['m1']
    # The submission is untouched by generation, whatever the workers did.
    assert lists(pd.read_csv(work / 'submission.csv')) == {'m1': [CAFFEINE, PHENOL], 'm2': [GLUCOSE, PHENOL]}


def test_generate_refuses_molecules_the_submission_does_not_hold(tmp_path, monkeypatch):
    work = Path(tmp_path)
    write_submission(work, {'m1': [CAFFEINE, PHENOL]})
    root = fake_worker(work, monkeypatch, {'m1': qr.candidate_keys([CAFFEINE, PHENOL])})
    with pytest.raises(KeyError, match='not in submission.csv'):
        qr.generate(driver_config(), work, work / 'test.parquet', work / 'edits', work / 'qwen',
                    ['m1', 'mX'], root, work / 'site', 120.0, devices=1)


def test_locate_package_finds_the_manifest_and_refuses_when_it_is_absent(tmp_path):
    root = Path(tmp_path) / 'input' / 'casmi26-exp123-qwen-v2'
    (root / 'package').mkdir(parents=True)
    (root / 'package' / qr.MANIFEST).write_text('{}')
    assert qr.locate_package(qr.MANIFEST, [Path(tmp_path) / 'input'], tmp_path, 'pkg') == root / 'package'
    with pytest.raises(FileNotFoundError):
        qr.locate_package(qr.EDIT_MANIFEST, [Path(tmp_path) / 'input'], tmp_path, 'pkg')
