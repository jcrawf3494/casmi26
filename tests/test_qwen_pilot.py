"""exp_117/118 Qwen check: insertion rule, exp_105 sampling, package round trip and the canary."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import zipfile
import numpy as np
import pandas as pd
import pytest
from casmi import qwen_pilot as qp, edit_pilot
from casmi.metric import smiles_to_inchikey14
from test_edit_pilot import base, props, tiny_package, hidden_rerun_fixture


@pytest.fixture(autouse=True)
def restore_rng():
    import torch
    state = torch.random.get_rng_state(); ns = np.random.get_state()
    yield
    torch.random.set_rng_state(state); np.random.set_state(ns)


def test_protected_insertion_is_exactly_the_exp101_rule():
    rng = np.random.default_rng(0)
    pool = ['CO', 'CCO', 'OCCO', 'CC(C)O', 'CCCO', 'C1CC1', 'CC=O', 'OC(=O)C']
    for _ in range(30):
        b = base(rng.normal(0, 3, 25))
        p = props([(s, float(v)) for s, v in zip(pool, rng.normal(0, 4, len(pool)))])
        for delta, lam in [(0., 0.), (2., 0.), (1., 1.)]:
            ours = qp.insert_proposals(b, p, delta, lam, protect_leader=True)
            theirs = edit_pilot.insert_edits(b, p, delta, lam)
            assert ours.smiles.tolist() == theirs.smiles.tolist()


def test_leader_opens_only_to_a_proposal_that_beats_the_whole_list():
    b = base()  # judge scores 25..1, leader 'C' scores 25
    free = qp.insert_proposals(b, props([('CO', 30.)]), 2., 0., protect_leader=False)
    assert free.smiles.iloc[:2].tolist() == ['CO', 'C'] and free.origin.iloc[0] == 'qwen'
    # 27 - 2 = 25 ties the leader: ties favour the baseline.
    tie = qp.insert_proposals(b, props([('CO', 27.)]), 2., 0., protect_leader=False)
    assert tie.smiles.iloc[:2].tolist() == ['C', 'CO']
    kept = qp.insert_proposals(b, props([('CO', 30.)]), 2., 0., protect_leader=True)
    assert kept.smiles.iloc[:2].tolist() == ['C', 'CO']
    assert len(free) == 25 and free.candidate_key.nunique() == 25
    assert free[free.origin.eq('baseline')].smiles.tolist() == b.smiles.tolist()[:24]


class FakeGen:
    def __init__(self, outputs):
        self.outputs, self.calls = outputs, []

    def sample(self, fp, formula, relative, n):
        self.calls.append((formula, relative, n))
        return (self.outputs.get(formula, []) * n)[:n]


GCFG = dict(hypotheses=3, samples=64, min_samples=8, require_formula_match=True)


def test_propose_follows_exp105_l3_sampling():
    gen = FakeGen({'C3H8': ['CCC', 'C(C)C', 'not-smiles', 'CCO'], 'C2H6O': ['CCO', 'COC'], 'CH4': ['C', 'CC']})
    frame, stats = qp.propose(gen, np.zeros(2048), 'CC', [('C3H8', 0.), ('C2H6O', -5.), ('CH4', -9.), ('C4H10', -12.)], GCFG)
    w = qp.hypothesis_weights([0., -5., -9.])
    assert [c[2] for c in gen.calls] == [max(8, int(round(64 * x))) for x in w]
    assert [c[0] for c in gen.calls] == ['C3H8', 'C2H6O', 'CH4'] and gen.calls[0][1] == 'CC'
    # Formula-matched only; 'CCC' and 'C(C)C' are one structure, counted together, best first.
    assert frame.smiles.tolist()[0] == 'CCC' and frame.formula.iloc[0] == 'C3H8'
    assert set(frame.formula) == {'C3H8', 'C2H6O', 'CH4'} and frame.chem_key.is_unique
    assert stats['samples'] == sum(c[2] for c in gen.calls) and stats['unique'] == len(frame)
    assert stats['formula_matched'] < stats['samples']
    empty, s = qp.propose(gen, np.zeros(2048), None, [], GCFG)
    assert empty.empty and s['samples'] == 0


def tiny_qwen_package(tmp_path):
    """A real (tiny) Qwen3 + tokenizer + LoRA + prefix, saved the way exp_117 packages it."""
    torch = pytest.importorskip('torch'); pytest.importorskip('peft')
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from peft import LoraConfig, get_peft_model
    from casmi.qwen_generator import Generator
    folder = tmp_path / 'qwen'; (folder / 'model').mkdir(parents=True)
    vocab = {t: i for i, t in enumerate(['<pad>', '<eos>', '<unk>'] + [chr(i) for i in range(32, 127)] + ['\n'])}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token='<unk>')),
                                  eos_token='<eos>', pad_token='<pad>', unk_token='<unk>')
    tok.save_pretrained(folder / 'model')
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=2, head_dim=16))
    model.save_pretrained(folder / 'model')
    g = dict(lora_rank=2, lora_alpha=4, lora_dropout=0., lora_targets=['q_proj', 'v_proj'], prefix_tokens=2,
             prefix_hidden=16, temperature=1., top_p=.95, max_new_tokens=4, samples=4, min_samples=2, hypotheses=2,
             require_formula_match=True)
    peft = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0., target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    with torch.no_grad():
        for name, p in peft.named_parameters():
            if 'lora_B' in name:
                p.normal_()  # a trained adapter is not the zero init
    gen = Generator(peft, tok, g, 'cpu')
    torch.save(gen.state(), folder / qp.STATE)
    (folder / qp.OFFLINE).write_text(json.dumps(dict(target_python=f'{sys.version_info.major}.{sys.version_info.minor}')))
    manifest = dict(complete=True, revision=qp.REVISION, proposer=qp.PROPOSER, rdkit='2026.03.3', generator=g,
                    policy=dict(delta=2., lam=0., formula_floor=-10., relative_band_da=150.))
    (folder / qp.MANIFEST).write_text(json.dumps(manifest))
    return folder, gen


def test_packaged_generator_reloads_the_trained_adapter_and_prefix(tmp_path):
    torch = pytest.importorskip('torch')
    folder, trained = tiny_qwen_package(tmp_path)
    loaded, manifest = qp.load_generator(folder, 'cpu')
    items = [(np.linspace(0, 1, 2048, dtype=np.float32), 'C2H6O', 'CC', 'CCO')]
    trained.base.eval(); trained.prefix.eval()
    with torch.no_grad():
        assert torch.allclose(trained.loss(items), loaded.loss(items), atol=1e-6)
    assert manifest['policy']['delta'] == 2.
    assert len(loaded.sample(np.zeros(2048, np.float32), 'C2H6O', None, 3)) == 3
    # A state from another model shape is refused rather than silently ignored.
    state = torch.load(folder / qp.STATE, weights_only=True)
    state['lora'] = {k.replace('q_proj', 'k_proj'): v for k, v in state['lora'].items()}
    torch.save(state, folder / qp.STATE)
    with pytest.raises(ValueError, match='does not fit'):
        qp.load_generator(folder, 'cpu')


def test_package_validation_and_kaggle_layouts(tmp_path):
    folder, _ = tiny_qwen_package(tmp_path)
    assert qp.validate_package(folder)['proposer'] == qp.PROPOSER
    # Extracted layout: used in place, nothing copied.
    assert qp.unpack(folder, tmp_path / 'work') == folder
    # dir_mode=zip layout: model/ arrives as model.zip.
    zipped = tmp_path / 'attached'; zipped.mkdir()
    for f in folder.iterdir():
        if f.is_file():
            (zipped / f.name).write_bytes(f.read_bytes())
    with zipfile.ZipFile(zipped / 'model.zip', 'w') as z:
        for f in (folder / 'model').iterdir():
            z.write(f, f.name)
    found = qp.unpack(zipped, tmp_path / 'work')
    assert found != zipped and (found / 'model' / 'config.json').is_file()
    assert qp.validate_package(found)['revision'] == qp.REVISION
    bad = json.loads((folder / qp.MANIFEST).read_text()); bad['complete'] = False
    (folder / qp.MANIFEST).write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='Incomplete'):
        qp.validate_package(folder)


def fake_generator(monkeypatch, outputs, delta):
    manifest = dict(generator=dict(GCFG, require_formula_match=False),
                    policy=dict(delta=delta, lam=0., formula_floor=-10., relative_band_da=150.))
    monkeypatch.setattr(qp, 'load_generator', lambda *a, **k: (FakeGen(outputs), manifest))


@pytest.mark.parametrize('protect', [False, True])
def test_every_molecule_answered_and_a_strong_proposal_can_lead(tmp_path, monkeypatch, protect):
    import torch
    torch.set_num_threads(1); edits = tiny_package(tmp_path)
    test, _, short = hidden_rerun_fixture(tmp_path)
    full = base().smiles.tolist()
    baseline = pd.DataFrame([dict(molecule_id='m', smiles=';'.join(full)), dict(molecule_id='bad', smiles=';'.join(full))])
    fake_generator(monkeypatch, {'C3H8': ['CO', 'CCO', 'CCO']}, delta=-1e6)
    out = tmp_path / 'out'; out.mkdir()
    cfg = dict(exp_id='exp_118', device='cpu', qwen_device='cpu', qwen_dtype='float32', pool_batch=16, seed=42, protect_leader=protect)
    final, report = qp.apply_to_baseline(edits, tmp_path, baseline, test, cfg, out)
    lists = final.set_index('molecule_id').smiles.str.split(';')
    execution = pd.read_parquet(out / 'exp118_qwen_execution.parquet').set_index('molecule_id')
    assert execution.at['m', 'status'] == 'COMPLETE' and execution.at['bad', 'status'] == 'NO_ACCEPTED_SPECTRA'
    assert execution.at['m', 'samples'] > 0 and execution.at['m', 'proposals'] == 2
    assert lists['bad'] == full
    if protect:
        assert lists['m'][0] == 'C' and set(lists['m'][1:3]) == {'CO', 'CCO'}
        assert report['changed_leaders'] == 0
    else:
        assert set(lists['m'][:2]) == {'CO', 'CCO'} and report['changed_leaders'] == 1
    assert all(len(v) == 25 for v in lists) and report['generated_molecules'] == 1
    assert (out / 'exp118_qwen_proposals.parquet').exists() and (out / 'exp118_qwen_participation.json').exists()


def test_weak_proposals_leave_the_baseline_and_errors_fall_back(tmp_path, monkeypatch):
    import torch
    torch.set_num_threads(1); edits = tiny_package(tmp_path)
    test, baseline, short = hidden_rerun_fixture(tmp_path)
    fake_generator(monkeypatch, {'C3H8': ['CO']}, delta=1e6)
    out = tmp_path / 'out'; out.mkdir()
    cfg = dict(exp_id='exp_118', device='cpu', qwen_device='cpu', qwen_dtype='float32', pool_batch=16, seed=42, protect_leader=False)
    final, report = qp.apply_to_baseline(edits, tmp_path, baseline, test, cfg, out)
    assert report['inserted'] == 0 and report['changed_leaders'] == 0
    assert final.set_index('molecule_id').at['m', 'smiles'].split(';') == edit_pilot.metric_clean(short)

    class Broken(FakeGen):
        def sample(self, *a):
            raise RuntimeError('CUDA out of memory')
    monkeypatch.setattr(qp, 'load_generator', lambda *a, **k: (Broken({}), dict(generator=GCFG, policy=dict(
        delta=0., lam=0., formula_floor=-10., relative_band_da=150.))))
    final, report = qp.apply_to_baseline(edits, tmp_path, baseline, test, cfg, out)
    execution = pd.read_parquet(out / 'exp118_qwen_execution.parquet').set_index('molecule_id')
    assert execution.at['m', 'status'] == 'QWEN_ERROR' and 'out of memory' in execution.at['m', 'detail']
    assert report['generated_molecules'] == 0 and len(final) == 2
    # Past the deadline every molecule keeps its baseline list.
    final, report = qp.apply_to_baseline(edits, tmp_path, baseline, test, cfg, out, deadline=0.)
    assert report['budget_stopped'] == 2


@pytest.mark.parametrize('fraction', [1.0, 0.25])
def test_canary_refuses_a_run_where_qwen_did_not_run(tmp_path, monkeypatch, fraction):
    import torch
    from casmi import sprint_baseline as baseline
    work = tmp_path / 'working'; work.mkdir(); inputs = tmp_path / 'input'; inputs.mkdir()
    edits = inputs / 'casmi26-edit-pilot-v1'; edits.mkdir(); qwen = inputs / 'casmi26-qwen-generator-v1'; qwen.mkdir()
    python = json.dumps({'target_python': f'{sys.version_info.major}.{sys.version_info.minor}'})
    (edits / 'offline_target.json').write_text(python); (qwen / qp.OFFLINE).write_text(python)
    (inputs / 'resolved_assets.json').write_text('{}')
    comp = inputs / 'competition'; comp.mkdir(); pd.DataFrame({'molecule_id': ['m']}).to_parquet(comp / 'test.parquet')
    frame = pd.DataFrame([dict(molecule_id='m', smiles=';'.join(base().smiles))])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True); monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(edit_pilot, 'validate_package', lambda _: {}); monkeypatch.setattr(qp, 'validate_package', lambda _: {})

    def run(*args):
        frame.to_csv(work / 'submission.csv', index=False)
        return dict(verdict='READY_FOR_SCORING', hidden_rerun=True)
    monkeypatch.setattr(baseline, 'run', run); monkeypatch.setattr(baseline, 'resolve_competition', lambda _: comp)
    report = dict(molecules=4, generated_molecules=int(4 * fraction), generated_fraction=fraction, molecules_with_proposals=1,
                  molecules_with_insertions=1, changed_leaders=0, fallback_counts={}, errors={})
    monkeypatch.setattr(qp, 'apply_to_baseline', lambda *a: (frame, report))
    out = tmp_path / 'out'; out.mkdir()
    cfg = dict(exp_id='exp_118', predicted_lb=.481, maximum_seconds=100., min_generated_fraction=.5)
    if fraction < .5:
        with pytest.raises(RuntimeError, match='Canary'):
            qp.infer(cfg, SimpleNamespace(WORK=work), out, edits, qwen)
        assert not (work / 'submission.csv').exists() and (out / 'exp118_baseline_submission.csv').exists()
        return
    result = qp.infer(cfg, SimpleNamespace(WORK=work), out, edits, qwen)
    assert result['verdict'] == 'QWEN_CHECK_FULL_INFERENCE' and result['hidden_rerun']
    assert pd.read_csv(work / 'submission.csv').equals(frame)
    assert (out / 'exp118_submission_manifest.json').exists()


def test_finish_writes_prefixed_records(tmp_path):
    out = tmp_path / 'ckpts' / 'exp_118' / 'v1' / 'run'; out.mkdir(parents=True)
    cfg = dict(exp_id='exp_118', runs_on='kaggle', protect_leader=False, predicted_lb=.481)
    qp.finish(out, cfg, dict(verdict='QWEN_CHECK_FULL_INFERENCE', qwen=dict(molecules=4)), {'version': 1})
    assert {p.name for p in out.iterdir()} == {'exp118_metrics.json', 'exp118_code_version.json', 'exp118_results.md'}
    assert 'Author: J' in (out / 'exp118_results.md').read_text()


def test_replay_reproduces_exp105_then_measures_both_leader_rules(tmp_path, capsys):
    from casmi import class3_eval as ev
    judge = tmp_path / 'judge'; judge.mkdir(); qwen = tmp_path / 'qwen'; qwen.mkdir()
    mids = ['cal0', 'cal1', 'rep0', 'rep1']
    baseline = pd.concat([base().assign(molecule_id=m, rank=np.arange(1, 26)) for m in mids], ignore_index=True)
    proposals = pd.concat([props([('CO', 30.)]).assign(molecule_id=m, proposer=qp.PROPOSER, proposer_rank=1,
                                                      proposer_score=1., formula='CH4O') for m in mids], ignore_index=True)
    answers = pd.DataFrame(dict(molecule_id=mids, role=['calibration'] * 2 + ['report'] * 2, cohort='absent',
                                novelty_proxy='C3', smiles='CO', answer_key=smiles_to_inchikey14('CO')))
    hyp = pd.DataFrame(dict(molecule_id=mids, formula='CH4O', log_prior=0.))
    cfg = dict(delta_grid=[0., 1., 2., 4., 8.], lambda_grid=[0., .5, 1.], seed=42, bootstrap_draws=200)
    recorded = ev.evaluate(baseline, proposals, answers, hyp, cfg)
    baseline.to_parquet(judge / 'baseline.parquet'); proposals.to_parquet(qwen / 'proposals.parquet')
    (qwen / 'evaluation.json').write_text(json.dumps({qp.PROPOSER: recorded}, default=float))
    bench = SimpleNamespace(answers=lambda: answers, hypotheses=hyp)
    result = qp.replay(bench, judge, qwen, -10., draws=200)
    assert result['selected']['delta'] == 4.
    arms = result['arms']
    assert arms['exp105_merge']['report']['new']['all']['mrr25'] == 1.
    assert arms['leader_protected']['report']['new']['all']['mrr25'] == .5
    assert arms['leader_free']['report']['new']['all']['mrr25'] == 1.
    assert arms['leader_free']['calibration']['rank1_lost'] == 0
    qp.print_replay(result)
    assert 'leader_free' in capsys.readouterr().out
    # A different qwen run (or judge) cannot pass as exp_105's.
    proposals.assign(judge_score=0.).to_parquet(qwen / 'proposals.parquet')
    with pytest.raises(ValueError, match='replay differs'):
        qp.replay(bench, judge, qwen, -10., draws=200)
