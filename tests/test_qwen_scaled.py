import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import qwen_scaled
from casmi.qwen_generator import Generator, prompt
from casmi.structure_decoder import sample_soft_fingerprint


def test_batch_tokenization_preserves_inputs_and_labels():
    torch = pytest.importorskip('torch')

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def __init__(self):
            self.calls = []

        def __call__(self, texts, add_special_tokens):
            assert not add_special_tokens
            self.calls.append(texts)
            return SimpleNamespace(input_ids=[list(t.encode()) for t in texts])

    gen = Generator.__new__(Generator)
    gen.torch, gen.device, gen.tok = torch, 'cpu', Tokenizer()
    items = [(np.zeros(4), 'CH4', None, 'C'), (np.ones(4), 'C2H6', 'CC', 'CC')]
    fp, ids, masks, labels = gen.batch(items)
    assert len(gen.tok.calls) == 2
    for i, (fingerprint, formula, relative, smiles) in enumerate(items):
        before = list(prompt(formula, relative).encode())
        after = list(f' {smiles}\n'.encode()) + [2]
        count = len(before) + len(after)
        assert np.array_equal(fp[i].numpy(), fingerprint)
        assert ids[i, :count].tolist() == before + after
        assert masks[i].tolist() == [1] * count + [0] * (ids.shape[1] - count)
        assert labels[i].tolist() == [-100] * len(before) + after + [-100] * (ids.shape[1] - count)


def test_soft_fingerprint_matches_original_interpolation():
    profile = np.random.default_rng(9).random((2, 2048, 33), dtype=np.float32)
    bits = np.resize([0, 1], 2048)
    positions = np.arange(len(bits))
    quantiles = profile[bits, positions]
    u = np.random.default_rng(42).random(len(bits)) * 32
    lo = u.astype(int)
    hi = np.minimum(lo + 1, 32)
    expected = (quantiles[positions, lo] * (1 - (u - lo)) + quantiles[positions, hi] * (u - lo)).astype(np.float32)
    np.testing.assert_array_equal(sample_soft_fingerprint(bits, profile, np.random.default_rng(42)), expected)


def test_stage2_restores_rng_and_stops_at_validation_plateau(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    clock = itertools.count()
    monkeypatch.setattr(qwen_scaled, 'time', SimpleNamespace(monotonic=lambda: next(clock)))

    class TinyGenerator:
        device = 'cpu'

        def __init__(self):
            self.torch = torch
            self.base = torch.nn.Linear(1, 1)
            self.prefix = torch.nn.Identity()

        def parameters(self):
            return list(self.base.parameters())

        def batch(self, items):
            return torch.tensor(items, dtype=torch.float32).reshape(-1, 1)

        def loss_from_batch(self, batch):
            return (self.base(batch) - torch.rand_like(batch)).square().mean()

        def loss(self, items):
            return torch.tensor(1.)

        def state(self):
            return {'base': self.base.state_dict()}

        def load(self, state):
            self.base.load_state_dict(state['base'])

    cfg = dict(exp_id='exp_123', seed=42, stage2_steps=20, stage2_lr=.01, weight_decay=.01,
               batch=1, stage2_validate_every=1, stage2_patience=3, stage2_checkpoint_minutes=.001)
    uninterrupted, resumed = tmp_path / 'uninterrupted', tmp_path / 'resumed'
    uninterrupted.mkdir()
    resumed.mkdir()
    torch.manual_seed(8)
    expected_model = TinyGenerator()
    expected = qwen_scaled.fit(expected_model, lambda rng: rng.random(), [0], cfg, uninterrupted, 'stage2')

    def disconnect(rng):
        if next(attempt) == 2:
            raise InterruptedError
        return rng.random()

    attempt = itertools.count()
    torch.manual_seed(8)
    with pytest.raises(InterruptedError):
        qwen_scaled.fit(TinyGenerator(), disconnect, [0], cfg, resumed, 'stage2')
    actual_model = TinyGenerator()
    actual = qwen_scaled.fit(actual_model, lambda rng: rng.random(), [0], cfg, resumed, 'stage2')
    assert actual['sessions'] == 2
    assert actual['best_step'] == expected['best_step'] == 1
    assert actual['step'] == expected['step'] == 4
    assert actual['stop_reason'] == 'validation_plateau'
    assert [row['train_loss'] for row in actual['log']] == [row['train_loss'] for row in expected['log']]
    for expected_param, actual_param in zip(expected_model.parameters(), actual_model.parameters()):
        torch.testing.assert_close(expected_param, actual_param)
    restored = qwen_scaled.fit(TinyGenerator(), None, [], cfg, resumed, 'stage2')
    assert restored == actual


def test_l3_checkpoints_empty_molecules_and_resumes(tmp_path):
    pytest.importorskip('rdkit')
    torch = pytest.importorskip('torch')
    attempts = []

    def sample(fp, formula, relative, n):
        attempts.append(relative)
        if relative == 'b' and attempts == ['a', 'b']:
            raise InterruptedError
        return ['CC' if relative == 'a' else 'C'] * n

    judge = SimpleNamespace(relatives=lambda mid, limit: pd.DataFrame({'smiles': [mid]}), fingerprint=lambda mid: None)
    model = SimpleNamespace(eval=lambda: None)
    gen = SimpleNamespace(base=model, prefix=model, torch=torch, sample=sample)
    bench = SimpleNamespace(formulas=lambda mid: [('CH4', 0.)])
    cfg = dict(seed=42, generation_cache=16, require_formula_match=True, ladder_checkpoint_molecules=1,
               hypotheses=1, min_samples=1, samples=2, sample_batch=2)
    with pytest.raises(InterruptedError):
        qwen_scaled.sample_ladder(gen, bench, judge, ['a', 'b'], [3], cfg, None, tmp_path)
    rows, _ = qwen_scaled.sample_ladder(gen, bench, judge, ['a', 'b'], [3], cfg, None, tmp_path)
    assert attempts == ['a', 'b', 'b']
    assert rows == [dict(molecule_id='b', smiles='C', proposer='qwen_scaled_L3', proposer_rank=1, proposer_score=2.)]
