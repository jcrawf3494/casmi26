"""exp_046 (idea_113): the supervised fingerprint predictor's numpy contract and its gate."""
import numpy as np
import pandas as pd
import pytest

from casmi import fp_predictor as fp


CFG = dict(max_peaks=8, n_freq=4, sqrt_intensity=True, fp_bits=32, fp_radius=2, batch_size=4,
           score_mode='loglik', n_slots=25, seed=42, bootstrap_draws=200, gain_bar=0.05,
           decision_min_queries=30, tier='Better', d_model=16, n_layers=1, n_heads=2,
           dropout=0.0, steps=2, validate_every=2, timing_steps=1, lr=1e-3, weight_decay=0.0,
           grad_clip=1.0, tqdm_miniters=1)


def test_tokenize_puts_the_precursor_first_and_masks_the_padding():
    feats, inten, mask = fp.tokenize([100.0, 150.0], [0.25, 1.0], 300.0, CFG)
    assert feats.shape == (CFG['max_peaks'] + 1, fp.token_dim(CFG) - 1)
    assert inten[0] == 1.0 and mask[0]
    assert mask.sum() == 3                      # precursor + two real peaks
    assert not mask[3:].any()
    assert inten[1] == pytest.approx(0.5)       # sqrt of 0.25
    assert feats[0, -1] == 1.0 and feats[1, -1] == 0.0   # the is_precursor flag


def test_tokenize_encodes_the_neutral_loss_not_only_the_mass():
    """Two spectra with identical peak m/z but different precursors must differ in features."""
    a, _, _ = fp.tokenize([100.0], [1.0], 300.0, CFG)
    b, _, _ = fp.tokenize([100.0], [1.0], 400.0, CFG)
    loss_channels = slice(2 * CFG['n_freq'], 4 * CFG['n_freq'])
    assert not np.allclose(a[1, loss_channels], b[1, loss_channels])


def test_tokenize_survives_a_missing_precursor():
    feats, inten, mask = fp.tokenize([100.0], [1.0], float('nan'), CFG)
    assert not mask[0]                          # the precursor token is masked out, not fabricated
    assert mask[1] and np.isfinite(feats).all()


def test_loglik_prefers_the_candidate_the_probabilities_describe():
    probs = np.array([0.99, 0.99, 0.01, 0.01])
    right = np.array([1.0, 1.0, 0.0, 0.0])
    wrong = np.array([0.0, 0.0, 1.0, 1.0])
    partial = np.array([1.0, 1.0, 1.0, 0.0])
    scores = fp.candidate_scores(probs, np.stack([right, wrong, partial]))
    assert scores[0] > scores[2] > scores[1]


def test_loglik_penalises_a_bit_the_spectrum_says_is_absent():
    """A candidate that is a superset of the predicted bits must score below the exact match."""
    probs = np.array([0.99, 0.99, 0.01, 0.01])
    exact = np.array([1.0, 1.0, 0.0, 0.0])
    superset = np.array([1.0, 1.0, 1.0, 1.0])
    scores = fp.candidate_scores(probs, np.stack([exact, superset]))
    assert scores[0] > scores[1]
    # Cosine cannot make that distinction as sharply: this is why loglik is the default.
    cos = fp.candidate_scores(probs, np.stack([exact, superset]), mode='cosine')
    assert (scores[0] - scores[1]) > 0 and cos[0] > cos[1]


def test_candidate_scores_is_finite_at_saturated_probabilities():
    scores = fp.candidate_scores(np.array([0.0, 1.0]), np.array([[1.0, 0.0]]))
    assert np.isfinite(scores).all()


def test_candidate_scores_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match='loglik'):
        fp.candidate_scores(np.array([0.5]), np.array([[1.0]]), mode='tanimoto')


def _pool(bits=32):
    from casmi import ranker_prod as rp
    frame = pd.DataFrame(dict(canonical_key=['a', 'b', 'c'], mass=[100.0, 100.0005, 500.0],
                              smiles=['C', 'CC', 'CCC']))
    packed = np.zeros((3, bits // 8), dtype=np.uint8)
    packed[0, 0] = 0b11000000      # key 'a' carries bits 0 and 1
    packed[1, 0] = 0b00110000      # key 'b' carries bits 2 and 3
    packed[2, 0] = 0b11000000
    return rp.Pool(frame, packed, bits)


def test_rank_window_orders_the_window_and_reports_its_size():
    pool = _pool()
    probs = np.full(32, 0.01)
    probs[0] = probs[1] = 0.99                  # the spectrum describes key 'a'
    order, size = fp.rank_window(probs, pool, 100.0, dict(candidate_ppm=20), CFG)
    assert size == 2                            # 'a' and 'b' are inside +-20 ppm, 'c' is not
    assert [pool.keys[i] for i in order] == ['a', 'b']


def test_rank_window_is_empty_outside_any_window():
    order, size = fp.rank_window(np.full(32, 0.5), _pool(), 1234.0, dict(candidate_ppm=20), CFG)
    assert size == 0 and len(order) == 0


def test_assert_same_fingerprint_space_catches_a_bit_width_mismatch():
    pool = _pool()
    fp.assert_same_fingerprint_space(pool, dict(fp_bits=32, fp_radius=2), CFG)
    with pytest.raises(ValueError, match='fp_bits'):
        fp.assert_same_fingerprint_space(pool, dict(fp_bits=2048, fp_radius=2), CFG)
    with pytest.raises(ValueError, match='fp_radius'):
        fp.assert_same_fingerprint_space(pool, dict(fp_bits=32, fp_radius=3), CFG)


def _result(rr_reachable, n_unreachable=0):
    rows = [dict(canonical_key=f'k{i}', rr=v, window=10, reachable=True)
            for i, v in enumerate(rr_reachable)]
    rows += [dict(canonical_key=f'u{i}', rr=0.0, window=0, reachable=False)
             for i in range(n_unreachable)]
    return pd.DataFrame(rows)


def test_report_factors_coverage_and_ranking_and_never_blends_them():
    out = fp.report(_result([1.0] * 40, n_unreachable=60), CFG)
    assert out['coverage'] == pytest.approx(0.4)
    assert out['ranking_given_reach'] == pytest.approx(1.0)
    assert out['honest_c2'] == pytest.approx(0.4)


def test_report_is_inconclusive_below_the_query_minimum():
    out = fp.report(_result([1.0] * 5), CFG)
    assert out['verdict'] == 'INCONCLUSIVE'


def test_report_is_inconclusive_on_the_good_tier_however_good_the_number():
    out = fp.report(_result([1.0] * 100), dict(CFG, tier='Good'))
    assert out['verdict'] == 'INCONCLUSIVE'


def test_report_supports_only_when_the_whole_interval_clears_the_bar():
    strong = fp.report(_result([0.9] * 100), CFG)
    assert strong['bar'] == pytest.approx(0.4156 + 0.05)
    assert strong['verdict'] == 'SUPPORTED'
    weak = fp.report(_result([0.42] * 100), CFG)
    assert weak['verdict'] == 'INCONCLUSIVE'


def test_report_rejects_when_the_interval_sits_wholly_below_the_baseline():
    out = fp.report(_result([0.05] * 100), CFG)
    assert out['verdict'] == 'REJECTED'


def test_structure_fingerprints_drops_what_rdkit_cannot_parse():
    frame = pd.DataFrame(dict(canonical_key=['good', 'bad'],
                              normalized_smiles=['CCO', 'not-a-smiles']))
    index = fp.structure_fingerprints(frame, ['good', 'bad'], CFG)
    assert set(index) == {'good'}
    assert index['good'].shape == (CFG['fp_bits'],)


def _frame():
    rng = np.random.default_rng(0)
    rows = []
    for key, smiles in [('a', 'CCO'), ('b', 'CCC')]:
        for _ in range(3):
            rows.append(dict(canonical_key=key, normalized_smiles=smiles,
                             ms2_mzs=np.sort(rng.uniform(50, 200, 5)),
                             ms2_normalized_intensities=rng.uniform(0.1, 1.0, 5),
                             precursor_mz=300.0, adduct='[M+H]+'))
    return pd.DataFrame(rows)


def test_batch_shapes_line_up_with_the_model_input_width():
    frame = _frame()
    index = fp.structure_fingerprints(frame, ['a', 'b'], CFG)
    feats, inten, mask, target = fp.batch(frame, fp.index_groups(frame), ['a', 'b'], index,
                                          CFG, np.random.default_rng(1))
    assert feats.shape == (CFG['batch_size'], CFG['max_peaks'] + 1, fp.token_dim(CFG) - 1)
    assert inten.shape == mask.shape == (CFG['batch_size'], CFG['max_peaks'] + 1)
    assert target.shape == (CFG['batch_size'], CFG['fp_bits'])


def test_model_runs_a_forward_pass_at_the_declared_width():
    torch = pytest.importorskip('torch')
    frame = _frame()
    index = fp.structure_fingerprints(frame, ['a', 'b'], CFG)
    feats, inten, mask, target = fp.batch(frame, fp.index_groups(frame), ['a', 'b'], index,
                                          CFG, np.random.default_rng(1))
    model = fp.build_model(CFG)
    logits = model(torch.from_numpy(feats), torch.from_numpy(inten), torch.from_numpy(mask))
    assert logits.shape == (CFG['batch_size'], CFG['fp_bits'])
    _, bce = fp.torch_modules()
    assert torch.isfinite(bce(logits, torch.from_numpy(target)))


def test_molecule_probs_averages_over_a_molecules_spectra_and_stays_in_range():
    pytest.importorskip('torch')
    frame = _frame()
    model = fp.build_model(CFG).eval()
    rows = [frame.iloc[i] for i in range(3)]
    probs = fp.molecule_probs(model, rows, CFG)
    assert probs.shape == (CFG['fp_bits'],)
    assert (probs >= 0).all() and (probs <= 1).all()
