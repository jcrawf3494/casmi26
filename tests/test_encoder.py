"""Tests for casmi.encoder — the idea_015 contrastive spectrum-structure towers.

The numpy half (tokenizing, fingerprints, pair sampling, metrics) is tested unconditionally; the
torch towers are tested only where torch is installed, because `casmi.encoder` is deliberately
importable without it.
"""
import numpy as np
import pytest

from casmi import encoder as E


# ---- peak tokenizing --------------------------------------------------------------------------

def test_peak_tokens_pads_masks_and_sorts_by_mz():
    m, x, mask = E.peak_tokens([300.0, 100.0], [0.25, 1.0], max_peaks=4, sqrt_intensity=False)
    assert m.tolist() == [100.0, 300.0, 0.0, 0.0]          # ascending m/z, then padding
    assert x.tolist() == [1.0, 0.25, 0.0, 0.0]
    assert mask.tolist() == [True, True, False, False]
    assert m.dtype == np.float32 and mask.dtype == bool


def test_peak_tokens_keeps_the_most_intense_then_re_sorts():
    m, x, mask = E.peak_tokens([100.0, 200.0, 300.0], [0.1, 1.0, 0.5],
                               max_peaks=2, sqrt_intensity=False)
    assert m.tolist() == [200.0, 300.0]                    # the 0.1 peak is dropped, not the last one
    assert x.tolist() == [1.0, 0.5]
    assert mask.all()


def test_peak_tokens_sqrt_compresses_intensity():
    _, x, _ = E.peak_tokens([100.0, 200.0], [1.0, 0.25], max_peaks=2, sqrt_intensity=True)
    assert x.tolist() == [1.0, 0.5]


def test_peak_tokens_empty_spectrum_is_all_mask_false():
    m, x, mask = E.peak_tokens([], [], max_peaks=3)
    assert not mask.any() and m.tolist() == [0.0] * 3 and x.tolist() == [0.0] * 3


def test_peak_tokens_negative_intensity_does_not_nan_under_sqrt():
    _, x, _ = E.peak_tokens([100.0], [-0.5], max_peaks=1, sqrt_intensity=True)
    assert np.isfinite(x).all() and x[0] == 0.0


# ---- m/z features -----------------------------------------------------------------------------

def test_mz_features_shape_and_range():
    f = E.mz_features(np.array([100.0, 200.0]), n_freq=8)
    assert f.shape == (2, 16) and f.dtype == np.float32
    assert np.abs(f).max() <= 1.0 + 1e-6


def test_mz_features_resolve_a_small_mass_difference():
    """Two m/z values 0.01 Da apart must land in different places, or formulas are inseparable."""
    a, b = E.mz_features(np.array([200.000])), E.mz_features(np.array([200.010]))
    assert np.abs(a - b).max() > 0.1
    same = E.mz_features(np.array([200.0]))
    assert np.allclose(a, same)                            # and the encoding is deterministic


# ---- fingerprints -----------------------------------------------------------------------------

def test_morgan_fp_is_binary_and_distinguishes_molecules():
    a = E.morgan_fp("CCO", n_bits=256)
    b = E.morgan_fp("c1ccccc1O", n_bits=256)
    assert a.shape == (256,) and set(np.unique(a)) <= {0.0, 1.0}
    assert not np.array_equal(a, b)
    assert np.array_equal(a, E.morgan_fp("CCO", n_bits=256))   # deterministic


def test_morgan_fp_returns_none_for_unparseable_smiles():
    assert E.morgan_fp("not a molecule", n_bits=64) is None


def test_fingerprint_matrix_drops_unparseable_keys():
    keys, mat = E.fingerprint_matrix({"K1": "CCO", "K2": "@@@bad@@@", "K3": "CCN"}, n_bits=64)
    assert keys == ["K1", "K3"] and mat.shape == (2, 64)
    keys, mat = E.fingerprint_matrix({"K1": "@@@bad@@@"}, n_bits=64)
    assert keys == [] and mat.shape == (0, 64)


# ---- positive-pair sampling -------------------------------------------------------------------

def test_cross_instrument_pairs_only_crosses_the_side_split():
    keys = np.array(["K1", "K1", "K1", "K2", "K2", "K3"])
    side = np.array([True, True, False, False, False, True])   # K2 one side only, K3 single row
    pairs = E.cross_instrument_pairs(keys, side, rng=np.random.default_rng(0), per_key=5)
    assert len(pairs) > 0
    for a, b in pairs:
        assert keys[a] == keys[b] == "K1"                      # only K1 has both sides
        assert side[a] and not side[b]                          # (tims row, other row), in that order


def test_cross_instrument_pairs_caps_at_the_available_pair_count():
    keys = np.array(["K1", "K1"])
    side = np.array([True, False])
    pairs = E.cross_instrument_pairs(keys, side, rng=np.random.default_rng(0), per_key=10)
    assert len(pairs) == 1                                     # 1 tims x 1 other = 1 pair, not 10


def test_cross_instrument_pairs_empty_when_nothing_crosses():
    keys = np.array(["K1", "K1"])
    pairs = E.cross_instrument_pairs(keys, np.array([True, True]),
                                     rng=np.random.default_rng(0), per_key=3)
    assert pairs.shape == (0, 2)                               # shape stays usable for indexing


def test_split_keys_by_fold_holds_out_exactly_one_fold():
    tr, va = E.split_keys_by_fold(np.array(["a", "b", "c"]), np.array([0, 1, 1]), holdout_fold=1)
    assert tr.tolist() == [True, False, False] and va.tolist() == [False, True, True]
    assert (tr & va).sum() == 0 and (tr | va).all()            # a partition, no row in both


# ---- retrieval metrics ------------------------------------------------------------------------

def test_retrieval_at_k_counts_a_hit_anywhere_in_the_top_k():
    sim = np.array([[0.1, 0.9, 0.5],        # truth 1 -> rank 1
                    [0.9, 0.5, 0.1]])       # truth 2 -> rank 3
    assert E.retrieval_at_k(sim, np.array([1, 2]), k=3) == 1.0
    assert E.retrieval_at_k(sim, np.array([1, 2]), k=1) == 0.5
    assert E.retrieval_at_k(np.zeros((0, 0)), np.array([]), k=5) == 0.0


def test_mrr_from_similarity_matches_hand_computed_ranks():
    sim = np.array([[0.1, 0.9, 0.5],        # truth 1 -> rank 1 -> 1.0
                    [0.9, 0.5, 0.1]])       # truth 2 -> rank 3 -> 1/3
    assert E.mrr_from_similarity(sim, np.array([1, 2])) == pytest.approx((1.0 + 1 / 3) / 2)
    assert E.mrr_from_similarity(sim, np.array([1, 2]), k=1) == pytest.approx(0.5)  # miss scores 0
    assert E.mrr_from_similarity(np.zeros((0, 0)), np.array([])) == 0.0


def test_mrr_is_never_above_retrieval():
    rng = np.random.default_rng(3)
    sim = rng.normal(size=(20, 40))
    truth = rng.integers(0, 40, 20)
    assert E.mrr_from_similarity(sim, truth, 25) <= E.retrieval_at_k(sim, truth, 25) + 1e-9


# ---- in-batch duplicate mask ------------------------------------------------------------------

def test_duplicate_mask_marks_same_key_off_diagonal_only():
    m = E.duplicate_mask(["K1", "K2", "K1"])
    assert m[0, 2] and m[2, 0]              # the two K1 rows are positives, not negatives
    assert not m[0, 0] and not m[1, 1]      # the diagonal IS the intended positive
    assert not m[0, 1]


# ---- the torch towers -------------------------------------------------------------------------

def test_towers_embed_to_a_unit_sphere_and_the_loss_decreases():
    torch = pytest.importorskip("torch")
    Spec, Struct, info_nce = E.torch_modules()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    spec = Spec(d_model=32, n_freq=8, n_layers=1, n_heads=2, d_out=16, dropout=0.0)
    struct = Struct(n_bits=64, d_hidden=32, d_out=16, dropout=0.0)

    mz = np.stack([E.peak_tokens(rng.uniform(50, 400, 5), rng.uniform(0.1, 1, 5), max_peaks=8)
                   for _ in range(4)])
    feats = torch.tensor(E.mz_features(mz[:, 0, :].astype("float32"), n_freq=8))
    ints = torch.tensor(mz[:, 1, :].astype("float32"))
    mask = torch.tensor(mz[:, 2, :].astype(bool))
    fp = torch.tensor(rng.integers(0, 2, (4, 64)).astype("float32"))

    z_s, z_m = spec(feats, ints, mask), struct(fp)
    assert z_s.shape == (4, 16) and z_m.shape == (4, 16)
    assert torch.allclose(z_s.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(z_m.norm(dim=-1), torch.ones(4), atol=1e-5)

    opt = torch.optim.Adam(list(spec.parameters()) + list(struct.parameters()), lr=1e-2)
    first = last = None
    for step in range(30):
        loss = info_nce(spec(feats, ints, mask), struct(fp))
        opt.zero_grad(); loss.backward(); opt.step()
        first = loss.item() if step == 0 else first
        last = loss.item()
    assert last < first, f'InfoNCE did not decrease: {first:.4f} -> {last:.4f}'


def test_masked_mean_ignores_padding():
    """A padded spectrum must embed identically to the same spectrum with no padding, or the
    tower learns to read the pad slots."""
    torch = pytest.importorskip("torch")
    Spec, _, _ = E.torch_modules()
    torch.manual_seed(0)
    spec = Spec(d_model=32, n_freq=8, n_layers=1, n_heads=2, d_out=16, dropout=0.0).eval()
    mzs, ints = [100.0, 200.0, 300.0], [1.0, 0.5, 0.25]
    short = E.peak_tokens(mzs, ints, max_peaks=3, sqrt_intensity=False)
    long = E.peak_tokens(mzs, ints, max_peaks=16, sqrt_intensity=False)
    outs = []
    for m, x, k in (short, long):
        with torch.no_grad():
            outs.append(spec(torch.tensor(E.mz_features(m, n_freq=8))[None],
                             torch.tensor(x)[None], torch.tensor(k)[None]))
    assert torch.allclose(outs[0], outs[1], atol=1e-5)


def test_info_nce_duplicate_mask_removes_same_key_negatives():
    torch = pytest.importorskip("torch")
    _, _, info_nce = E.torch_modules()
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    dup = torch.tensor(E.duplicate_mask(["K1", "K2", "K1"]))
    assert info_nce(z, z.clone(), duplicate_mask=dup).item() < info_nce(z, z.clone()).item()
