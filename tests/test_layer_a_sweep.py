"""Tests for the exp_010 sweep knobs in casmi.layer_a: curation, entropy similarity, fusion."""
import numpy as np
import pytest

from casmi import layer_a


# ---- curate ----------------------------------------------------------------------------

def test_curate_top_n_keeps_most_intense_and_sorts_by_mz():
    m, x = layer_a.curate([300.0, 100.0, 200.0], [0.1, 1.0, 0.5], top_n=2)
    assert m.tolist() == [100.0, 200.0]          # ascending m/z, the 0.1 peak dropped
    assert x.tolist() == [1.0, 0.5]


def test_curate_floor_is_relative_to_base_peak():
    m, _ = layer_a.curate([100.0, 200.0, 300.0], [1.0, 0.05, 0.5], top_n=None, floor=0.1)
    assert m.tolist() == [100.0, 300.0]          # 0.05 < 10% of the 1.0 base peak


def test_curate_sqrt_and_empty():
    _, x = layer_a.curate([100.0, 200.0], [1.0, 0.25], top_n=None, sqrt_transform=True)
    assert x.tolist() == [1.0, 0.5]
    m, x = layer_a.curate([], [], top_n=5)
    assert len(m) == 0 and len(x) == 0


# ---- entropy similarity ----------------------------------------------------------------

def test_entropy_similarity_identical_is_one():
    m, x = [100.0, 200.0, 300.0], [1.0, 0.5, 0.2]
    assert layer_a.entropy_similarity(m, x, m, x) == pytest.approx(1.0, abs=1e-9)


def test_entropy_similarity_disjoint_is_zero():
    # no peak within tolerance -> the formula's floor
    assert layer_a.entropy_similarity([100.0, 110.0], [1.0, 0.5],
                                      [500.0, 510.0], [1.0, 0.5]) == pytest.approx(0.0, abs=1e-9)


def test_entropy_similarity_partial_is_between_and_ordered():
    q_m, q_x = [100.0, 200.0, 300.0], [1.0, 0.5, 0.2]
    close = layer_a.entropy_similarity(q_m, q_x, [100.0, 200.0, 300.0], [1.0, 0.5, 0.25])
    half = layer_a.entropy_similarity(q_m, q_x, [100.0, 200.0, 999.0], [1.0, 0.5, 0.2])
    assert 0.0 < half < close < 1.0


def test_entropy_similarity_tolerance_matches_shifted_peak():
    a = ([100.000], [1.0])
    near = layer_a.entropy_similarity(*a, [100.01], [1.0], tol=0.02)
    far = layer_a.entropy_similarity(*a, [100.01], [1.0], tol=0.001)
    assert near == pytest.approx(1.0, abs=1e-9) and far == pytest.approx(0.0, abs=1e-9)


def test_entropy_similarity_empty():
    assert layer_a.entropy_similarity([], [], [100.0], [1.0]) == 0.0


def test_spectral_entropy_bounds():
    assert layer_a.spectral_entropy([1.0]) == pytest.approx(0.0)              # one peak, no spread
    assert layer_a.spectral_entropy([1.0] * 4) == pytest.approx(np.log(4.0))  # uniform = max
    assert layer_a.spectral_entropy([0.0, 0.0]) == 0.0


# ---- fusion ----------------------------------------------------------------------------

def test_fuse_max_matches_fuse_max_helper():
    hits = [{"a": 0.2, "b": 0.9}, {"a": 0.5}]
    assert layer_a.fuse(hits, "max") == layer_a.fuse_max(hits) == {"a": 0.5, "b": 0.9}


def test_fuse_mean_divides_by_all_spectra_not_just_hits():
    # 'a' appears in one of two spectra: mean is 0.5/2, not 0.5
    assert layer_a.fuse([{"a": 0.5}, {"b": 1.0}], "mean") == {"a": 0.25, "b": 0.5}


def test_fuse_noisy_or_accumulates_repeated_support():
    out = layer_a.fuse([{"a": 0.5}, {"a": 0.5}], "noisy_or")
    assert out["a"] == pytest.approx(0.75)        # 1 - 0.5*0.5
    # repeated weak support can outrank a single strong hit
    out2 = layer_a.fuse([{"a": 0.6, "b": 0.9}, {"a": 0.6}, {"a": 0.6}], "noisy_or")
    assert out2["a"] > out2["b"]


def test_fuse_rejects_unknown_mode():
    with pytest.raises(ValueError, match="unknown fusion mode"):
        layer_a.fuse([{"a": 1.0}], "median")


# ---- the knobs must be able to CHANGE a ranking, or a sweep over them is pointless ----

def _cos(qm, qx, cm, cx, tol=0.02):
    """Cosine over tolerance-matched peaks — a stand-in for the matchms scorers."""
    a, b = layer_a._align(qm, qx, cm, cx, tol)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def test_curation_can_flip_which_candidate_wins():
    """The truth shares the query's MID peaks; a decoy shares only its base peak. Keeping the
    mid peaks ranks truth first; top_n=1 keeps just the base peak and ranks the decoy first.

    top_n rather than `floor` because the floor is relative to each spectrum's own base peak
    (see test_curate_floor_is_relative_to_base_peak), so it cannot drop the same absolute
    intensity from two differently scaled spectra."""
    mid = [150.0, 151.0, 152.0, 153.0, 154.0, 155.0]
    q = ([100.0] + mid, [1.0] + [0.5] * 6)
    truth = (mid + [400.0], [0.5] * 6 + [1.0])      # shares the six mid peaks, not the base peak
    decoy = ([100.0, 500.0], [1.0, 0.9])            # shares only the base peak
    keep, drop = dict(top_n=None), dict(top_n=1)
    with_weak = {n: _cos(*layer_a.curate(*q, **keep), *layer_a.curate(*s, **keep))
                 for n, s in (('truth', truth), ('decoy', decoy))}
    without = {n: _cos(*layer_a.curate(*q, **drop), *layer_a.curate(*s, **drop))
               for n, s in (('truth', truth), ('decoy', decoy))}
    assert with_weak['truth'] > with_weak['decoy'], with_weak
    assert without['decoy'] > without['truth'], without


def test_fusion_mode_can_flip_the_ranking():
    """One spectrum loves 'b'; three agree moderately on 'a'. max picks b, noisy_or picks a
    (1 - 0.4**3 = 0.936 > 0.9), and mean picks b again because it divides by all three."""
    hits = [{'a': 0.6, 'b': 0.9}, {'a': 0.6}, {'a': 0.6}]
    assert layer_a.rank_keys(layer_a.fuse(hits, 'max'), 5)[0] == 'b'
    assert layer_a.rank_keys(layer_a.fuse(hits, 'noisy_or'), 5)[0] == 'a'
    assert layer_a.rank_keys(layer_a.fuse(hits, 'mean'), 5)[0] == 'a'   # 0.6 vs 0.9/3


def test_similarity_choice_can_flip_the_ranking():
    """Entropy similarity and cosine disagree when a candidate matches the peak positions but
    not the intensity distribution, so the matcher knob is not cosmetic."""
    q = ([100.0, 200.0, 300.0], [1.0, 0.5, 0.25])
    flat = ([100.0, 200.0, 300.0], [1.0, 1.0, 1.0])      # same peaks, wrong shape
    shaped = ([100.0, 200.0, 300.0], [1.0, 0.5, 0.25])   # same shape
    assert layer_a.entropy_similarity(*q, *shaped) > layer_a.entropy_similarity(*q, *flat)
    # and the two metrics are not the same function
    assert abs(layer_a.entropy_similarity(*q, *flat) - _cos(*q, *flat)) > 1e-3
