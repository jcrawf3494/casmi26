"""Tests for casmi.ladder — the shared-slate ladder behind exp_016 (idea_051).

The one property that matters: a slate never contains a duplicate and never silently pads.
exp_015's "63 decoys" were ~3 repeats (idea_050); a ladder built on padding measures nothing,
so the no-padding guarantee is tested harder than anything else here.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import ladder


def _pool():
    # six structures: three C2H6O isomers at ~10 Da, one C3H8O at 20, one C9H9NO4 at 30,
    # one formula-less row at 40 (the competition data does have missing formulas)
    return pd.DataFrame({
        'molecular_formula': ['C2H6O', 'C2H6O', 'C3H8O', 'C9H9NO4', None, 'C2H6O'],
        'mass': [10.0, 10.0001, 20.0, 30.0, 40.0, 10.0002],
    })


def _sorted(pool):
    mass = pool['mass'].to_numpy()
    order = np.argsort(mass, kind='stable')
    return mass[order], order


def test_formula_index_groups_isomers_and_drops_missing():
    idx = ladder.formula_index(_pool())
    assert idx['C2H6O'].tolist() == [0, 1, 5]
    assert idx['C3H8O'].tolist() == [2]
    assert None not in idx and '' not in idx       # the formula-less row joins no class


def test_slate_always_holds_the_answer_first_and_no_duplicates():
    pool = _pool(); sm, order = _sorted(pool)
    for k in (1, 2, 4, 6, 99):
        s = ladder.densify(2, [2], k, mode='mass', center=20.0, sorted_mass=sm, order=order)
        assert s[0] == 2, k                                  # the answer is in every slate
        assert len(set(s.tolist())) == len(s), k             # never a repeat
        assert len(s) <= min(k, len(pool)), k


def test_slate_never_pads_beyond_what_the_pool_can_supply():
    """The whole point: ask for 1024 from a 6-row pool and get 6, not 1024 with repeats."""
    pool = _pool(); sm, order = _sorted(pool)
    s = ladder.densify(2, [2], 1024, mode='mass', center=20.0, sorted_mass=sm, order=order)
    assert len(s) == len(pool)
    assert sorted(s.tolist()) == list(range(len(pool)))


def test_window_comes_first_and_is_truncated_not_dropped():
    """A K smaller than the natural window keeps the answer and trims the rest."""
    pool = _pool(); sm, order = _sorted(pool)
    s = ladder.densify(0, [0, 1, 5], 2, mode='mass', center=10.0, sorted_mass=sm, order=order)
    assert s[0] == 0 and len(s) == 2
    assert s[1] in (1, 5)


def test_formula_mode_only_offers_true_isomers():
    pool = _pool(); fi = ladder.formula_index(pool)
    s = ladder.densify(0, [0], 64, mode='formula', formula_ids=fi['C2H6O'])
    assert sorted(s.tolist()) == [0, 1, 5]                   # cannot invent isomers
    s1 = ladder.densify(2, [2], 64, mode='formula', formula_ids=fi['C3H8O'])
    assert s1.tolist() == [2]                                # a formula with no other isomer


def test_formula_mode_subsamples_deterministically_with_a_seed():
    pool = _pool(); fi = ladder.formula_index(pool)
    a = ladder.densify(0, [0], 2, mode='formula', formula_ids=fi['C2H6O'],
                       rng=np.random.default_rng(42))
    b = ladder.densify(0, [0], 2, mode='formula', formula_ids=fi['C2H6O'],
                       rng=np.random.default_rng(42))
    assert a.tolist() == b.tolist() and len(a) == 2 and a[0] == 0


def test_mass_mode_fills_with_the_nearest_masses_available():
    pool = _pool(); sm, order = _sorted(pool)
    # query at 10.0: the three C2H6O rows are nearest, the 20 Da row comes only after them
    s = ladder.densify(0, [0], 4, mode='mass', center=10.0, sorted_mass=sm, order=order)
    assert set(s[:3].tolist()) == {0, 1, 5}
    assert s[3] == 2


def test_bad_mode_and_missing_arguments_raise():
    pool = _pool(); sm, order = _sorted(pool)
    with pytest.raises(ValueError, match='mode'):
        ladder.densify(0, [0], 4, mode='tanimoto')
    with pytest.raises(ValueError, match='formula_ids'):
        ladder.densify(0, [0], 4, mode='formula')
    with pytest.raises(ValueError, match='center'):
        ladder.densify(0, [0], 4, mode='mass')


def test_ladder_plan_is_sorted_and_complete():
    plan = ladder.ladder_plan([256, 4, 64], ['mass', 'formula'], ['analog', 'ranker', 'blind'])
    assert len(plan) == 3 * 2 * 3
    assert [p['k'] for p in plan[:3]] == [4, 4, 4]           # K ascending inside a mode
    assert plan[0]['mode'] == 'mass' and plan[-1]['mode'] == 'formula'


def test_formula_mode_accepts_an_empty_isomer_set():
    """A formula the pool knows no isomers for is a pool property, not a caller error.

    exp_016 v1 crashed here: the notebook passed None for such a query and densify (rightly)
    rejects None as a forgotten argument. An EXPLICIT empty array must instead mean "no fill
    available", leaving the slate at its window size so the real number is what gets reported.
    """
    window = np.array([5, 7, 9], dtype=np.int64)
    slate = ladder.densify(5, window, 64, mode='formula',
                           formula_ids=np.empty(0, dtype=np.int64),
                           rng=np.random.default_rng(0))
    assert slate.tolist() == [5, 7, 9]          # window only, never padded to 64
    bare = ladder.densify(5, np.array([], dtype=np.int64), 64, mode='formula',
                          formula_ids=np.empty(0, dtype=np.int64))
    assert bare.tolist() == [5]                 # the answer alone, honestly reported as size 1
