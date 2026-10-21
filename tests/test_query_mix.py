"""idea_082: the honest-CV query mix must be steerable toward the test's chemistry (2026-10-21)."""
import numpy as np
import pandas as pd
import pytest

from casmi import pool_cv as pc, ranker_prod as rp

NOVELTY = {f'K{i}': ('C1', 'C2', 'C3')[i % 3] for i in range(60)}
GROUPS = {k: None for k in NOVELTY}
# K0..K5 are the rare headline library; the rest are the two that dominate train.
LIBS = {k: (['np-examples'] if i < 6 else ['gnps'] if i % 2 else ['pluskal'])
        for i, k in enumerate(sorted(NOVELTY))}


def test_default_path_is_unchanged_so_existing_splits_still_reproduce():
    """No library_floor in CONFIG => identical keys AND identical rng consumption as before."""
    cfg = dict(select_per_class=5)
    a = rp.selection_queries(GROUPS, NOVELTY, cfg, np.random.default_rng(42))
    b = rp.selection_queries(GROUPS, NOVELTY, cfg, np.random.default_rng(42), libraries=LIBS)
    assert a == b, 'passing libraries alone must not change the split'
    r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
    rp.selection_queries(GROUPS, NOVELTY, cfg, r1)
    rp.selection_queries(GROUPS, NOVELTY, cfg, r2, libraries=LIBS)
    assert r1.integers(0, 10**9) == r2.integers(0, 10**9), 'rng must be advanced identically'


def test_floor_pulls_in_the_headline_library_the_default_mix_starves():
    cfg = dict(select_per_class=5, library_floor=2, headline_libraries=['np-examples'])
    chosen = rp.selection_queries(GROUPS, NOVELTY, cfg, np.random.default_rng(42), libraries=LIBS)
    plain_q = rp.selection_queries(GROUPS, NOVELTY, dict(select_per_class=5),
                                   np.random.default_rng(42))
    mix, plain = rp.library_mix(chosen, LIBS), rp.library_mix(plain_q, LIBS)
    assert mix['np-examples'] > plain.get('np-examples', 0)
    assert len(chosen) == len(plain_q)                    # the budget is unchanged, only its mix


def test_floor_is_capped_by_what_the_library_actually_has():
    """Asking for more than exists must not inflate the class budget or repeat a molecule."""
    cfg = dict(select_per_class=5, library_floor=99, headline_libraries=['np-examples'])
    chosen = rp.selection_queries(GROUPS, NOVELTY, cfg, np.random.default_rng(0), libraries=LIBS)
    keys = [k for k, _ in chosen]
    assert len(keys) == len(set(keys)), 'a molecule was selected twice'
    for cls in ('C1', 'C2', 'C3'):
        assert sum(1 for _, c in chosen if c == cls) <= cfg['select_per_class']


def test_unknown_headline_library_is_a_no_op_not_a_crash():
    cfg = dict(select_per_class=5, library_floor=2, headline_libraries=['does-not-exist'])
    chosen = rp.selection_queries(GROUPS, NOVELTY, cfg, np.random.default_rng(1), libraries=LIBS)
    assert len(chosen) == 15


def test_library_mrr_reports_each_library_and_flags_the_thin_ones():
    frame = pd.DataFrame({'rr': [1.0, 0.5, 0.0, 0.25, 1.0],
                          'libraries': ['gnps', 'gnps', 'gnps', 'np-examples', 'np-examples;gnps']})
    out = pc.library_mrr(frame, min_n=3, draws=100)
    by = {r['library']: r for r in out['by_library']}
    assert by['gnps']['n'] == 4 and by['np-examples']['n'] == 2
    assert by['np-examples']['small'] is True and by['gnps']['small'] is False
    assert by['gnps']['mrr'] == pytest.approx((1.0 + 0.5 + 0.0 + 1.0) / 4)


def test_library_mrr_weighting_renormalises_and_names_what_it_dropped():
    frame = pd.DataFrame({'rr': [1.0, 0.0, 0.5], 'libraries': ['gnps', 'gnps', 'np-examples']})
    out = pc.library_mrr(frame, weights={'np-examples': 3, 'gnps': 1, 'absent': 5}, draws=100)
    w = out['weighted']
    assert w['dropped'] == ['absent']
    assert w['libraries']['np-examples'] == pytest.approx(0.75)
    assert w['mrr'] == pytest.approx(0.75 * 0.5 + 0.25 * 0.5)   # np 0.5, gnps mean 0.5
    assert w['any_small'] is True
