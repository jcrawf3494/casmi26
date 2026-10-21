"""idea_080: choose the ranker's query spectra by usable adduct, and count what that buys.

The defect being guarded: `rank_molecule_ids` takes the median of the *finite* query masses of
the rows it is given and returns an empty list when there are none, so a molecule whose first
`spectra_eval` spectra all carry an adduct with no shift loses its window — and its 25 slots —
even when a later spectrum could have supplied the mass.
"""
import numpy as np
import pandas as pd
import pytest

from casmi import ranker_prod as rp

CFG = dict(spectra_eval=2, adduct_shifts={'[M+H]+': (1.007276, 1)})


def group(*adducts):
    return pd.DataFrame(dict(adduct=list(adducts),
                             precursor_mz=np.arange(len(adducts), dtype=float) + 300.0))


def test_default_is_the_plain_head_so_every_earlier_bar_still_compares():
    g = group('weird', 'weird', '[M+H]+')
    assert rp.eval_spectra(g, CFG).equals(g.head(2))


def test_adduct_first_reaches_past_the_unusable_head():
    g = group('weird', 'weird', '[M+H]+', '[M+H]+')
    chosen = rp.eval_spectra(g, dict(CFG, adduct_first=True))
    assert list(chosen.adduct) == ['[M+H]+', '[M+H]+']
    assert len(chosen) == 2


def test_adduct_first_is_a_no_op_when_the_head_is_already_usable():
    g = group('[M+H]+', '[M+H]+', 'weird')
    picked = rp.eval_spectra(g, dict(CFG, adduct_first=True))
    assert picked.equals(g.head(2))


def test_falls_back_to_the_head_when_no_spectrum_has_a_shift():
    g = group('weird', 'odd', 'strange')
    picked = rp.eval_spectra(g, dict(CFG, adduct_first=True))
    assert picked.equals(g.head(2))
    assert len(picked) == 2


def test_the_rescued_molecule_only_gets_a_mass_under_adduct_first():
    g = group('weird', 'weird', '[M+H]+')
    plain = rp.eval_spectra(g, CFG)
    picked = rp.eval_spectra(g, dict(CFG, adduct_first=True))
    finite = lambda f: [np.isfinite(rp.query_mass(r, CFG)) for _, r in f.iterrows()]
    assert not any(finite(plain))        # today: no window at all, 0 of 25 slots usable
    assert all(finite(picked))


def test_query_mass_reach_counts_the_loss_and_what_the_switch_buys():
    groups = {
        'rescued': group('weird', 'weird', '[M+H]+'),      # lost today, reached by the switch
        'hopeless': group('weird', 'odd'),                 # lost either way
        'fine': group('[M+H]+', 'weird'),                  # never lost
    }
    out = rp.query_mass_reach(groups, groups, CFG)
    assert out == dict(molecules=3, head_none=2, adduct_first_none=1, rescued=1)


def test_query_mass_reach_accepts_an_exhaustible_keys_iterable():
    groups = {'fine': group('[M+H]+')}
    assert rp.query_mass_reach(groups, iter(['fine']), CFG)['molecules'] == 1
