"""exp_028 v2: the analog channel's place in the fused list (2026-10-21)."""
import pytest

from casmi import ranker_prod as rp

CFG = dict(fusion_tau=0.7, fusion_lead_a=3, fusion_lead_ranker=3)


def test_fuse_channels_off_or_empty_analog_is_exactly_fuse():
    a = ['CCO', 'CCN', 'CCC', 'CCCl']; r = ['c1ccccc1', 'CC(=O)O', 'CO', 'CCO']; p = ['CCCC', 'CCCO']
    for top in (0.9, 0.1, None):
        assert rp.fuse_channels(a, top, r, p, dict(CFG, analog_mode='off')) == rp.fuse(a, top, r, CFG)
        assert rp.fuse_channels(a, top, r, [], dict(CFG, analog_mode='shared')) == rp.fuse(a, top, r, CFG)


def test_fuse_channels_shared_keeps_the_lead_and_interleaves_three_lists():
    a = ['CCO', 'CCN', 'CCC', 'CCCl']; r = ['c1ccccc1', 'CC(=O)O', 'CO']; p = ['CCCC', 'CCCO', 'CCO']
    cfg = dict(CFG, analog_mode='shared')
    out = rp.fuse_channels(a, 0.9, r, p, cfg)
    lead = CFG['fusion_lead_a']
    assert out[:lead] == a[:lead]                            # Layer A's lead is untouched
    assert out[lead:lead + 2] == ['c1ccccc1', 'CCCC']        # then ranker, analog, Layer A in turn
    assert len(out) == len(set(out)) == 9                    # CCO from the analog list deduped
    assert rp.fuse_channels(a, 0.1, r, p, cfg)[:CFG['fusion_lead_ranker']] == r[:CFG['fusion_lead_ranker']]


def test_fuse_channels_tail_reserves_the_last_slots_for_the_analog_list():
    a = ['CCO', 'CCN', 'CCC', 'CCCl']; r = ['c1ccccc1', 'CC(=O)O', 'CO']; p = ['CCCC', 'CCN']
    cfg = dict(CFG, analog_mode='tail', analog_slots=3)
    base = rp.fuse(a, 0.9, r, CFG)
    out = rp.fuse_channels(a, 0.9, r, p, cfg, n=6)
    assert out[:3] == base[:3] and out[3] == 'CCCC'          # fuse keeps 6-3=3 slots, analog takes the rest
    assert 'CCN' in out[:4] or out[4:] == [s for s in base[3:] if s not in out[:4]][:2]
    assert len(out) == len(set(out)) == 6


def test_fuse_channels_tail_with_zero_slots_is_off():
    a = ['CCO', 'CCN', 'CCC']; r = ['c1ccccc1', 'CC(=O)O']; p = ['CCCC', 'CCCO']
    cfg = dict(CFG, analog_mode='tail', analog_slots=0)
    assert rp.fuse_channels(a, 0.9, r, p, cfg) == rp.fuse(a, 0.9, r, CFG)


def test_fuse_channels_refuses_an_unknown_mode():
    with pytest.raises(ValueError):
        rp.fuse_channels(['CCO'], 0.9, [], ['CCC'], dict(CFG, analog_mode='both'))
