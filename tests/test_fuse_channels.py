"""exp_028 v2: the analog channel's place in the fused list (2026-10-21)."""
import ast
import re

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


def _without_torch(source):
    """Cell 01 minus torch: drop `torch` from imports and every other statement that uses it."""
    tree = ast.parse(source)
    body = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            node.names = [a for a in node.names if a.name.split('.')[0] != 'torch']
            if node.names:
                body.append(node)
        elif 'torch' not in (ast.get_source_segment(source, node) or ''):
            body.append(node)
    tree.body = body
    return compile(tree, '<cell 01>', 'exec')


def test_exp_028_cell_01_runs_and_its_mode_is_one_the_library_implements():
    """v2 shipped `assert analog_mode in ('off','shared','late')` with analog_mode='tail' and died on
    Kaggle in cell 01 (J, 2026-10-21). The precheck only parses cells and no test ran one, so a CONFIG
    that fails its own assert reached a submission. This executes cell 01 of every exp_028 notebook.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    books = sorted((root / 'notebooks').glob('exp_028_*.ipynb'))
    assert books, 'no exp_028 notebook found'
    for path in books:
        cells = [c for c in json.loads(path.read_text(encoding='utf-8'))['cells']
                 if c['cell_type'] == 'code']
        # v1-v3 wrote `CONFIG = dict(`, v4 writes `CONFIG = {`; a guard that only knew the first
        # form stopped seeing the notebook it exists to protect.
        config_cell = next(c for c in cells
                           if re.search(r'^CONFIG\s*=\s*(dict\(|\{)', ''.join(c['source']), re.M))
        ns = {}
        # cell 00 has already put the package on sys.path at runtime; here it is simply importable.
        # Seeding statements that touch torch are skipped: they are not what this guard tests,
        # and the CONFIG assignment and every assert in the cell still run.
        exec(_without_torch(''.join(config_cell['source'])), ns)       # the assert fires in here
        cfg = ns['CONFIG']
        assert cfg['analog_mode'] in rp.ANALOG_MODES, path.name
        if cfg['analog_mode'] == 'tail':
            assert isinstance(cfg['analog_slots'], int) and cfg['analog_slots'] >= 0, path.name
        # and the mode the notebook ships actually reaches a branch of the function that places slots
        out = rp.fuse_channels(['CCO', 'CCN'], 0.9, ['CCC'], ['CCCl'], dict(cfg), n=4)
        assert out and len(out) == len(set(out)), path.name
