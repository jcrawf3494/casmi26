"""exp_060 (`casmi.dreams_channel`): the SSL-only checkpoint guard, the adaptive embedder, features."""
import math
import pathlib
import types

import numpy as np
import pandas as pd
import pytest

from casmi import dreams_channel as dc


def test_only_the_ssl_checkpoint_is_allowed(tmp_path):
    assert dc.assert_allowed_checkpoint(tmp_path / 'ssl_model.ckpt').name == 'ssl_model.ckpt'
    for bad in ('embedding_model.ckpt', 'other.ckpt'):
        with pytest.raises(ValueError):
            dc.assert_allowed_checkpoint(tmp_path / bad)
    with pytest.raises(ValueError):
        dc.fetch_checkpoint('http://x', tmp_path / 'embedding_model.ckpt')


def test_existing_checkpoint_is_not_downloaded_again(tmp_path):
    p = tmp_path / 'ssl_model.ckpt'
    p.write_bytes(b'x' * 2000)
    assert dc.fetch_checkpoint('http://unreachable.invalid', p, min_bytes=1000)[2] is False


def test_install_adds_missing_modules_one_at_a_time_and_never_touches_torch():
    calls, have = [], {'dreams'}

    def pip(*args):
        calls.append(args)
        have.update({'lightning', 'pyteomics'} & {a.replace('-', '_') for a in args} | (
            {'lightning'} if 'lightning' in args else set()) | ({'pyteomics'} if 'pyteomics' in args else set()))

    def importer(name):
        for need in ('lightning', 'pyteomics'):
            if name == 'dreams.api' and need not in have:
                raise ModuleNotFoundError(f'No module named {need!r}', name=need)
        return types.ModuleType(name)

    assert dc.install('git+https://example/DreaMS.git', pip=pip, importer=importer) == ['lightning', 'pyteomics']
    assert calls[0] == ('--no-deps', 'git+https://example/DreaMS.git')

    def importer_torch(name):
        raise ModuleNotFoundError("No module named 'torch'", name='torch')
    with pytest.raises(ModuleNotFoundError):
        dc.install('x', pip=lambda *a: None, importer=importer_torch)


def test_write_mgf_one_block_per_spectrum_and_never_empty(tmp_path):
    p = dc.write_mgf([([100.0, 50.0], [0.5, 1.0], 200.0), ([], [], 150.0)], tmp_path / 'a.mgf')
    text = p.read_text()
    assert text.count('BEGIN IONS') == 2 and text.count('END IONS') == 2
    assert '50.000000 1' in text.split('END IONS')[0]          # sorted by m/z
    assert '150.000000 1' in text.split('END IONS')[1]         # empty spectrum gets a stand-in peak


def _fake_api(shape_fn, params=('model_ckpt', 'spectra', 'batch_size', 'layers_idx', 'precursor_only')):
    seen = []
    ns = {}
    src = f"def compute_dreams_predictions({', '.join(p if i < 2 else p + '=None' for i, p in enumerate(params))}):\n" \
          "    seen.append(dict(locals()))\n    return shape_fn(spectra, locals())\n"
    exec(src, {'seen': seen, 'shape_fn': shape_fn}, ns)
    return types.SimpleNamespace(compute_dreams_predictions=ns['compute_dreams_predictions']), seen


def _n(mgf):
    return pathlib.Path(mgf).read_text().count('BEGIN IONS')


def test_embedder_uses_the_last_layer_variant_and_remembers_it(tmp_path):
    api, seen = _fake_api(lambda mgf, kw: np.ones((1, _n(mgf), 16)) if kw.get('layers_idx') else np.ones((_n(mgf), 3)))
    embed = dc.make_embedder(tmp_path / 'ssl_model.ckpt', tmp_path / 'w', api=api)
    out = embed([([100.0], [1.0], 200.0)] * 3)
    assert out.shape == (3, 16) and embed.state['chosen']['layers_idx'] == [-1]
    embed([([100.0], [1.0], 200.0)] * 2)
    assert len(seen) == 2                                      # the chosen variant only, no retries
    assert not list((tmp_path / 'w').glob('*.mgf'))            # temp files cleaned up


def test_embedder_falls_back_and_reports_everything_it_tried(tmp_path):
    api, _ = _fake_api(lambda mgf, kw: (_ for _ in ()).throw(KeyError('nope')) if kw.get('layers_idx')
                       else np.ones((_n(mgf), 32)))
    embed = dc.make_embedder(tmp_path / 'ssl_model.ckpt', tmp_path / 'w', api=api)
    assert embed([([1.0], [1.0], 2.0)]).shape == (1, 32)
    assert any('KeyError' in e for e in embed.state['errors'])
    api, _ = _fake_api(lambda mgf, kw: np.ones((2, 2)))
    with pytest.raises(RuntimeError, match='no DreaMS call worked'):
        dc.make_embedder(tmp_path / 'ssl_model.ckpt', tmp_path / 'w', api=api)([([1.0], [1.0], 2.0)])


def test_embed_all_normalises_in_chunks():
    embed = lambda block: np.arange(len(block) * 4, dtype=float).reshape(len(block), 4) + 1
    out = dc.embed_all(embed, list(range(10)), chunk=3)
    assert out.shape == (10, 4) and np.allclose(np.linalg.norm(out.astype(float), axis=1), 1, atol=1e-3)


def test_pick_library_rows_spreads_over_libraries():
    lib = pd.DataFrame(dict(canonical_key=['A'] * 5 + ['B'], ingest_lib=['x', 'x', 'x', 'y', 'z', 'x'],
                            num_peaks=[50, 40, 30, 5, 1, 9]))
    out = dc.pick_library_rows(lib, ['A', 'B'], per_key=3)
    assert sorted(out[out.canonical_key == 'A'].ingest_lib) == ['x', 'y', 'z']
    assert len(out[out.canonical_key == 'B']) == 1


def test_group_features_hold_out_own_library_and_the_answer():
    lib_vecs = np.eye(3, dtype=np.float32)
    lib_libs = np.array(['x', 'y', 'y'])
    lib_index = {'ANS': np.array([0, 1]), 'OTHER': np.array([2])}
    q = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)          # identical to ANS's spectrum in lib x
    f = dc.group_features('ANS', 'in_library', ['ANS', 'OTHER', 'NOLIB'], q, ['x'], lib_index, lib_vecs, lib_libs)
    f = f.set_index('key')
    assert f.loc['ANS', 'd_sim'] == pytest.approx(0.0)         # its lib-x copy is held out; lib y is orthogonal
    assert f.loc['NOLIB', 'd_has'] == 0 and math.isnan(f.loc['NOLIB', 'd_sim'])
    g = dc.group_features('ANS', 'not_in_library', ['ANS', 'OTHER'], q, ['z'], lib_index, lib_vecs, lib_libs)
    g = g.set_index('key')
    assert g.loc['ANS', 'd_has'] == 0                          # the answer is deleted (class-2 stand-in)
    assert g.loc['OTHER', 'd_rank'] == 1 and g.loc['OTHER', 'd_gap'] == pytest.approx(0.0)
    assert dc.own_order(g.reset_index()) == ['OTHER']


def test_merge_features_is_a_left_join():
    stacked = pd.DataFrame(dict(group=['g', 'g', 'h'], key=['a', 'b', 'a']))
    per = {'g': pd.DataFrame(dict(key=['a'], d_sim=[0.5], d_rank=[1.0], d_top=[0.5], d_gap=[0.0], d_has=[1.0]))}
    out = dc.merge_features(stacked, per)
    assert len(out) == 3 and out.d_has.tolist() == [1.0, 0.0, 0.0] and out.d_sim.isna().sum() == 2


def test_module_never_names_the_banned_call_or_hashes():
    text = pathlib.Path(dc.__file__).read_text()
    code = text.split('"""', 2)[2]                              # skip the module docstring
    assert 'dreams_embeddings(' not in code and 'hashlib' not in text


def test_install_applies_the_matchms_shim_on_a_renamed_import(monkeypatch):
    import sys
    fake_sim = types.ModuleType('matchms.similarity')
    fake_sim.ModifiedCosineGreedy = object
    monkeypatch.setitem(sys.modules, 'matchms', types.ModuleType('matchms'))
    monkeypatch.setitem(sys.modules, 'matchms.similarity', fake_sim)
    sys.modules['matchms'].similarity = fake_sim

    def importer(name):
        if name == 'dreams.api' and not hasattr(fake_sim, 'ModifiedCosine'):
            raise ImportError("cannot import name 'ModifiedCosine' from 'matchms.similarity'")
        return types.ModuleType(name)

    assert dc.install('x', pip=lambda *a: None, importer=importer) == ['shims']
    assert fake_sim.ModifiedCosine is object
    assert dc.apply_shims() == []                    # idempotent


def test_an_unrelated_import_error_still_raises(monkeypatch):
    import sys
    fake_sim = types.ModuleType('matchms.similarity')
    fake_sim.ModifiedCosine = object
    monkeypatch.setitem(sys.modules, 'matchms', types.ModuleType('matchms'))
    monkeypatch.setitem(sys.modules, 'matchms.similarity', fake_sim)
    sys.modules['matchms'].similarity = fake_sim

    def importer(name):
        raise ImportError("cannot import name 'Something' from 'elsewhere'")
    with pytest.raises(ImportError):
        dc.install('x', pip=lambda *a: None, importer=importer)


def test_find_entry_point_searches_the_whole_package(tmp_path, monkeypatch):
    import sys
    pkg = tmp_path / 'fakedreams'
    (pkg / 'sub').mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    (pkg / 'api.py').write_text('def dreams_embeddings(msdata): pass\n')
    (pkg / 'sub' / '__init__.py').write_text('')
    (pkg / 'sub' / 'inference.py').write_text('def compute_dreams_predictions(model_ckpt, spectra, batch_size=32): pass\n')
    (pkg / 'broken.py').write_text('import not_a_real_module\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    fn, offered = dc.find_entry_point('fakedreams')
    assert fn is not None and fn.__module__ == 'fakedreams.sub.inference'
    assert any('dreams_embeddings' in o for o in offered)
    for m in [m for m in sys.modules if m.startswith('fakedreams')]:
        del sys.modules[m]
