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

    assert dc.install('git+https://example/DreaMS.git', pip=pip, importer=importer, frozen={'pyarrow': '21.0.0'}) == ['lightning', 'pyteomics']
    assert calls[0] == ('--no-deps', 'git+https://example/DreaMS.git')
    assert calls[1][0] == '-c' and calls[1][2] == 'lightning'          # installed under the pins

    def importer_torch(name):
        raise ModuleNotFoundError("No module named 'torch'", name='torch')
    with pytest.raises(ModuleNotFoundError):
        dc.install('x', pip=lambda *a: None, importer=importer_torch, frozen={})


def test_write_mgf_one_block_per_spectrum_and_never_empty(tmp_path):
    p = dc.write_mgf([([100.0, 50.0], [0.5, 1.0], 200.0), ([], [], 150.0)], tmp_path / 'a.mgf')
    text = p.read_text()
    assert text.count('BEGIN IONS') == 2 and text.count('END IONS') == 2
    assert '50.000000 1' in text.split('END IONS')[0]          # sorted by m/z
    assert '150.000000 1' in text.split('END IONS')[1]         # empty spectrum gets a stand-in peak


def _fake_dreams_api(out_fn):
    calls = []

    class PreTrainedModel:
        @classmethod
        def from_ckpt(cls, ckpt, ckpt_cls, n_highest_peaks):
            calls.append(('load', pathlib.Path(ckpt).name, ckpt_cls.__name__, n_highest_peaks))
            return 'MODEL'

    class DreaMSModel:
        pass

    class MSData:
        @staticmethod
        def from_pandas(frame, hdf5_pth, in_mem):
            calls.append(('msdata', list(frame.columns), str(frame.precursor_mz.dtype)))
            return frame

    def dreams_intermediates(model, msdata, **kw):
        calls.append(('embed', model, kw))
        return out_fn(len(msdata))

    return types.SimpleNamespace(PreTrainedModel=PreTrainedModel, DreaMSModel=DreaMSModel,
                                 dreams_intermediates=dreams_intermediates,
                                 du=types.SimpleNamespace(MSData=MSData)), calls


def test_embedder_loads_the_ssl_backbone_once_and_asks_for_last_layer_embeddings(tmp_path):
    api, calls = _fake_dreams_api(lambda n: np.ones((n, 1024)))
    embed = dc.make_embedder(tmp_path / 'ssl_model.ckpt', tmp_path, api=api)
    assert embed([([100.0], [1.0], 200.0)] * 3).shape == (3, 1024)
    embed([([100.0], [1.0], 200.0)] * 2)
    loads = [c for c in calls if c[0] == 'load']
    assert loads == [('load', 'ssl_model.ckpt', 'DreaMSModel', 60)]          # loaded once, bare backbone
    assert [c for c in calls if c[0] == 'msdata'][0][1:] == (['spectrum', 'precursor_mz', 'charge'], 'float64')
    kw = [c for c in calls if c[0] == 'embed'][0][2]
    assert kw['compute_embeddings'] is True and kw['compute_attn_matrices'] is False and kw['precursor_only'] is True
    assert not [p for p in tmp_path.iterdir() if p.name.startswith('dreams_')]  # scratch removed


def test_embedder_refuses_the_fine_tuned_checkpoint_and_a_wrong_shape(tmp_path):
    api, _ = _fake_dreams_api(lambda n: np.ones((n, 1024)))
    with pytest.raises(ValueError):
        dc.make_embedder(tmp_path / 'embedding_model.ckpt', api=api)
    api, _ = _fake_dreams_api(lambda n: np.ones((n + 1, 1024)))
    with pytest.raises(ValueError):
        dc.make_embedder(tmp_path / 'ssl_model.ckpt', api=api)([([1.0], [1.0], 2.0)])
    with pytest.raises(RuntimeError):
        dc.make_embedder(tmp_path / 'ssl_model.ckpt', api=types.SimpleNamespace())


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
    assert 'dreams_embeddings(' not in code and 'ContrastiveHead' not in code.replace('`ContrastiveHead`', '') and 'hashlib' not in text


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

    assert dc.install('x', pip=lambda *a: None, importer=importer, frozen={}) == ['shims']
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
        dc.install('x', pip=lambda *a: None, importer=importer, frozen={})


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


def test_load_backbone_allowlists_only_plain_container_globals(monkeypatch):
    import argparse
    import pickle
    torch = pytest.importorskip('torch')
    added = []
    monkeypatch.setattr(torch.serialization, 'add_safe_globals', lambda xs: added.extend(xs))
    state = {'n': 0}

    class PTM:
        @classmethod
        def from_ckpt(cls, ckpt, model_cls, n):
            state['n'] += 1
            if argparse.Namespace not in added:
                raise pickle.UnpicklingError('Weights only load failed... Unsupported global: GLOBAL '
                                             'argparse.Namespace was not an allowed global by default.')
            return 'MODEL'

    api = types.SimpleNamespace(PreTrainedModel=PTM)
    assert dc.load_backbone(api, 'ssl_model.ckpt', object, 60) == ('MODEL', ['argparse.Namespace'])

    class Evil:
        @classmethod
        def from_ckpt(cls, ckpt, model_cls, n):
            raise pickle.UnpicklingError('Unsupported global: GLOBAL os.system was not an allowed global')
    with pytest.raises(pickle.UnpicklingError):
        dc.load_backbone(types.SimpleNamespace(PreTrainedModel=Evil), 'ssl_model.ckpt', object, 60)


def test_to_msdata_is_numeric_only_and_keeps_rows():
    seen = {}

    class MSData:
        @staticmethod
        def from_pandas(frame, hdf5_pth, in_mem):
            seen['frame'] = frame
            return 'MS'

    out = dc.to_msdata([([150.0, 100.0], [0.5, 2.0], 300.25), ([], [], float('nan'))], '/tmp/x.hdf5',
                       types.SimpleNamespace(MSData=MSData))
    f = seen['frame']
    assert out == 'MS' and len(f) == 2 and f.precursor_mz.tolist() == [300.25, 100.0]
    assert f.spectrum.iat[0].shape == (2, 2) and f.spectrum.iat[0][0].tolist() == [100.0, 150.0]
    assert f.spectrum.iat[0][1].max() == 1.0                      # intensities relative to the base peak
    assert all(str(t) != 'object' for c, t in f.dtypes.items() if c != 'spectrum')


def test_load_backbone_registers_the_name_the_file_uses(monkeypatch):
    """The real ssl_model.ckpt names `pathlib.PosixPath` (pickled on Python <= 3.12)."""
    import pathlib
    import pickle
    torch = pytest.importorskip('torch')
    added = []
    monkeypatch.setattr(torch.serialization, 'add_safe_globals', lambda xs: added.extend(xs))

    class PTM:
        @classmethod
        def from_ckpt(cls, ckpt, model_cls, n):
            if (pathlib.PosixPath, 'pathlib.PosixPath') not in added:
                raise pickle.UnpicklingError('Unsupported global: GLOBAL pathlib.PosixPath was not allowed')
            return 'MODEL'

    model, allowed = dc.load_backbone(types.SimpleNamespace(PreTrainedModel=PTM), 'ssl_model.ckpt', object, 60)
    assert model == 'MODEL' and allowed == ['pathlib.PosixPath']


def test_checkpoint_globals_are_read_without_loading_and_preallowed(tmp_path, monkeypatch):
    import argparse
    import pathlib
    torch = pytest.importorskip('torch')
    p = tmp_path / 'ssl_model.ckpt'
    torch.save({'hyper_parameters': {'args': argparse.Namespace(x=pathlib.Path('/a'))},
                'state_dict': {'w': torch.zeros(2)}}, p)
    names = dc.checkpoint_globals(p)
    assert 'argparse.Namespace' in names and any(n.endswith(type(pathlib.Path('/a')).__name__) for n in names)
    added = []
    monkeypatch.setattr(torch.serialization, 'add_safe_globals', lambda xs: added.extend(xs))
    assert dc.preallow_checkpoint_globals(p) == names
    assert (argparse.Namespace, 'argparse.Namespace') in added


def test_msml_names_resolve_to_dreams_classes_without_msml(tmp_path, monkeypatch):
    """The real ssl_model.ckpt pickles msml.utils.* (DreaMS's former package name)."""
    import sys
    torch = pytest.importorskip('torch')
    fake_dreams_data = types.ModuleType('dreams.utils.data')

    class SpectrumPreprocessor:
        pass
    fake_dreams_data.SpectrumPreprocessor = SpectrumPreprocessor
    monkeypatch.setitem(sys.modules, 'dreams.utils.data', fake_dreams_data)
    monkeypatch.setattr(dc, 'checkpoint_globals', lambda ckpt: ['msml.utils.data.SpectrumPreprocessor'])
    added = []
    monkeypatch.setattr(torch.serialization, 'add_safe_globals', lambda xs: added.extend(xs))
    assert dc.preallow_checkpoint_globals('x') == ['msml.utils.data.SpectrumPreprocessor']
    assert (SpectrumPreprocessor, 'msml.utils.data.SpectrumPreprocessor') in added
    assert 'msml' not in sys.modules


def test_install_pins_everything_installed_and_falls_back_to_no_deps(tmp_path):
    import subprocess
    calls, have = [], set()

    def pip(*args):
        calls.append(args)
        if args[0] == '-c':
            pins = pathlib.Path(args[1]).read_text()
            assert 'pyarrow==21.0.0' in pins and 'numpy==2.0.2' in pins
            raise subprocess.CalledProcessError(1, 'pip')       # the module wants a newer pyarrow
        have.add(args[-1])

    def importer(name):
        if name == 'dreams.api' and 'wandb' not in have:
            raise ModuleNotFoundError("No module named 'wandb'", name='wandb')
        return types.ModuleType(name)

    assert dc.install('x', pip=pip, importer=importer, frozen={'pyarrow': '21.0.0', 'numpy': '2.0.2'}) == ['wandb']
    assert calls[-1] == ('--no-deps', 'wandb')


def test_installed_versions_lists_real_packages():
    v = dc.installed_versions()
    assert 'numpy' in v and 'pandas' in v
