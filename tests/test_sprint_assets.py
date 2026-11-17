"""First-run and downstream-readiness regressions for exp_072 v2."""
import copy
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from casmi import sprint_assets as sa, sprint_baseline as sb, sprint_io as sio


class Response:
    def __init__(self, status=200, *, data=None, location=None):
        self.status_code = status
        self.data = data
        self.headers = {'Location': location} if location else {}
        self.closed = False

    def json(self): return self.data
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError('HTTP failure')
    def close(self): self.closed = True


class PublicMetadata:
    """A metadata server that rejects any attempted bulk or signed-file download."""
    def __init__(self, records, wrong_ref=None):
        self.records = records
        self.wrong_ref = wrong_ref
        self.calls = []
        self.responses = []

    def close(self): pass

    def get(self, url, **kw):
        self.calls.append((url, kw))
        if url.endswith('/kernels/output'):
            a = next(a for a in self.records if a['kind'] == 'kernel_output')
            assert kw['params']['versionLabel'] == f"v{a['version']}"
            version = a['source_version_id'] + (a['ref'] == self.wrong_ref)
            response = Response(data=dict(files=[dict(fileName='run/' + name,
                url=f'https://www.kaggleusercontent.com/kf/{version}/transient-token')
                for name in ['final_model.pt', 'config_used.json']], nextPageToken=''))
        else:
            a = next(a for a in self.records if '/'+a['ref']+'/' in url)
            assert kw['params'] == dict(datasetVersionNumber=a['version'])
            assert kw['allow_redirects'] is False and kw['stream'] is True
            version = a['source_version_id'] + (a['ref'] == self.wrong_ref)
            response = Response(302, location=f"https://storage.googleapis.com/data/{a['dataset_id']}/{version}/file")
        self.responses.append(response)
        return response


@pytest.fixture
def seed():
    return sio.read_json(sa.RESOURCES/'public_assets.reviewed.json')


def test_fresh_run_stages_source_and_reports_pending_without_bulk_download(tmp_path, seed, monkeypatch):
    manifest = tmp_path/'workflow'/'public_assets.json'
    out = tmp_path/'out'
    server = PublicMetadata(seed['assets'])
    report = sa.prepare_sources(dict(asset_manifest=str(manifest)), out, session=server)
    assert report['pin_checks_ok'] and not report['ready_for_073']
    assert len(server.calls) == 9 and all(r.closed for r in server.responses)
    assert sio.read_json(manifest) == seed
    assert (out/'gold_apex_supplied.ipynb').read_bytes() == sb.REFERENCE.read_bytes()
    assert not any(out.rglob('*.pt'))
    result = sa.finalize(out, dict(ready=True, wheel_count=12))
    assert result['verdict'] == 'PREPARED_NOT_READY_FOR_073'
    assert 'legacy' in (out/'ATTACHMENTS.md').read_text(encoding='utf-8').lower()
    assert 'transient-token' not in (out/'resolved_assets.json').read_text()
    with pytest.raises(ValueError, match='not ready'):
        sio.require_assets(sio.read_json(out/'resolved_assets.json'))
    monkeypatch.setattr(sio, 'publish', lambda *a, **k: pytest.fail('unready publication'))
    assert sa.publish_prepared(out, 'owner/source')['verdict'] == 'SKIPPED_NOT_READY'


def test_old_blank_template_is_upgraded_but_user_changes_are_preserved(tmp_path, seed):
    path = tmp_path/'public_assets.json'
    old = sio.read_json(sa.RESOURCES/'public_assets.template.json')
    sio.write_json(path, old)
    assert sa.bootstrap_manifest(path) == seed
    assert sio.read_json(tmp_path/'public_assets.v1-template.json') == old
    custom = copy.deepcopy(old)
    custom['assets'][0]['evidence'] = 'User-supplied producer evidence; do not replace'
    sio.write_json(path, custom)
    assert sa.bootstrap_manifest(path) == custom
    assert sio.read_json(path) == custom


@pytest.mark.parametrize('index', [0, 8])
def test_wrong_dataset_or_kernel_version_cannot_become_ready(tmp_path, seed, index):
    for a in seed['assets']:
        a.update(review_status='verified', nist_gradient_free=True, evidence='fixture review')
    path = tmp_path/'manifest.json'; sio.write_json(path, seed)
    out = tmp_path/'out'
    sa.prepare_sources(dict(asset_manifest=str(path)), out,
        session=PublicMetadata(seed['assets'], wrong_ref=seed['assets'][index]['ref']))
    report = sa.finalize(out, dict(ready=True, wheel_count=12))
    assert not report['pin_checks_ok'] and not report['ready_for_073']
    assert len(report['pin_issues']) == 1
    assert not report['review_issues']


def test_disabled_pin_checks_never_imply_readiness(tmp_path, seed):
    path = tmp_path/'manifest.json'; sio.write_json(path, seed)
    result = sa.prepare_sources(dict(asset_manifest=str(path), check_public_pins=False), tmp_path/'out')
    assert not result['pin_checks_ok'] and len(result['pin_issues']) == 9


def test_complete_review_and_checked_pins_allow_guarded_publication(tmp_path, seed, monkeypatch):
    for a in seed['assets']:
        a.update(review_status='verified', nist_gradient_free=True, evidence='fixture review')
    path = tmp_path/'manifest.json'; sio.write_json(path, seed)
    out = tmp_path/'out'
    sa.prepare_sources(dict(asset_manifest=str(path)), out, session=PublicMetadata(seed['assets']))
    assert not sio.read_json(out/'resolved_assets.json')['ready_for_073']  # wheels not complete
    report = sa.finalize(out, dict(ready=True, wheel_count=12))
    assert report['verdict'] == 'READY_FOR_073'
    sio.require_assets(sio.read_json(out/'resolved_assets.json'))
    monkeypatch.setattr(sio, 'publish', lambda folder, ref, title: dict(verdict='PUBLICATION_REQUESTED', dataset_ref=ref))
    assert sa.publish_prepared(out, 'owner/source')['dataset_ref'] == 'owner/source'


@pytest.mark.parametrize('bad_tag', [False, True])
def test_wheels_target_kaggle_instead_of_producer_python(tmp_path, monkeypatch, bad_tag):
    import subprocess
    calls=[]
    def wheel(path, name, version, dependencies=''):
        with zipfile.ZipFile(path,'w') as archive:
            archive.writestr(f'{name}-{version}.dist-info/METADATA',
                f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'+dependencies)
    def download(command, check):
        calls.append(command)
        assert check and '--only-binary=:all:' in command
        assert command[command.index('--python-version')+1] == '3.13'
        assert command[command.index('--platform')+1] == 'manylinux_2_28_x86_64'
        dest = Path(command[command.index('--dest')+1])
        tag = 'cp312-cp312-win_amd64' if bad_tag else 'cp313-cp313-manylinux_2_28_x86_64'
        wheel(dest/f'rdkit-2026.3.3-{tag}.whl','rdkit','2026.3.3')
        wheel(dest/'transformers-4.57.3-py3-none-any.whl','transformers','4.57.3',
              'Requires-Dist: linux-helper>=1; sys_platform == "linux"\n')
        if 'linux-helper>=1' in command:
            wheel(dest/'linux_helper-1.0-py3-none-any.whl','linux-helper','1.0')
    monkeypatch.setattr(subprocess, 'run', download)
    args = dict(python_version='3.13', platforms=['manylinux_2_28_x86_64'])
    if bad_tag:
        with pytest.raises(ValueError, match='incompatible'):
            sb.download_wheels(tmp_path, ['rdkit==2026.03.3', 'transformers==4.57.3'], **args)
        assert not (tmp_path/'wheel_environment.json').exists()
    else:
        result = sb.download_wheels(tmp_path, ['rdkit==2026.03.3', 'transformers==4.57.3'], **args)
        assert result['ready'] and result['wheel_count'] == 3
        assert result['linux_dependencies_checked'] and len(calls)==2


@pytest.mark.parametrize('extra,accepted', [
    ('nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl', True),
    ('futurelib-1.0-cp313-cp313-manylinux_2_34_x86_64.whl', False)])
def test_older_manylinux_wheels_pass_for_a_newer_kaggle_target(tmp_path, monkeypatch, extra, accepted):
    # exp_093, 2026-11-16: pip took a manylinux2010 CUDA wheel for the manylinux2014 target;
    # the tag check knew only the four literal platform names and rejected it.
    import subprocess
    platforms = ['manylinux_2_28_x86_64', 'manylinux_2_27_x86_64', 'manylinux_2_17_x86_64', 'manylinux2014_x86_64']
    def download(command, check):
        dest = Path(command[command.index('--dest')+1])
        for name, version, tag in [('rdkit', '2026.3.3', 'cp313-cp313-manylinux_2_28_x86_64'),
                                   ('transformers', '4.57.3', 'py3-none-any')]:
            with zipfile.ZipFile(dest/f'{name}-{version}-{tag}.whl', 'w') as archive:
                archive.writestr(f'{name}-{version}.dist-info/METADATA', f'Name: {name}\nVersion: {version}\n')
        with zipfile.ZipFile(dest/extra, 'w') as archive:
            archive.writestr(f'{extra.split("-")[0]}-{extra.split("-")[1]}.dist-info/METADATA', 'Name: x\n')
    monkeypatch.setattr(subprocess, 'run', download)
    args = dict(python_version='3.13', platforms=platforms)
    if accepted:
        result = sb.download_wheels(tmp_path, ['rdkit==2026.03.3', 'transformers==4.57.3'], **args)
        assert result['wheel_count'] == 3 and result['platforms'] == platforms
    else:
        with pytest.raises(ValueError, match='incompatible.*manylinux_2_34'):
            sb.download_wheels(tmp_path, ['rdkit==2026.03.3', 'transformers==4.57.3'], **args)
    assert 'manylinux_2_12_x86_64' in sb.glibc_platforms(['manylinux_2_28_x86_64'])
    assert 'manylinux_2_29_x86_64' not in sb.glibc_platforms(['manylinux_2_28_x86_64'])


def test_vendored_dist_info_does_not_hide_the_wheels_own_metadata(tmp_path):
    # setuptools 84.2.1 carries twelve vendored .dist-info/METADATA files under
    # setuptools/_vendor/; only the root-level one describes the wheel (exp_093, 2026-11-16).
    with zipfile.ZipFile(tmp_path/'setuptools-84.2.1-py3-none-any.whl', 'w') as archive:
        archive.writestr('setuptools-84.2.1.dist-info/METADATA',
            'Metadata-Version: 2.1\nName: setuptools\nVersion: 84.2.1\n')
        archive.writestr('setuptools/_vendor/wheel-0.46.3.dist-info/METADATA',
            'Metadata-Version: 2.1\nName: wheel\nVersion: 0.46.3\nRequires-Dist: not-staged>=1\n')
    assert sa.missing_linux_dependencies(tmp_path, ['setuptools>=80'], '3.13') == []
    with zipfile.ZipFile(tmp_path/'broken-1.0-py3-none-any.whl', 'w') as archive:
        archive.writestr('broken/_vendor/x-1.dist-info/METADATA', 'Name: x\n')
    with pytest.raises(ValueError, match='Invalid wheel metadata: broken'):
        sa.missing_linux_dependencies(tmp_path, ['setuptools>=80'], '3.13')


@pytest.mark.parametrize('exists', [False, True])
def test_publication_uses_current_api_and_private_creation(tmp_path, exists):
    class API:
        def dataset_list(self, *, mine, search):
            assert mine and search == 'source'
            return [SimpleNamespace(ref='other/source')] + ([SimpleNamespace(ref='owner/source')] if exists else [])
        def dataset_create_new(self, folder, *, public, dir_mode):
            assert not exists and public is False and dir_mode == 'zip'
        def dataset_create_version(self, folder, *, version_notes, dir_mode):
            assert exists and version_notes and dir_mode == 'zip'
    record = sio.publish(tmp_path, 'owner/source', 'Source package', api=API())
    assert record['action'] == ('version' if exists else 'create')
    assert record['completed_version'] is None


def test_notebook_body_completes_with_fresh_manifest_and_pending_publication(tmp_path, seed, monkeypatch):
    """Execute the real 03–07 orchestration cells, including the final archive."""
    import json
    root = Path(__file__).resolve().parents[1]
    nb = sio.read_json(root/'notebooks/exp_072_public-baseline-assets_v3.ipynb')
    cfg = sio.read_json(root/'configs/exp_072.yaml')
    cfg['publish'] = True
    out = tmp_path/'ckpts'/'exp_072'/'v2'/'fixture-run'; out.mkdir(parents=True)
    monkeypatch.setattr(sa, '_session', lambda: PublicMetadata(seed['assets']))
    monkeypatch.setattr(sb, 'download_wheels', lambda *a, **k: dict(ready=True,wheel_count=33))
    monkeypatch.setattr(sio, 'publish', lambda *a, **k: dict(verdict='PUBLICATION_REQUESTED'))
    namespace = dict(CONFIG=cfg, OUT=out, paths=SimpleNamespace(WORK=tmp_path),
                     sio=sio, CASMI_CODE_INFO=dict(commit='fixture'))
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        source=''.join(cell['source'])
        if source.startswith(tuple(f'# [cell {i:02d}]' for i in range(3,8))):
            exec(compile(source,'exp_072_v2_fixture','exec'),namespace)
    result=json.loads((out/'metrics.json').read_text())
    assert result['verdict']=='READY_FOR_073_WITH_WORKING_ASSUMPTION'
    assert result['publication']['verdict']=='PUBLICATION_REQUESTED'
    assert (tmp_path/'executed_experiments'/'exp_072'/'fixture-run'/'results.md').exists()


def test_scoped_user_assumption_allows_073_without_rewriting_provenance(tmp_path, seed):
    out = tmp_path/'out'
    sa.prepare_sources(dict(asset_manifest=str(tmp_path/'manifest.json'),
        accept_v9_working_assumption=True), out, session=PublicMetadata(seed['assets']))
    result = sa.finalize(out, dict(ready=True, wheel_count=32))
    assert result['verdict'] == 'READY_FOR_073_WITH_WORKING_ASSUMPTION'
    manifest = sio.read_json(out/'resolved_assets.json')
    first = manifest['assets'][0]
    assert first['review_status'] == 'pending'
    assert first['nist_gradient_free'] is None
    sio.require_assets(manifest)
    first['nist_gradient_free'] = False
    with pytest.raises(ValueError):
        sio.require_assets(manifest)
    first['nist_gradient_free'] = None
    first['version'] = 10
    with pytest.raises(ValueError):
        sio.require_assets(manifest)
