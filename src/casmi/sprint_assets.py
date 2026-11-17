"""CPU-only source preparation for exp_072; no model loading or bulk asset downloads."""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import sprint_io as sio

RESOURCES = Path(__file__).parent / 'resources'


def bootstrap_manifest(path):
    """Install factual records on first run, upgrading only the untouched v1 template."""
    path = Path(path)
    old = sio.read_json(path) if path.exists() else None
    template = sio.read_json(RESOURCES / 'public_assets.template.json')
    if old is None or old == template:
        if old is not None:
            shutil.copy2(path, path.with_name(path.stem + '.v1-template.json'))
        manifest = sio.read_json(RESOURCES / 'public_assets.reviewed.json')
        sio.write_json(path, manifest)
        print('Installed pinned asset records:', path, flush=True)
        return manifest
    print('Preserving existing asset records:', path, flush=True)
    return old


def review_issues(assets):
    """Describe actual missing records; factual pin checks never approve a checkpoint."""
    issues = []
    if not assets:
        return ['No assets are recorded.']
    for a in assets:
        ref = a.get('ref', '(missing reference)')
        if not sio.accepted_assumption(a) and (a.get('review_status') != 'verified' or not a.get('evidence')):
            reasons = a.get('blocking_issues') or ['Licence and training/build provenance incomplete.']
            issues.extend(f'{ref}: {reason}' for reason in reasons)
        if a.get('nist_gradient_free') is not True and not sio.accepted_assumption(a):
            issues.append(f'{ref}: no-NIST training provenance is not fully recorded.')
        if not a.get('licence'):
            issues.append(f'{ref}: licence terms are not recorded.')
    return issues


def check_pin(asset, session, timeout=30):
    """Check the original numeric source ID using metadata, without following data downloads."""
    ref = asset.get('ref', '')
    if not re.fullmatch(r'[\w-]+/[\w-]+', ref):
        raise ValueError(f'Invalid Kaggle reference: {ref}')
    for key in ['version', 'source_version_id']:
        if type(asset.get(key)) is not int or asset[key] < 1:
            raise ValueError(f'{ref}: missing integer {key}; latest is never substituted')
    expected = asset['source_version_id']
    if asset.get('kind') == 'kernel_output':
        owner, slug = ref.split('/')
        names, ids, token = set(), set(), None
        for _ in range(20):
            params = dict(userName=owner, kernelSlug=slug,
                          versionLabel=f"v{asset['version']}", pageSize=100)
            if token:
                params['pageToken'] = token
            response = session.get('https://www.kaggle.com/api/v1/kernels/output',
                                   params=params, timeout=timeout)
            try:
                response.raise_for_status()
                data = response.json()
            finally:
                response.close()
            for f in data.get('files', []):
                names.add(f['fileName'])
                location = urlsplit(f.get('url', ''))
                match = re.search(r'/kf/(\d+)/', location.path) if (
                    location.scheme == 'https' and location.hostname and
                    location.hostname.endswith('.kaggleusercontent.com')) else None
                if match:
                    ids.add(int(match.group(1)))
            token = data.get('nextPageToken')
            if not token:
                break
        else:
            raise ValueError(f'{ref}: output inventory exceeded 20 pages')
        prefixes = [n[:-len('final_model.pt')] for n in names if n.endswith('final_model.pt')]
        if ids != {expected} or not any(p + 'config_used.json' in names for p in prefixes):
            raise ValueError(f'{ref}: output ID or final_model.pt/config_used.json pair differs')
        # Signed download URLs and the original log are deliberately not persisted.
        return dict(ok=True, source_version_id=expected, files=sorted(names),
                    method='versioned public output metadata')
    if type(asset.get('dataset_id')) is not int or asset['dataset_id'] < 1:
        raise ValueError(f'{ref}: missing dataset_id')
    probe = asset.get('pin_probe')
    if not probe:
        raise ValueError(f'{ref}: missing version-check probe filename')
    url = f'https://www.kaggle.com/api/v1/datasets/download/{ref}/{quote(probe, safe="")}'
    response = session.get(url, params=dict(datasetVersionNumber=asset['version']),
                           allow_redirects=False, stream=True, timeout=timeout)
    try:
        if response.status_code not in (302, 303, 307):
            response.raise_for_status()
            raise ValueError(f'{ref}: no version-bearing download redirect')
        location = urlsplit(response.headers.get('Location', ''))
        pair = f"/{asset['dataset_id']}/{expected}/"
        if location.scheme != 'https' or location.hostname != 'storage.googleapis.com' or pair not in location.path:
            raise ValueError(f'{ref}: download redirect does not identify original source ID {expected}')
        return dict(ok=True, source_version_id=expected, probe=probe,
                    method='versioned single-file redirect; download not followed')
    finally:
        response.close()


def _session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(
        total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=['GET'])))
    return session


def prepare_sources(cfg, out, *, session=None):
    """Always stage source/notices and report all pending items; no bulk asset downloads."""
    from tqdm.auto import tqdm
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = bootstrap_manifest(cfg['asset_manifest'])
    if cfg.get('accept_v9_working_assumption', False):
        for asset in manifest.get('assets', []):
            if (asset.get('ref') == 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
                    and asset.get('version') == 9 and asset.get('source_version_id') == 21343139):
                asset['working_assumption'] = dict(accepted_by='J', date='2026-11-08',
                    basis='User directed retaining and using v9 while provenance questions remain open.')
                print('Working assumption accepted for v9; original pending provenance retained.', flush=True)
    sio.write_json(out / 'public_assets.reviewed.json', manifest)
    for filename in ['gold_apex_supplied.ipynb', 'ATTRIBUTION.md', 'PUBLIC_ASSET_REVIEW.md']:
        shutil.copy2(RESOURCES / filename, out / filename)
    inventory, errors = [], []
    enabled = cfg.get('check_public_pins', True)
    own_session = session is None and enabled
    if own_session:
        session = _session()
    try:
        for a in tqdm(manifest.get('assets', []), desc='Checking original asset versions',
                      miniters=5, maxinterval=20):
            try:
                if not enabled:
                    raise ValueError('Public version check disabled; not ready for 073')
                check = check_pin(a, session, cfg.get('request_timeout_seconds', 30))
            except Exception as exc:
                # Keep partial work and continue to report every dependency. Do not
                # retain response bodies, signed URLs, credentials or session headers.
                message = f"{a.get('ref', '(missing reference)')}: {type(exc).__name__}"
                if isinstance(exc, ValueError):
                    message += f': {exc}'
                status = getattr(getattr(exc, 'response', None), 'status_code', None)
                if status:
                    message += f' (HTTP {status})'
                errors.append(message)
                check = dict(ok=False, error=message)
            inventory.append(dict(a, pin_check=check))
            sio.write_json(out / 'asset_checks.json', dict(assets=inventory))
            print(f"{'CHECKED' if check['ok'] else 'PENDING'} {a.get('ref')} v{a.get('version')}", flush=True)
    finally:
        if own_session:
            session.close()
    resolved = dict(manifest, assets=inventory, pin_checks_ok=bool(inventory) and not errors,
                    ready_for_073=False)
    sio.write_json(out / 'resolved_assets.json', resolved)
    report = dict(verdict='SOURCE_PREPARED', sources_ready=True, wheels_ready=False,
                  assets=len(inventory), pin_checks_ok=resolved['pin_checks_ok'],
                  pin_issues=errors, review_issues=review_issues(inventory), ready_for_073=False,
                  model_weights_downloaded=False, public_lb=None, mrr25=None)
    sio.write_json(out / 'preparation.json', report)
    _attachment_notes(out, resolved, report)
    return report


def _attachment_notes(out, manifest, report):
    lines = ['# exp_072 source preparation', '',
             f"**Ready for exp_073: {report['ready_for_073']}**", '',
             'This package contains source, notices, dependency records and offline wheels.',
             'Original model/data assets attach directly on Kaggle; they are not copied to Colab.', '',
             '| Original input | Kaggle version | Numeric source version ID |', '|---|---:|---:|']
    for a in manifest['assets']:
        kernel = a.get('kind') == 'kernel_output'
        url = f"https://www.kaggle.com/{'code' if kernel else 'datasets'}/{a['ref']}"
        url += f"?scriptVersionId={a.get('source_version_id')}" if kernel else f"/versions/{a.get('version')}"
        lines.append(f"| [{a['ref']}]({url}) | {a.get('version')} | {a.get('source_version_id')} |")
    lines += ['', 'Also attach competition data, casmi26-code, casmi26-wheels and casmi26-baseline-source.',
              'The original unused sanpier/catalogue-experiment-saner input is excluded.', '',
              '## Remaining issues', '']
    issues = report['pin_issues'] + report['review_issues']
    lines += ['- ' + s for s in issues] if issues else ['None in the recorded asset/version checks.']
    for asset in manifest['assets']:
        if sio.accepted_assumption(asset):
            lines += ['', '## Working assumption accepted by J',
                      asset['working_assumption']['basis'],
                      'Original review_status and no-NIST evidence remain unchanged.',
                      *asset.get('blocking_issues', [])]
    lines += ['', 'A published dataset or successful preparation run is not organizer approval.',
              'The saved source is unchanged; credits and the source-review limitations are retained.']
    (out / 'ATTACHMENTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def finalize(out, wheels):
    """Set readiness after successful wheel preparation; preserve the downstream gate."""
    out = Path(out)
    report = sio.read_json(out / 'preparation.json')
    manifest = sio.read_json(out / 'resolved_assets.json')
    report.update(wheels_ready=bool(wheels.get('ready')), wheel_count=wheels.get('wheel_count', 0))
    ready = report['pin_checks_ok'] and report['wheels_ready'] and not report['review_issues']
    report.update(ready_for_073=bool(ready), verdict='READY_FOR_073' if ready else 'PREPARED_NOT_READY_FOR_073')
    report['working_assumptions'] = [a['ref'] for a in manifest['assets'] if sio.accepted_assumption(a)]
    if ready and report['working_assumptions']:
        report['verdict'] = 'READY_FOR_073_WITH_WORKING_ASSUMPTION'
    manifest['ready_for_073'] = report['ready_for_073']
    sio.write_json(out / 'resolved_assets.json', manifest)
    sio.write_json(out / 'preparation.json', report)
    _attachment_notes(out, manifest, report)
    print('PREPARATION:', report['verdict'], '| original asset pins:', report['pin_checks_ok'],
          '| offline wheels:', report['wheels_ready'], flush=True)
    for issue in report['pin_issues'] + report['review_issues']:
        print('REMAINING:', issue, flush=True)
    print('Attachment instructions:', out / 'ATTACHMENTS.md', flush=True)
    return report


def publish_prepared(out, ref):
    """An unresolved preparation is archived successfully, never published as ready."""
    out = Path(out)
    report = sio.read_json(out / 'preparation.json')
    if not report['ready_for_073']:
        record = dict(verdict='SKIPPED_NOT_READY', dataset_ref=ref)
        print('Publication skipped: exp_073 readiness is false. Details: ATTACHMENTS.md', flush=True)
    else:
        sio.require_assets(sio.read_json(out / 'resolved_assets.json'))
        record = sio.publish(out, ref, 'CASMI26 reference source and reviewed asset pins')
    sio.write_json(out / 'publication.json', record)
    return record


def missing_linux_dependencies(folder, requirements, python_version):
    """Check wheel metadata with Kaggle markers; pip cross-target markers can use the host OS."""
    from email.parser import BytesParser
    import zipfile
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename
    environment = default_environment()
    environment.update(implementation_name='cpython', implementation_version=python_version+'.0',
        os_name='posix', platform_machine='x86_64', platform_python_implementation='CPython',
        platform_release='', platform_system='Linux', platform_version='',
        python_full_version=python_version+'.0', python_version=python_version, sys_platform='linux')
    available = {}
    for path in sorted(Path(folder).glob('*.whl')):
        name, version, _, _ = parse_wheel_filename(path.name)
        with zipfile.ZipFile(path) as archive:
            # The wheel's own metadata sits at the archive root; setuptools also ships vendored
            # packages' .dist-info/METADATA under setuptools/_vendor/, which describe other packages.
            entries = [n for n in archive.namelist()
                       if n.endswith('.dist-info/METADATA') and n.count('/') == 1]
            if len(entries) != 1:
                raise ValueError(f'Invalid wheel metadata: {path.name}')
            metadata = BytesParser().parsebytes(archive.read(entries[0]))
        available.setdefault(name, []).append((version, metadata.get_all('Requires-Dist', [])))
    pending = [Requirement(r) for r in requirements]
    seen, missing = set(), set()
    while pending:
        req = pending.pop()
        contexts = [''] + sorted(req.extras)
        if req.marker and not any(req.marker.evaluate(dict(environment, extra=e)) for e in contexts):
            continue
        req.marker = None
        key = str(req)
        if key in seen:
            continue
        seen.add(key)
        candidates = [(v, deps) for v, deps in available.get(canonicalize_name(req.name), [])
                      if v in req.specifier]
        if not candidates:
            missing.add(key)
            continue
        _, dependencies = max(candidates, key=lambda p: p[0])
        for line in dependencies:
            dep = Requirement(line)
            if dep.marker is None or any(dep.marker.evaluate(dict(environment, extra=e)) for e in contexts):
                dep.marker = None
                pending.append(dep)
    return sorted(missing)


def reuse_wheels(previous, out):
    """Copy prior wheels to the new run; download_wheels rechecks target/dependencies."""
    previous, out = Path(previous), Path(out)
    target = out / 'wheels'
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for source in sorted((previous / 'wheels').glob('*.whl')):
        shutil.copy2(source, target / source.name)
        count += 1
    print('Prior wheels copied for validation:', count, flush=True)
    return count
