"""Shared records for the November reproduction/transformer workflow (Author: J)."""
from __future__ import annotations
import json
import os
import shutil
import time
from pathlib import Path


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf-8')
    os.replace(tmp, path)


def write_frame(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    frame.to_parquet(tmp, index=False); os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def start(cfg, paths, code):
    out = Path(paths.CKPTS) / cfg['exp_id'] / cfg['revision'] / time.strftime('%Y%m%d-%H%M')
    if cfg.get('resume_run'):
        out=Path(cfg['resume_run'])
        if not out.is_absolute():out=Path(paths.WORK)/out
        old=read_json(out/'config.json')
        if {k:v for k,v in old.items() if k!='resume_run'}!={k:v for k,v in cfg.items() if k!='resume_run'}:
            raise ValueError('resume settings differ from the original run')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', cfg); write_json(out / 'code_version.json', code)
    return out


def finish(out, cfg, metrics, code, prefix=None):
    """Archive records, never invent a score or write repository experiment rows.

    ``prefix`` (e.g. ``'exp117'``) names the records ``exp117_metrics.json`` and
    ``exp117_results.md`` for new experiments (rules.md §1c); the default keeps old names.
    """
    metrics_name, results_name = (f'{prefix}_metrics.json', f'{prefix}_results.md') if prefix else ('metrics.json', 'results.md')
    out = Path(out); write_json(out / metrics_name, metrics)
    text = (f"# {cfg['exp_id']} {cfg['revision']}\n\nAuthor: J\n\n"
            f"Code: {code}\n\nInputs and settings: config.json\n\n"
            f"```json\n{json.dumps(metrics, indent=2, default=str)}\n```\n\n"
            "Credits: docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md. "
            "Diagnostic validation is not public leaderboard MRR.\n")
    (out / results_name).write_text(text, encoding='utf-8')
    archive = out.parents[3] / 'executed_experiments' / cfg['exp_id'] / out.name
    archive.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / results_name, archive / results_name)
    try:
        import nbformat
        from IPython import get_ipython
        from google.colab import _message
        reply = _message.blocking_request('get_ipynb', timeout_sec=30)
        if reply and reply.get('ipynb'):
            nbformat.write(nbformat.from_dict(reply['ipynb']), archive / f"{cfg['exp_id']}__{out.name}.ipynb")
    except Exception as exc:
        print('Notebook auto-copy unavailable; download the executed notebook:',type(exc).__name__)
    print('ARTIFACTS', out, '\nVERDICT', metrics.get('verdict', 'RECORDED'),
          '\nDownload the executed notebook; review before updating repo ledgers.', flush=True)


def accepted_assumption(asset):
    """J's explicit 2026-11-08 decision applies only to the original v9 bundle."""
    return (asset.get('ref') == 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
            and asset.get('version') == 9 and asset.get('source_version_id') == 21343139
            and asset.get('nist_gradient_free') is not False
            and asset.get('working_assumption') == dict(accepted_by='J', date='2026-11-08',
                basis='User directed retaining and using v9 while provenance questions remain open.'))


def require_assets(manifest):
    """Per-checkpoint provenance is required; a public licence alone is insufficient."""
    if not manifest.get('assets'):
        raise ValueError('asset manifest is empty')
    if manifest.get('ready_for_073') is False or manifest.get('pin_checks_ok') is False:
        raise ValueError('exp_072 preparation is not ready for exp_073; read its ATTACHMENTS.md')
    for asset in manifest['assets']:
        if isinstance(asset.get('version'), bool) or not isinstance(asset.get('version'), int) or asset['version'] < 1:
            raise ValueError(f"Pin an integer version: {asset.get('ref')}")
        if not accepted_assumption(asset) and (asset.get('review_status') != 'verified' or not asset.get('evidence')):
            raise ValueError(f"Review licence and provenance: {asset.get('ref')}")
        if asset.get('nist_gradient_free') is not True and not accepted_assumption(asset):
            raise ValueError(f"NIST provenance unresolved: {asset.get('ref')}")


def publish(folder, ref, title, *, api=None):
    """Colab-only publication; token is supplied by the generated loader, never printed."""
    if api is None:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
    folder = Path(folder)
    write_json(folder / 'dataset-metadata.json',
               dict(id=ref, title=title, licenses=[dict(name='other')]))
    # Kaggle 2.x uses the authenticated listing, as does tools/casmi_code.py.
    existing=[d for d in api.dataset_list(mine=True,search=ref.split('/')[-1]) or []
              if getattr(d,'ref',None)==ref]
    if not existing:
        api.dataset_create_new(str(folder), public=False, dir_mode='zip')
        action='create'
    else:
        api.dataset_create_version(str(folder), version_notes='Versioned experiment artifacts', dir_mode='zip')
        action='version'
    record=dict(verdict='PUBLICATION_REQUESTED',dataset_ref=ref,action=action,completed_version=None)
    write_json(folder/'publication.json',record)
    print('Publication requested:', ref, 'Record completed integer version before inference.')
    return record
