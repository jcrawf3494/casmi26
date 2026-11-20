"""exp_131: FRIGID + adapted MIST as an offline Kaggle Dataset, checked offline before publishing (Author: J).

Kaggle submission runs have no internet, and FRIGID needs its own Python 3.10 with pins that
conflict with ours (torch 2.6.0, numpy 1.26.4, transformers 4.56.2). So the package carries:

  exp131_python.tar.gz          a relocatable CPython 3.10 (the uv-managed build exp_103/104 used)
  exp131_wheels.tar             every wheel FRIGID's requirements resolve to, plus VENV_FIXES
  exp131_frigid_source.tar.gz   the pinned FRIGID source (Apache-2.0), imported through PYTHONPATH
  exp131_frigid_dlm.ckpt        FRIGID decoder (Zenodo 23543494, Apache-2.0)
  exp131_mist_msg_aug.ckpt      MIST encoder (Zenodo 23303289, MIT)
  exp131_mist_adapted.pt        J's exp_104 adapted encoder state (best validation step)
  exp131_selection.json         exp_130's chosen arm, gate and promotion rule (if exp_130 ran)
  exp131_package.json           what is inside, sizes, versions, where each file came from

Before publishing, ``offline_environment`` rebuilds the venv from the package with
``pip --no-index`` (exactly the Kaggle path) and one benchmark job is generated with it.
"""
from __future__ import annotations
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tarfile
import time
from . import sprint_io as io

REVISION = 1
FILES = dict(python='exp131_python.tar.gz', wheels='exp131_wheels.tar', source='exp131_frigid_source.tar.gz',
             dlm='exp131_frigid_dlm.ckpt', mist='exp131_mist_msg_aug.ckpt', state='exp131_mist_adapted.pt',
             selection='exp131_selection.json', manifest='exp131_package.json')
REQUIRED = ('python', 'wheels', 'source', 'dlm', 'mist', 'state', 'manifest')


def _tar(target, source, arcname, mode):
    with tarfile.open(target, mode) as t:
        t.add(source, arcname=arcname)
    return target


def _extract(archive, target):
    with tarfile.open(archive) as t:
        t.extractall(target, filter='data')


def check_package(folder):
    folder = Path(folder)
    missing = [FILES[k] for k in REQUIRED if not (folder / FILES[k]).exists()]
    if missing:
        raise FileNotFoundError(f'{folder} is missing {missing}: attach the complete casmi26-frigid package')
    return io.read_json(folder / FILES['manifest'])


def find_package(input_root):
    found = sorted({p.parent for p in Path(input_root).rglob(FILES['manifest'])})
    if len(found) != 1:
        raise FileNotFoundError(f'Attach exactly one FRIGID package Dataset (found {[str(p) for p in found]})')
    return found[0]


def offline_environment(package, scratch):
    """Same dict as frigid_bridge.environment(), built with no network from an attached package."""
    from .frigid_bridge import _run, _probe, VENV_FIXES, _child_env
    package = Path(package); manifest = check_package(package)
    root = Path(scratch) / 'exp131_frigid_offline'; root.mkdir(parents=True, exist_ok=True)
    for key, name in (('python', 'python'), ('source', 'frigid_source'), ('wheels', 'wheels')):
        if not (root / name).exists():
            print('extract', FILES[key], flush=True); _extract(package / FILES[key], root)
    interpreter = root / 'python' / 'bin' / f"python{manifest['python_minor']}"
    venv = root / 'venv'; py = venv / 'bin' / 'python'; src = root / 'frigid_source'
    if not py.exists():
        _run([interpreter, '-m', 'venv', venv], env=_child_env())
        pip = [py, '-m', 'pip', 'install', '--no-index', '--find-links', root / 'wheels', '-q']
        _run(pip + ['-r', src / 'env' / 'requirements.txt'], env=_child_env())
        _run(pip + ['--no-deps', *VENV_FIXES], env=_child_env())
    versions = _probe(py)
    if versions != manifest['versions']:
        raise RuntimeError(f'offline FRIGID environment {versions} differs from the packaged one {manifest["versions"]}')
    files = {k: package / FILES[k] for k in ('dlm', 'mist', 'state')}
    return dict(python=str(py), src=str(src), dlm=str(files['dlm']), mist=str(files['mist']), encoder_state=str(files['state']),
                versions=versions, sizes={p.name: p.stat().st_size for p in files.values()}, offline=True)


def build(cfg, paths, out):
    """Colab, internet on: assemble the package from the exp_103/104 environment, check it offline, publish."""
    from . import frigid_bridge as fb
    from .class3_bench import Bench, BENCH_FILES, require_stages, upstream
    started = time.monotonic(); out = Path(out)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'frigid_adapted': ('mist_adapted.pt', 'complete.json')})
    selection = None
    if cfg.get('frigid_fast_run'):
        selection = upstream(cfg, paths, 'frigid_fast') / 'exp130_selection.json'
        if not selection.exists():
            raise FileNotFoundError(f'{selection} not found: exp_130 chose no arm, or frigid_fast_run is wrong')
    env = fb.environment(cfg, paths)
    package = out / 'exp131_package'; package.mkdir(parents=True, exist_ok=True)
    src = Path(env['src']); py = Path(env['python'])
    # 1. The interpreter uv installed (python-build-standalone, relocatable).
    found = subprocess.run([sys.executable, '-m', 'uv', 'python', 'find', cfg['frigid_python']], capture_output=True, text=True, check=True)
    interpreter_root = Path(found.stdout.strip()).resolve().parents[1]
    if not (package / FILES['python']).exists():
        print('pack interpreter', interpreter_root, flush=True)
        _tar(package / FILES['python'], interpreter_root, 'python', 'w:gz')
    # 2. Wheels for every pinned requirement and the two fixes, built by the venv's own pip.
    wheels = Path(paths.SCRATCH) / 'exp131_wheels' / 'wheels'
    if not (package / FILES['wheels']).exists():
        wheels.mkdir(parents=True, exist_ok=True)
        fb._run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', py, f"pip=={cfg['pip_version']}"])
        fb._run([py, '-m', 'pip', 'wheel', '-q', '-w', wheels, '-r', src / 'env' / 'requirements.txt'], env=fb._child_env())
        fb._run([py, '-m', 'pip', 'wheel', '-q', '--no-deps', '-w', wheels, *fb.VENV_FIXES], env=fb._child_env())
        _tar(package / FILES['wheels'], wheels, 'wheels', 'w')
    # 3. Source and weights.
    if not (package / FILES['source']).exists():
        _tar(package / FILES['source'], src, 'frigid_source', 'w:gz')
    for key, origin in (('dlm', env['dlm']), ('mist', env['mist']), ('state', runs['frigid_adapted'] / 'mist_adapted.pt')):
        if not (package / FILES[key]).exists():
            shutil.copy2(origin, package / FILES[key])
    if selection is not None:
        shutil.copy2(selection, package / FILES['selection'])
    manifest = dict(exp_id=cfg['exp_id'], revision=REVISION, python_minor=cfg['frigid_python'], versions=env['versions'],
                    frigid_commit=cfg['frigid_commit'], venv_fixes=list(fb.VENV_FIXES),
                    origins=dict(dlm=cfg['frigid_checkpoints_url'], mist=cfg['mist_checkpoint_url'],
                                 state=str(runs['frigid_adapted'] / 'mist_adapted.pt'), selection=str(selection) if selection else None,
                                 source=cfg['frigid_archive_url'], interpreter=str(interpreter_root)),
                    licences=dict(frigid='Apache-2.0 (code and DLM checkpoint)', mist='MIT (encoder checkpoint)',
                                  state="J's exp_104 adaptation of the MIT MIST encoder"),
                    sizes={p.name: p.stat().st_size for p in sorted(package.iterdir()) if p.is_file()})
    io.write_json(package / FILES['manifest'], manifest)
    # 4. The Kaggle path, offline: fresh venv from the package with pip --no-index, then one real job.
    check = Path(paths.SCRATCH) / 'exp131_offline_check'; shutil.rmtree(check, ignore_errors=True)
    offline = offline_environment(package, check)
    smoke = smoke_test(offline, Bench(runs['benchmark']), cfg, out)
    if not smoke['structures']:
        raise RuntimeError(f'offline FRIGID produced no structures in the smoke job: {smoke}')
    publication = None
    if cfg['publish']:
        # dataset-metadata.json is the name Kaggle's API requires; publication.json is moved out.
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(package, f"{owner}/{cfg['package_dataset']}", cfg['dataset_title'], api=api)
        if (package / 'publication.json').exists():
            shutil.move(package / 'publication.json', out / 'exp131_publication.json')
    return dict(verdict='PACKAGE_PUBLICATION_REQUESTED' if publication else 'PACKAGE_BUILT', package=str(package),
                manifest=manifest, offline_versions=offline['versions'], smoke=smoke, publication=publication,
                seconds=time.monotonic() - started)


def smoke_test(env, bench, cfg, out):
    """One L3 job for the first benchmark molecule with a hypothesis, through the offline venv."""
    from . import frigid_bridge as fb
    jobs, _ = fb.benchmark_jobs(bench, bench.answers(), dict(cfg, levels=[3], hypotheses=1, molecules_limit=cfg['smoke_molecules']))
    jobs = jobs[:1]
    if not jobs:
        raise RuntimeError('no benchmark molecule has a supported spectrum and a formula hypothesis')
    folder = Path(out) / 'exp131_smoke'; folder.mkdir(parents=True, exist_ok=True)
    job_path = folder / 'exp131_smoke_jobs.jsonl'; job_path.write_text(json.dumps(jobs[0]) + '\n')
    output = folder / 'exp131_smoke_generated.jsonl'; output.unlink(missing_ok=True)
    fb.driver(env, 'generate', fb.settings_for(env, cfg, folder / 'work', jobs=str(job_path), output=str(output),
              encoder_state=env['encoder_state']), folder, prefix='exp131_smoke_')
    row = json.loads(output.read_text().splitlines()[0])
    return dict(molecule_id=row['molecule_id'], formula=row['formula'], structures=len(row.get('smiles', [])),
                seconds=row.get('seconds'), error=row.get('error'))
