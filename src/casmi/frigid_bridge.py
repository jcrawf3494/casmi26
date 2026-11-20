"""exp_103/104: FRIGID unchanged and with an adapted MIST encoder, on the class 3 benchmark (Author: J).

FRIGID (coleygroup/FRIGID, Apache-2.0 code; checkpoints Apache-2.0 at Zenodo 23543494; MIST
encoders MIT at Zenodo 23303289) runs in its own Python 3.10 environment because its pins
(torch 2.6.0, numpy 1.26.4, transformers 4.56.2, ...) conflict with ours. This module builds that
environment, writes job files, calls ``frigid_driver.py`` and turns its output into proposals.

Unlike FRIGID's own benchmark script, which hands the decoder the TRUE formula, the deployable
level here uses our formula hypotheses. The decoder ladder:
  L1 true formula + true fingerprint (decoder ceiling, label-using diagnostic)
  L2 true formula + MIST fingerprint (encoder quality, label-using diagnostic)
  L3 our top formula hypotheses + MIST fingerprint (deployable)
Imported-model exposure is unknown: FRIGID's decoder pretrained on up to 230M structures and its
exclusion list is used only to define the frigid_excluded evaluation group.
Final keys are recomputed in OUR environment with RDKit 2026.03.3.
"""
from __future__ import annotations
from pathlib import Path
import codecs
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import numpy as np
import pandas as pd
from . import sprint_io as io

ION = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+', '[M-H2O+H]+': '[M-H2O+H]+',
       '[M+NH4]+': '[M+H3N+H]+', '[M-2H2O+H]+': '[M-H4O2+H]+'}


# FRIGID's pinned requirements do not import together (found by exp_103, 2026-11-17):
#  - safe-mol 0.1.13 imports GPT-2 docstring constants that transformers 4.56.2 no longer has, so
#    `import safe` in dlm/sampler.py fails. 0.1.14 changes only those docstring decorators (both
#    wheels compared), so it is installed over the pin.
#  - safe imports wandb 0.13.5, which needs pkg_resources; a uv venv has no setuptools.
# With both, every FRIGID import frigid_driver.py makes succeeds in a venv built from the pins.
VENV_FIXES = ('safe-mol==0.1.14', 'setuptools<81')


def _child_env(**extra):
    """Our environment for a FRIGID-venv process, with matplotlib set to the Agg backend.

    Colab sets MPLBACKEND=module://matplotlib_inline.backend_inline; the venv has no
    matplotlib_inline, so `import safe` (safe/viz.py imports pyplot) fails without this."""
    return {**os.environ, 'MPLBACKEND': 'Agg', **extra}


def _run(command, **kw):
    """Run a child process and relay its output, so the child's own error shows in the notebook.

    Colab does not display what a subprocess writes straight to the kernel's stdout or stderr."""
    command = [str(c) for c in command]
    print('$', ' '.join(command), flush=True)
    decode = codecs.getincrementaldecoder('utf-8')('replace'); tail = ''
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw) as p:
        while chunk := p.stdout.read1(1 << 16):
            text = decode.decode(chunk); sys.stdout.write(text); sys.stdout.flush(); tail = (tail + text)[-6000:]
    if p.returncode:
        raise RuntimeError(f'exit status {p.returncode} from: {" ".join(command)[:300]}\nLast output:\n{tail}')


def _download(url, target):
    target = Path(target)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True); tmp = target.with_name(target.name + '.part')
    print('download', url, '->', target, flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    os.replace(tmp, target)
    return target


def _probe(py):
    """Import FRIGID's stack in the venv; a broken environment fails here with its error shown."""
    probe = subprocess.run([str(py), '-c', 'import sys,importlib.metadata as m,torch,numpy,rdkit,safe;'
        "print(sys.version.split()[0],torch.__version__,numpy.__version__,rdkit.__version__,m.version('safe-mol'),m.version('transformers'))"],
        capture_output=True, text=True, env=_child_env())
    if probe.returncode:
        raise RuntimeError(f'FRIGID environment check failed:\n{probe.stderr[-6000:]}')
    return dict(zip(['python', 'torch', 'numpy', 'rdkit', 'safe-mol', 'transformers'], probe.stdout.strip().splitlines()[-1].split()))


def environment(cfg, paths):
    """Pinned FRIGID source archive, isolated venv, checkpoints kept on Drive between sessions."""
    from .class3_bench import locate
    root = Path(paths.SCRATCH) / 'frigid'; root.mkdir(parents=True, exist_ok=True)
    src = root / f'FRIGID-{cfg["frigid_commit"]}'
    if not src.exists():
        archive = _download(cfg['frigid_archive_url'], root / 'frigid_source.tar.gz')
        with tarfile.open(archive) as t:
            t.extractall(root, filter='data')
    py = root / 'venv' / 'bin' / 'python'
    if not py.exists():
        _run([sys.executable, '-m', 'pip', 'install', '-q', f'uv=={cfg["uv_version"]}'])
        _run([sys.executable, '-m', 'uv', 'python', 'install', cfg['frigid_python']])
        _run([sys.executable, '-m', 'uv', 'venv', '--python', cfg['frigid_python'], root / 'venv'])
        _run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', py, '-r', src / 'env' / 'requirements.txt'])
        _run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', py, '--no-deps', '-e', src])
    # Every call, so a venv built before a fix was added is repaired too; a no-op once installed.
    _run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', py, '--no-deps', *VENV_FIXES])
    versions = _probe(py)
    ckpt = locate(paths.WORK, cfg['checkpoint_dir']); ckpt.mkdir(parents=True, exist_ok=True)
    dlm = ckpt / 'DLM.ckpt'
    if not dlm.exists():
        bundle = _download(cfg['frigid_checkpoints_url'], ckpt / 'frigid_pretrained_checkpoints.tar.gz')
        with tarfile.open(bundle) as t:
            member = next(m for m in t.getmembers() if m.name.endswith('DLM.ckpt'))
            member.name = 'DLM.ckpt'; t.extract(member, ckpt, filter='data')
    mist = _download(cfg['mist_checkpoint_url'], ckpt / Path(cfg['mist_checkpoint_url']).name)
    return dict(python=str(py), src=str(src), dlm=str(dlm), mist=str(mist),
        versions=versions, sizes={p.name: p.stat().st_size for p in (dlm, mist)})


def spectra_payload(frame, cfg):
    """Our cache peaks with FRIGID ion names; unsupported ions (all negative mode) are dropped."""
    out = []
    frame = frame.assign(n=frame.ms2_mzs.map(len)).sort_values('n', ascending=False, kind='stable')
    for r in frame.itertuples(index=False):
        if r.adduct in ION:
            out.append(dict(mz=[float(x) for x in r.ms2_mzs], inten=[float(x) for x in r.ms2_normalized_intensities],
                ion=ION[r.adduct], instrument=cfg['instrument_map'].get(r.instrument, 'Unknown (LCMS)')))
    return out[:cfg['max_spectra']]


def benchmark_jobs(bench, answers, cfg):
    truth = answers.set_index('molecule_id'); jobs = []; unsupported = 0
    ids = list(bench.queries.molecule_id)[:cfg['molecules_limit'] or None]
    for mid in ids:
        spectra = spectra_payload(bench.frame(mid), cfg)
        if not spectra:
            unsupported += 1; continue
        base = dict(molecule_id=mid, spectra=spectra, n_required=cfg['n_required'], max_attempts=cfg['max_attempts'])
        if 1 in cfg['levels']:
            jobs.append(dict(base, level=1, formula=truth.at[mid, 'formula'], weight=1., smiles=truth.at[mid, 'smiles']))
        if 2 in cfg['levels']:
            jobs.append(dict(base, level=2, formula=truth.at[mid, 'formula'], weight=1., smiles=truth.at[mid, 'smiles']))
        if 3 in cfg['levels']:
            hyp = bench.formulas(mid)[:cfg['hypotheses']]
            if hyp:
                w = np.exp(np.array([h[1] for h in hyp])); w = w / w.sum()
                jobs += [dict(base, level=3, formula=f, weight=float(x), smiles=None) for (f, _), x in zip(hyp, w)]
    return jobs, unsupported


def settings_for(env, cfg, work, **extra):
    return dict(frigid_src=env['src'], dlm_checkpoint=env['dlm'], mist_checkpoint=env['mist'], seed=cfg['seed'],
        work=str(work), mass_ppm=cfg['subformula_ppm'], magma_modulo=2048, max_peaks=cfg['mist_max_peaks'],
        fp_bits=4096, fp_radius=2, fp_threshold=cfg['fp_threshold'], batch_size=cfg['batch_size'],
        softmax_temp=cfg['softmax_temp'], randomness=cfg['randomness'], **extra)


def driver(env, mode, settings, out, prefix=''):
    path = Path(out) / f'{prefix}{mode}_settings.json'; io.write_json(path, settings)
    script = Path(__file__).with_name('frigid_driver.py')
    _run([env['python'], script, mode, path], cwd=env['src'], env=_child_env(PYTHONPATH=str(Path(env['src']) / 'src')))


def to_proposals(rows, tag):
    out = []
    for r in rows:
        for i, (s, sim) in enumerate(zip(r.get('smiles', []), r.get('similarities', []))):
            out.append(dict(molecule_id=r['molecule_id'], smiles=s, proposer=f'{tag}_L{r["level"]}',
                proposer_score=float(sim) + float(np.log(max(r['weight'], 1e-6))), formula_hypothesis=r['formula'], position=i))
    frame = pd.DataFrame(out, columns=['molecule_id', 'smiles', 'proposer', 'proposer_score', 'formula_hypothesis', 'position'])
    frame = frame.sort_values(['molecule_id', 'proposer', 'proposer_score', 'position'], ascending=[True, True, False, True], kind='stable')
    frame['proposer_rank'] = frame.groupby(['molecule_id', 'proposer']).cumcount() + 1
    return frame


def generation(cfg, paths, out, tag, encoder_state=None):
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages
    # The judge run is only read by the reporting tail, so check it (and the benchmark) before
    # the FRIGID environment download and hours of generation.
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES})
    bench = Bench(runs['benchmark']); answers = bench.answers(); env = environment(cfg, paths)
    jobs, unsupported = benchmark_jobs(bench, answers, cfg)
    job_path = Path(out) / 'jobs.jsonl'; job_path.write_text(''.join(json.dumps(j) + '\n' for j in jobs))
    output = Path(out) / 'generated.jsonl'
    driver(env, 'generate', settings_for(env, cfg, Path(paths.SCRATCH) / 'frigid_work', jobs=str(job_path), output=str(output),
        encoder_state=encoder_state), out)
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    if len(rows) < len(jobs):
        raise RuntimeError(f'driver finished {len(rows)} of {len(jobs)} jobs; rerun with resume_run')
    proposals = to_proposals(rows, tag); molecules = len({j['molecule_id'] for j in jobs})
    info = {}
    for level in cfg['levels']:
        sub = [r for r in rows if r['level'] == level]
        info[f'{tag}_L{level}'] = dict(kind='generator', deployable=level == 3, uses_labels=level < 3,
            seconds=float(sum(r.get('seconds', 0) for r in sub)), molecules=molecules, imported_exposure='unknown')
    l2 = [r['fp_tanimoto_to_truth'] for r in rows if r['level'] == 2 and 'fp_tanimoto_to_truth' in r]
    extra = dict(environment=env, unsupported_molecules=unsupported, jobs=len(jobs),
        mist_fp_tanimoto_mean=float(np.mean(l2)) if l2 else None, empty_jobs=sum(1 for r in rows if not r.get('smiles')))
    return bench, proposals, info, extra


def frigid_unchanged(cfg, paths, out):
    from .class3_eval import stage_report
    _, proposals, info, extra = generation(cfg, paths, out, 'frigid')
    return stage_report(cfg, paths, out, 'frigid', proposals, info, extra)


def finetune_jobs(bench, cfg):
    mol = bench.cache.mol; keys = mol.loc[mol.role.eq('train'), 'key'].to_numpy().copy()
    np.random.default_rng(cfg['seed']).shuffle(keys)
    keys = [k for k in keys if k in bench.cache.groups][:cfg['train_molecules']]
    bench.assert_disjoint(keys, 'MIST adaptation set')
    from .class3_bench import cache_frame
    lines = []
    for k in keys:
        spectra = spectra_payload(cache_frame(bench.cache, bench.cache.groups[k]), cfg)
        if spectra:
            lines.append(dict(name=k, formula=bench.cache.by_key.at[k, 'formula'], smiles=bench.cache.by_key.at[k, 'smiles'], spectra=spectra))
    cut = max(1, int(len(lines) * cfg['validation_fraction']))
    return lines[cut:], lines[:cut]


def frigid_adapted(cfg, paths, out):
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages
    from .class3_eval import stage_report
    # exp_103's completed run is only read after generation; resolve it (with the benchmark and
    # the judge) before the MIST fine-tune, which costs GPU hours.
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES, 'frigid': ('complete.json',)})
    out = Path(out); bench = Bench(runs['benchmark']); env = environment(cfg, paths)
    state = out / 'mist_adapted.pt'
    if not state.exists():
        train, valid = finetune_jobs(bench, cfg)
        for name, lines in (('train', train), ('valid', valid)):
            (out / f'finetune_{name}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))
        driver(env, 'finetune', settings_for(env, cfg, Path(paths.SCRATCH) / 'frigid_finetune', train=str(out / 'finetune_train.jsonl'),
            valid=str(out / 'finetune_valid.jsonl'), strategy=cfg['finetune_strategy'], lr=cfg['lr'], weight_decay=cfg['weight_decay'],
            steps=cfg['steps'], batch=cfg['batch'], validate_every=cfg['validate_every'], state_out=str(state), log_out=str(out / 'finetune_log.json')), out)
    _, proposals, info, extra = generation(cfg, paths, out, 'frigid_adapted', encoder_state=str(state))
    unchanged = io.read_json(runs['frigid'] / 'complete.json')['metrics']
    extra.update(finetune=io.read_json(out / 'finetune_log.json'), unchanged_mist_fp_tanimoto_mean=unchanged.get('mist_fp_tanimoto_mean'))
    return stage_report(cfg, paths, out, 'frigid_adapted', proposals, info, extra)
