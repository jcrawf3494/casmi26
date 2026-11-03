"""CPU packaging of our existing weights; no retraining, upload, or competition submit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import datetime as dt
import os
import shutil
import tempfile
import time
import zipfile
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from . import forward_finish as ff, inverse_model as im, forward_model as fm


def copy_atomic(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.partial')
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


# The ZIP epoch. Used as every entry's timestamp unless `fragment_keep_mtime` is set; see below.
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def read_fragment(path, keep_mtime=False):
    """One saved vocabulary's bytes, and the timestamp to record for its ZIP entry.

    Reading the modification time costs a SECOND round trip to the mount for every file, and on
    the measured Drive mount round trips are the entire cost of this step. Nothing reads these
    timestamps: `DeploymentBank` looks entries up by name and uses only `mass`, `features`, `raw`
    and `censored` from inside each `.npz`. So the default records the ZIP epoch and makes one
    request per file; `fragment_keep_mtime` restores the original times at twice the requests.
    """
    if keep_mtime:
        return path.read_bytes(), time.localtime(path.stat().st_mtime)[:6]
    return path.read_bytes(), FIXED_TIME


def read_fragments(fragments, workers, batch, keep_mtime=False):
    """`(path, (bytes, mtime))` in the given order, with `workers` reads outstanding at once.

    Serial reads of the 81k-file bank over the Drive mount ran at about 1.3 files/s, which is
    roughly 17 hours. Each file is a few kilobytes, so that wait is per-file round-trip latency
    rather than bandwidth, and concurrent readers remove it. Order is preserved and the bytes are
    untouched, so the archive this feeds is the same archive a serial pass would have written.
    Reads run in batches so that only `batch` files are held in memory at a time.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(fragments), batch):
            window = fragments[start:start + batch]
            yield from zip(window, pool.map(lambda path: read_fragment(path, keep_mtime), window))


def probe_read_rate(pending, cfg):
    """Files per second measured on files this run has NOT read yet, or None if there are none.

    Samples the END of the pending list, because staging walks it in order, so the tail is the
    part the mount has not already served and cached. A rate measured on the head of the list is a
    cache rate: an earlier benchmark of mine did exactly that and over-reported by two orders of
    magnitude. The result is printed as an estimate and nothing branches on it.
    """
    sample = pending[-int(cfg['fragment_probe']):]
    if not sample:
        return None
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=int(cfg['fragment_read_workers'])) as pool:
        list(pool.map(lambda path: len(path.read_bytes()), sample))
    seconds = time.perf_counter() - start
    return len(sample) / seconds if seconds > 0 else None


def stage_fragments(fragments, cfg, progress):
    """Copy the bank to local VM disk, skipping whatever is already there, and return local paths.

    Resumable by design. The mount serves these files at a few per second however many readers
    ask, so a disconnect two thirds of the way through must not mean starting over: existence
    checks on local disk are instant, so re-running this simply continues. The whole bank is about
    115 MB, so local disk is never the constraint.
    """
    staging = Path(cfg['fragment_staging_dir'])
    staging.mkdir(parents=True, exist_ok=True)
    pending = [path for path in fragments if not (staging / path.name).exists()]
    print(f'  {len(fragments) - len(pending)} of {len(fragments)} already on local disk; '
          f'{len(pending)} still to fetch from Drive', flush=True)
    if pending:
        rate = probe_read_rate(pending, cfg)
        if rate:
            print(f'  measured {rate:.1f} files/s on untouched files, so roughly '
                  f'{len(pending) / rate / 60:.0f} min for the rest. If this cell is interrupted, '
                  'run it again and it resumes from what is already staged.', flush=True)
        stream = read_fragments(pending, int(cfg['fragment_read_workers']),
                                int(cfg['fragment_read_batch']),
                                bool(cfg.get('fragment_keep_mtime', False)))
        for path, (data, _) in progress(stream, total=len(pending),
                                        desc='Stage fragment bank to local disk'):
            target = staging / path.name
            temporary = target.with_name(path.name + '.partial')
            temporary.write_bytes(data)
            os.replace(temporary, target)
    return [staging / path.name for path in fragments]


def pack_fragments(fragments, cfg, progress):
    """The staged bank as a ZIP on local VM disk; the caller copies it to Drive once.

    Reads are local by the time this runs, and the single large copy to Drive at the end replaces
    81,048 small writes over the mount. Entries keep their names, order, bytes and `ZIP_STORED`,
    and nothing is compressed, digested or renamed (rules.md §0.9).
    """
    for path in fragments:
        if len(path.stem) != 14 or not path.stem.isalpha():
            raise ValueError('Unexpected fragment filename: ' + path.name)
    staged = Path(tempfile.mkdtemp(prefix='exp_052_fragments_')) / 'saved_fragments.zip'
    stream = read_fragments(fragments, int(cfg['fragment_read_workers']),
                            int(cfg['fragment_read_batch']),
                            bool(cfg.get('fragment_keep_mtime', False)))
    with zipfile.ZipFile(staged, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path, (data, modified) in progress(stream, total=len(fragments),
                                               desc='Package original saved fragment vocabulary'):
            archive.writestr(zipfile.ZipInfo(path.name, date_time=modified), data)
    return staged


def stable_listing(folder, suffix, cfg, label):
    """Names in `folder` ending with `suffix`, read until the mount gives a settled answer.

    The Drive mount enumerates a large directory lazily. A cold read of the 81k-entry fragment
    bank has returned **zero** names while the identical read minutes later returned all 81,048,
    so one empty or still-growing listing is a fact about the mount, not about the folder, and
    must never be reported as a missing bank. This reads the directory until
    `listing_confirmations` consecutive reads agree on a non-empty set, waiting
    `listing_retry_seconds` between tries, and prints every count it saw so a slow mount is
    visible rather than silent. It raises only after `listing_attempts` reads have failed to
    settle, which is the one case that really does mean the folder is missing or empty.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'{label}: not a directory: {folder}')
    previous, agreed, counts = None, 0, []
    for attempt in range(1, int(cfg['listing_attempts']) + 1):
        try:
            names = sorted(name for name in os.listdir(folder) if name.endswith(suffix))
        except OSError as error:
            # The mount can refuse to enumerate a large folder outright (Colab returned EIO on the
            # 81k-entry bank). Record it and keep trying; the caller decides what to do if it never
            # succeeds, because for the bank there is a listing-free route and for small folders
            # there is not.
            counts.append(f'errno {error.errno}')
            time.sleep(cfg['listing_retry_seconds'])
            continue
        counts.append(len(names))
        agreed = agreed + 1 if names and names == previous else (1 if names else 0)
        previous = names
        if agreed >= int(cfg['listing_confirmations']):
            print(f'  {label}: {len(names)} entries, settled after {attempt} reads {counts}', flush=True)
            return [folder / name for name in names]
        time.sleep(cfg['listing_retry_seconds'])
    raise FileNotFoundError(f'{label}: {folder} did not settle to a non-empty listing in '
                            f'{attempt} reads; counts seen {counts}. The mount may be cold — '
                            'list the folder in a cell and rerun, or raise listing_attempts.')


def open_export(paths, cfg, stamp):
    parent = ff.inside(paths.CKPTS, cfg['parent_relative'])
    source = ff.inside(paths.CKPTS, cfg['source_relative'])
    replay = ff.inside(paths.CKPTS, cfg['replay_relative'])
    original = parent / 'casmi26-wildcard-sudoku'
    old = ff.read_json(original / 'wildcard_meta.json')
    source_id = ff.read_json(source / 'run_identity.json')
    replay_id = ff.read_json(replay / 'run_identity.json')
    selected = ff.read_json(replay / 'selected_policy.json')
    if source_id['code_stamp'] != cfg['expected_source_version'] or source_id['config']['exp_id'] != 'exp_050':
        raise ValueError('Expected the completed original 050 model')
    if source_id['config']['parent_relative'] != cfg['parent_relative']:
        raise ValueError('050 was trained against a different parent')
    if replay_id['config']['source_relative'] != cfg['source_relative'] or replay_id['config']['parent_relative'] != cfg['parent_relative']:
        raise ValueError('Replay/source lineage mismatch')
    if old['config']['training_seeds'] != cfg['final_seeds']:
        raise ValueError('Export both reviewed seeds')
    if old.get('external_assets') != cfg['external_assets'] or source_id['config']['external_assets'] != cfg['external_assets']:
        raise ValueError('External asset declaration mismatch')
    if selected['common_fusion'] != dict(mode='independent', lead=1):
        raise ValueError('Expected the reviewed independent-library lead-1 policy')
    if selected['choices']['learned']['weight'] != .5 or selected['choices']['uniform']['weight'] != .25:
        raise ValueError('Expected calibration-selected learned .5 and uniform .25, not NP-selected .25 learned')
    summary = ff.read_json(source / 'forward_training/training_summary.json')
    if not summary.get('excludes_all_np_report_identities') or summary['history'][-1]['step'] != source_id['config']['forward_steps']:
        raise ValueError('Incomplete or unverified own forward training')
    name = dt.datetime.now(ZoneInfo(cfg['timezone'])).strftime('%Y%m%d-%H%M')
    out = Path(paths.CKPTS) / cfg['exp_id'] / cfg['revision'] / name
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(config=cfg, code_version=stamp,
                    input_paths=dict(parent=str(parent), source=str(source), replay=str(replay)))
    marker = out / 'run_identity.json'
    if marker.exists() and ff.read_json(marker) != identity:
        raise ValueError('A different export exists this minute; use a new timestamp')
    ff.atomic_json(identity, marker)
    folder = out / cfg['dataset_slug']
    folder.mkdir(exist_ok=True)
    return dict(paths=paths, cfg=cfg, parent=parent, source=source, replay=replay, original=original,
                model_cfg=old['config'], forward_cfg=source_id['config'], replay_cfg=replay_id['config'],
                selected=selected, summary=summary, out=out, folder=folder, started=time.perf_counter())


def readable(path, action, attempts=4):
    """`action(path)`, retried through transient mount errors; None if it never succeeds.

    Opening a named file keeps working on a mount that will not enumerate its directory, but a
    single attempt can still fail, so every direct read on the bank goes through this.
    """
    for attempt in range(attempts):
        try:
            return action(path)
        except OSError:
            time.sleep(1 + attempt)
    return None


def keys_from_records(source, cfg, progress):
    """Every candidate key exp_050 recorded, read without enumerating the fragment bank.

    The Drive mount can refuse to enumerate the 81k-entry bank at all, returning EIO rather than
    a short listing, and no amount of retrying a listing fixes that. exp_050's own per-query
    records name every candidate it scored and live in directories of a few hundred files, so the
    bank's contents can be *derived* instead of listed, and each file then opened by name.
    """
    keys = set()
    for label in ('calibration', 'np_report'):
        for proxy in ('C1', 'C2', 'C3'):
            unary = source / label / proxy / 'unary'
            if not unary.is_dir():
                print(f'  {label}/{proxy}: absent, skipped', flush=True)
                continue
            records = stable_listing(unary, '.json', cfg, f'{label}/{proxy} candidate records')
            read = lambda path: [state['key'] for state in ff.read_json(path)['states']]
            with ThreadPoolExecutor(max_workers=int(cfg['fragment_read_workers'])) as pool:
                for part in progress(pool.map(lambda path: readable(path, read), records),
                                     total=len(records), desc=f'{label}/{proxy} candidate records'):
                    if part is None:
                        raise OSError(f'Unreadable candidate record under {unary}')
                    keys.update(part)
            print(f'  {label}/{proxy}: {len(records)} records, {len(keys)} keys so far', flush=True)
    return {key for key in keys if isinstance(key, str) and len(key) == 14 and key.isalpha()}


def bank_fragments(ctx, progress):
    """The bank's paths and the count to insist on, by listing it or by deriving it.

    A real listing is preferred and `fragment_minimum` then guards against a listing that settled
    short. When the mount will not enumerate the folder at all, the derived set is authoritative,
    so it replaces that configured count — and says so, rather than quietly lowering the bar.
    """
    bank = ctx['source'] / 'forward_fragments'
    cfg = ctx['cfg']
    try:
        return stable_listing(bank, '.npz', cfg, 'original 050 forward_fragments'), cfg.get('fragment_minimum')
    except OSError as error:
        print('  the mount will not enumerate the bank:', error, flush=True)
    derived = keys_from_records(ctx['source'], cfg, progress)
    candidates = [bank / (key + '.npz') for key in sorted(derived)]
    with ThreadPoolExecutor(max_workers=int(cfg['fragment_read_workers'])) as pool:
        here = list(pool.map(lambda path: bool(readable(path, Path.is_file)), candidates))
    fragments = [path for path, ok in zip(candidates, here) if ok]
    print(f'  derived {len(derived)} scored structures; {len(fragments)} have a saved vocabulary, '
          f'{len(derived) - len(fragments)} do not. fragment_minimum becomes {len(fragments)}, '
          'the derived count, in place of the configured listing-based one.', flush=True)
    if not fragments:
        raise FileNotFoundError(f'No saved vocabularies found under {bank}; refusing to package '
                                'an empty bank')
    return fragments, len(fragments)


def package(ctx, progress):
    import torch
    out, old = ctx['folder'], ctx['original']
    # Invalidate a partially overwritten manifest before copying any file.
    marker = out / 'comparison_meta.json'
    if marker.exists():
        marker.unlink()
    files = [(old / 'wildcard_pool.parquet', out / 'wildcard_pool.parquet'),
             (Path(ctx['paths'].CKPTS) / 'exp_004/canonical_keys.parquet', out / 'canonical_keys.parquet'),
             (ctx['source'] / 'forward_training/best.pt', out / 'forward.pt')]
    for seed in ctx['cfg']['final_seeds']:
        files.extend([(old / f'weights_{seed}.pt', out / f'screen_{seed}.pt'),
                      (old / f'vectors_{seed}.npy', out / f'vectors_{seed}.npy')])
    for source, target in progress(files, desc='Copy existing own assets'):
        copy_atomic(source, target)
    for seed in progress(ctx['cfg']['final_seeds'], desc='Extract final model states from resumes'):
        checkpoint = torch.load(ctx['parent'] / f'seed_{seed}/resume.pt', map_location='cpu', weights_only=False)
        if checkpoint['step'] != ctx['model_cfg']['steps']:
            raise ValueError('Final checkpoint has not reached the reviewed training step')
        model = im.make_model(ctx['model_cfg'])
        model.load_state_dict(checkpoint['model'], strict=True)
        path = out / f'final_{seed}.pt'
        torch.save(model.state_dict(), path.with_suffix('.partial.pt'))
        os.replace(path.with_suffix('.partial.pt'), path)
        del checkpoint, model
    with np.load(old / 'graphs/offsets.npz', allow_pickle=False) as offsets:
        valid = offsets['valid']
        np.save(out / 'valid.npy', valid)
    pool = pd.read_parquet(out / 'wildcard_pool.parquet', columns=['canonical_key', 'smiles', 'mass'])
    if len(valid) != len(pool) or not pool.mass.is_monotonic_increasing or not pool.canonical_key.is_unique:
        raise ValueError('Original pool validity/order contract mismatch')
    for seed in ctx['cfg']['final_seeds']:
        v = np.load(out / f'vectors_{seed}.npy', mmap_mode='r', allow_pickle=False)
        if v.shape != (len(pool), ctx['model_cfg']['width']):
            raise ValueError('Original vector rows do not match the pool')
    # A listing can settle on a PARTIAL answer, which a short bank would hide until deployment.
    # The observed bank holds 81,048 vocabularies; set fragment_minimum to None to accept any.
    fragments, least = bank_fragments(ctx, progress)
    if least is not None and len(fragments) < int(least):
        raise FileNotFoundError(f'Only {len(fragments)} of at least {least} saved vocabularies '
                                'were found; refusing to package a short bank')
    local = stage_fragments(fragments, ctx['cfg'], progress)
    staged = pack_fragments(local, ctx['cfg'], progress)
    copy_atomic(staged, out / 'saved_fragments.zip')
    os.remove(staged)
    ctx['pool_rows'] = len(pool)
    ff.atomic_json(dict(training=ctx['summary'], original_parent=str(ctx['parent']),
        original_forward=str(ctx['source']), replay=str(ctx['replay']), selection=ctx['selected'],
        eligibility='Own competition-trained weights, registered COCONUT structures. Private own dataset only. No competitor artifacts.',
        new_fragment_policy='Original saved arrays preserved; uncached structures use fixed-seed ring sampling, with identical feature dimensions and limits.'), out / 'provenance.json')
    print('Copied model states, pool, valid mask, screening vectors and', len(fragments), 'fragment vocabularies.')


def verify_saved_scores(ctx, progress):
    """Small numerical parity check against completed 050v2 scores, not a new CV run."""
    import torch
    import pyarrow.parquet as pq
    sources = stable_listing(ctx['replay'] / 'scores/calibration/C2', '.json', ctx['cfg'],
                             'completed 050 v2 calibration score cache')
    chosen = next((p for p in sources if len(ff.read_json(p)['keys']) >= ctx['cfg']['parity_candidates']), None)
    if chosen is None:
        raise ValueError('No nonempty calibration score record')
    saved = ff.read_json(chosen)
    node = ff.read_json(ctx['source'] / 'calibration/C2/unary' / chosen.name)
    rows = node['states'][:ctx['cfg']['parity_candidates']]
    if [r['key'] for r in node['states']] != saved['keys']:
        raise ValueError('Saved scores and candidate identities do not align')
    wanted = set(saved['query_rows'])
    columns = ['precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev', 'ionization_mode']
    parts, offset = [], 0
    for batch in progress(pq.ParquetFile(ctx['paths'].TRAIN_PARQUET).iter_batches(
            batch_size=ctx['cfg']['read_batch_rows'], columns=columns), desc='Find recorded calibration spectra for parity'):
        indexes = np.arange(offset, offset + batch.num_rows)
        mask = np.isin(indexes, list(wanted))
        if mask.any():
            frame = batch.to_pandas().loc[mask].copy()
            frame['row_id'] = indexes[mask]
            parts.append(frame)
        offset += batch.num_rows
        if offset > max(wanted):
            break
    frame = pd.concat(parts).set_index('row_id').loc[saved['query_rows']]
    queries = list(frame.itertuples(index=False))
    finals = []
    for seed in ctx['cfg']['final_seeds']:
        model = im.make_model(ctx['model_cfg'])
        model.load_state_dict(torch.load(ctx['folder'] / f'final_{seed}.pt', map_location='cpu', weights_only=True), strict=True)
        finals.append(model.eval())
    forward = fm.make_model(ctx['forward_cfg'])
    forward.load_state_dict(torch.load(ctx['folder'] / 'forward.pt', map_location='cpu', weights_only=True), strict=True)
    # Exercise the very same packaged-bank reader used on Kaggle.
    from .deployment_fragments import DeploymentBank
    check = dict(cfg={**ctx['replay_cfg'], 'inverse_batch': ctx['cfg']['parity_candidates'],
                      'forward_batch': ctx['cfg']['parity_candidates']}, model_cfg=ctx['model_cfg'],
                 forward_cfg=ctx['forward_cfg'], device='cpu', finals=finals, forward=forward.eval(),
                 bank=DeploymentBank(ctx['folder'] / 'saved_fragments.zip', ctx['out'] / 'parity_fragments', ctx['forward_cfg'], ctx['cfg']['seed']))
    graphs = [im.graph(r['smiles']) for r in rows]
    inverse = ff.inverse_scores(check, im.spectrum(queries, ctx['model_cfg']), graphs)
    values, used = ff.forward_scores(check, queries, rows, graphs)
    actual = np.column_stack([inverse, values])
    check['bank'].archive.close()
    expected = np.asarray(saved['scores'], np.float32)[:len(rows)]
    difference = float(np.max(abs(actual - expected)))
    passed = bool(np.allclose(actual, expected, atol=ctx['cfg']['parity_atol'], rtol=ctx['cfg']['parity_rtol']))
    record = dict(passed=passed, max_absolute_difference=difference, candidates=len(rows), spectra=used,
                  source_record=str(chosen), scope='Raw score parity, small calibration slice; not a full CV or hidden-run test.')
    ff.atomic_json(record, ctx['out'] / 'export_parity.json')
    if not passed or check['bank'].new_keys:
        raise ValueError('Export score parity failed; do not upload this package. ' + str(record))
    ctx['parity'] = record
    print('Export score parity passed:', record)
    return record


def finish_export(ctx):
    import rdkit
    out = ctx['folder']
    # exp_053 checks every name and size in `files`, so a short listing here would quietly
    # weaken that check rather than fail; settle this listing for the same reason as the bank's.
    listed = [p for p in stable_listing(out, '', ctx['cfg'], 'export package') if p.is_file()]
    meta = dict(format='casmi-own-forward-comparison-v1', rdkit=rdkit.__version__,
        model_config=ctx['model_cfg'], forward_config=ctx['forward_cfg'], replay_config=ctx['replay_cfg'],
        seeds=ctx['cfg']['final_seeds'], external_data=True, external_assets=ctx['cfg']['external_assets'],
        policy=ctx['selected']['common_fusion'], learned_weight=ctx['selected']['choices']['learned']['weight'],
        uniform_weight=ctx['selected']['choices']['uniform']['weight'], pool_rows=ctx['pool_rows'],
        export_parity=ctx['parity'], files={p.name: p.stat().st_size for p in listed
                                            if p.name != 'comparison_meta.json'})
    ff.atomic_json(meta, out / 'comparison_meta.json')
    readme = ('Own 046-final / 050 comparison assets. Keep this Kaggle Dataset PRIVATE.\n'
              'COCONUT structures: CC0/CC BY 4.0, https://coconut.naturalproducts.net/ .\n'
              'Own weights trained on competition train.parquet; training code is in this repository.\n'
              'No competitor models, predictions or lists. No training happens during packaging.\n'
              'Upload this folder as casmi26-forward-comparison-v1; record its Kaggle version.\n')
    (out / 'README.txt').write_text(readme, encoding='utf8')
    archive = shutil.make_archive(str(ctx['out'] / ctx['cfg']['dataset_slug']), 'zip', root_dir=out)
    # `make_archive` walks the package folder itself, so it can also be served a short listing.
    # exp_053 would catch that only after the upload, so check the upload ZIP here instead.
    wanted = set(meta['files']) | {'comparison_meta.json', 'README.txt'}
    with zipfile.ZipFile(archive) as built:
        packed = {name.rstrip('/').split('/')[-1] for name in built.namelist()}
    if not wanted <= packed:
        raise ValueError('The upload ZIP is missing packaged files; do not upload it. Absent: '
                         + str(sorted(wanted - packed)))
    settled = [p for p in stable_listing(out, '', ctx['cfg'], 'export package') if p.is_file()]
    report = dict(package=str(out), upload_zip=archive,
                  bytes=sum(p.stat().st_size for p in settled),
                  elapsed_minutes=(time.perf_counter() - ctx['started']) / 60, parity=ctx['parity'],
                  uploaded=False, trained=False, original_inputs_modified=False)
    ff.atomic_json(report, ctx['out'] / 'export_report.json')
    (ctx['out'] / 'results.md').write_text('# exp_052 comparison asset export\n\nAuthor: J\n\n' +
        '\n'.join(f'- {k}: {v}' for k, v in report.items()) + '\n', encoding='utf8')
    print('PACKAGE READY:', archive, '\nUpload as your private own Kaggle Dataset:', ctx['cfg']['dataset_slug'])
    print('Then attach it and casmi26-wheels to exp_053; record their exact version numbers in CONFIG.')
    return report
