# [final cell] LOG & ARCHIVE — drop-in replacement (2026-10-20): prints first, then VM disk, then
# Drive in a thread with a timeout, and never calls os.sync() or get_ipynb. Paste over the stuck cell.
import threading
run_time = datetime.datetime.now(); elapsed = time.time() - T_START
ts = run_time.strftime('%Y%m%d-%H%M')
filename = f"{CONFIG['exp_id']}_{CONFIG['slug']}__{ts}.ipynb"
work_seconds = globals().get('RUN_SECONDS')
report = (f"# {CONFIG['exp_id']} — {CONFIG['title']}\n- Author: J\n"
          f"- Notebook: {filename}\n"
          f"- Work time (cell 08): "
          f"{'unknown' if work_seconds is None else format(work_seconds/60, '.1f') + ' min'}; "
          f"notebook wall time {elapsed/60:.1f} min (includes the stall in the original final cell); "
          f"tier {CONFIG['tier']}; {CONFIG['runtime_versions']}\n"
          f"- external_data=True; eligibility: competition data (§5 exemption); COCONUT CC0 / CC BY 4.0, "
          f"host-cleared 743234; matchms MIT; RDKit BSD-3; no weights loaded, no NIST, "
          f"no competitor assets\n"
          f"- Code: {CASMI_STAMP}; pool frame: {PKG}; durable artifacts: {OUT}\n"
          f"## Hypothesis\n{CONFIG['hypothesis']}\n"
          f"## CONFIG\n{json.dumps(CONFIG, sort_keys=True, default=str)}\n"
          f"## Results\n{json.dumps(ev.json_safe(METRICS), indent=2)}\n"
          f"## Verdict\n{DECISION['verdict']}\n"
          f"## Scope\nThe analog library excludes every held-out structure, so this is propagation from a "
          f"different molecule's spectra, not library matching. Coverage of train structures by COCONUT is a "
          f"proxy for hidden-test reach, not a measurement of it. Queries come from the NP libraries only; "
          f"C3 is 0 by construction (absent from COCONUT by definition) and says nothing about generation. "
          f"The runtime projection scales this run's per-molecule cost and assumes the screening index is "
          f"already built.\n")

# 1. stdout first, so the executed notebook itself carries the verdict even if every write fails
print(report)

# 2. the VM's own disk: cannot block on a wedged Drive mount
local = pathlib.Path('/content') / f"{CONFIG['exp_id']}_archive"
local.mkdir(parents=True, exist_ok=True)
(local / 'results.md').write_text(report, encoding='utf-8')
print('results.md written on the VM:', local / 'results.md')

# 3. Drive, in a daemon thread joined with a timeout: a hung FUSE write cannot stall the cell, and
#    os.fsync on this one file replaces os.sync(), which flushed every dirty buffer on the machine.
archive = pathlib.Path(paths.WORK) / 'executed_experiments' / CONFIG['exp_id'] / OUT.name
state = {}
def _copy_to_drive():
    try:
        archive.mkdir(parents=True, exist_ok=True)
        tmp = archive / 'results.md.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            fh.write(report); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, archive / 'results.md')
        state['ok'] = str(archive / 'results.md')
    except Exception as exc:                      # a dead mount raises here instead of hanging the cell
        state['error'] = f'{type(exc).__name__}: {str(exc)[:200]}'
_worker = threading.Thread(target=_copy_to_drive, daemon=True)
_worker.start(); _worker.join(120)
if state.get('ok'):
    print('results.md also on Drive:', state['ok'])
elif state.get('error'):
    print('Drive write failed:', state['error'], '-> keep the VM copy above')
else:
    print('Drive still unresponsive after 120s: the mount is wedged, so the VM copy above is the one '
          'that counts. Re-mount Drive in a fresh session and copy it to', archive)

# 4. The executed notebook: downloaded by hand, because the get_ipynb handshake is what hung for 8 hours.
print('\nREQUIRED (rules §3.3): File > Download > Download .ipynb in the browser — that is served by the '
      'browser, so it works while the kernel is busy — then copy it to', archive / filename)
print('Durable artifacts already written by cells 08 and 09 (nothing here is needed to keep them):')
for _name in ('analog_metrics.json', 'propagation_report.parquet', 'propagation_partial.csv'):
    _p = OUT / _name
    print('  ', _name, 'present' if _p.exists() else 'MISSING', f'({_p})')
# NOTE: notebooks do NOT write experiments/experiments.csv (rules §3.4) — that row is added at review.
print('\n[final cell done]', DECISION['verdict'],
      f"work {'unknown' if work_seconds is None else format(work_seconds/60, '.1f') + ' min'}")
