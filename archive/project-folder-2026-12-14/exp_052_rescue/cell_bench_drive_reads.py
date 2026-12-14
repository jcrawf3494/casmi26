# [bench] Measure how fast this mount will actually hand over the fragment bank.
# Interrupt the running cell first. This reads 160 DIFFERENT files per trial, so no trial is
# served from another trial's cache, and 800 files in total out of 81,048. Nothing is written.
# `mtime=True` costs a second round trip per file (stat, then read); the packager only needs the
# bytes, so if mtime=False is faster that is free speed.
import os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BANK = CTX['source'] / 'forward_fragments'
NAMES = sorted(name for name in os.listdir(BANK) if name.endswith('.npz'))
TOTAL, SAMPLE = len(NAMES), 160
print(TOTAL, 'vocabularies in the bank; sampling', SAMPLE, 'per trial', flush=True)


def trial(workers, keep_mtime, offset):
    paths = [BANK / name for name in NAMES[offset:offset + SAMPLE]]

    def read(path):
        if keep_mtime:
            time.localtime(path.stat().st_mtime)
        return len(path.read_bytes())

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        total_bytes = sum(pool.map(read, paths))
    seconds = time.perf_counter() - start
    rate = len(paths) / seconds
    print(f'  workers={workers:4d}  mtime={str(keep_mtime):5}  {rate:7.1f} files/s  '
          f'{total_bytes / len(paths) / 1024:5.1f} KB avg  '
          f'-> {TOTAL / rate / 60:6.1f} min for the whole bank', flush=True)
    return rate, workers, keep_mtime


RESULTS, offset = [], 0
for workers, keep_mtime in [(32, True), (32, False), (64, False), (128, False), (256, False)]:
    RESULTS.append(trial(workers, keep_mtime, offset))
    offset += SAMPLE

BEST = max(RESULTS)
print(f'\nFastest: {BEST[1]} workers, mtime={BEST[2]}, {BEST[0]:.1f} files/s '
      f'= {TOTAL / BEST[0] / 60:.0f} min for all {TOTAL}.')
print('Paste these numbers back. If the best is still under ~40 files/s the mount is the wall '
      'and reading it file by file is the wrong approach, whatever the worker count.')
