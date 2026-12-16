# [bench v2] My first benchmark was confounded and these numbers are not trustworthy yet.
#
# It sampled NAMES[0:800] -- the START of the sorted list. Every earlier packaging attempt walked
# that same sorted order and got 33, then 1020 files in, so those files had already been pulled
# through the mount and were being served from its local cache. 2,215 files/s at 1.4 KB is 3 MB/s,
# which is a cache rate, not 81,048 Drive round trips.
#
# This measures files no attempt has ever touched -- the TAIL of the list and a slice past 1020 --
# and the head again for comparison. The head/tail ratio is the answer: if they match, the mount
# really is fast now and the earlier 6.77 files/s was something transient. Nothing is written.
import os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BANK = CTX['source'] / 'forward_fragments'
NAMES = sorted(name for name in os.listdir(BANK) if name.endswith('.npz'))
TOTAL, SAMPLE = len(NAMES), 160
print(TOTAL, 'vocabularies;', SAMPLE, 'per trial, mtime=False throughout', flush=True)


def trial(label, paths, workers):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        read = sum(pool.map(lambda path: len(path.read_bytes()), paths))
    seconds = time.perf_counter() - start
    rate = len(paths) / seconds
    print(f'  {label:28} workers={workers:4d}  {rate:8.1f} files/s  '
          f'-> {TOTAL / rate / 60:7.1f} min for the whole bank', flush=True)
    return rate


SLICES = [('tail, never touched', NAMES[-SAMPLE:], 32),
          ('tail again, 64 readers', NAMES[-2 * SAMPLE:-SAMPLE], 64),
          ('tail again, 128 readers', NAMES[-3 * SAMPLE:-2 * SAMPLE], 128),
          ('middle, past the old 1020', NAMES[40000:40000 + SAMPLE], 32),
          ('head, already pulled once', NAMES[:SAMPLE], 32)]
RATES = {label: trial(label, [BANK / n for n in names], workers)
         for label, names, workers in SLICES}

COLD = min(RATES['tail, never touched'], RATES['middle, past the old 1020'])
WARM = RATES['head, already pulled once']
print(f'\ncoldest untouched slice: {COLD:.1f} files/s = {TOTAL / COLD / 60:.1f} min for the bank')
print(f'previously-read head:    {WARM:.1f} files/s  (ratio {WARM / COLD:.1f}x)')
print('\nIf the ratio is near 1, the mount is genuinely fast: run cell 04c and it finishes in '
      'minutes.\nIf the head is many times faster, the first benchmark measured its cache and the '
      'real cold rate is\nwhat the top lines show -- paste these numbers back before packaging.')
