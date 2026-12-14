# [cell 04c] PACKAGE the bank using the settings the benchmark measured.
# Set the two values below from the benchmark's "Fastest" line, then run. Paste below cell 04;
# no kernel restart and no re-running cell 03. Safe to run more than once: the ZIP is rebuilt
# from scratch on local disk each time and copied to Drive only when complete.
WORKERS = 32           # <- the worker count from the benchmark's Fastest line
KEEP_MTIME = False     # <- the mtime setting from that same line

import time

# One request per file instead of two. Nothing reads these timestamps: DeploymentBank looks
# entries up by name and uses only mass, features, raw and censored from inside each .npz.
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def read_fragment(path, keep_mtime=KEEP_MTIME):
    if keep_mtime:
        return path.read_bytes(), time.localtime(path.stat().st_mtime)[:6]
    return path.read_bytes(), FIXED_TIME


ce.read_fragment = read_fragment
CTX['cfg'] = {**CTX['cfg'], 'fragment_read_workers': WORKERS}
print('packaging with', WORKERS, 'readers, keep_mtime =', KEEP_MTIME, flush=True)
ce.package(CTX, PROGRESS)
print('[cell 04c done] continue with cell 05')
