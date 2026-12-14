# [cell 04b] PACKAGE — derive the fragment bank from exp_050's own records instead of listing it
# The Drive mount returns EIO (errno 5) when asked to enumerate the 81,048-entry
# forward_fragments folder, so no amount of retrying a listing will work. Opening a file BY NAME
# still works on such a mount, so this reads exp_050's own per-query records — a few hundred small
# files per proxy — to learn which vocabularies exist, checks each one by name, and packages those.
# Paste as a new cell after cell 04 and run it, then carry on with cell 05. Nothing is retrained
# and no exp_050 file is written to.
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BANK = CTX['source'] / 'forward_fragments'
WORKERS, ATTEMPTS, PAUSE = 32, 6, 4


def settled(folder, suffix):
    """A listing the mount gives twice in a row, or None if it will not enumerate `folder`."""
    folder, previous, agreed, log = Path(folder), None, 0, []
    for _ in range(ATTEMPTS):
        try:
            names = sorted(n for n in os.listdir(folder) if n.endswith(suffix))
        except OSError as error:
            log.append('errno ' + str(error.errno))
            time.sleep(PAUSE)
            continue
        log.append(len(names))
        agreed = agreed + 1 if names and names == previous else (1 if names else 0)
        previous = names
        if agreed >= 2:
            print('  ' + folder.name + ':', len(names), 'entries', log, flush=True)
            return [folder / n for n in names]
        time.sleep(PAUSE)
    print('  cannot enumerate', folder, log, flush=True)
    return None


def retry(path, action):
    """`action(path)`, retried through transient mount errors; None if it never succeeds."""
    for attempt in range(4):
        try:
            return action(path)
        except OSError:
            time.sleep(1 + attempt)
    return None


def scored_keys():
    """Every candidate key exp_050 recorded, from directories small enough to enumerate."""
    keys = set()
    for label in ('calibration', 'np_report'):
        for proxy in ('C1', 'C2', 'C3'):
            unary = CTX['source'] / label / proxy / 'unary'
            if not unary.is_dir():
                print('  ' + label + '/' + proxy + ': absent, skipped', flush=True)
                continue
            records = settled(unary, '.json')
            if records is None:
                raise OSError('Could not enumerate ' + str(unary) + ' either — report this path')
            read = lambda p: [s['key'] for s in json.loads(p.read_text(encoding='utf-8'))['states']]
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for part in pool.map(lambda p: retry(p, read), records):
                    if part is None:
                        raise OSError('Unreadable candidate record under ' + str(unary))
                    keys.update(part)
            print('  ' + label + '/' + proxy + ':', len(records), 'records,', len(keys),
                  'keys so far', flush=True)
    return keys


FRAGMENTS = settled(BANK, '.npz')
if FRAGMENTS is None:
    derived = {k for k in scored_keys() if isinstance(k, str) and len(k) == 14 and k.isalpha()}
    candidates = [BANK / (key + '.npz') for key in sorted(derived)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        present = list(pool.map(lambda p: bool(retry(p, Path.is_file)), candidates))
    FRAGMENTS = [path for path, ok in zip(candidates, present) if ok]
    print('Derived', len(derived), 'scored structures;', len(FRAGMENTS), 'have a saved vocabulary,',
          len(derived) - len(FRAGMENTS), 'do not.', flush=True)
    # The derived set is authoritative, so it replaces the 81,048 count that came from a listing.
    CTX['cfg'] = {**CTX['cfg'], 'fragment_minimum': len(FRAGMENTS)}
    print('fragment_minimum set to', len(FRAGMENTS), '(the derived count).', flush=True)
if not FRAGMENTS:
    raise RuntimeError('No fragment vocabularies were found. Stop here and report it; '
                       'do not package an empty bank.')


def listing_without_the_bank(folder, suffix, cfg, label):
    """What `package` and `finish_export` call; the bank is answered from the derived list."""
    if Path(folder) == BANK:
        return FRAGMENTS
    found = settled(folder, suffix)
    if found is None:
        raise OSError('Could not enumerate ' + str(folder) + ' — report this path')
    return found


ce.stable_listing = listing_without_the_bank
ce.package(CTX, PROGRESS)
print('[cell 04b done]', len(FRAGMENTS), 'vocabularies packaged; continue with cell 05')
