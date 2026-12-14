# [sync] GitHub -> Drive: copy src/casmi/ (and notebooks/) from the repo into the Drive folder
# the Colab notebooks read from. Run it at the top of a Colab session, before any exp notebook.
# Needs a read-only GitHub token in Colab Secrets named GITHUB_TOKEN (the repo is private).
import os, io, sys, json, time, shutil, zipfile, hashlib, pathlib, urllib.request

REPO = 'jcrawf3494/casmi26'
REF = 'main'                      # branch, tag or commit sha to sync
SYNC_NOTEBOOKS = True             # also copy notebooks/*.ipynb into Drive casmi26/notebooks/
DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/casmi26')

if not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')
from google.colab import userdata
try:
    TOKEN = userdata.get('GITHUB_TOKEN')
except Exception as e:
    raise RuntimeError('Add a Colab Secret named GITHUB_TOKEN (fine-grained PAT, this repo only, '
                       'Contents: Read-only) and turn on notebook access for it.') from e

def gh(url, accept='application/vnd.github+json'):
    req = urllib.request.Request(url, headers={'Authorization': f'Bearer {TOKEN}', 'Accept': accept,
                                               'X-GitHub-Api-Version': '2022-11-28'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

SHA = gh(f'https://api.github.com/repos/{REPO}/commits/{REF}', 'application/vnd.github.sha').decode()
zf = zipfile.ZipFile(io.BytesIO(gh(f'https://api.github.com/repos/{REPO}/zipball/{SHA}')))
top = zf.namelist()[0].split('/')[0] + '/'          # GitHub wraps everything in <owner>-<repo>-<sha>/
STAMP = time.strftime('%Y%m%d-%H%M%S')

def sync_dir(repo_dir, dst, pattern):
    """Mirror repo_dir/<pattern> into dst. Changed or extra files are moved aside, never deleted."""
    want = {n[len(top + repo_dir):]: n for n in zf.namelist()
            if n.startswith(top + repo_dir) and not n.endswith('/')
            and '/' not in n[len(top + repo_dir):] and pathlib.Path(n).match(pattern)}
    assert want, f'nothing matching {repo_dir}{pattern} at {REPO}@{SHA[:7]}'
    dst.mkdir(parents=True, exist_ok=True)
    backup = dst / f'_replaced_{STAMP}'
    added, updated, same, moved = [], [], [], []
    for name, member in sorted(want.items()):
        data, target = zf.read(member), dst / name
        if target.exists() and target.read_bytes() == data:
            same.append(name); continue
        if target.exists():
            backup.mkdir(exist_ok=True); shutil.copy2(target, backup / name); updated.append(name)
        else:
            added.append(name)
        tmp = target.with_suffix(target.suffix + '.tmp')
        tmp.write_bytes(data); os.replace(tmp, target)
    for extra in sorted(p.name for p in dst.glob(pattern) if p.is_file() and p.name not in want):
        backup.mkdir(exist_ok=True); shutil.move(str(dst / extra), backup / extra); moved.append(extra)
    shutil.rmtree(dst / '__pycache__', ignore_errors=True)
    print(f"  {repo_dir:<12} -> {dst}\n    added {added or '-'}\n    updated {updated or '-'}\n"
          f"    unchanged {len(same)} · moved aside (not in repo) {moved or '-'}"
          + (f"\n    previous versions kept in {backup.name}/" if backup.exists() else ''))

print(f'syncing {REPO}@{REF} = {SHA[:7]}')
sync_dir('src/casmi/', DRIVE_ROOT / 'src' / 'casmi', '*.py')
if SYNC_NOTEBOOKS:
    sync_dir('notebooks/', DRIVE_ROOT / 'notebooks', '*.ipynb')
(DRIVE_ROOT / 'src' / 'SYNCED_FROM.json').write_text(json.dumps(
    {'repo': REPO, 'ref': REF, 'sha': SHA, 'synced_at': STAMP}, indent=1))
for m in [m for m in sys.modules if m == 'casmi' or m.startswith('casmi.')]:
    del sys.modules[m]                              # next `import casmi` loads the fresh code
os.sync()
print(f'[sync done] Drive src/ now matches {REPO}@{SHA[:7]} (recorded in src/SYNCED_FROM.json)')
