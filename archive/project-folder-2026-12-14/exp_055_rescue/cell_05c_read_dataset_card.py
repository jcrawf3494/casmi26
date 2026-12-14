# [cell 05c] READ the dataset card — the check PROJECT_STATE §7 actually asked for.
# The TSV and the MGF both carry the same 12 fields and no original library ids, so the released
# data cannot certify its own composition per-row. But §7's open item was always "confirm
# NIST-free composition FROM THE PAPER", and the repository ships README.md. Reading it is not a
# workaround for the gate; it is the originally specified check, which the per-row attempt was
# only ever a stronger substitute for. Read-only, seconds, no config change.
import re, requests

for name in ('README.md', 'data/molecules/README.md'):
    url = f"https://huggingface.co/datasets/{CONFIG['hf_repo']}/resolve/main/{name}"
    try:
        response = requests.get(url, timeout=120)
    except Exception as error:
        print(f'{name}: request failed:', type(error).__name__, str(error)[:200])
        continue
    print(f'===== {name} · HTTP {response.status_code} · {len(response.content)} bytes =====')
    if response.status_code != 200:
        continue
    text = response.content.decode('utf-8', errors='replace')
    print(text[:12000])
    if len(text) > 12000:
        print(f'\n...[{len(text) - 12000} more characters]...')
    # Flag every library name the card mentions, permitted or not, so nothing is skimmed past.
    NAMES = ('nist', 'metlin', 'mzcloud', 'thermo', 'bruker', 'sciex', 'wiley', 'gnps', 'massbank',
             'mona', 'massive', 'hmdb', 'riken', 'msdial', 'mtbls', 'nih', 'respect', 'mssearch')
    found = {n: len(re.findall(n, text, re.I)) for n in NAMES}
    print('\nlibrary names mentioned:', {k: v for k, v in found.items() if v})
print('\n[cell 05c done] paste the licence and data-composition parts back')
