# [cell 05b] PROBE — does the auxiliary MGF keep per-spectrum provenance that the TSV drops?
# The TSV's `identifier` is a sequential MassSpecGymID and carries no origin. The auxiliary MGF is
# the one remaining place a per-row source could survive, because MGF headers often retain the
# original library's own spectrum IDs (GNPS `CCMSLIB...`, MassBank `MSBNK-...`). Read-only: this
# fetches only the first 256 KB by HTTP range, enough for the first few spectrum headers, so it
# does not download the whole file. If the range request is refused, it says so and stops rather
# than quietly pulling hundreds of megabytes; set ALLOW_FULL_DOWNLOAD = True only if you want that.
ALLOW_FULL_DOWNLOAD = False

import requests

MGF = 'data/auxiliary/MassSpecGym.mgf'
URL = f"https://huggingface.co/datasets/{CONFIG['hf_repo']}/resolve/main/{MGF}"
TEXT = None
try:
    response = requests.get(URL, headers={'Range': 'bytes=0-262143'}, timeout=120)
    print('range request:', response.status_code, len(response.content), 'bytes')
    if response.status_code in (200, 206) and b'BEGIN IONS' in response.content:
        TEXT = response.content.decode('utf-8', errors='replace')
    else:
        print('  no MGF content in the response')
except Exception as error:
    print('range request failed:', type(error).__name__, str(error)[:200])

if TEXT is None and ALLOW_FULL_DOWNLOAD:
    path = pathlib.Path(hf_hub_download(CONFIG['hf_repo'], MGF, repo_type='dataset'))
    print('downloaded', path.name, f'{path.stat().st_size/1e6:.1f} MB')
    TEXT = path.read_text(encoding='utf-8', errors='replace')[:262144]

if TEXT is None:
    print('\nCould not read the MGF without a full download. Nothing else to try from the file; '
          'the provenance question is now a decision, not a lookup.')
else:
    blocks = TEXT.split('BEGIN IONS')[1:4]
    fields = set()
    for number, block in enumerate(blocks, 1):
        header = [line.strip() for line in block.splitlines()
                  if '=' in line and line.strip() and not line.strip()[0].isdigit()]
        print(f'--- spectrum {number} header ---')
        for line in header:
            print('   ', line[:200])
        fields.update(line.split('=', 1)[0] for line in header)
    print('\nfield names present:', sorted(fields))
    print('\nA field holding an ORIGINAL library id (CCMSLIB..., MSBNK-..., MoNA...) means the gate '
          'can\nread provenance properly. Only sequential MassSpecGym ids means it cannot.')
print('[cell 05b done] paste this back')
