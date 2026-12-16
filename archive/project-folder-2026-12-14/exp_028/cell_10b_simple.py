# [cell 10b — SIMPLE] PUBLISH one arm as /kaggle/working/submission.csv
# No guard, no prompts. Pick the arm, run it, Submit from the Output tab.
import pathlib, glob, shutil
ARM = 'prior'          # 'prior' = lambda 1.0 (the hypothesis) · 'baseline' = lambda 0

try:
    SRC = pathlib.Path(OUT) / f'submission_{ARM}.csv'
except NameError:
    SRC = pathlib.Path(sorted(glob.glob(f'/kaggle/working/**/submission_{ARM}.csv',
                                        recursive=True))[0])
DST = pathlib.Path('/kaggle/working/submission.csv')
shutil.copyfile(SRC, DST)

import pandas as pd
FRAME = pd.read_csv(DST)
BAD = int((FRAME.smiles.str.count(';') + 1 != 25).sum())
print(f'[cell 10b done] {ARM} -> {DST} · {len(FRAME):,} rows · '
      f'{"all rows fill 25 slots" if not BAD else f"{BAD} rows DO NOT fill 25 slots"}')
