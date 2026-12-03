# Exp_163 and Exp_164 on Kaggle

1. Merge the code PR and wait for **publish casmi code** to complete on main. Attach the new version of `jcrawf1077/casmi26-code`.
2. Import the **assembled** notebook. Keep its original Apex and competition inputs, plus `jcrawf1077/casmi26-edit-pilot-v1` (datasetVersion ID 22123236, from the Exp_113 and Exp_129 notebook inputs) and `jcrawf1077/casmi26-mined-edits-v1` (ID 22479661, used by Exp_161).
3. Use T4 and internet off. Save Version → Save & Run All. The fast commit checks the attachments and package. After it succeeds, submit `submission.csv` to the competition. Kaggle runs the full pipeline on the scoring data.
4. Submit Exp_163 first against the reported 0.502 Apex reference. Submit Exp_164 separately against Exp_161's reported 0.509.

The repository notebooks contain only the project overlay cells. Assemble them locally with the original supplied Apex v2450 linked-analogues notebook.

```text
python tools/apex_board_notebooks.py /path/to/supplied-apex.ipynb --out /path/to/output --variant exp163_targeted-rank-one_v2 --edit-pilot-version-id 22123236 --mined-edits-version-id 22479661
python tools/apex_board_notebooks.py /path/to/supplied-apex.ipynb --out /path/to/output --variant exp164_family-catalogue --edit-pilot-version-id 22123236 --mined-edits-version-id 22479661
```

The final receipt records the code commit, configuration and run status. On scored reruns the decisions record original rank and the source of each promotion. Exp_164 also records its family-stage changes and how often the catalogue's original mass cutoff fell within a tie.
