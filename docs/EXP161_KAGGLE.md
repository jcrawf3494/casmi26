# Exp_161 Kaggle deployment

1. Open [the Colab code uploader](../notebooks/exp_161a_publish-code.ipynb). Enable the `KAGGLE_API_TOKEN` Colab secret, run all cells, and select the prepared `casmi.zip` when prompted.
2. Attach the exact `casmi26-code` Dataset version printed and verified by the uploader. Keep the existing `casmi26-mined-edits-v1` Dataset and the original Apex inputs attached to the Exp_161 Kaggle notebook.
3. Save the Kaggle notebook with internet off. The fast commit checks the code attachment and skips Parallax. A full scoring rerun still uses Parallax and the joint-family overlay.

The Colab uploader reads the locally prepared archive, so it can run before the GitHub PR merges. The regular repository workflow can publish code automatically after merge. The uploader publishes only the project code Dataset.

Run the commands below from the repository root to assemble Exp_161 from J’s original supplied Apex notebook and rebuild the code package.

```text
python tools/apex_board_notebooks.py /path/to/supplied-apex.ipynb --out /path/to/output
python tools/casmi_code.py build --out /path/to/output/casmi26-code
```
