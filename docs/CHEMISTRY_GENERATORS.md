# Chemistry generator notebooks for Exp_164

| Experiment | Platform | Model input |
|---|---|---|
| Exp_168 | Colab GPU | Competition training spectra. Fits our mass-conditioned SMILES model from scratch. |
| Exp_169 | Colab CPU | Stages the official FRIGID and MS-GPT releases and their shared MIST encoder and offline Python dependencies. |
| Exp_170 | Kaggle GPU | MS-GPT 50M decoder, matching tokenizer and real-only MassSpecGym MIST. |
| Exp_171 | Kaggle GPU | FRIGID October decoder and real-only MassSpecGym MIST. |
| Exp_172 | Kaggle GPU | Exp_168's own weights. |
| Exp_173 | Kaggle GPU | All three. Generates on the same weakly explained molecules, then applies one deduped fragment comparison. |

## What to run

1. Publish the updated code package as a new version of your existing `casmi26-code` dataset. Use the same code version for both Colab and Kaggle.
2. Run Exp_168 in Colab with a GPU. Its package directory contains `exp168_mass_lm.pt` and `exp168_training.json`. Upload those two files to `casmi26-mass-lm-v1`. The training input defaults to the existing CASMI Drive `data/competition/train.parquet`.
3. Run Exp_169 in Colab. The default builds FRIGID using reviewed official October weights. To add MS-GPT, open the official bundle linked in the [authors' README](https://github.com/VIKI623/MS-GPT#2-place-the-released-assets). Save its folder tree in Drive at `casmi26/external/ms-gpt-release`. The notebook needs `checkpoints/mlm/ms_gpt_mlm_msg_50m.pt` and the tokenizer files under `checkpoints/safe_gpt_base_msg_50m`. Add `ms_gpt` to `CONFIG["models"]` and record the exact 50M weights and paired tokenizer redistribution terms in `CONFIG["ms_gpt_review"]` once confirmed. Upload `exp169_pretrained_bundle.tar` to `casmi26-chemgen-pretrained-v1`. The combined notebook requires a bundle with both public generators.
4. Import the **assembled** Kaggle notebooks. Keep the original Exp_164 inputs, update `casmi26-code`, and attach the model datasets listed in each notebook. Select T4 and internet off. Save & Run All checks the attachments. The competition rerun reads the hidden spectra, runs the Exp_164 control, and applies the selected generator comparison before writing `submission.csv`.

Exp_168 and Exp_169 can run in parallel. MS-GPT and FRIGID use inference weights, so neither requires retraining on CASMI. The published arms share a real-only MIST spectrum encoder trained on MassSpecGym. Exp_170 uses the from-scratch 50M decoder and multiple fingerprint thresholds. Exp_171 samples the diffusion decoder with a fixed fingerprint threshold and no separately trained length predictor. Exp_172 uses a small autoregressive model conditioned on the observed spectrum and precursor mass. It takes inspiration from MARLIN's use of mass and loads only weights trained by Exp_168.

## Assemble the Kaggle notebooks locally

The repository stores the overlay notebooks. Pass the complete Kaggle download of Exp_164 to the assembler, then import the file it writes. For example, to assemble the combined generator notebook, run this from the repository root.

```text
python tools/apex_board_notebooks.py path/to/exp-164.ipynb --out path/to/output --variant exp173_combined-generators
```

The single-model variants are `exp170_ms-gpt`, `exp171_frigid` and `exp172_mass-lm`. The Colab notebooks, Exp_168 and Exp_169, open directly. The assembler keeps Exp_164's Kaggle input pins, so update `casmi26-code` to a version containing the new modules and add the model attachments specified above.

## Weight provenance

- **FRIGID** uses only `DLM.ckpt` from the [October release](https://zenodo.org/records/23543494), licensed Apache-2.0. The [source and training recipe](https://github.com/coleygroup/FRIGID/tree/5adba44b643e444b5b28e54645ce8dde11df2437) and [paper Appendix B.2](https://arxiv.org/html/2604.16648v2#A2.SS2) describe pretraining on the [molecule-only SAFE corpus](https://github.com/datamol-io/safe#license). The host's conditional clearance is recorded in [the host rulings log](COMPLIANCE_HOST_RULINGS.md).
- **MIST** uses only `mist_msg_noaug.ckpt` from the [MIT release](https://zenodo.org/records/23303289), with measured MassSpecGym training data and [the official recipe](https://github.com/coleygroup/MIST). Both public generators condition on this same encoder.
- **MS-GPT** uses the 50M structure decoder described in [Appendix B.2](https://arxiv.org/html/2607.23607v2#A2.SS2), with [training code](https://github.com/VIKI623/MS-GPT/tree/ec032f87dcaa54c6380176c2f959e11335440ae5) and [public pretraining structures](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/data/molecules/MassSpecGym1.5_pretraining_molecules_50M_tani070.txt). The authors granted Apache-2.0 permission for the MS-GPT model in [July](https://github.com/VIKI623/MS-GPT/issues/1#issuecomment-5130759988). The 50M artifact appeared in the later release. Verify applicability to the exact October files before introducing those weights.

Each run routes up to 28 molecules without a measured lock and caps promotions at 16. Candidates must match the measured neutral mass and pass an independent fragment comparison. Outputs include completed generation jobs, unique novel mass-matched candidates and accepted positions. The preview cannot establish hidden gains. Full model execution and T4 timing are pending.
