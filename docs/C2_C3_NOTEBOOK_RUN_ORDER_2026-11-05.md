# C2/C3 notebook launch plan — 2026-11-05

**Owner:** J · **Target:** 0.450 public MRR@25 · **Current last scored first-party confirmed before today:** exp_061 0.247; **user-reported exp_065:** 0.229 (2026-11-05; executed notebook/version not yet archived into GitHub). This is a **−0.018** regression; do not adopt exp_065. Future GPU GLACIER use is limited to *training-synthetic pilot*, not production ranking unless separately validated.

**No FRIGID data, code, pretrained weights, checkpoints, or other assets.** Published method can inspire own work only.

## Notebook run matrix

| Priority | Notebook | Platform / tier | Inputs / dependency | Can run concurrently? | Delivers |
|---|---|---|---|---|---|
| 0 | Existing `submission_comparison_20261028/notebooks/exp_053_forward-comparison-submission_v2.ipynb` | Kaggle T4/L4, Internet OFF | `casmi26-forward-comparison-v1` v1, `casmi26-wheels`, competition data; pin explicit version numbers in CONFIG | Yes, wholly independent of all new Colab notebooks | **First new public LB probe** of already-packaged 046-final/050 (replacement pipeline). Dry run first, then manually submit if valid |
| 1 | `notebooks/exp_067_c2-specialist-ranker.ipynb` | Colab CPU High-RAM (GPU not needed) | exp_059 `ckpts/exp_059/v1/20261104-0311`, exp_060 `ckpts/exp_060/v1/20261104-0644/ranker_v2`, exp_004, exp_027/COCONUT | Yes; separate Colab VM from exp_068 if RAM-limited | Same-slate C2 specialist vs exp_060 generalist, with C1/C2/C3 novelty proxies and NP report |
| 1 | `notebooks/exp_068_np-transform-c3-reach.ipynb` | Colab CPU High-RAM (GPU not needed) | exp_004, exp_027/COCONUT; separate holdout-excluded seed pool | Yes on separate Colab CPU VM; no need exp_067 or exp_066 | New exact-structure proposal recall@25/100/500 for pseudo-C3 |
| 1 | `notebooks/exp_066_massspecgym-real-spectra.ipynb` | Colab GPU A100 recommended, High-RAM | **Existing exp_055 artifact** `ckpts/exp_055/v1/20261103-2019/external_train.parquet` and `provenance.json`; exp_004, exp_027/COCONUT | Yes with CPU exp_067/068 on **different** runtimes. It trains base and extra arms **sequentially** within its GPU | Exact matched C2-like measured-spectrum benefit with 95% molecule bootstrap |
| 2 | `notebooks/exp_069_glacier-coconut-synthetic.ipynb` | Colab A100 or L4 + local disk ≥9GB free; start **Good = 100** | Private `jcrawf1077/casmi26-glacier` v1, registered COCONUT, exp_004 frozen keys; KAGGLE_API_TOKEN Colab Secret | Yes with exp_053 Kaggle + separate CPU jobs. **Do not run simultaneously with exp_066 on the same GPU**; separate GPU VM may be quota-limited. | Source-labelled synthetic spectral parquet chunks and validity rate; not a ranking result |

## Mandatory start-up sequence

1. Review/merge [PR #147](https://github.com/jcrawf3494/casmi26/pull/147) yourself. Any changes to `src/casmi/` require the GitHub `publish-code` Action to finish; the new notebooks must load a code version containing `spectra_augment` and `c3_novelty`. Check the **cell 00 printed commit** before burning GPU; leave `CASMI_CODE_VERSION=None` for latest until the newly published version is visible.
2. Each Colab notebook starts fresh, **Run All**. Its generated cell 00 mounts Drive and requests the KGAT secret immediately. Subsequent cells use `casmi.paths` and no extra prompts. Use Good tier for short feasibility before Better. Never delete old exp_004/027/055 artifacts.
3. **In parallel** on independent runtimes: exp_053 Kaggle, exp_067 Colab CPU, exp_068 Colab CPU, exp_066 Colab GPU. exp_069 Good 100 can run on a *different* Colab GPU VM if available, otherwise run when exp_066's GPU is free. Sharing the same **Drive** is okay since output paths use unique experiment IDs; sharing a single **Colab GPU VM** between training and GLACIER is not.
4. After exp_053 dry run with **write_submission=False** and successful validation/timing, set **write_submission=True** and Save & Run All. Manually submit `submission.csv`; record actual public LB against exp_061 0.247 and reported exp_065 0.229. Do **not** automatically select a winner by an estimated 0.27 proxy.
5. Inspect exp_066 `metrics.json`, `paired.parquet` and exp_067 `metrics.json` for any material NP C2 gain. Inspect exp_068 for *exact key* C3 reach above the ~5–7% old local-edit proxy; this notebook does **not** rank via spectral evidence and is not yet a submitted C3 system.
6. Only after exp_069 Good smoke shows a functioning checkpoint and valid, nonzero synthetic rows, select Better 10k and **new execution version**. Once measured extra-spectra and synthetic corpora exist, prepare the next separate notebook to compare **real-only vs real+GLACIER vs real+MassSpecGym vs both** under matched steps. Do not claim that comparison has been built/executed yet.
7. Archive every executed notebook with outputs and `results.md`; review then add the `experiments.csv` row and any score entries. Notebook never edits Git history or the experiment ledger.

## Blockers to raise, not bypass

- **0.229 exp_065 score:** user-reported, no exact Kaggle version or executed log in this PR. Keep `exp_061` as control until exp_053 beats it; exp_065 is rejected for production.
- **True 046-final/050-integrated LightGBM v3:** unavailable without fold-safe upstream per-candidate predictions and training provenance for the exact exp_059 train identities. This PR deliberately builds a reproducible **C2-specialist 32-feature control** (exp_067) but does not silently add in-sample 046/050 features. A separate cross-fitting/score-export task must be built after OOF evidence identity audit; otherwise the CV will be optimistically leaked.
- **Our existing exp_051 generator:** lives under an older separate embedded-code directory with dependencies not in current `casmi26-code`. This PR's exp_068 uses *independent, simpler own transformations* as a feasibility baseline. Full fragment-assembly port and its neural scorer is a separate review step.
- **No Kaggle packaging of newly trained models:** exp_066/067 and exp_069 do not auto-publish or construct `submission.csv`. A winning arm needs new **versioned private Kaggle Dataset**, exact version pin, Kaggle-only offline inference notebook, ≥25 valid unique candidates per molecule, and ≤9h runtime proof.
- **Colab/runtime validation:** model weights on Drive and actual GLACIER environment have not been executed from the assistant's environment; official static/precheck CI can catch syntax, but not full GPU import, disk quota, input presence, split correctness, or runtime.

## Source rule references

`rules.md` §0, §1.3b, §5, `.claude/skills/notebook-authoring/SKILL.md`, `.claude/skills/notebook-precheck/SKILL.md`, `docs/ENV.md` runtime contract, `docs/DATA.md` verified schema, `src/casmi/external_pool.py` registration. No hashing/digests of own artifacts. `experimental/experiments.csv` is updated at **review**, never by a notebook.
