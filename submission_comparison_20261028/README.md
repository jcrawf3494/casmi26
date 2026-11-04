# Forward-evidence comparison submission

Built 2026-10-28. No training, Kaggle upload or leaderboard submission has been performed here.

1. Run [exp_052 export](notebooks/exp_052_forward-comparison-export.ipynb) in **Colab CPU + High-RAM**. It reads your existing046 finals,050 model/caches and completed050v2 replay. No retraining. It packages the assets and checks two cached candidates' raw scores against the completed replay.
2. Publish the package with [exp_053a](../notebooks/exp_053a_publish-forward-comparison.ipynb) (Colab CPU, ~10–40 min). It creates the **private** Kaggle Dataset **casmi26-forward-comparison-v1** and prints its version. Do not upload the ZIP in the browser: Kaggle unpacks ZIPs, and `saved_fragments.zip` must stay one (exp_053 v2's cell 02b repairs it if that happens, at the cost of a re-pack).
3. Open [exp_053 submission](notebooks/exp_053_forward-comparison-submission_v3.ipynb) on **Kaggle GPU T4, Internet OFF**. Attach the new package, your **casmi26-wheels**, and the competition. No other weights/datasets are required.
4. Fill `CONFIG['dataset_versions']` with the actual version integers for both own datasets and pin those versions in Kaggle's attachments. Run all with the default `write_submission=False` for the full visible dry run.
5. After validation/timing passes, set `write_submission=True`, Save Version/Run all, and submit that version's **submission.csv**. Keep the0.244 champion version. Return the executed notebook and score.

The export reads these existing Drive checkpoint directories:

- `exp_046/v1/3ba983f5e4cfe47c2996`: original wildcard export and both `seed_*/resume.pt` final checkpoints.
- `exp_050/v1/af4c7e22cf2a87c59957`: forward best checkpoint, summary, original candidates and fragment bank.
- `exp_050/v2-evidence-replay/20261027-2213`: saved policy and raw scores for packaging parity.
- `exp_004/canonical_keys.parquet`, plus competition `train.parquet`.

The learned arm is fixed to final046 +50% learned050 evidence, independent20ppm library/lead1, generation off. Controls are inverse-only and25% uniform fragments. They are saved for diagnosis but do not choose the submitted arm from test outcomes.

Reviewed NP proxies: C1/C2/C3=.684757/.365876/0; macro≈.350211. These compare against wildcard046, **not our0.244 submitted champion**. The .27 planning prediction (subjective .20–.35 range) is not calibrated. This run measures transfer; it does not establish a route to.7.

Screening preserves050's union of both original packaged seeds and their average; final checkpoints rerank. Cached fragment vocabularies are unchanged. Uncached candidates use the same bounded feature grammar with fixed-seed ring-pair ordering rather than the historical SMILES digest seed, following current project rules. Capped vocabularies may differ; counts are logged and this limits exact CV-to-deployment equivalence. No competitor-derived artifact is used.

Estimated export20–90min CPU; inference2–6h T4,1–4h L4,0.7–3h A100; CPU10–30h is unsuitable. These are unmeasured estimates; full visible timing remains required. A7.5h stop prevents incomplete output from becoming submission.csv. Full run processes every molecule with25 unique valid metric identities; no placeholders.

Local validation is intentionally bounded: notebook prechecks, syntax/config/source stamps, and a tiny synthetic CPU scoring/fusion/output check. Actual saved weights, Drive export parity, GPU memory and hidden runtime cannot be verified locally. Dataset version numbers are declared pins checked for completeness, not discoverable offline.

Code is self-contained in each notebook's minimal generated cell00. Helpers here are a versioned deployment snapshot; they do not replace the repository's separate root046/047/048 experiments. See [references](../references.md) for competitor attribution and the qualified compliance review.
