> November10: use exp_083_baseline-component-ablations_v2.ipynb with updated code (baseline_replay.REVISION2). The old081 ZIP omitted e004_candidate_inputs.json. The original file was recovered from Kaggle version368076878; put it at MyDrive/casmi26/workflow/e004_candidate_inputs.json. V2 stages it into every arm and refuses stage failures and stalev1 caches. Preserve081 ZIP and old083 outputs; no081 rerun needed. Full real replay remains pending.

> Use **exp_081_baseline-execution-audit_v2.ipynb** (2026-11-10). Both known adapter repairs are applied and verified automatically in Setup before expensive work, including with the existing attached code dataset. Open the complete v2 notebook in a fresh Kaggle T4 session, keep the same attachments and internet OFF, then Run All. No separate repair cell or publication wait is needed for this compatibility version.

# Baseline diagnostics: exp_081–086

Author: J · 2026-11-09

These notebooks explain the reproduced community baseline for which J reports public MRR@25 0.481. They do not submit predictions or train new models. They can run independently of exp_076.

## Run order and platforms

| ID | Purpose | Platform | Dependency |
|---|---|---|---|
| 081 | Execute the instrumented attributed baseline and export stage/candidate/per-spectrum evidence | Kaggle GPU T4, internet OFF; source runtime ~2–8h provisional | Same original attachments as 073 |
| 082 | Retrieval funnel, unknown coverage and first observed answer losses | Colab CPU High-RAM ~5–30min | Completed 081 ZIP |
| 083 | Remove one outer component; verify control replay first | Colab CPU High-RAM ~0.5–4h provisional | Completed 081 ZIP |
| 084 | Equal, quality, adduct-balanced and best-quality-spectrum neural aggregation | Colab CPU High-RAM ~5–30min | Completed 081 per-spectrum scores |
| 085 | Mass windows, offsets and observed/alternative adduct retrieval bounds | Colab CPU High-RAM ~5–40min | Completed 081 source neighborhoods |
| 086 | Agreement, margins, reliability bins and calibration-selected leader rules | Colab CPU ~5–30min | Completed 081 evidence |

081 is the expensive common producer. After it finishes, 082–086 can run concurrently in separate Colab sessions; archive extraction is locked and reused. 076 may train independently on its A100. All six notebook headers contain per-tier estimates; actual GPU timing remains unmeasured locally.

## Launch 081

Merge this PR and wait for casmi26-code publication before opening the new notebook. Use a fresh Kaggle session with GPU T4, internet disabled. Attach competition data and the exact sources from 073:

- casmi26-code: new version containing baseline_audit/baseline_audit_runner/baseline_diagnostics/baseline_replay.
- jcrawf1077/casmi26-baseline-source: completed exp_072 v3 package, containing resolved_assets.json.
- jcrawf1077/casmi26-wheels.
- dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets v9.
- dmitriigluzdov/casmi26-pubchem-popularity-prior v13.
- dmitriigluzdov/casmi26-natural-product-panel-benchmark v10.
- dmitriigluzdov/casmi26-natural-product-knowledge-table v10.
- sanpier/casmi-spectrum-model-v1 v1.
- dmitriigluzdov/casmi26-fold-safe-fpnet v5.
- qwertykeypadapple/casmi26-lotus-candidates v2.
- The original popwenman v80 v1 output ID366017954, or J's unchanged private casmi26-scorer-train-v80 repackaging used by the scored 073.

081 validates the retained asset assumption from 072. It selects 128 training identities by default, prioritizing up to half from Enveda-labeled rows, then streams all spectra of selected raw identities. Good=8, Better=64 and Best=128 are cohort-size choices; no per-molecule spectrum cap is used. The canonical molecule identities are unique. Labels and roles are written separately from the test-format query file; training labels never become spectrum features or inserted candidates.

The source reference is preserved. The diagnostic adapter directs the frozen subprocess at the selected visible cohort, forces full cohort processing, adapts only the path assertion in preflight 28, retains original receipt 50 (required by overlay 52), and replaces terminal inventory receipt 54, and observes main retrieval plus engine shortlists and stage outputs. It does not edit ranking/model code. Namespace separation accommodates the upstream engine's distinct package also named casmi. Observer time is recorded separately; diagnostic wall time includes instrumentation and is not the scored hidden runtime.

Do not submit 081. It reads a labeled training cohort and explicitly refuses a declared competition rerun. Its final root prediction file is renamed audit_predictions.csv. For an interrupted post-baseline per-spectrum pass in the same runtime, set resume_run to the printed 081 output path; completed model/molecule parts are reused. The original baseline process itself needs a fresh runtime if it failed before capture. Files and journals are preserved on failure; Kaggle commit output persistence follows Kaggle's normal session behavior.

## Transfer the evidence once

When 081 says AUDIT_COMPLETE, download `/kaggle/working/baseline_audit_evidence.zip` from notebook Output. Put that ZIP in Google Drive `MyDrive/casmi26/workflow/baseline_audit_evidence.zip`. This matches the default CONFIG of 082–086. The notebooks mount Drive and authenticate the code loader first; then Run All. No individual model/output file picking is needed. The ZIP includes evidence, labels, helper source, original reference/credits and source review; it excludes model weights and the symlinked competition training parquet.

## Evidence and limits

- Stages: per-cell seconds/status, subprocess stage marks, observer seconds, fallback/error/budget mentions, candidate counts and leader/tail changes. Text matches are pointers into full logs, not proof every mention is an actual failure.
- Funnel: metric-normalized observed retrieval/shortlist/core-final/final candidates. Source membership uses mass-index neighborhoods around labeled exact mass for audit only; source-witness rows are not fed into prediction. Unknown/uninstrumented source coverage is preserved.
- Source neighborhoods: the tier, delta and growth PubChem byte-buffer/offset stores are read in their original format, along with the main pool and LOTUS. Capture is ±40ppm around the observed median, every supported observed adduct mass and the configured alternative hypotheses. Canonicalization is bounded to 64 unique structures per source/query plus direct exact-SMILES witnesses; remaining identities stay unknown. This prevents another source-wide multi-hour canonicalization. Mass experiments report recall bounds and raw source-row counts where identities are unresolved; unknown recall is never silently zero. Alternate hypotheses or widths outside captured coverage stop.
- Ablations: the original consensus, physical, prior, dedupe/backfill and mass layers are replayed using captured public/v80 scores and exact candidate prior lookups. The unchanged replay must reproduce all captured final lists before any removal is interpreted. Seven removals target mass, outer documentation, outer natural-product, outer spectral prior, physical overlay, public neural and v80 neural. Frozen inner engines, their internal priors and candidate retrieval are held fixed. Physical checks may be recomputed on CPU when neural order changes. Control mismatch writes a report and stops rather than claiming an effect.
- Aggregation: the public/v80 models generate scores once per usable spectrum in 081. Their equal-weight means must match the original scorer within float32 tolerance before the ZIP is marked complete. 084 compares the same frozen candidate set and protected available leader under equal, quality-weighted, adduct-balanced and single-best-quality rules. Individual-spectrum neural ranks are separate descriptive diagnostics. The complete final baseline is context; a tail experiment is not an end-to-end replacement recipe.
- Mass: label mass identifies audit witnesses but never defines operational retrieval centers. Filters use precursor/adduct hypotheses. Selection uses calibration recall lower bounds and candidate cost; report rows remain separate. No reranked MRR is invented for retrieval-only output.
- Confidence: two-model agreement, score margin, library support and distinct main/engine2/PubChem source votes. A small fixed rule grid is selected on calibration; report paired effects use molecule bootstrap. Reliability bins are empirical, not a claim of calibrated probabilities. If no positive calibration delta appears, keep the baseline. Output remains diagnostic, not automatically deployable.

## Exposure and metric interpretation

These are competition-training examples. The v80 model was trained on the competition corpus and other model exposure is not fully enumerated. The calibration/report partition controls our rule selection; it does not make third-party full-data models unseen. MRR/top1/recall are descriptive. No hidden test labels are read. No gain over 0.481 is established until independent evaluation and a scored experiment.

No audited novelty-class labels are supplied by this cohort. Reports therefore include C1/C2/C3 with n=0 and null metrics, rather than inventing hidden classes or labeling every example C2. Source/instrument/adduct tables supply alternative diagnostics. Ranking uses the project's official-RDKit canonical identity and molecule-level MRR@25; paired effects retain the same molecule cohort, including misses.

## Credits and eligibility

The six headers repeat the original Gold Apex/community credits and link the repo attribution document. Reuse and the documented v9 working assumption follow J's existing instructions, extended to these requested diagnostics. Notices and upstream component terms remain attached. No new training data or model checkpoint is introduced; no weights are redistributed in the evidence ZIP. The original already-executed foreign reference retains its inherited checks; no new file hashes are implemented by our diagnostic helpers.


## Build validation

Linked workflow regression suite: 127 passed, 2 skipped. Final dedicated diagnostic suite: 13 passed. All six notebook prechecks: zero errors/warnings. CPU fixtures exercise actual original outer-layer code, exact control replay and mismatch rejection, the actual observer subprocess with upstream/our casmi namespace separation, all analyses, feature-label separation, source uncertainty, archive reuse, packed PubChem storage decoding, and per-spectrum score/rejection/resume behavior. No full real-asset Kaggle GPU audit has been executed locally; runtime estimates remain provisional. No experiment or leaderboard score is fabricated by these build checks.


November 10 repair: the combined immediate cell in EXP_081_RECEIPT_FIX_2026-11-10.md includes both the namespace and required-receipt fixes. It runs after Setup and before Workflow. Original cell 50 is required and must not be skipped.
