# Public baseline input review — 2026-11-08

## exp_072 v2 preparation repair

`exp_072_public-baseline-assets_v2.ipynb` replaces the first-run blank-template
failure with bundled factual pins, metadata-only version checks, source/notices,
Kaggle Python 3.13/Linux binary wheels and an explicit readiness report. It
preserves edited records and backs up/upgrades the untouched v1 template.
Current unresolved legacy provenance remains pending; preparation finishes and
archives its results, but `ready_for_073=False` blocks publication and downstream
model execution. It is not a request for J to certify missing producer history.

Local validation: 103 tests passed, 2 skipped; precheck zero errors/warnings;
metric self-test passed. Live public checks matched all nine original source IDs.
Actual wheel download/metadata validation found and filled a Linux-only hf-xet
dependency missed by the initial Windows producer marker evaluation: 33 binary
wheels now satisfy the recorded Linux/Python target. No GPU/Colab execution,
Kaggle publication, checkpoint loading or new leaderboard score is claimed.

## Correction after inspecting the complete public training package

Inspected `ahmedberatozer/casmi26-training-code` **version 2**, all 363
archive entries as source/data records only; no source was executed and no
checkpoint was loaded. The assertion that the fingerprint-bit selection recipe
is unavailable is **not supported** by this package:

- `scripts/04_make_split.py` calls
  `structs.select_bits(fp, lo=0.005, hi=0.995, sample=200000)` and saves
  `work/fp_bits.npy`.
- `casmi/structs.py` publishes the helper: seed 0, up to 200,000 sampled structure
  rows, frequency thresholds 0.005–0.995, and sorted int32 selected indices.
- `scripts/01_build_train_structs.py`, `02_build_coconut.py`, and
  `05_build_pool.py` publish the upstream structure preparation and pool assembly.

This establishes **published generation code**, not an independently regenerated
match to the released array. The unanswered participant question about missing
selection code must not be treated as an organizer finding or as proof that the
code is absent. Earlier chat descriptions and the earlier aggregate review were
too broad on this point. Missing seeds and GPU nondeterminism likewise do not by
themselves establish a rules violation: the host permits existing weights when
the original code and permitted data needed to reproduce them are available.

The narrower remaining concern is the legacy second-engine checkpoint/export
and ranker-feature cache production chain described by its own source release.
The primary engine's published producer package must be assessed separately,
rather than treating one pending component as a ban on the entire collection.
No aggregate certification or completed regeneration is asserted here.

Recommended next work: finish actual producer/input checks; retain the primary
engine and separately documented neural/forward components when those checks
pass; regenerate/retrain or omit a legacy component only if its essential
producer remains missing. Exp_074 preparation and exp_076 scratch-model training
do not depend on clearing the public legacy engine and can proceed in parallel.
An actual scored baseline is the next milestone; 0.4 remains a target, not a
guaranteed score from removing or retaining any component.

## Earlier review and pinned input inventory

The exp_072 first-run failure occurs before downloads: prepare_sources creates an
unreviewed template and raises. J requested a single replacement Colab cell.
Source/wheel preparation can finish without copying the original datasets; model
use and publication must not treat the pending template as verified evidence.

J explicitly resolved the AGENTS.md/rules.md licence conflict on November 8:
follow the competition host's rule allowing open noncommercial data.

Exact source pins were checked using public Kaggle download redirect paths and
the v80 output API. These are factual pins, not blanket model clearance:

| Input | Version | Numeric source version ID |
|---|---:|---:|
| dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets | 9 | 21343139 |
| dmitriigluzdov/casmi26-pubchem-popularity-prior | 13 | 21320784 |
| dmitriigluzdov/casmi26-natural-product-panel-benchmark | 10 | 21021253 |
| dmitriigluzdov/casmi26-natural-product-knowledge-table | 10 | 21147023 |
| sanpier/casmi-spectrum-model-v1 | 1 | 21146315 |
| dmitriigluzdov/casmi26-fold-safe-fpnet | 5 | 21057797 |
| qwertykeypadapple/casmi26-lotus-candidates | 2 | 21543924 |
| metric/rdkit-2026-3-3-wheel | 1 | 19518628 |
| popwenman/casmi26-scorer-train-v80 output | 1 | 366017954 |

The unused original sanpier/catalogue-experiment-saner v1 (21177404) is explicitly
identified as unread by the supplied notebook's attribution cell. Its licence is
Unknown, so it is excluded. The fold-safe dataset archive endpoint returns 404;
its versioned README redirect confirms the pin without downloading the archive.

The actual public v80 output records, newly inspected, show competition-only
training, 56 completed selection epochs, best epoch 52 and a 52-epoch full-data
refit. Its 0.66028 diagnostic metric is **not** leaderboard MRR. The previously
provided ZIP is the separate 16-epoch original kit. No checkpoint was loaded.

Component notices identify the bundled ICEBERG and GLACIER checkpoints as
MassSpecGym-trained. This resolves that specific checkpoint-family question.
It does not certify every model in the aggregate. The public legacy source
release documents unresolved historical exports and producer lineage; newer
host questions about those gaps and selected-fingerprint-bit generation remain
unanswered. The aggregate remains pending instead of being self-certified.

Evidence reviewed:

- [Host open-data/NIST rule](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330).
- [Host reproducibility replies](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882): published original code and permitted data are required; independent bit-identical retraining is not required. New case-specific questions remain open.
- [Official DreaMS and reproducibility clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/754610).
- [Ahmed training-source package](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code).
- [Recovered legacy sources and stated gaps](https://github.com/cubres/enveda-casmi-2026/tree/main/reproduction/legacy-v2).
- [v80 original output](https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80?scriptVersionId=366017954).
- [Primary LOTUS snapshot](https://zenodo.org/records/19360665): CC BY 4.0, despite the candidate uploader's CC0 label. Preserve upstream attribution.

The paired public_assets.reviewed.json records distinguish checked facts from
the unresolved aggregate. Eligibility entries rely on published source records,
not independent retraining or a claim of organizer certification. No new score,
weight download, experiment execution or publication occurred.
