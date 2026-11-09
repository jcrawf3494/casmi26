# Attribution for public reproduction and transformer experiments

Author: J · 2026-11-08

| Source | Contribution and our use |
|---|---|
| [popwenman — CASMI26 0482 Gold Apex V22](https://www.kaggle.com/code/popwenman/casmi26-0482-gold-apex-v22) | Supplied inference source preserved verbatim at src/casmi/resources/gold_apex_supplied.ipynb. Model reuse authorized by J for this workflow. The filename's 0.482 is not independently verified here. |
| Supplied `casmi26-lb-0-481-gold-apex-v22-mass-prior.ipynb` | Executable cells match the reference; reports submission 58062843, 2026-11-06, public 0.481. Saved outputs are setup-only. Its reporting is summarized, not adopted as our result. |
| [romanrozen — From Peaks to Structures v9](https://www.kaggle.com/code/romanrozen/0-482-casmi-from-peaks-to-structures) | Mass prior, optional same-formula isomer reranking; supplied configuration enables MASS, disables RR. |
| zz3t3rn41 — Enveda Natural-Product Gold Apex V22 | Natural-product/library priors, LOTUS backfill and outer baseline integration. |
| bgunshui — neural ensemble; popwenman scorer-train-v80 | Dual-scorer ensemble; supplied v80 launcher extends training limit, not a new corpus. |
| [Saner Turhaner / sanpier — spectrum-candidate kit](https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1) | Conceptual reference for peak transformer, contrastive retrieval, auxiliary Morgan supervision, hard negatives and full-data refit. New sprint_* implementations are independent; kit weights not copied into our new model. Kit code declares Apache-2.0; exact derivative/weight terms require artifact review. |
| [Dmitrii Gluzdov — attributed reproduction assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) | Aggregated source assets, models and candidate sets; individual notices and provenance remain binding. |
| [PubChem popularity prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior) | Public baseline structure index and documentation/natural-product features. |
| [Natural-product panel benchmark](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark) | Development panel with known upstream-exposure limitations, not clean validation of full-data public models. |
| [Natural-product knowledge table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table) | Baseline biological annotations and small reference-spectrum supplement. |
| busyaprime; Roman Tamrazov; Alex Chilton; Baidalin Adilzhan; Kunal Desale; Kozykorpesh | Variant-M merge, Spectral Parallax physical checks, rank-dependent fusion, deduplication/filling and consensus refinements. Original detailed credits remain in reference. |
| Ahmed Berat Özer; canqiang; prvsiyan; megayak; downstream authors in embedded reference | Main and second engines, fingerprint models, rankers, analogue propagation, candidate sources and integration. |
| Coley group / ms-pred authors | GLACIER/ICEBERG forward models used by the public baseline. Exact packaged weights must have eligible training provenance; NIST-trained variants remain barred. |
| Hugging Face Transformers / Qwen authors | Apache-2.0 architecture implementation; new Qwen3 backbone initialized randomly. No pretrained Qwen weights or tokenizer are downloaded. |
| Our exp_027/046/050/061/071 work | Existing ranker and frozen graph/forward deployment modules; legacy module names preserve the distinct archived 046 architecture. |

No global licence is asserted for the aggregated baseline. Record exact source versions, notices,
redistribution terms and gradient provenance in public_assets.json before execution/publication.
Attribution is not eligibility certification. Competition rules and our no-NIST requirement remain binding.

Foreign reference runtime checks are retained in the already-executed source. New project code
does not create artifact digests. Notebook headers link this file and repeat the principal credits.


## Baseline diagnostics exp_081–086 (2026-11-09)

The six requested diagnostics instrument and replay the same attributed Gold Apex reference. Original engine/model/fragment/consensus/prior authors above retain credit. J's additions are cohort selection, read-only observation, evidence packaging, bounded source audits, paired diagnostic reports and calibration/report rule evaluation. No new training corpus or model checkpoint is adopted. The existing v9 working assumption and original review limitations remain recorded in exported evidence; reuse is not organizer certification. Original helper/reference code and notices are carried with the evidence ZIP. Source training-cohort results do not establish independent performance.
