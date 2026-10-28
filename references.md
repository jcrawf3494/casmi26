# References

Reviewed 2026-10-28. These are works cited for conceptual comparison, not assets imported into our solution. Our submission uses our own weights, code and existing registered data. No competitor notebook is copied into this repository, executed, or used to supply predictions.

## Supplied public notebook

**busyaprime** (account identified in the notebook's run history; personal name not established). *LB 0.477 — Two 0.472 Fixes, Merged the Right Way*. Supplied file: `lb-0-477-two-0-472-fixes-merged-the-right-way.ipynb`, downloaded by J. The notebook identifies its m1 run as `busyaprime/33-casmi26-px-m1`, submission57722897, score0.477, read2026-10-28 08:48UTC; J confirms0.477. The exact current public URL/version could not be independently retrieved. Citation refers to the supplied executed file, including its embedded base notebook and credits, inspected as text without executing it.

Contribution credited to this notebook: analyzing interactions between two public modifications; evaluating the fragment leader rule on its original contender order, then retaining that leader change over a stronger tail ordering. Its reported seven submissions change multiple switches in some comparisons, so individual causal contributions are not fully isolated. Visible execution processes12 molecules and gives zero physical leader moves; hidden scoring predictions are not included.

## Authors and upstream works credited by that notebook

| Author / account | Work | Contribution cited |
|---|---|---|
| Roman Tamrazov (`romantamrazov`) | [CASMI 2026: Spectral Parallax](https://www.kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax), version22 | Immediate upstream; physical fragment check and optional provenance reranker. Provenance is OFF in the supplied0.477 run. |
| Roman Rozen (`romanrozen`) | [From Peaks to Structures](https://www.kaggle.com/code/romanrozen/0-468-casmi-from-peaks-to-structures) | Conservative leader / stronger tail consensus and outside-candidate collection. |
| alex chilton (`alexchilton`) | [Leader-Safe, Ranks2–25 at0.75](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-472-leader-safe-ranks-2-25-at-0-75) | Higher neural weight for ranks2–25. |
| Saner Turhaner (`sanpier`) | [PubChem + Neural025](https://www.kaggle.com/code/sanpier/pubchem-neural025-lb-0-466) | Spectrum–candidate scorer, reciprocal-rank fusion and helper modules. |
| Dmitrii Gluzdov (`dmitriigluzdov`) | [The Data Behind Spectra to Structures](https://www.kaggle.com/code/dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures) | Embedded reported0.465 base, attributed asset collection, candidate channels, documentation/NP priors and development panel. |
| Huseyin Emre Aksoy (`huseyinemreaksoy`) | [Author profile](https://www.kaggle.com/huseyinemreaksoy); `frag_rescore.py`, as credited in the supplied notebook | Untrained MetFrag-like fragment scorer, stated Apache-2.0, reached through the upstream v7c notebook. |
| Kozykorpesh (`kozykappa`) | [Balanced Acquisition Evidence](https://www.kaggle.com/code/kozykappa/lb-0-468-balanced-acquisition-evidence) | Reproducible V2 consensus/evidence pipeline credited by Spectral Parallax. |
| Ahmed Berat Özer (`ahmedberatozer`) | [Long-schedule spectrum model](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-spectrum-model-long) and engines credited in the embedded base | Base model/ranker packaging; longer neural model is used in other experimental rows, **not the selected m1 model**. |
| Coley research group; Sam Goldman, Runzhong Wang, Rui-Xi Wang and collaborators | [ms-pred: ICEBERG and GLACIER](https://github.com/coleygroup/ms-pred) | Original forward-spectrum model research/software. Official repository is MIT-licensed; that does not settle the training provenance of every checkpoint. |

The embedded base additionally credits **canqiang** (E006 inference base), **prvsiyan**, **megayak**, **seyitkaangunes** (second engine/analog/fusion), **flexonafft** (N1 challenger), **hengck23** (DreaMS resource), and public spectral-library authors. This preserves their attribution without asserting that every credited component is active in the final configuration. See the supplied file's §8 and embedded base §6 for the original full credits.

## Competition-rule review

**Finding: the described approach is compatible in principle; full asset-level compliance is not established from the supplied notebook.** A public score does not certify prize eligibility. No claim of disqualification is made.

Sources: [competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules), the repository's [host-ruling capture](docs/COMPLIANCE_HOST_RULINGS.md), and [current project rules](rules.md). Live Kaggle pages were attempted on2026-10-28 but exposed no substantive text to the reader; the detailed conclusions rely on the previously captured host replies, not a fresh authenticated ruling.

| Item disclosed in supplied notebook | Assessment | Evidence / remaining condition |
|---|---|---|
| Offline candidate ranking, RRF, physical fragmentation, candidate-derived formulas | Compatible in principle | No need for true hidden formula or labels. Host rulings permit candidate-derived formulas. Oracle-formula panel diagnostics must remain separate from inference; they are not deployable accuracy evidence. |
| PubChem, COCONUT, ChEBI, LIPID MAPS, MassSpecGym; distributed GNPS/MassBank/MoNA | Host-cleared categories | Threads741857,743234,742991,745841,744556 in the captured rulings. Clearance of a source category does not authenticate an arbitrary repackaged artifact. |
| LOTUS / NPAtlas and documentation priors | Potentially eligible with attribution/provenance | Supplied credits give mixed LOTUS licence descriptions (CC0 vs CC BY4.0) and NPAtlas CC BY-NC4.0. Exact versions and notices need checking before adopting them. No such table is adopted here. |
| Official MassSpecGym ICEBERG/GLACIER checkpoints | Host-cleared **specific checkpoints**, not every weight with those names | [Host discussion744338](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338), [745841](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745841). The [official model repository](https://github.com/coleygroup/ms-pred) also advertises NIST23-trained weights. Need the actual packaged checkpoint's training lineage and reproducible recipe; no checkpoint was downloaded or authenticated here. |
| NIST | Prohibited except the specific host-grandfathered GNPS-NIST14-MATCHES release | Threads744556/745832 in captured rulings. The supplied prior documentation mentions a NIST depositor/source flag. Public PubChem metadata bearing that name is not by itself proof of using restricted NIST spectra, but its derivation is unresolved and not an approval to adopt it. We do not use it. |
| Competitor-trained FPNet, spectrum model, rankers and derived assets | Competition eligibility conditional; **forbidden for our project** | Hosts require permitted data, redistribution of derivatives and published reproducible training code. Our rule§0.7 separately forbids competitor weights/checkpoints/embeddings/predictions/candidate artifacts even if competition-legal. Read ideas, implement/train ourselves. |
| CC BY-NC / CC BY-NC-SA labels | Not an automatic competition violation | [Host discussion744556](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744556) permits open NC datasets under its stated derivative/reproducibility conditions. Exact code, weight and underlying-data notices still matter; a code licence alone is insufficient. Our submission introduces no new NC asset. |
| Runtime, Internet and public access | Partially supported, not fully verified | Metadata shows InternetOFF. Visible run≈24.5min is12-molecule smoke, not hidden400-molecule runtime. Author reports full hidden execution but we cannot independently establish its duration. Dataset pages/provenance/training recipes need artifact-level confirmation for a full eligibility attestation. |

The attributed bundle is [Dmitrii Gluzdov's Public Models and Candidate Sets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets); the neural model is [Saner Turhaner's spectrum model v1](https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1). These links identify what needs auditing, **not authorization to use them**. Public labels in the supplied credits and datasetVersion IDs do not establish each file's training data, accessibility at the required time, or licence inheritance.

## What we adopt now

Only conceptual references, recorded in ideas117/118 and the existing ideas023/028/045/047/048. The current [comparison submission](submission_comparison_20261028/README.md) deploys our pre-existing046/050 work. It imports no competitor code, data table, model, prediction or candidate list. Future reference-inspired changes will be evaluated separately after this measurement.
