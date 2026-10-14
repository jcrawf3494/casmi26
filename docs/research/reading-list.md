# Reading list: understanding CASMI26 (spectra → structure)

Ordered from "what is this" to "how the best methods work". ★ = start here.
Items marked (new) are not yet in casmi26/resources_index.md.

## 1. The problem in plain terms
- ★ **MassSpecGym** (NeurIPS 2024). The clearest framing of the three tasks: retrieval, de novo,
  and spectrum simulation, which match our Layers B, C and the reranking idea.
  https://arxiv.org/abs/2410.23326 · code https://github.com/pluskal-lab/MassSpecGym
- ★ (new) **Mass spectrometry-based metabolomics: a guide for annotation, quantification and best
  reporting practices** (Alseekh et al., Nature Methods 2021). Chemist's view of how MS/MS
  annotation works in the lab: adducts, formulas, library matching, confidence levels.
  https://research.chalmers.se/en/publication/525018
- (new) **Machine Learning in Small-Molecule Mass Spectrometry** (Annual Review of Analytical
  Chemistry, 2026). A recent overview of spectrum prediction, learned spectral matching and
  structure prediction. https://par.nsf.gov/biblio/10636863-machine-learning-small-molecule-mass-spectrometry
- (new) **Computational methods for metabolite identification, with emphasis on ML** (Nguyen et al.,
  Briefings in Bioinformatics 2018). Older, but explains the fundamentals (fingerprints,
  fragmentation trees, kernels) that newer papers assume. https://pmc.ncbi.nlm.nih.gov/articles/PMC6954430/

## 2. How earlier CASMI contests went
- ★ (new) **CASMI 2022 results** (Fiehn lab). The best teams got 2D structures right only up to ~38%;
  formulas and adducts were much easier. https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results
- (new) **CASMI 2016: automated methods** (Schymanski et al., J Cheminformatics 2017). What the
  winning pipelines did: formula → database candidates → fingerprint/fragmentation ranking.
  https://hal.inrae.fr/hal-02626233
- (new) **Revisiting five years of CASMI contests with EPA identification tools** (2020). Shows how
  much a candidate database plus metadata priors alone can achieve.
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7345619/

## 3. Method papers, one or two per layer
- Layer A (library matching): **matchms** https://github.com/matchms/matchms; spectral entropy
  (Li et al., Nature Methods 2021, cite only).
- Layer B (retrieval): **One Small Step with Fingerprints** (2025). A simple, strong
  spectrum → fingerprint → candidate pipeline. https://arxiv.org/abs/2508.04180
  Code for MIST, ICEBERG and SCARF: https://github.com/samgoldman97/ms-pred
- Layer C (de novo): **DiffMS** https://arxiv.org/abs/2502.09571 ·
  **Test-time-tuned LMs (ICLR 2026)** https://arxiv.org/abs/2510.23746
- State of de novo: **2026 survey** https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/

## 4. Read before trusting any benchmark number
- ★ (new) **MassSpecGym in the Wild** (June 2026). At least 17 of 26 papers had evaluation bugs or
  leakage. Explains why published numbers often don't transfer. https://arxiv.org/abs/2606.19624

## 5. Similar projects with code
- MassSpecGym (benchmark + baselines): https://github.com/pluskal-lab/MassSpecGym
- ms-pred (MIST / ICEBERG / SCARF): https://github.com/samgoldman97/ms-pred
- matchms (spectrum cleaning + similarity): https://github.com/matchms/matchms
- DreaMS / GeMS pretraining corpus: https://zenodo.org/records/10997887

Licences still apply: check any code or weights against the project rules before use.
