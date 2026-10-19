# exp_005 v2 executed review — 2026-10-19

- Author: J · notebook `exp_005_candidate-db_v2__20261018-2355.ipynb` · casmi stamp `331457f9e760` (its 24 files are byte-identical to main's `src/casmi/`) · key fingerprint `2979db353f27` (= exp_004 v3) · Colab CPU High-RAM, tier Better, 232.1 min (plan said 1–2 h; cell 05 alone 225 min at 55 structures/s).
- Path: **B** (`external_data` True, `external_assets` ['coconut']). COCONUT `coconut_csv_lite-10-2026.zip`, sha256 `a602502a4fa0950c…` (configured URL 403'd; cell 03 found the same file on the download page).
- Hypothesis: COCONUT alone holds ≥ 80% of `enveda-np-examples` structures under the metric key (Wilson 95% lower bound), so it is enough as the first external pool.
- Execution: cells 1–11 ran once, in order, no errors; code identical to `notebooks/exp_005_candidate-db_v2.ipynb` on main apart from the newer cell 00 stamp. The in-notebook archive failed (Colab `get_ipynb` returned None); the downloaded copy is this file.
- Pool (cell 06): 738,794 rows · 4 unparsed · 710,969 in 150–1,200 Da · **454,845 unique metric keys**, 26.0 MB. Packaged to Drive `candidates/casmi26-coconut-pool/`.
- Coverage (cell 07): **enveda-np-examples 236/240 = 0.983, Wilson [0.958, 0.994]**. Others: riken 0.756, mona 0.758, masaryk 0.753, msdial 0.743, drug_plus 0.683, massbank 0.570, gnps 0.352, spectraverse 0.333, pluskal_ms2 0.164, **enveda-180 50/182,939 = 0.0003**; all train 24,859/274,186 = 0.091 (0.272 without enveda-180). 430k pool structures have no train spectrum.
- Density (cell 08), np-examples queries, ±10 ppm median slate: train 13 → COCONUT 41.5 → union 59 (mean 26.6 → 88.2); in-window hit given in pool 0.996.
- Scope: np-examples coverage is a class-1-like proxy for COCONUT's reach into the test's NP chemistry, not a hidden class-2 coverage number (exp_029 measures reach for held-out structures). COCONUT reaches almost none of the drug-like enveda-180 chemistry.
- Eligibility: COCONUT CC0 / CC BY 4.0, host-cleared 743234, PROJECT_STATE §7; competition data under §5; RDKit BSD-3; no NIST, no weights, no competitor artifact.
- **Verdict: SUPPORTED — COCONUT is enough as the first path-B pool; no PubChem slice yet.**
- Next: exp_027 path B on Colab (reads the Drive package), then exp_029; upload `casmi26-coconut-pool` as a private Kaggle Dataset alongside.
