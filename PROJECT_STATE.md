# CASMI 2026 — PROJECT STATE
> Single source of truth. Update at the end of every working session. Upload to the Claude Project knowledge (or paste at session start) so the assistant is always current.
> Last updated: 2026-10-11 (session — competitor notebook review; metric stereo fix idea_040; no-competitor-weights rule; 77 tests pass)

---

## 1. Competition card (fixed facts)
- **Verified data schema:** see [docs/DATA.md](docs/DATA.md). This differs from the competition doc in a few important places — for example, train has no `spectrum_id`, and the train/test identity keys differ (`inchikey14` vs `molecule_id`).
- **Task:** Predict molecular structure from MS/MS spectra. Up to 25 ranked SMILES per `molecule_id`, semicolon-joined, best first.
- **Metric:** MRR@25. Match = same InChIKey14 after RDKit tautomer canonicalization (**RDKit pinned at 2026.03.3** — use the same version locally).
- **Key rule:** Predictions are per MOLECULE, not per spectrum (1–16 spectra each, median 3). Aggregate evidence.
- **Deadlines:** Entry/team merge Dec 7, 2026 · Final submission Dec 14, 2026 (11:59 PM UTC).
- **Submission environment:** Kaggle Notebooks, ≤9h runtime, **internet disabled** → all weights/DBs must be attached as Kaggle Datasets. File must be `submission.csv`.
- **Test set:** ~1,500 spectra / ~400 molecules, all Bruker timsTOF, natural-product-like, 157–1,159 Da (median 348), 10 adduct types.
- **Novelty classes (hidden per molecule):** 1 = in public spectral libraries → library matching · 2 = structure in PubChem/COCONUT, no public spectra → retrieval · 3 = not in PubChem → de novo.
- **Train:** ~2.5M spectra / ~275k structures, 12 source libraries. `enveda-np-examples` (250 compounds, 1,151 spectra) = golden dev set (same instrument + pipeline as test). `enveda-180` = instrument-matched but drug-like chemistry (domain shift!).
- **Collision energy:** use `collision_energy_ev` (aligned with test convention).

## 2. Strategy (agreed 2026-09-30)
Layered ensemble, fused per molecule, always fill 25 slots, dedupe by InChIKey14:
- **Layer A (Class 1):** precursor-mass filter (±ppm, per adduct) + spectral similarity (modified cosine / spectral entropy via matchms) against train spectra; score fusion across a molecule's spectra.
- **Layer B (Class 2):** formula inference from precursor m/z + adduct → candidates from COCONUT + mass-indexed PubChem slice (150–1,200 Da) → learned ranking (fingerprint prediction à la MIST, or contrastive spectrum–structure embedding; consider DreaMS init).
- **Layer C (Class 3):** de novo generator conditioned on spectrum + formula (DiffMS-style graph diffusion or SMILES decoder). Built last; fills tail slots.
- **Fusion:** confidence-gated — near-perfect library match ⇒ rank 1; else lead with Layer B; pad with Layer C + NP-likely DB hits. Tune slot allocation on validation.

## 3. Validation protocol
- Local 3-class simulation from train: C1-proxy = held-out spectra, structure still in train · C2-proxy = structure removed from spectra, kept in candidate DB · C3-proxy = structure removed from candidate DB.
- Report MRR@25 overall AND per class for every experiment.
- `enveda-np-examples` = domain-adaptation dev set (preprocessing, CE handling, thresholds).
- Metric code replicated locally with pinned RDKit: [ ] not yet done

## 4. Roadmap / status
- [~] W1: EDA **done** (exp_001); local metric done (self-test passes); validation split, trivial baseline submitted, Kaggle offline dry-run still open
- [ ] W2–3: Layer A (matchms similarity + curation sweep + per-molecule fusion)
- [~] W3–4: Candidate infra (COCONUT + PubChem mass-indexed parquet; formula inference) — **ON HOLD** (exp_005 built but parked; competition-data-first, see Decisions 2026-10-07)
- [ ] W4–6: Layer B learned ranker (A100 training)
- [ ] W7–8: Layer C de novo
- [ ] W9–10: Fusion tuning, runtime budget, final 2 submissions

## 5. Experiment log
| ID | Date | Approach | CV (C1/C2/C3/all) | LB | Verdict / notes |
|----|------|----------|-------------------|----|-----------------|
| exp_000 | — | (template) | — | — | — |
| exp_010 | built 2026-10-10 | Layer A tuning sweep (coordinate descent over similarity / curation / fusion / adduct / ppm) | not run | — | v1 stopped at cell 03 on 2026-10-11 (kernel restarted after cell 02's pip install, so `casmi` was gone). v2 (`exp_010_layerA-sweep_v2.ipynb`) skips the install when present, stops with "Restart session, then Run all" if pip replaces an imported package, and guards cell 03; ran end to end on synthetic data. Pre-registered stage order, strict `>` so ties keep the incumbent, bar = +0.02 MRR@25 over the inherited baseline. C1 only by construction (dev set is in-library); C2/C3 printed as n/a with the reason. v3 (`exp_010_layerA-sweep_v3.ipynb`, 2026-10-12): cell 02 hands pip a constraints file pinning every already-imported package, so installing matchms can no longer replace Colab's matplotlib — v2 hit its own guard on every fresh VM and needed Restart session + Run all. Unblocked by exp_004 v3: the rebuilt keys are identical, so a sweep on the current cache is final. |
| exp_011 | built 2026-10-10 | matchms + full dep closure as an offline Kaggle Dataset | n/a (infra) | — | BUILT, not run. A live wheel build during authoring caught two real defects: pip's `--platform` needs manylinux_2_17 AND _2_28 (matplotlib ships 2_17, so a single tag fails the whole closure), and the probe's two spectra need the SAME precursor m/z or ModifiedCosine's shift scores a disjoint pair 1.0. Licensing is a computed gate over each wheel's METADATA, not an assumption; ~191 MB over 40 wheels after dropping RDKit (exp_007 supplies the pin, which still satisfies matchms' `rdkit>=2024.3.5`). |
| exp_012 | built 2026-10-10 | idea_039: recount the idea_037 positive-pair census on `instrument_type`, not library membership | not run | — | BUILT, not run. Runs the SAME census under both flags so the inflation in exp_008's 8,909 is measured. Asserts the two flags actually disagree before publishing a recount. Gates exp_013. |
| exp_013 | built 2026-10-10 | idea_015: contrastive spectrum-structure encoder (peak transformer + fingerprint MLP, symmetric InfoNCE) | not run | — | BUILT, not run; **gated on exp_012** (refuses to train below 5,000 honest cross-instrument keys). Bars fixed up front: held-out retrieval@25 >= 0.30 and MRR@25 >= 0.10 vs a 0.025 random baseline. Reports a verdict of INVALID, not SUPPORTED, if the held-out pool comes out too small to compare against those bars. |
| exp_001 | 2026-10-04 | Combined EDA (sanity, library heterogeneity, instrument gap) | n/a (EDA) | — | SUPPORTED: large per-library heterogeneity + instrument gap. Clean arrays; `ppm` field garbage in aggregator libs; CE missing 40–100% in several libs; same-compound cross-instrument cosine 0.127 (naive — re-measure w/ modified cosine, idea_021); candidates/±10ppm median 445; top-64 peaks=97.8% intensity; test 79% [M+H]+; test mass 246–439 Da. See executed_experiments/exp_001/results.md |

| exp_014 | built 2026-10-11 | idea_041: train-only mass-shifted analog propagation (ideas 043/044) | not run | — | BUILT, NOT RUN; pre-registered C2 +0.020 MRR lift over mass-only, candidate recall gate; Colab. |
| exp_015 | built 2026-10-11 | idea_042: two-view fp32 fingerprint ranker, 63 in-window decoys | not run | — | BUILT, NOT RUN; selection on fold 0, held-out evaluation on fold 1; C2 +0.020 bar; Colab A100. Replaces no-go exp_013. |

## 6. Decisions log
- 2026-09-30: Layered ensemble architecture (A/B/C + fusion). Dedupe by InChIKey14; always 25 slots.
- 2026-09-30: Dev on Colab (A100 for training; T4/L4 for EDA/inference), checkpoints to Drive, submission assets versioned as Kaggle Datasets as soon as built.
- 2026-10-07 (J): **Competition data only for now.** exp_005 (candidate database, COCONUT + PubChem) is built but **ON HOLD** — external augmentation is deferred and revisited later only if competition-data-only layers fall short. The COCONUT licence call is therefore **deferred, not pending** (§7).
- 2026-10-08 (J): **Submission notebooks run ONLY on Kaggle** — no Colab branch, no Drive mount. Root cause of the exp_006 Kaggle crash: the Kaggle image ships the `google.colab` package, so the old "detect Colab by importing google.colab" logic fired on Kaggle and tried to mount Drive. Fixed in `src/casmi/paths.py` (detect Kaggle first, via `/kaggle/input` / `KAGGLE_KERNEL_RUN_TYPE`, before consulting `google.colab`) and in exp_006 (now `_v3`, Kaggle-only, loads `src/` from `casmi26-repo` via a path-candidate list). Rule codified in rules.md §0.4 / §1.3 and docs/ENV.md.
- 2026-10-09 (J): **One platform per notebook (rules.md §1.3a, runtime contract).** The 10-08 "detect Kaggle first via `/kaggle/input`" fix broke exp_009 on Colab, because Colab mounts Kaggle datasets at `/kaggle/input`. That made two flips, each fixing one platform and breaking the other. Now every notebook declares `CONFIG['runs_on']` and checks it with the only two platform-unique markers: `/var/colab/hostname` (Colab) and `KAGGLE_KERNEL_RUN_TYPE` (Kaggle). It also asserts `paths.ENV == runs_on`. `paths.py`, the template, both notebook skills and the precheck (pass 5, now enforcing this) all agree. exp_009 → `_v2`. Older notebooks get fixed when next revised. 
- 2026-10-10 (J): **Notebooks carry their own copy of the code (rules.md §1.3b).** Manual Drive syncs and `casmi26-repo` re-uploads kept going stale. Now `python -m casmi.stamp` writes `src/casmi/` into a generated cell 00 in each notebook, re-stamped in the same PR as any code change. The precheck fails a missing or stale cell 00. Drive `src/` and the `casmi26-repo` Dataset are retired. Kaggle needs only `casmi26-wheels` and the data. exp_002 → v3 and exp_009_v2 are stamped; older notebooks get stamped when next revised.
- 2026-10-11 (J): **No weights or trained artifacts from other competitors.** Public Kaggle notebooks, Datasets and repos for this competition are read only for ideas on improving our own models; anything adopted is reimplemented and trained by us (rules.md §0.7, §9.6).
- 2026-10-11 (J): **COCONUT stays on hold; build our own models on competition data first.** The competitor review (docs/competitor_review_2026-10-11.md) suggested unparking COCONUT (licence now verified CC0) for the C2 candidate pool; J declined. Focus is on building our own models as they stand; additional external training data can be added later if needed. The 2026-10-07 competition-data-first decision stands, so analog propagation (idea_041) and the fingerprint model (idea_042) start on the train-only pool.
- 2026-10-11 (J): **Competition data is exempt from the commercial-use/redistribution check (rules.md §5).** The organizers said the commercial-licence requirement covers the winning solution's *external* data, models and tools. Competition data is used under the competition rules, and models trained on it are fine. Everything external still passes §5 in full.

- 2026-10-11: exp_014 and exp_015 authored with competition-only candidates; no competitor artifacts and no external candidate database. Exp_014 prioritized, with exp_004 v3 metric-key cache a prerequisite. Outcomes await Colab execution; do not populate experiments.csv until review (rules.md §3.4).

## 7. Licensing register (commercial use + redistribution REQUIRED; NIST BANNED — incl. weights trained on NIST)
| Asset | Type | License | Verified? | Link/notes |
|-------|------|---------|-----------|------------|
| PubChem | DB | Public domain | ☐ | bulk download |
| COCONUT | DB | CC0 (download page, read 2026-10-11: "No attribution is required") | ☐ (deferred) | verification deferred — exp_005 on hold, competition-data-first (Decisions 2026-10-07); revisit terms if/when augmentation is needed |
| matchms | Code | Apache-2.0 | ☐ | |
| ms-pred (ICEBERG / GLACIER code) | Code | MIT (GitHub, read 2026-10-11) | ☐ | MassSpecGym-trained checkpoints are Dropbox links with NO stated licence; NIST-trained weights also exist (sent on request) and are BANNED. See idea_046 |
| RDKit | Code | BSD | ☐ | pin 2026.03.3 |
| MassSpecGym | Code/data | MIT (code); HF dataset card says MIT (read 2026-10-11) | ☐ | confirm NIST-free composition from the paper |
| DreaMS weights | Weights | Zenodo 10997887: CC BY 4.0; code MIT (read 2026-10-11) | ☐ | SSL model pretrained on GeMS/MassIVE; fine-tuning data of `embedding_model.ckpt` not stated |
| DiffMS checkpoints | Weights | ? | ☐ | check |
| MS2DeepScore weights | Weights | ? | ☐ | check |
| SIRIUS / CSI:FingerID | Software | ⚠ commercial restrictions likely | ☐ | ideas only unless verified; needs internet anyway |
| NIST | DB | ❌ BANNED | ✔ | do not touch, incl. derivatives |

## 8. Infrastructure
- Repo: `<github url TBD>` — notebooks thin, logic in `src/`
- Drive root: `/content/drive/MyDrive/casmi26/` — `data/`, `ckpts/`, `logs/`, `candidates/`
- Kaggle API key in Colab secrets; competition data pulled per session or cached in Drive
- Kaggle Datasets published: (none yet)
- Verified runtime + third-party library quirks: `docs/ENV.md` (pins, what Colab's Python
  resolves, required import shims). Read it before importing a third-party API in a notebook.
  First entry 2026-10-07: matchms renamed `ModifiedCosine` to `ModifiedCosineGreedy` in 0.32.0
  and changed its zero-shift branch, which affects how exp_003's output table reads.
  2026-10-08: the Kaggle image also ships the `google.colab` package, so importing it is NOT a
  valid Colab check. Submission notebooks are Kaggle-only (no Colab/Drive).
  2026-10-09: `/kaggle/input` is not a valid Kaggle check either (Colab mounts Kaggle datasets
  there). Platform is decided only by `/var/colab/hostname` / `KAGGLE_KERNEL_RUN_TYPE`; see
  docs/ENV.md "Runtime contract" and rules.md §1.3a.

## 9. Open questions / next actions
1. ~~Run EDA notebook~~ **done (exp_001)** — see executed_experiments/exp_001/results.md.
2. Replicate metric locally; verify on sample_submission. (self-test passes; still need sample_submission.csv to check the full pipeline.)
3. Estimate what fraction of enveda-np-examples structures are recoverable by pure library matching (Layer A ceiling check) — fold idea_021 (modified-cosine gap re-measure) into this.
4. ~~Kaggle offline dry-run with dummy model~~ **done (exp_006 v6, SUPPORTED)**: offline path works; attach `casmi26-wheels` to every submission notebook (the `casmi26-repo` Dataset is retired since 2026-10-10: code travels in cell 00). See executed_experiments/exp_006/results.md.
5. Verify licenses in §7 table.
6. Run exp_002 (Layer A baseline) using exp_001 defaults: top-64–128 curation, positive-mode [M+H]+ first, ±10 ppm candidate window.
7. ~~Before idea_006 (candidate DB), confirm the test mass slice~~ **confirmed (exp_003 cell 08: 206–479 Da)**, but idea_006 / exp_005 is **ON HOLD** — competition-data-first (Decisions 2026-10-07). Revisit the candidate DB + COCONUT licence only if augmentation is needed.
8. **Visible test = copies of `enveda-180` train spectra (exp_009).** Use it only as a smoke test with known answers. Never calibrate, score or estimate anything on it; the hidden test can only be judged via the LB.
9. **First LB score: 0.127 (sub-1011-1, exp_002 Layer A only).** Implies only ~14–16% of hidden molecules are in the train library, so ~85% are C2/C3. Layer A tuning can add at most a few hundredths; the leaderboard gap (top 0.484) is in Layers B/C. Reprioritise toward candidate retrieval (idea_006 / exp_005, currently on hold).
9. **Four notebooks are built and waiting on a run (2026-10-10).** Order matters: exp_012 (CPU, minutes) gates exp_013 (A100), and exp_010's winning config decides whether exp_011's matchms Dataset is on the submission path at all. Suggested order: exp_012 → exp_010 → exp_011 (only if exp_010 picks a matchms scorer) → exp_013.
10. **No merges.** Claude sessions push branches and open or update PRs only; J merges. Recorded 2026-10-10 at J's instruction.
11. **Competitor notebook review (2026-10-11):** see docs/competitor_review_2026-10-11.md. Found and fixed a metric bug (idea_040: stereo must be stripped before tautomer canonicalization) — **rebuild exp_004's canonical-key cache before reusing it.** The 10-11 exp_004 re-run did not do this: cell 04 resumed the existing parquet and recomputed 0 structures. Needs exp_004 v3 (stamped cell 00, cache invalidated on metric change). New ideas idea_041–049. Two open questions for J: (a) ~~exempt competition data in §5?~~ **J, 2026-10-11: yes, rules.md §5 now says so** (see Decisions). (b) unpark COCONUT (now verified CC0) for the C2 candidate pool?
12. **exp_004 v3 (2026-10-11):** `notebooks/exp_004_cv-harness_v3.ipynb` rebuilds the canonical-key cache with the stereo fix. Stamped cell 00, and the cache now carries a key-function fingerprint (`canonical_keys.meta.json`) so it rebuilds itself whenever the metric's canonicalization or RDKit changes. **Ran 2026-10-12 (21.3 min, tier=Best): SUPPORTED.** All 275,810 keys rebuilt on the fixed metric (fingerprint `2979db353f27`), cell 07 5/5 PASS, and every number identical to the 10-07 pre-fix run — the stereo strip is a no-op on train `normalized_smiles`, so **exp_002/008/012 need no re-scoring**. **Next:** re-upload `canonical_keys.parquet` + `canonical_keys.meta.json` to the `casmi26-exp004-keys` Kaggle Dataset, then run exp_014.

- **Review fixes to exp_014/exp_015 (2026-10-12, PR pending):** both notebooks died on cell 00 (the generated line read `len(Object.keys(fs))`, JavaScript) and carried a hand-edited stamp; both re-stamped with `python -m casmi.stamp`. `analog.mass_array` fell back to the raw `precursor_mz` where `molecular_formula` is missing, one adduct shift (~1 Da) off the neutral mass it is compared against, so those structures fell outside their own ±10 ppm window; it now takes the adduct shifts, and `neutral_mass` returns NaN for an unknown adduct instead of assuming a zero shift. exp_014 tier set to Best to match configs/exp_014.yaml; exp_015 reports on 300 molecules per class (`report_queries_per_class`) rather than 80, since the ±0.020 bar sits inside the noise of 80. Both notebooks now pass the precheck; 87 tests pass.
- **NEW (2026-10-11):** Run exp_014 first after confirming the exp_004 v3 canonical cache; then run exp_015. Both must report C1/C2/C3/all and candidate recall. C3 is unreachable under the train-only pool by construction; log the limitation. Use executed results before adding experiments.csv entries.

## 10. Reading list
MassSpecGym (NeurIPS'24) · DreaMS (Nat Biotech'25) · MIST + MIST-CF (Goldman'23) · DiffMS (Bohde'25) · FlowMS'26 · MARLIN'26 · MS-BART'25 · MSAnchor (AAAI'26) · FRIGID'26 · ICEBERG/SCARF (forward simulation rerank) · spectral entropy (Li, Nat Methods'21) · survey: "De Novo Structure Prediction from Tandem MS" (2026) · Spec2Vec / MS2DeepScore
