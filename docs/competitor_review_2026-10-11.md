# Competitor notebook review (2026-10-11)

> **Idea fuel only (rules.md §0.7, §9.6).** Nothing here is adopted. Every idea below enters as an
> `ideas.md` entry (idea_040 to idea_049) and gets built and trained by us. We never attach,
> download or load another competitor's weights, checkpoints, candidate tables or other outputs.
> Every score quoted here is the notebook author's own claim on the public LB. Nobody here has
> re-measured any of it.

J picked six public Kaggle notebooks. The uploaded `archive (27).zip` holds only the four
RDKit 2026.03.3 wheels (cp310 to cp313) behind the host's `metric/rdkit-2026-3-3-wheel` Dataset. It
contains no notebook.

## 1. The six notebooks at a glance

| Notebook (author) | Public LB (claimed) | What it is | Can we copy it? |
|---|---|---|---|
| `casmi-mean-reciprocal-rank` (Kaggle metric, v14) | n/a | The official scorer | Code is Apache-2.0. It exposed a bug in **our** metric (§2) |
| `analog-propagation-casmi-2026-baseline` (prvsiyan) | 0.340 | Self-contained retrieval engine with a long, honest write-up of what worked and what failed | **No.** Its weights, ranker rows and pools are competitor Datasets. Its ideas are the most useful in this set |
| `enveda-casmi-2026-v18-sovereign-zenith` (bobthebot369) | 0.421 base | Fuses Ahmed Berat Özer's "v4n" engine with prvsiyan's engine | **No.** Built on Datasets labelled "Other (non-commercial)" |
| `casmi26-v1-1-metric-audit-and-safe-tail` (obstacledeveloper) | 0.425 / 0.433 | Same lineage plus a post-ranking dedupe and tail fill | **No** (same reason) |
| `casmi26-public-baseline-adaptation-experiments` (flexonafft) | 0.436 base | Same lineage plus a fusion overlay. Both overlays were no-ops (0 molecules changed) | **No** (same reason) |
| `casmi26-metric-fusion-consensus-backfill` | 0.436 base | Same notebook as the one above | **No** (same reason) |

**Takeaway.** The public 0.42 to 0.44 notebooks are one lineage: Ahmed Berat Özer's engine, plus
prvsiyan's analog propagation, a PubChem popularity prior, a PubChem tier at fixed slots and
GLACIER re-ranking. The notebooks' own notes say Ahmed's Datasets are "Other (non-commercial)", so
that lineage fails rules.md §5 and §0.7. The ideas are still usable once we rebuild them ourselves.

## 2. Bug found in our code (fixed on this branch, idea_040)

The official metric calls `Chem.RemoveStereochemistry(mol)` **before**
`TautomerEnumerator.Canonicalize`. `src/casmi/metric.py` did not. A stereocentre can pin a double
bond, so one skeleton drawn with and without stereo canonicalized to two different InChIKey14s.
Verified locally with RDKit 2026.03.3 on the host's own regression case:

| SMILES | ours (before) | official |
|---|---|---|
| `C=C(C)C1CCC2CCC(=O)C=C2C1` | UMCVTKGFWFSNGJ | UMCVTKGFWFSNGJ |
| `C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1` | **PUSIBJUZNMNGHT** | UMCVTKGFWFSNGJ |

This affected CV scoring and InChIKey14 dedupe, so a submission could waste a slot on a duplicate
or score a correct answer as wrong. The fix is in `metric.py`, with `tests/test_metric.py` and the
six stamped notebooks re-stamped. **Follow-up:** exp_004's canonical-key cache on Drive was built
with the old function and needs a rebuild before its numbers are reused.

The official metric also accepts several comma-separated answer SMILES per molecule. We don't need
that for scoring, but it's worth knowing.

## 3. Ideas, ranked by how much they could move us

Our position: Layer A only (exp_002, LB 0.127). That means C2 and C3 currently score close to zero.

| # | Idea | Their evidence (claimed) | Already in ideas.md? | New entry |
|---|---|---|---|---|
| 1 | **Mass-shifted analog propagation.** `score(c) = max over analogs a of sim(a)^3 × Tanimoto(c, a)`. Analogs are library spectra within ±200 Da, compared with a shifted (modified) entropy similarity. It reaches C2 molecules that have no reference spectrum, and C1 falls out free as the zero-shift analog | C2 holdout MRR 0.138 random → **0.521** (0.551 after items 3 and 4). LB 0.151 → 0.233 when added | Partly (idea_001 uses modified cosine, but only for direct matching) | idea_041 |
| 2 | **Spectrum → fingerprint model scored by `f·z`.** `f·z` with raw logits is exactly the Bayes log-likelihood, so ranking is one matmul. Trained with softmax CE against **63 decoys from the same ±10 ppm window**. Two input views: a per-spectrum model and a merged multi-spectrum model (`merge_p 0.6`), each fed its own view, then averaged | Alone 0.468 to 0.517 on C2. The **two-view pair added +0.019 LB**, their largest isolated effect. A third model of the same view lost 0.006 | Paradigm yes (idea_008/009/015). The in-window decoys, two views, best-checkpoint and fp16 details are new | idea_042 |
| 3 | **Index the library on molecular-formula mass**, not precursor+adduct. That avoids riken's absolute-precision ppm failures and gnps's wrong adduct labels (121,805 train spectra disagree by >10 ppm) | C1 0.9206 → 0.9253 with *fewer* spectra inspected | Related to idea_016 | idea_043 |
| 4 | **Instrument-matched analog representatives.** One spectrum per structure, preferring the test's instrument (timsTOF), then the richest. Matching CE or polarity instead *hurt* | Analog channel 0.524 → 0.541 → 0.551 (with N_ANALOG 200) | Related to idea_039 | idea_044 |
| 5 | **MetFrag-lite in-silico fragmentation.** Break every bond and bond pair, allow ±2 H, score the explained sqrt-intensity. It needs no training and is nearly independent of analogs (r = 0.058) | +0.021 LB. Within-isomer-group MRR +0.109 over random | No | idea_045 |
| 6 | **GBM ranker over the channels**, with folds held out **by query** and class priors mixed (W1 = 0.30/0.60). Bag over 4 seeds, because unseeded `HistGradientBoosting` alone moved LB by 0.006 | Four-channel ranker C2 0.612 vs 0.606 for a z-score blend | idea_028 (AutoGluon) is close | folded into idea_042 / idea_028 note |
| 7 | **Forward-simulation re-rank inside same-formula groups.** `z(ranker) + λ·z(GLACIER)`, with GLACIER predicting [M+H]+ only. ICEBERG *hurt*: it was trained on Orbitrap/QTOF data and the test is 100% timsTOF | GLACIER-only beat ICEBERG+GLACIER, 0.417 vs 0.402. Forward stage alone +0.007 | idea_012 | idea_046 (adds the GLACIER-only / [M+H]+ detail and the eligibility status) |
| 8 | **Popularity prior.** `z(ranker) + 0.15–0.25 × (log1p #PubChem SIDs + log1p #PubMed PMIDs)`, applied only within the top 60 and only when the best library match is below 0.90 | +0.008 to +0.010 LB | idea_023 (refines it with real counts) | idea_047 |
| 9 | **PubChem-only tier at fixed slots.** Gated on library match < 0.90. PubChem structures fill slots 4/8/12/16/20, or 2/4/6/8/10 when their fit beats the pool's best by a margin, and never pass through the ranker. A promotion rule lets one lead when S > 6 and pop ≥ 5. **Merging PubChem into the pool was catastrophic: 0.335 → 0.205** | Tier + prior +0.009. Promotion claimed ≥ +0.024 | idea_006 / idea_018 adjacent | idea_048 |
| 10 | **Library confidence lock.** A molecule with a library match of 0.90 or more stays at rank 1 and is never touched by priors or simulators | Used in every top notebook | idea_018 | note on idea_018 |
| 11 | **Reciprocal-rank fusion of two engines.** `1/(3 + r1) + 0.6/(3 + r2)`. Vote once per metric identity per engine | 0.42x lineage | idea_024 | note on idea_024 |
| 12 | **Entropy similarity with entropy weighting** instead of cosine | C1 0.893 → 0.93 | idea_003 | evidence note on idea_003 |

## 4. Measured dead ends (theirs), worth knowing before we spend time

Each of these is one author's measurement on their own setup, so treat it as a prior, not a result.

- **NP-likeness prior: 0.037 MRR, worse than random** (0.138). This is negative evidence for our idea_017.
- **Bigger candidate pools dilute ranking.** ±20/±30 ppm and all PubChem isomers all lose. At ±10 ppm
  the median is about 56 candidates and recall in their holdout was 100%. They measured a timsTOF
  calibration offset of +1.4 ppm.
- **A candidate cap before the ranker** (top 80 by `lib_sim×100 − |Δm|`) silently drops 24% of C2
  answers while C1 retention stays at 0.992. Lesson: **check retention per class.**
- Targeted derivative enumeration (±O, ±CH₂, ±hexose) did not help.
- DreaMS embedding cosine as the analog similarity was worse than shifted entropy, because it has no
  mass-shift invariance.
- A cross-encoder head over (z, f) can't beat `f·z`, since it never sees the peaks. To separate
  isomers you need a model of which bonds break.
- Explicit formula prediction only shrinks the candidate set 1.4×, because 72% of window candidates
  already share the true formula.
- Test-time averaging of one model over both views loses to feeding it the view it was trained on.

## 5. Evaluation lessons that apply to our harness (idea_049)

- **The public LB is about 132 molecules, so one molecule is worth about 0.0076.** Byte-identical
  reruns differed by up to 0.007. Submit an unchanged notebook twice to measure the noise floor, and
  change one thing per submission. This sharpens idea_029.
- **Their implied class mix:** C1 ≈ 16% (library-only 0.151 ÷ C1 MRR 0.93), C2 ≈ 27–30%, C3 ≈ 55%.
  Our 0.127 Layer A score is consistent with that. Their pool recall on C2 was about 1 with train ∪
  COCONUT, so **ranking, not recall, was their bottleneck.** This is inference from their LB, not
  a measurement.
- **Two leaks in masked holdouts.** (a) Provenance features such as "train vs COCONUT" or a
  NaN-for-train NP-likeness score leak the answer (0.94 vs an honest 0.55). (b) A C1 simulation must
  drop the query's own *source library*, not only its InChIKey. This complements our idea_022/025
  guards.
- Local CV was good at catching broken things (retention, leaks) and bad at choosing between two
  working configurations.

## 6. Licence audit of everything these notebooks use

Checked against rules.md §5 (commercial use + redistribution, no NIST) and §0.7 (no competitor
artifacts). "Verified" means I read the licence at the source today.

| Asset | Used by | Licence / provenance | Status for us |
|---|---|---|---|
| Ahmed Berat Özer Datasets (`casmi26-v4b-models`, `-v3-models`, `-v2-pool`, `-pubchem-tier`, `-fpnet-full1`, `-iceberg`) | 4 of 6 | "Other (non-commercial)" per the notebooks' own note | ❌ Fails §5.2 and §0.7 |
| prvsiyan Datasets (`casmi26-fp-models-v2`, `ranker-features`, `coconut-casmi26-candidates`, `pubchem-npformula-massindex`, `pubchem-popularity-counts`, `forward-reference-stack`) | all 5 engine notebooks | Labelled CC0 / CC BY / mixed. The author says the models are trained on competition data | ❌ §0.7 (competitor artifacts). Rebuild from sources |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior`, `hengck23/…dreams…`, `eveliaveldrine/rdkit-wheels` | 4 of 6 | Competitor Datasets | ❌ §0.7. Rebuild from sources |
| ChEBI + LIPID MAPS bundle | sovereign-zenith lineage | CC BY-NC-SA 4.0 per prvsiyan. LIPID MAPS terms page blocked automated fetch | ❌ as bundled (NC). ChEBI alone needs its own check |
| **COCONUT 2.0** | pool | **CC0, verified** on coconut.naturalproducts.net/download ("No attribution is required"). prvsiyan's CC BY label is stale | ✅ Eligible. Parked by J on 2026-10-07 |
| PubChem (structures, CID–SID, CID–PMID) | tier and prior | NCBI public data. Our register already lists it as public domain, not yet ticked | ⚠ Verify the register entry before use |
| MassSpecGym data | GLACIER/ICEBERG training | **MIT, verified** on the HF dataset page | ✅ Eligible, though the NIST-free composition is still to confirm from the paper |
| ms-pred code (ICEBERG, GLACIER) | forward stage | **MIT, verified** on GitHub | ✅ Code eligible |
| GLACIER / ICEBERG MassSpecGym checkpoints | forward stage | Dropbox links with **no licence stated**. NIST-trained weights also exist, sent on request with proof of a NIST licence, so they must never be the ones used. The notebooks say the host allowed MassSpecGym-trained models and GLACIER by name (not verified here) | ⚠ Unverified. Either confirm the terms or retrain on MassSpecGym ourselves |
| DreaMS | tail channel | Code MIT (verified). Zenodo weights CC BY 4.0 (verified). Pretrained on GeMS/MassIVE. The fine-tuning data for `embedding_model.ckpt` is not stated | ⚠ Unverified training data (idea_010 stays blocked) |
| Competition data | all | prvsiyan states **CC BY-NC 4.0** and no redistribution | ❓ Question for J (below) |
| Official metric code / RDKit wheel | all | Apache-2.0 / BSD-3 | ✅ |

## 7. Questions for J

1. **Competition data licence.** One notebook says the competition data is CC BY-NC 4.0. Read
   literally, §5.2 ("no NC clauses") would then cover every model we train on `train.parquet`.
   Presumably the competition data is exempt as the host's own data. Should §5 say so explicitly?
2. **Unpark COCONUT?** Ideas 1, 2 and 5 rank a candidate pool. For C2 that pool has to reach beyond
   the train structures, since C2 answers have no train spectra by definition. COCONUT is CC0
   (verified), and the competitor evidence says train ∪ COCONUT already covers most C2 answers.

## 8. Suggested order of work for us

1. Rebuild exp_004's canonical-key cache with the fixed metric, then re-score anything already
   quoted on CV.
2. Fold ideas 3, 4 and 12 into Layer A. They are cheap and use competition data only.
3. Build idea 1 (analog propagation) on our C2 scaffold folds, first with the train-only pool, then
   with train ∪ COCONUT if J unparks it.
4. Rework exp_013 toward idea 2 (decoys from the ±10 ppm window, two input views).
5. Add idea 5 (MetFrag-lite) and a query-grouped GBM ranker (idea 6).
6. Do ideas 7 to 9 (forward re-rank, popularity prior, PubChem tier) only after their licences are
   verified (§6).
