# Lessons from other competitions (ideas only)

Source: write-ups J pasted on 2026-10-06 (BMS Molecular Translation 3rd/4th, Open Polymer 2025 1st–5th,
CHAMPS 1st, Leash BELKA 1st/5th), plus a check of current MS/MS literature. Nothing here is a decision
and nothing was copied into the casmi26 repo or ledgers. "→ CASMI" lines are my suggestions.

Age warning: CHAMPS (2019) and BMS (2021) predate today's MS/MS models. Take their **process** lessons,
not their architectures.

---

## 1. Generate many candidates, then rerank (BMS 3rd and 4th)
- 3rd place pooled candidates from 5 different image→InChI models plus beam search, then sorted by
  (RDKit-valid first) → (average training loss across all models, lowest first). Single models scored
  0.8–0.9 on the LB; the reranked pool reached 0.54. Most of the gain came from reranking, not from better models.
- A learned pointwise reranker (real/fake classifier on beam-search negatives) did **not** work for them;
  plain averaged model likelihood did.
- 4th place: take the first RDKit-valid beam result. Re-run a wide beam (32) only on the ~3,500 rows
  still invalid. Cheap, targeted extra compute.
- → CASMI: fusion should score the **pooled** candidates from A/B/C with every scorer you have and
  average, rather than interleaving three ranked lists. Spend expensive compute only on molecules where
  the cheap layers are unsure.

## 2. Close the CV/LB gap by making training look like test
- BMS: test images had more salt-and-pepper noise; adding that noise as augmentation fixed the CV/LB gap.
  Pseudo-labelling test images also helped (4th used ~1.3M pseudo-labels).
- Polymer: the final ranking came down to a shift in **one** target between train and test. 2nd place says
  a 2021 baseline plus the right shift correction matched his final ensemble.
- → CASMI: test is all Bruker timsTOF, while train mixes instruments. Spectrum augmentation that mimics
  timsTOF (peak dropout, intensity noise, small m/z jitter) and the instrument-matched dev set are
  the analogues. Check CV per novelty class against the LB early so a gap shows up before it's baked in.

## 3. Validation that matches the test split
- Polymer 1st: external data goes **only into training folds**; CV is scored on host data only, so tuning
  external-data choices can't fake a better CV.
- BELKA 1st: held out 3% of building blocks so validation contained molecules with unseen blocks,
  mirroring the test's novelty mix. Polymer 5th used grouped CV for the same reason.
- Polymer 1st found a bug that gave unrealistically good CV, then added Tanimoto ≥0.99 near-duplicate
  removal. In hindsight he says exact canonical-SMILES dedup was enough. (Corrects my earlier summary.)
- → CASMI: split by InChIKey14 (all spectra of a molecule in one fold) and build C1/C2/C3-style folds
  (in library / in PubChem only / novel scaffold). External spectra only ever in training.

## 4. Audit for leakage. This is the most CASMI-specific finding
"MassSpecGym in the Wild" (arXiv 2606.19624, June 2026) found problems in at least 17 of 26 papers
reporting MassSpecGym results:
- **Canonicalization mismatch:** true answers kept their source formatting while decoys were
  RDKit-canonical, so models learned syntax. One method fell from 82% to 7% Hit@1 once fixed.
- **Spectrum-blind baseline:** ranking candidates by PubChem's default order, with no spectrum at all,
  got ~50% Hit@1. Candidate popularity is a strong prior and also a leakage alarm.
- **Pretraining leakage:** decoders or simulators pretrained on molecules similar to test, or a formula
  predictor trained on test, inflated scores (e.g. MIST retrieval 67.8% vs 53.8% when properly split).
- **Batched-inference mask bug** in a widely reused encoder inflated de novo Top-1 from 10.7% to 31.8%.
- → CASMI: (a) run every candidate and every label through the same RDKit 2026.03.3 pipeline;
  (b) add a "spectrum masked" control run, where the score must collapse; (c) try a candidate-popularity
  prior as a ranker **feature**; (d) before using any pretrained weights, check what molecules they saw
  against the dev set.

## 5. External data: per-source handling, but don't over-clean
- Polymer 1st cleaned each source with isotonic rescaling, error-based filtering, and an Optuna-tuned
  weight per source. When duplicates conflicted, the row from the lower-weight source was dropped.
- His own caveat afterwards: the cleaning gave a slight public-LB gain but **backfired on private LB**.
  His best raw private scores used lots of uncleaned external data. 24th place saw the same.
- → CASMI: weight spectral sources (instrument / library) rather than hard-filtering them, and judge
  each choice on the instrument-matched dev set, not on overall CV.

## 6. Pick final submissions to survive a shake-up
- Polymer 1st submits one "trust CV" and one "trust LB" final. That's what saved him.
- Polymer 1st probed the LB with ±0.1σ shifts per target and found broken test labels. Not expected here,
  but with ~400 test molecules the public LB will be noisy, so don't chase small LB gains.

## 7. Modelling habits that kept recurring
- **Bigger isn't better on small data.** BELKA 1st used a 4-layer, 32-dim transformer. ModernBERT-large
  lost to base. Polymer 3rd found batch 64 beat 128/256.
- **Simple tokenization wins.** Character-level beat BPE, SentencePiece and atom tokenizers (BELKA 1st and 5th).
- **General code models beat chemistry-specific ones on SMILES.** ModernBERT and CodeBERT beat
  ChemBERTa and polyBERT for Polymer 1st.
- **Pretrain on a cheap auxiliary task with low overfitting risk.** BELKA 1st: MLM then SMILES→ECFP.
  Polymer 1st: pairwise "which is higher" ranking on pseudo-labels (RankUp). DiffMS does the same idea
  for spectra (spectrum→fingerprint, fingerprint→structure on 2.8M pairs).
- **Augmentation:** 10 random SMILES per molecule at train time; 50 at test time with the median taken
  (~0.01 LB). More train-time augmentation was not better. Random stereoisomers and tautomers hurt.
- **Ensembles:** CHAMPS 1st used medians of model subsets (choose the best 9 of 13 by agreement with the
  overall median). BELKA 5th trained each architecture on a different fold to get diversity when compute
  was short.
- **AutoGluon** "best" preset beat a hand-tuned XGB+LGBM+TabM ensemble with ~20x less compute. That makes
  it a strong first baseline for a tabular reranker.
- **Domain-aware heads:** CHAMPS 1st split 8 coupling types into 33 sub-types, each with its own head.
  "Cutout" (drop 2 atoms and everything touching them) was a strong regularizer.
  → CASMI: per-adduct handling; peak dropout as the cutout analogue.

## 8. RDKit and process hygiene
- RDKit can segfault on odd inputs. Run parsing in a `multiprocessing.Pool` with a timeout so a crash
  becomes `None` instead of killing a 9-hour Kaggle run (BMS comments).
- A silent feature bug: Polymer 1st's "torsion" fingerprint was actually a second atom-pair generator
  (`GetAtomPairGenerator` used by mistake). A one-line test per featurizer would have caught it.
- `RemoveHs` before building graphs helped Polymer 3rd's GNN.
- Iterate on ~10% of the data first, then scale up (BMS 4th). Keep a running "didn't work" list; every
  winner published one.

## 9. Where MS/MS state of the art is now (for calibrating effort)
- Retrieval with a known formula (corrected MassSpecGym): MIST ~54% Hit@1, ~75% Hit@20.
- De novo, leakage-controlled: still single digits. Test-time-tuned LM (ICLR 2026) 3.2% Top-1 vs DiffMS
  2.3% on MassSpecGym; 14.0% vs 8.3% on NPLIB1. It pretrains on ~4M **simulated** spectra (no NIST),
  uses formula-constrained decoding, and fine-tunes per test cluster on retrieved similar training
  examples. That is costly per spectrum and needs a check against the 9h limit.
- A 2026 review: >95% of compounds in leakage-controlled benchmarks are still not recovered exactly.
- → Supports the current plan: most MRR will come from Layers A/B; Layer C is a late add-on.
  Check licences of any of these before use, per project rules.

## The CHAMPS repo J linked
github.com/mv-lab/CHAMPS-Kaggle19 holds GNN / MPNN / SemGCN / SchNet / LightGBM notebooks from the 2019
competition. No licence is shown, so it is ideas only (as J said). The 1st-place team's own code is
github.com/boschresearch/BCAI_kaggle_CHAMPS (MIT). Nothing from either was copied.

## Sources
- Pasted Kaggle write-ups (J, 2026-10-06)
- MassSpecGym in the Wild: https://arxiv.org/html/2606.19624v1
- Test-time tuned LMs for MS/MS: https://arxiv.org/html/2510.23746v2
- De novo MS/MS review (Molecules 2026): https://www.mdpi.com/1420-3049/31/5/769
- MassSpecGym: https://github.com/pluskal-lab/MassSpecGym
