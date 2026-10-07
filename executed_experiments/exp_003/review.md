# Review — exp_003 (executed 2026-10-07 01:47, tier `Good`, 3.0 min)

## Run summary
exp_003 ran to completion on Colab after a matchms import failure in cell 02 was patched by a
pasted `[cell 02b]`. It produced all four intended measurements: the modified-cosine gap
re-measure (cell 05), a peak-truncation sweep (cell 06), a Layer-A ceiling on `enveda-np-examples`
(cell 07) and the full-test mass slice (cell 08). Two of the four numbers are trustworthy as
printed; the gap magnitude and the ceiling both measure something narrower than their labels
claim, for reasons given below. The decision the notebook was run to make — whether idea_015 stays
critical-path — comes out the same way under every correction, and comes out *more* strongly.

## Execution integrity
- All cells produced output and ran in order, 01 → 02 → 02b → 03 … 10.
- **cell 02 raised `ImportError: cannot import name 'ModifiedCosine' from 'matchms.similarity'`**
  and stopped partway. Everything before the failing line had already bound (`T_START`, `SRC`,
  `casmi`, `rdkit`, `paths`, `mrr_at_25`, `pd`, `tqdm`, `Spectrum`), and `[cell 02b]` supplied the
  rest (`ModifiedCosine` alias, `CosineGreedy`, `OUT`, `atomic_save`). Nothing downstream read an
  undefined name, and `T_START` was set before the error, so the 3.0 min elapsed figure is valid.
- `[cell 02 done]` never printed, so the archived notebook has one cell whose completion line is
  absent (rules §2). Cell 02b's print covers it. Cause and fix are recorded in `docs/ENV.md`.
- No other errors, no truncated loops, final log cell ran.

## Setup validity

### BLOCKER
**B1 — cell 07's "Layer-A ceiling" is not a cross-instrument ceiling, and the number that matters
most (MRR@25 = 0.9250) is measured on an easier task than the one it is used to reason about.**

Cell 07 builds its candidate library as
`lib = train[ok_ppm & (train['ingest_lib'] != CONFIG['ref_lib'])]` — it excludes `enveda-np-examples`
and nothing else. But `CONFIG['timstof_libs']` names five libraries, and the other four
(`enveda-180`, `masaryk`, `msdial`, `spectraverse`) stay in the candidate pool. Those are the same
instrument family as np-examples and as the hidden test. Cell 05, measuring the *gap*, deliberately
excluded all five (`other = train[~train['ingest_lib'].isin(TIMS)]`).

So the two headline numbers sit on different footings: cell 05 asks "how well does a timsTOF
spectrum match a non-timsTOF spectrum of the same molecule" (separation 0.1184) and cell 07 asks
"how well does a timsTOF spectrum match *anything else in train*, mostly other timsTOF" (MRR
0.9250). The apparent paradox — a similarity function that barely separates same from decoy
nonetheless ranking the right structure first 92.5% of the time — dissolves once you see that
cell 07 is largely matching timsTOF to timsTOF.

Why it blocks the stated conclusion: decision #3 in cell 09 reads "the structure is usually
reachable; ranking is where Layer A gains". That is true for a test molecule with a timsTOF
sibling in train, and unproven for one whose only library spectra live in the aggregator libraries
— which is exactly the population cell 05 shows is hard. The ceiling as printed cannot be used for
Layer-A planning or for a predicted-LB estimate.

Fix: re-run cell 07 with `lib` excluding all of `CONFIG['timstof_libs']`, matching cell 05's
`other`, and report the ceiling **split** by whether the query structure has a timsTOF sibling.
Two numbers, not one. Same tier, ~16 s of compute — cheap.

### WARNING
**W1 — the "reproduction check" failed and the notebook passed over it.** Cell 05 prints
`exp_001 reported 0.127 ... this run's naive control = 0.0337 (reproduction check)` and then says
nothing about the 3.8x discrepancy. The two are not comparable: exp_001 cell 08 measured
same-compound cosine over *any* cross-library pair (timsTOF↔timsTOF included), this run restricted
one side to non-timsTOF. The difference is the pair population, not the metric. Consequence: the
hypothesis was anchored to a number this experiment never reproduces, so "did modified cosine beat
0.127" is not a question this run can answer. The within-run lift (0.0337 → 0.1296 on identical
pairs) is the sound comparison and should be the one quoted.

**W2 — cell 05's 0.1296 is an upper bound, inflated by unconstrained adducts and unfiltered
precursor error.** Cell 04 pairs spectra on `inchikey14` alone: no adduct match, no
`ionization_mode` match, and no ppm-quality filter on the `other` side (cell 07 applies `ok_ppm`;
cell 04 does not). The printed table proves this bites, via a mechanism visible in matchms ≥ 0.32 —
`ModifiedCosineGreedy` delegates to `CosineGreedy` when `|Δprecursor| ≤ tolerance`:

- decoy column: modified 0.0112 == greedy 0.0112. Decoys are drawn within ±10 ppm of the query
  precursor (≈0.003 Da at m/z 300, under the 0.02 Da tolerance), so every decoy short-circuits.
  The mechanism is confirmed in this run's own output.
- CE-matched = True (n=15): modified 0.0627 == greedy 0.0627. Identical ⇒ those pairs also have
  `|Δprecursor| ≤ 0.02` ⇒ same adduct and charge.
- CE-matched = False (n=1,164): modified 0.1300 ≠ greedy 0.0598. Differing ⇒ precursors disagree
  by more than the fragment tolerance ⇒ different adduct, different charge, or a wrong precursor.

So the headline is carried by pairs whose precursors disagree, where the mass-shift term does the
work. Some of that shift is real chemistry (a genuine [M+H]+ vs [M+Na]+ pair), and some is library
error: exp_001 established `precursor_error_ppm` p99 is garbage in precisely these aggregator
libraries (riken 117k, gnps 78k, drug_plus 76k, mona 54k, massbank 11k ppm), and cell 04 filters
none of it. The only clean same-adduct estimate this run offers is **0.0627 at n=15** — too small
to lean on, and *below* the headline, not above.

Fix: constrain pairs to matching `adduct` and `ionization_mode`, apply `ok_ppm` to both sides, and
report same-adduct and cross-adduct arms separately. Note this makes the gap look **worse**, so it
strengthens rather than threatens the idea_015 decision.

**W3 — the curation sweep is not a controlled comparison, and its "winner" is not actionable.**
Cell 06 calls `decoy_for(...)` fresh inside each `top_n` iteration, and `decoy_for` draws with
`rng.integers`, so **every row of the sweep uses a different decoy set**. The `decoy_median` column
duly jitters (0.0009 → 0.0075 with no trend) and the `separation` column inherits that noise. Total
spread across the whole grid is 0.016, with `all` (0.1520) beating `top_n=64` (0.1506) by 0.0014 —
far inside the noise. `same_median` rising monotonically with more peaks is a mechanical
consequence of giving the matcher more peaks to match, not evidence that curation hurts.

Read as: this run shows **no distinguishable curation effect**, which is itself a useful negative.
It does not override exp_001's top-64 recommendation (97.8% of intensity at a fraction of the
cost), and decision #2's "curation default: top_n=all" should not be adopted. Fix: draw the decoy
once per pair, outside the `top_n` loop, and reuse it across the grid.

**W4 — the tier knob does not scale cell 05.** CONFIG requested `n_pairs=4000`; cell 04 delivered
**1,179**, because only 250 structures are shared between np-examples and the non-timsTOF libraries
and the pair builder takes `min(len(a_rows), len(b_rows))` per structure. `Better` (10,000) and
`Best` (20,000) would deliver the same 1,179. Only `ceiling_n_molecules` and `cand_cap` actually
respond to the tier, so the header's tier table overstates what a bigger run buys. The gap number
cannot be tightened by spending more compute — only by widening the library pairing or loosening
the structure key.

### NOTE
- **N1** Seeds set for `random`/`numpy` (+torch guard) in cell 01; `rdkit==2026.03.3` confirmed
  installed and printed. Drive-only setup correct, positive-Colab detection first, `casmi` verified
  from Drive. Schema guards present and passing — test never reads a label column. Metric is
  `mrr_at_25` on InChIKey14 with candidates deduped by `inchikey14` before ranking (the `fused`
  dict keys on it). Per-class reporting present and honestly caveated as C1-only.
- **N2** The header `Verdict:` line and the generated `results.md` "## Verdict" both still hold
  placeholders. Filled in the corrected `results.md` beside this file.
- **N3** The root `results.md` index required by rules §3.2 does not exist yet; exp_001 has no line
  in it either. One-line fix, included in the ledger updates below.
- **N4** 3.0 min against a 20–40 min estimate — 13x over. Stage times: cell 03 load 69.5 s
  (dominant), cell 04 21.4 s, cell 05 5.7 s, cell 06 3.0 s, cell 07 16.2 s, cell 08 ~0 s.
- **N5** Eligibility clean: competition data only, no external assets, nothing NIST-derived.

## Hypothesis verdict — REJECTED on the primary claim; decision CONFIRMED

The hypothesis predicted the same-compound median would rise **materially above 0.127**. Cell 05:
**0.1296** — indistinguishable from 0.127. The decoy-null half held (0.0112). Under W2's
corrections the honest same-adduct figure is lower again (0.0627, n=15).

The "naive binning understates similarity" sub-claim is vindicated on the sound comparison: 3.8x
within-run, 0.0337 → 0.1296 on identical pairs (cell 05). But the absolute level stays low, which
is what the decision turns on.

- **(a) idea_015 (domain adaptation) stays critical-path.** Confirmed, and robust to every
  correction above: 0.1296 against a pre-registered 0.30 threshold, and the cleanest subset is
  0.0627. This is a useful rejection — the hypothesis hoped to retire idea_015 and could not.
- **(b) Layer A similarity = modified cosine**, on separation (0.1184 vs greedy 0.0498 vs naive
  0.0309). Curation default **unsettled** (W3) — keep exp_001's top-64.
- **(c) Candidate-DB slice 206–479 Da.** Clean full-test confirmation of exp_001's 246–439 range,
  every test adduct covered. idea_020 closes.

Cell 07's ceiling is **INVALID-SETUP** pending the B1 re-run and contributes nothing to the verdict.

## Secondary findings
- **S1 (high confidence, high planning weight) — `enveda-np-examples` is ~97% non-novel with
  respect to the rest of train.** Cell 07's retrieval ceiling of 0.967 means 58 of 60 sampled
  structures exist elsewhere in train within ±10 ppm, same mode, same adduct. The dev set is
  therefore almost pure C1 and **cannot serve as a C2 or C3 proxy at all** — any novelty-class CV
  has to come from exp_004's scaffold holdout, not from np-examples. This raises exp_004 from
  useful to load-bearing. → PROJECT_STATE note + new idea row.
- **S2 (confirmed empirically here) — the matchms ≥ 0.32 short-circuit is observable in this
  table.** Identical modified/greedy values in the decoy column and the CE-matched row are the
  `|Δprecursor| ≤ tolerance` delegation, and they are what makes W2's inference possible. A
  modified-vs-greedy comparison is only meaningful across differing precursors. Already recorded in
  `docs/ENV.md`; this run is the confirmation.
- **S3 (high confidence) — CE-matched cross-instrument pairs are supply-limited to 1.3%.** 15 of
  1,179 (cell 04). exp_001 found `collision_energy_ev` null in 40–100% of the aggregator libraries;
  this quantifies the downstream cost: any CE-conditioned analysis (idea_014) cannot be validated
  on cross-instrument pairs, because the pairs do not exist. → new idea row with a revisit
  condition.
- **S4 (high confidence) — most of modified cosine's advantage is the mass-shift term, not the m/z
  tolerance.** Cosine greedy (tolerance, no shift) reaches 0.0609 against naive 0.0337 — 1.8x —
  while modified cosine reaches 0.1296 — 3.8x. So tolerant binning buys little and shift handling
  buys a lot, which restates W2 as a design conclusion: **adduct handling matters more than binning
  for Layer A.**
- **S5 (medium confidence) — rare test adducts are nearly free to defer.** 1,152 of 1,213 test
  spectra (95.0%) are [M+H]+ or [M-H]-; [M+NH4]+, [M+Cl]- and [M+K]+ are 1–3 molecules each
  (cell 08). A Layer A that handles only the two main adducts forfeits ~5% of spectra.
- **S6 (high confidence) — runtime recalibration.** Full-train load dominates at 69.5 s; all four
  measurements together cost ~46 s. `Best` tier on this notebook is minutes, not hours, so there is
  no reason to run it at `Good` again. The §1b tier table for measurement notebooks of this shape
  is over-estimated by roughly an order of magnitude.

No other findings; every printed table was examined.

## Next actions, prioritized
1. **Re-run cell 07 under B1's fix** (exclude all `timstof_libs`, split by timsTOF-sibling
   presence) before any Layer-A ceiling number informs planning or a predicted LB. ~16 s.
2. **Re-run cell 05 under W2's fix** (match adduct + ionization mode, `ok_ppm` on both sides,
   same-adduct and cross-adduct arms reported separately) to get a defensible gap magnitude. The
   decision does not depend on it, but the number will be quoted for a while, so it should be right.
3. **Fix cell 06's decoy draw** (W3) and re-run; until then keep exp_001's top-64 curation default
   and record "no distinguishable curation effect" rather than "top_n=all".
4. Fold S1 into exp_004's framing — it is now the only source of C2/C3 CV.
5. Proceed with the 206–479 Da candidate-DB slice (decision (c) is clean and needs nothing further).
6. Treat the cell 05 tier knob as fixed at 1,179 pairs (W4) and run future tiers of this notebook
   at `Best` (S6).
