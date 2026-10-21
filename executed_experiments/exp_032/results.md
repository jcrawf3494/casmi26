# exp_032 v2 executed review — 2026-10-20

- Author: J · notebook `exp_032_analog-union-pool_v2__20261020-1424.ipynb` · casmi stamp `b43891baeab6`
  (= main at PR #80) · key fingerprint `2979db353f27` (= exp_004 v3) · Colab, tier Better, 25.1 min of
  work (plan 2–4 h), 28 min end to end.
- Path B (`external_assets` coconut). Eligibility: competition data under §5; COCONUT CC0 / CC BY 4.0,
  host-cleared 743234; matchms MIT (`ModifiedCosineGreedy`); RDKit BSD-3. No weights loaded, no NIST,
  no competitor assets. Policy printed in cell 02.
- Hypothesis: analog propagation (`max_a sim(a)^3 × Tanimoto(c, a)`) on the train ∪ COCONUT pool beats
  mass-only ordering of the same slate by ≥ 0.020 MRR@25 on the honest held-out molecules, so it earns a
  slot as a second Layer B channel.
- Execution: 11 cells, in order, counts 1–11, no errors.
- Setup: honest pool 654,295 structures (train 219,349 + external 434,946; 49,877 held-out structures
  removed, `pool_cv.assert_honest` passed). The analog library drops the whole held-out fold —
  219,349 representatives, instrument-matched — so no query's own spectra are in it. 900 queries
  (300/class) from fold 4's report half, NP libraries only. Fingerprints built for the 60,057 pool
  structures (9.18%) inside some query window.
- **Results (cell 09), honest MRR@25 vs mass-only on the same slate:** C1 0.1160 / 0.0658 ·
  C2 0.0879 / 0.0475 · C3 0.1045 / 0.0480 · all **0.1028 / 0.0538**. Paired gain **+0.0490,
  CI [0.0360, 0.0622]**, n = 900, against the +0.020 bar. Coverage 0.280; MRR given reach 0.3671.
- **Runtime (cell 09): 1.7 s per molecule → 0.17 h projected for ~1,500 test spectra against the 9 h
  budget**, with the screening index prebuilt (it took 2.5 min for 219k representatives here).
- **Verdict: SUPPORTED.** Decision-grade: tier Better, n = 900 ≥ 100, and the whole interval sits above
  the bar. The channel roughly doubles mass-only ordering on a pool it has never seen before, and it is
  source-blind, so no provenance caveat applies to it.
- Decision it drives: package propagation as a second Layer B channel for exp_028. **Runtime is not the
  blocker; matchms offline is** — the channel needs `ModifiedCosineGreedy` with internet disabled, and
  `casmi26-wheels` was never asked to carry matchms (exp_010 took it off the critical path). exp_011
  (matchms wheels) is back on the critical path before any submission can use this.
- **Correction to the scope line this notebook wrote (v1/v2 text, wrong):** it says "C3 is 0 by
  construction (absent from COCONUT by definition)". That is the competition's class 3; the C1/C2/C3
  labels here are exp_004 novelty strata of **train** structures, which COCONUT can and does hold.
  C3 = 0.1045 is scaffold-novel retrieval, not de novo reach, and says nothing about the hidden class 3.
  Fixed in the notebook at v3.
- Caveat on the absolute level: the query mix is not the test's chemistry. `pluskal_ms2` (467) and `gnps`
  (433) dominate the 900 and have the lowest coverage (0.176 / 0.370), while `enveda-np-examples` — the
  only library matching the test's instrument and chemistry — contributes 5 molecules. On the NP-ish
  libraries propagation reaches 0.24–0.29 (mona 0.2848, msdial 0.2721, drug_plus 0.2664, riken 0.2519,
  massbank 0.2433). Read 0.1028 as a floor, the way exp_030's 0.19 was a floor against the 0.237 LB.
- Coverage is the binding constraint, not ranking: 0.280 reach × 0.367 ranking = 0.103. exp_033 then
  rejected the PubChem NP slice (+0.0022 coverage), so the reach that is left is non-NP chemistry.
- Notes: 14 of 900 queries have no usable adduct shift and score 0 in both arms (idea_080). 15 queries
  carry an `enveda-180` label as well as an NP one and are kept, since the exclusion is per spectrum
  library, not per structure; their coverage is 0 and they hit both arms equally. Per-class coverage was
  not printed, so reach and ranking cannot be separated per class from this run.
- The v2 final cell did its job: Drive `results.md` landed, and the `get_ipynb` archive failed fast
  (`TypeError: 'NoneType' object is not subscriptable`) with the manual-download instruction instead of
  the ~8 h stall the v1 cell produced.
- Next: run exp_031 v2 (ranker source bias) on the same split for the matched head-to-head, and measure
  where propagation and the ranker disagree before wiring a second lead into exp_028.
