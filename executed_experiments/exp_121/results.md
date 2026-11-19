# exp_121 v1 — mined edit library

Author: J. Reviewed 2026-11-19.

**Hypothesis (idea_188):** one-step substituent swaps mined from allowed pool structures (support = distinct contexts), applied to the judge's top 20 relatives, reach more absent-cohort answers than exp_101's fixed operator (edit020) without ranking damage.

**Run:** `ckpts/exp_121/v1/20261118-2121`, Colab CPU High-RAM, 8 workers, casmi code v31 / `22b0553`, RDKit 2026.03.3, 423.4 min (plan 1–4 h). Cells in order, no errors. Mining read 250,000 allowed structures (benchmark and blocked rows removed): 2,843,894 cut records, 292,391 shared contexts, 63,677 hydrogen-parent records, 174,664 transformations with support ≥ 3. 1,000,000 virtual structures written for exp_123 (1.6M attempts, 2.07M products, none in the pool).

**Numbers (exp_099; recall over all roles, MRR on report n=298 after the calibrated merge):**

| proposer | absent any | absent @25 | present any | report MRR@25 delta [95% CI] | C3 MRR | C2 MRR | rank-1 lost | s/molecule |
|---|---|---|---|---|---|---|---|---|
| **mined_edit** | **0.236** | 0.121 | 0.521 | **+0.0328 [0.0173, 0.0492]** | 0.074 | 0.792 | 1 | 10.6 |
| edit020 (exp_101) | 0.100 | 0.093 | 0.086 | +0.0230 [0.0095, 0.0389] | 0.050 | 0.795 | 0 | 1.2 |

Judge baseline C2 0.7964, C3 0. Top transformations are alkyl chain length (±CH2, ±C2H4), methyl/H, hydroxyl/H and methoxy/H on aromatic carbon; the long-chain ladder (C5–C12 alkyls, support 3,900–5,400) shows lipid-like series dominate the counts.

**Verdict: SUPPORTED.** Mined edits reach 2.4× edit020's absent answers (0.236 vs 0.100), with the best report delta of any proposer so far (+0.033; FRIGID L3 +0.024, edit020 +0.023, Qwen +0.006). The two deltas' CIs overlap, so "better than edit020 on MRR" is not shown by a paired test; Gate 1's bar is recall gain ≥ 0.02 over edit020, CI lower bound ≥ 0 vs baseline, rank-1 losses ≤ 1% (1 of 110 is within 1.1) and ≤ 20 s/molecule (10.6), so it should pass all four on these numbers; exp_107 v2 confirms on report-only recall. Cost: C2 −0.004 and one leader lost. Only half of the recalled absent answers sit in the proposer's own top 25 (0.121), so ranking within the proposals still loses recall.

**Eligibility:** competition data and the registered COCONUT pool; no new asset, no NIST.

**Next:** exp_123 (dependency now met; set `use_formula_v2` True), then exp_107 v2. For Kaggle: 400 molecules × 10.6 s ≈ 70 CPU-minutes, ~20 min on 4 cores beside the 0.481 baseline; package the 174,664-row library.
