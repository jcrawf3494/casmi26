# exp_029 v2 — Honest pool CV: coverage-aware C2 on held-out structures (idea_073, PROJECT_STATE §3)
- Author: J
- Notebook: exp_029_honest-pool-cv_v2__20261024-0611.ipynb
- Run 2026-10-24, Colab GPU (cuda), **99.3 min**, tier **Best** (plan said Better ~1–2 h)
- Code `177b0e50e90b`; ranker `casmi26-ranker-b`; artifacts `ckpts/exp_029/v2/67c435bc09d37097815a`
- Eligibility: competition data (§5 exemption); COCONUT CC0 / CC BY 4.0, host-cleared 743234; our
  own exp_027 weights; RDKit BSD-3; PyTorch BSD-3; no NIST, no competitor assets.

## Hypothesis
Held-out structures COCONUT does not hold are unreachable, so honest C2 MRR@25 =
coverage x MRR-given-reach and sits materially below the inflated number.

## Numbers as printed
- 9,383 query molecules from fold 4's report half, NP libraries only (`enveda-180` excluded from
  selection); per class C1 7,126 / C2 1,436 / C3 821. exp_027 reported on 300 C2 molecules.
- Honest pool 654,295 structures (49,877 held-out removed); `assert_honest` passed. Of the 9,383
  queries, **2,521 are in COCONUT** and the rest are unreachable. Median window 39 honest / 43 inflated.
- **Honest MRR@25 0.1117 CI [0.1059, 0.1172]** · coverage **0.269** CI [0.2598, 0.2777] ·
  MRR given reach **0.4156** · inflated 0.5986 · **overstatement +0.4869**.
- Per class honest 0.1099 / 0.1135 / 0.1233 (C1/C2/C3) against inflated 0.5999 / 0.6014 / 0.5820.
- Per library, coverage → honest MRR: `pluskal_ms2` 0.171 → 0.077 (4,669), `gnps` 0.349 → 0.159
  (4,607), `spectraverse` 0.344 → 0.142, `massbank` 0.581 → 0.249, `riken` 0.758 → 0.257,
  `mona` 0.762 → 0.287, `msdial` 0.773 → 0.263, `drug_plus` 0.715 → 0.399, `masaryk` 0.813 → 0.540
  (32), `enveda-np-examples` **1.000 → 0.384** (27, diagnostic only), `enveda-180` 0.000 → 0.000 (203).

## Verdict
**REJECTED** — the bootstrap upper bound 0.1172 is below the pre-registered 0.20 bar, so the gate
is decided, not straddled. The run answers PROJECT_STATE §3: the blind spot is **+0.4869**, and
exp_015's 0.7387 and exp_027's 0.526 are ranking-given-reach, not C2.

It also reproduces exp_031 v3's honest arm B (0.1115 on 900 queries) at 0.1117 on 9,383, so that
number was never a small-sample artefact.

## Decision this drives
Not "drop COCONUT retrieval" — the board paid +0.088 for it (0.149 → 0.237). The query mix here is
~99% `pluskal_ms2` + `gnps`, the two libraries COCONUT covers worst, while the NP-like library is
fully covered at honest MRR 0.384, so this headline is a floor on chemistry the test does not
contain (exp_041's recorded pessimism, same direction). What it settles is the ceiling's location:
**reach at 0.269**, with ranking given reach a healthy 0.4156. Levers acting on the 0.4156
(exp_035 window, exp_036 source prior) move the smaller term; the reach instruments are a better
pool (exp_033 killed the PubChem NP slice at +0.002) and generation (exp_038 capped the router).

## Caveats and one defect
- Coverage of TRAIN structures by COCONUT is a proxy for hidden-test reach, not a measurement.
- **The final cell's scope paragraph is wrong and is now in the Drive copy of this run's
  results.md:** it says "C3 is absent from COCONUT by definition, so a C3 row is 0 by construction",
  while the run measured C3 honest 0.1233. It is the stale line exp_031 v4 and exp_032 v3 corrected
  elsewhere; exp_029's final cell still carries it.
- `enveda-180` appearing with 203 structures is not an exclusion leak: cell 05 keeps a structure
  that appears in any non-`enveda-180` library, and the per-library table counts a structure under
  each of its libraries.

## Next action
Measure the binding term properly (idea_101: full-population coverage census per library over all
274,186 labelled molecules, no model), rather than reading coverage off samples of 900–9,383
through saved ranker reports.
