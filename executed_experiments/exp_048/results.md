# exp_048 v1 — What a denser candidate pool costs this scorer (idea_115)

- Author: J · notebook `exp_048_pool-dilution_v1__20261102-0432.ipynb` · casmi stamp
  `e9a64ada7fe3` · Colab GPU (cuda), tier Better, **2.7 min** end to end.
- Run artifacts: `ckpts/exp_048/v1/20261102-0429`. **This is the first run on the post-§0.9
  code and it behaved**: a plain `<YYYYMMDD-HHMM>` folder, no content digest in the name, and no
  `hashing input` lines anywhere in the output.
- Path B. Eligibility: competition train table (§5 exemption); COCONUT CC0 / CC BY 4.0
  host-cleared 743234, registered; our own exp_027 path-B weights. PubChem is named in the
  projection and never read. No NIST, no competitor assets.
- Hypothesis: ranking given reach falls as the candidate window grows, steeply enough that a
  PubChem-density pool would lose more ranking than the coverage it buys. SUPPORTED only if the
  projected `coverage x ranking` at the target density beats today's product by +0.02.

## Verdict: INCONCLUSIVE — on sample size, and the gate never evaluated the projection

`pool_dilution.decide` computes `enough = tier != 'Good' and n(factor 1.0) >= decision_min_queries`
and returns INCONCLUSIVE whenever that is False, before the gain is compared with the bar. The
floor is **300** and the run had **71**, so the verdict is INCONCLUSIVE regardless of any number
below it. **The projected gain of +0.0054 did not drive the verdict and must not be quoted as
"a denser pool does not pay"** — that question is still open.

Why only 71: cell 04 drew its queries from the whole held-out fold, giving 725 usable of 900
eligible, and coverage of the holdout in the pool is **0.0904** (cell 03). The fold is roughly
two thirds `enveda-180`, which exp_042 measures COCONUT as covering at **0.0003**, so the
unreachable share is structural rather than bad luck. Fixed in v2 by drawing from the NP-eligible
holdout only, the filter exp_029/031/032 use, with `max_queries` raised to 2,500.

## What the run does establish

The decay itself is measured, not projected, over four real doublings:

| factor | median window | ranking given reach | paired vs undiluted | 95% CI |
|---|---|---|---|---|
| 1 | 85 | 0.5284 | — | — |
| 2 | 170 | 0.4841 | −0.0443 | [−0.0772, −0.0185] |
| 4 | 340 | 0.4322 | −0.0962 | [−0.1449, −0.0528] |
| 8 | 680 | 0.3998 | −0.1286 | [−0.1824, −0.0808] |
| 16 | 1,360 | 0.2842 | −0.2442 | [−0.3121, −0.1750] |

Fit **−0.0573 MRR per doubling**, r² **0.9453**, intercept 0.9073. Every paired interval excludes
zero and widens monotonically with the factor, so dilution costs this scorer real ranking and the
direction is not in doubt. The projection to a 3,000-structure window needs only **1.141**
doublings past the measured range and was not clipped, so the extrapolation is modest — it is the
n, not the reach of the fit, that blocks the decision.

Context worth keeping: −0.0573 per doubling sits close to exp_016's −0.069, and exp_035 found
that *shrinking* the window 43 → 24 bought only +0.0034. Those two do not reconcile, and
PROJECT_STATE §11's warning against converting a padded-pool slope into a real-pool score applies
to this slope too. The notebook's own scope line says the padding, drawn from the existing pool,
understates what a chemically different database would do.

## The 71 are biased, not merely few

They score ranking given reach **0.5284**, against exp_029 v2's **0.4156** over 9,383 queries —
about 27% better. So the reachable remnant of a whole-holdout draw is an easier query set than the
population, which is also why this run's `honest_c2_today` reads 0.1421 (0.269 x 0.5284) while the
same identity on exp_029's population base gives 0.1104. Both are the same formula on a different
base; neither is wrong, and the population one is the one to quote.

Assumptions this run multiplies, which are CONFIG inputs and not findings of it: current coverage
0.269 (exp_029), target coverage 0.60, target window 3,000 structures.

## Next action
Run v2, which draws from the NP-eligible holdout. At exp_042's NP-eligible coverage of 0.2656,
2,500 drawn should put roughly 500 reachable molecules at the undiluted rung and make the gate
decidable. Nothing about the pool build should be decided on v1.
