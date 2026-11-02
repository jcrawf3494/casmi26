# exp_048 — What a denser candidate pool costs this scorer (idea_115)

v2 is the decision-grade run. v1 is kept below because it is the run that exposed the query-draw
defect, and because its numbers are in `experiments.csv` and must stay readable.

---

# exp_048 v2 — REJECTED: a denser pool costs more ranking than the coverage it could buy

- Author: J · notebook `exp_048_pool-dilution_v2__20261102-0532.ipynb` · casmi stamp
  `e9a64ada7fe3` · Colab **CPU**, tier Better, **2.6 min** end to end.
- Run artifacts: `ckpts/exp_048/v2/20261102-0530` — a plain timestamp, no digest, no
  `hashing input` lines (§0.9).
- Path B. Eligibility: competition train table (§5 exemption); COCONUT CC0 / CC BY 4.0
  host-cleared 743234, registered; our own exp_027 path-B weights. PubChem is named in the
  projection and never read. No NIST, no competitor assets.

## The gate fired this time
2,447 queries of 2,500 NP-eligible holdout keys (53 dropped for no usable adduct), of which
**621 are reachable** in the pool against `decision_min_queries` 300, and n=**573** at every rung.
v1 drew over the whole fold and reached 71, under the floor, so its verdict was INCONCLUSIVE on
sample size and decided nothing.

## Numbers as printed

| factor | median window | ranking given reach | paired vs undiluted | 95% CI |
|---|---|---|---|---|
| 1 | 84 | 0.4256 | — | — |
| 2 | 168 | 0.3726 | −0.0531 | [−0.0637, −0.0426] |
| 4 | 336 | 0.3203 | −0.1053 | [−0.1205, −0.0910] |
| 8 | 672 | 0.2734 | −0.1522 | [−0.1703, −0.1344] |
| 16 | 1,344 | 0.2287 | −0.1969 | [−0.2192, −0.1765] |

- Fit **−0.0493 MRR per doubling**, r² **0.9985**, intercept 0.7378, four real doublings.
- Projection to a 3,000-structure window: ranking **0.1684**, only **1.158** doublings past the
  measured range, not clipped.
- **Honest C2 today 0.1145** (coverage 0.269 x ranking 0.4256) vs **projected 0.1011**
  (0.60 x 0.1684) → **gain −0.0134** against the +0.02 bar.

## Verdict
**REJECTED.** The projection is not merely short of the bar, it is *below today*: even granting
the generous assumption that a PubChem-density pool lifts coverage 0.269 → 0.60, this scorer loses
more ranking to the dilution than the extra reach returns. Every paired interval excludes zero and
the fit is near-exact (r² 0.9985), so the decay is not in question.

Conservative in the right direction: the padding is drawn from our own pool, so its extra
candidates are chemically closer to the real ones than a foreign database's would be, which if
anything **understates** the dilution a real PubChem pool would cause.

## The independent check this run passed
Base ranking given reach came out **0.4256**, against exp_029 v2's **0.4156** over 9,383 queries —
the NP-eligible redraw reproduces the population figure without being asked to. v1's reachable 71
gave 0.5284, about 27% better, which confirms that sample was biased and not merely small. So
v2's `honest_c2_today` 0.1145 sits with exp_029's population base 0.1104, not with v1's 0.1421.

## Decision this drives
**idea_115 closes: a denser candidate pool is not the reach instrument.** With exp_033 having
killed the PubChem NP slice at +0.0022 and exp_035 having closed the mass window, the pool-side
levers are exhausted. (Corrected 2026-11-02: this first said reach "has to come from generation"; on the
test's own chemistry COCONUT already holds 236/240 per exp_042, so class-2 headroom is ranking, and
generation is the class-3 lever only.) Any future pool proposal (idea_073,
idea_111) must price itself as `coverage x ranking` against this −0.0493 per doubling, not on
coverage alone.

Assumptions that remain CONFIG inputs rather than findings: current coverage 0.269 (exp_029),
target coverage 0.60, target window 3,000 structures. A pool that reached *less* than 0.60 would
be worse still, so the verdict is robust to that assumption in the only direction that matters.

---

# exp_048 v1 — INCONCLUSIVE on sample size; the gate never evaluated the projection

- Author: J · notebook `exp_048_pool-dilution_v1__20261102-0432.ipynb` · casmi stamp
  `e9a64ada7fe3` · Colab GPU (cuda), tier Better, 2.7 min. Artifacts
  `ckpts/exp_048/v1/20261102-0429`.
- **This was the first run on the post-§0.9 code and it behaved**: a plain `<YYYYMMDD-HHMM>`
  folder, no content digest, no `hashing input` lines.

`pool_dilution.decide` computes `enough = tier != 'Good' and n(factor 1.0) >= decision_min_queries`
and returns INCONCLUSIVE whenever that is False, before the gain is compared with the bar. The
floor is 300 and the run had **71**. **The projected gain of +0.0054 did not drive the verdict and
must not be quoted as "a denser pool does not pay"** — v2 is what answers that, and it answers it
the other way round, as a measured loss.

Why only 71: cell 04 drew from the whole held-out fold (725 usable of 900; coverage of holdout in
pool 0.0904). The fold is roughly two thirds `enveda-180`, which exp_042 measures COCONUT as
covering at 0.0003, so the unreachable share was structural rather than bad luck. exp_047 v1
carried the identical draw.

What v1 measured, over the same four doublings: ranking given reach 0.5284 (window 85) → 0.4841
(170) → 0.4322 (340) → 0.3998 (680) → 0.2842 (1,360); fit −0.0573 per doubling, r² 0.9453. The
direction agreed with v2 and the slope was close (−0.0573 vs −0.0493), but on a biased sample.
