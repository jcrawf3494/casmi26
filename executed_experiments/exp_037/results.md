# exp_037 v1 executed review — 2026-10-21

- Author: J · notebook `exp_037_rank-histogram_v1__20261021-2224.ipynb` · casmi stamp
  `5a41d30310f2` · key fingerprint `2979db353f27` · Colab CPU, tier Better, 2.0 min end to end
  (plan ~2 min), pandas 2.2.3, RDKit 2026.03.3.
- Path B. Eligibility: nothing new — our own exp_031 v3 and exp_032 v2 outputs over competition
  data (§5) and COCONUT (CC0 / CC BY 4.0, host-cleared 743234) plus our own exp_027 weights. No
  NIST, no competitor assets. Policy printed in cell 02.
- Hypothesis: on the 900 honest queries, perfectly re-ranking the existing 25-slot lists would
  gain at least 0.020 MRR@25 over what we score now, which would make ranking rather than reach
  the binding constraint on class 2.
- Execution: 9 cells, in order, counts 1–8, no errors. Cell 03 found both reports by glob
  (`exp_031/v3/2729b8480cf59a9e1e15`, `exp_032/v2/36a0e44334b7e1055116`), 900 molecules each;
  cell 04's same-molecules check passed, so all three channels are profiled on one set. Nothing
  is re-scored — `rank = 1/rr` exactly — so no model ran. Artifacts `rank_panel.parquet`,
  `rank_histogram.parquet`, `rank_headroom.parquet`, `rank_metrics.json` all present under
  `exp_037/v1/47c19e3f850d033c04ea`.

## The decomposition

`1 = (1 − h) + (h − MRR) + MRR` is an identity, not an estimate: reorder every list perfectly and
each hit moves to rank 1, so MRR becomes exactly the hit rate `h`. Only the bootstrap interval on
the middle term is statistical.

| channel | reach wall | re-rankable | held (MRR) | hit rate | mean rank of a hit |
| --- | --- | --- | --- | --- | --- |
| **ranker-b** (headline) | 0.7811 | **0.1074** | 0.1115 | 0.2189 | 5.12 |
| ranker-a | 0.7911 | 0.1212 | 0.0877 | 0.2089 | 6.11 |
| propagation | 0.7967 | 0.1006 | 0.1028 | 0.2033 | 4.92 |

**VERDICT: RANKING — `binding: reach`.** The re-ranking headroom on the headline channel is
0.1074, CI [0.0900, 0.1254], and the whole interval clears the +0.020 bar, so the pre-registered
rule returns RANKING: exp_035 (window sweep) and exp_036 (source prior) are aimed at a pool that
really exists. But reach is the larger term by a factor of seven, so ranking work is worth doing
and cannot be the plan.

Propagation ranks its hits best (mean rank 4.92) and reaches fewest, which is the exp_034 reading
arriving again: it is a complementary channel, not a better one.

## Where the score actually lives (ranker-b)

| band | n | share of molecules | RR mass | **share of score** |
| --- | --- | --- | --- | --- |
| 1 | 65 | 0.0722 | 65.00 | **64.8%** |
| 2 | 41 | 0.0456 | 20.50 | **20.4%** |
| 3 | 15 | 0.0167 | 5.00 | 5.0% |
| 4–5 | 17 | 0.0189 | 4.10 | 4.1% |
| 6–10 | 29 | 0.0322 | 3.89 | 3.9% |
| 11–25 | 30 | 0.0333 | 1.86 | **1.9%** |
| miss | 703 | 0.7811 | 0.00 | 0.0% |

Ranks 1–2 carry 85.2% of the score; the entire 11–25 tail carries 1.9%. That is the exp_028
analog-tail submission (−0.001 on the public board, `sub-1021-1`) measured a second time by a
completely different route. **Tail-filling is retired as a class of idea** — logged as idea_100,
to be cited when rejecting future rows at the ledger rather than running them. Slots 1–3 are the
only slots worth an experiment.

## The novelty cut is flat

| class | n | MRR | hit rate | from_ranking | from_reach |
| --- | --- | --- | --- | --- | --- |
| C1 | 300 | 0.1215 | 0.2333 | 0.1118 | 0.7667 |
| C2 | 300 | 0.1019 | 0.2100 | 0.1081 | 0.7900 |
| C3 | 300 | 0.1111 | 0.2133 | 0.1023 | 0.7867 |

The exp_004 novelty strata carry essentially no information about where we win or lose: the reach
walls differ by 2.3 points across the three, inside the per-class bootstrap intervals. Splitting
future bars by novelty class is spending resolution on a variable that does not move.

(As in exp_031 and exp_032: these are novelty strata of TRAIN structures, so a C3 row is
scaffold-novel retrieval and says nothing about the competition's class 3.)

## The library cut is not flat, and it is the finding

| library | n | MRR | hit rate | from_ranking | from_reach | small |
| --- | --- | --- | --- | --- | --- | --- |
| pluskal_ms2 | 467 | 0.0651 | **0.1413** | 0.0762 | **0.8587** | |
| gnps | 433 | 0.1643 | 0.3025 | 0.1383 | 0.6975 | |
| riken | 154 | 0.2611 | 0.5325 | 0.2714 | 0.4675 | |
| mona | 105 | 0.2977 | **0.5714** | 0.2737 | **0.4286** | |
| spectraverse | 88 | 0.1796 | 0.3295 | 0.1500 | 0.6705 | |
| massbank | 77 | 0.3042 | 0.5325 | 0.2283 | 0.4675 | |
| msdial | 77 | 0.2765 | 0.5195 | 0.2430 | 0.4805 | |
| drug_plus | 23 | 0.2186 | 0.4783 | 0.2596 | 0.5217 | small |
| enveda-180 | 15 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | small |
| enveda-np-examples | 5 | 0.3111 | 0.6000 | 0.2889 | 0.4000 | small |
| masaryk | 4 | 0.5000 | 0.7500 | 0.2500 | 0.2500 | small |

A **five-fold spread in hit rate** — 0.141 to 0.571 — across query sources, on one pool, with one
ranker, in one run. Novelty is flat and library is not, so the binding variable is **query-side
spectrum quality, not structural novelty**. Every lever currently queued acts on the pool
(idea_077, idea_098) or on the scorer (idea_085, idea_093); none acts on the query. Since the
reach wall is 78% of the budget, this is the only non-generation direction left that attacks it.
Logged as **idea_099**, with a one-hour CPU diagnostic to run before idea_093 spends an A100.

Two cautions on reading the table. The spread conflates two causes that call for opposite work:
pluskal_ms2 spectra may be *less informative*, or pluskal_ms2 *molecules* may be absent from the
pool. `arm_report` carries `in_pool` and `window`, so that split is computable from data already
on Drive and is the first cell of the follow-up. And `enveda-180` at 0.000 on 15 molecules is the
library closest to the test's chemistry scoring zero, which is idea_082's warning in its sharpest
form.

## Scope and caveats

- These are honest-CV numbers on a query mix idea_082 flags as unlike the test's chemistry
  (467 pluskal_ms2 + 433 gnps against 5 enveda-np-examples), so the **levels are floors**. The
  ranking-versus-reach **split** is the more robust reading, because both terms move with coverage
  together — but it is still this mix, which is why the per-library cut is printed beside it.
- A RANKING verdict does not promise that any particular re-ranking change pays; it says the pool
  perfect re-ranking would reach is larger than the bar. A REACH verdict would not have meant no
  ranking change helps any molecule.

## Consequences

1. **Run exp_035 and exp_036.** They are cheap and the target is real.
2. **Do not start idea_093** (train on the metric, over the deployment window, A100) until the
   idea_099 diagnostic reports: if the reach wall is query-side, an A100 spent on ranking buys at
   most a slice of 0.107 while 0.781 sits untouched.
3. **Reject tail-filling rows at the ledger** (idea_100).
4. **Stop splitting bars by novelty class alone**; split by library, or by whatever the idea_099
   diagnostic finds underneath library.
5. **For the C3 track:** rank 1–2 carry 85% of the score, so a generator should be scored on
   top-3 reach, not on 25-slot coverage, and any router gate trained on CV must be checked for
   picking up spectrum quality rather than novelty.
