# exp_034 v1 executed review — 2026-10-21

- Author: J · notebook `exp_034_channel-disagreement_v1__20261021-0300.ipynb` · casmi stamp
  `11c49b9a653e` (= main at PR #84) · key fingerprint `2979db353f27` · Colab CPU, tier Better,
  1.6 min end to end (plan ~2 min), pandas 2.2.3, RDKit 2026.03.3.
- Path B. Eligibility: nothing new — our own exp_031 v3 and exp_032 v2 outputs over competition
  data (§5) and COCONUT (CC0 / CC BY 4.0, host-cleared 743234) plus our own exp_027 weights. No
  NIST, no competitor assets. Policy printed in cell 02.
- Hypothesis: the two Layer B channels fail on different molecules, so the oracle over them beats
  the better single channel by ≥ 0.020 MRR@25 — the ceiling on fusing them as two leads.
- Execution: 7 cells, in order, counts 1–7, no errors. Cell 03 found both reports by glob
  (`exp_031/v3/2729b8480cf59a9e1e15`, `exp_032/v2/36a0e44334b7e1055116`), 900 molecules each, and
  cell 04's identity check passed, so the join is molecule for molecule.
- **Results (cells 04–05).** Hits in 25 slots, all 900 queries: ranker 197 · analog 183 · **both
  174 · only-ranker 23 · only-analog 9** · neither 694 · union 206. Per class the unique-analog
  count is 3 / 3 / 3. Mean MRR@25: ranker 0.1115 · analog 0.1028 · mass-only 0.0538 · **oracle
  0.1356**. Oracle minus ranker **+0.0241, CI [0.0169, 0.0320]**, n = 900, against the +0.020 bar;
  on the 252 reachable molecules +0.0860 [0.0613, 0.1131]; per class +0.0299 (C1) / +0.0180 (C2) /
  +0.0243 (C3).
- **Verdict: INCONCLUSIVE at the gate** — the interval straddles the bar, so the ceiling is neither
  established above it nor ruled out. **The practical reading is not ambiguous, though.** Of the
  21.7 reciprocal-rank points the oracle gains over the ranker, at most 9 can come from the 9
  molecules only propagation hits (and only if every one of them were ranked first); **≥ 58% of the
  ceiling is re-ordering molecules both channels already hit**, which needs a per-molecule oracle
  no implementable rule has. The channels overlap: 174 of the 206 molecules either one finds are
  found by both, and propagation adds **1.0% of the query set** (9 in 900).
- **Decision it drives: no lead slots for propagation in exp_028.** Keep the exp_028 v1 winner (τ
  0.7, lead_a 3, lead_ranker 3) and give the analog channel zero lead, appended last after Layer A
  and the ranker, so it can only occupy slots the first two leave empty after dedupe. Any
  interleaving spends slots that are already earning: exp_028's own leaderboard runs put the cost
  of worse ordering at 0.019–0.022 (0.237 vs 0.218 and 0.215), two orders above the ~0.0006 honest
  MRR the 9 unique molecules are worth at a tail rank. Propagation is a real channel (exp_032,
  +0.0490 over mass-only) and it is still dominated by the ranker on the same pool.
- Secondary: the ranker beats propagation on every class and the gap is widest on C2 (0.1019 vs
  0.0879), the class the competition weights most, so there is no routing split by class to exploit
  either. 694 of 900 molecules are missed by both — 46 of them reachable — which is the same
  coverage ceiling (0.280) both channels share. Reach is still the only lever.
- **Gap, and a 2-minute follow-up:** this run does not split the disagreement by spectrum library,
  and the query mix is the one idea_082 flags — `pluskal_ms2` (467) and `gnps` (433) dominate while
  `enveda-np-examples`, the only library matching the test's chemistry, contributes 5 molecules. If
  the 9 unique-analog molecules sit in the NP-ish libraries, the test-set value is higher than 1%.
  `mix_report.parquet` already carries the `libraries` column, so v2 adds the per-library table and
  needs no new computation (idea_086).
- Next: do not package matchms for this channel yet (exp_011 comes off the critical path again,
  idea_084 parked); run exp_034 v2 for the per-library split, and put the next effort into reach.
