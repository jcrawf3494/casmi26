# exp_057 — RRF and gated isomer swaps vs the 0.244 gate: all three REJECTED

**Author:** J · **Run:** 2026-11-04, Colab GPU (cuda), 16.8 min against a 35–60 min estimate, tier Better ·
**Code:** 00003ad5d002 (stamped) · **Run folder:** `ckpts/exp_057/v1/20261104-0011`
**Eligibility:** competition data; registered COCONUT (CC0 / CC BY 4.0); own weights; no NIST.

**Hypothesis:** on the report half of exp_030's design, a leader-locked RRF chosen on the calibration half beats the champion's gate by ≥ 0.005 weighted MRR@25, and a same-formula swap overlay adds ≥ 0.005.

**Reproduction passed:** the λ 0 gate gave 0.8949 / 0.1018 against exp_030's 0.8949 / 0.1018 (cell 10).

| paired gain (report half, 0.16 in-library + 0.45 not-in-library) | estimate | 95% CI | verdict |
|---|---|---|---|
| A: RRF vs gate | +0.0001 | [−0.0011, 0.0013] | REJECTED |
| B: gate + swaps vs gate | +0.0004 | [0.0000, 0.0008] | REJECTED |
| C: RRF + swaps vs RRF | +0.0005 | [0.0001, 0.0010] | REJECTED |

Weighted: gate 0.1952 · RRF 0.1954 · gate+swaps 0.1956 · RRF+swaps 0.1959 · Layer A alone 0.1418 · ranker alone 0.1235.
Per scenario × class (cell 13): in-library gate C1 0.885 / C2 0.843 / C3 0.932; not-in-library gate C1 0.129 / C2 0.103 / C3 0.124, ranker alone 0.146 / 0.114 / 0.131.

**Verdict: REJECTED.** `exp058_settings.json` has `submit: false`. exp_058 is not submitted and the gate stays.
Ordering of the champion's existing candidates is exhausted. Swaps are real but tiny (B and C have CIs above 0); RRF changes rank 1 on only 1.2% of rows.

**Next:** stop tuning fusion order. The rebuild targets reach (the answer is reachable on only 0.22 of not-in-library rows) and the scorer.
