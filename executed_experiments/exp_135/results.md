# exp_135 v1 — PUBLIC ARM: exp_126 reranker on the 0.481 baseline (Kaggle board read)

Author: J. Reviewed 2026-11-21. **PUBLIC ARM: trained on competitor-model predictions under J's 2026-11-20 waiver, board read only.**

**Hypothesis:** the exp_126 public-arm reranker (refit on all 512 exp_089 molecules, 17 features, leader rule tau 0.5) over the union of the reproduced 0.481 lists and the pool's 10 ppm window raises hidden MRR@25 above 0.481; its +0.0437 was measured on exposed C2 identities.

**Run:** `ckpts/exp_135/v1/20261120-2055`, Kaggle T4 x2, internet off, casmi code `21560f7` (built 2026-11-20T19:53Z), RDKit 2026.03.3, LightGBM 4.6.0, package `casmi26-union-reranker-public-v1`, model `refit`, tau 0.5, expected changes from exp_126 report: 127/128 lists, 16/128 leaders (12.5%). The files J uploaded are snapshots taken about 2 minutes in (log ends at 113.8 s, cell 03 still running, cell 04 unexecuted), so the rerank block (changed lists and leaders, fallbacks, neural coverage, runtimes) is not in hand yet. The run passed its canary, since a submission.csv was scored.

**Score:** public LB **0.399** (J-reported), −0.082 against the 0.481 control. Predicted 0.470 (0.44–0.50). CV C1/C2/C3/all unavailable (hidden labels).

**Eligibility:** exp_113 v3 baseline inputs under the v9 working assumption, registered COCONUT, and the exp_134 package under J's 2026-11-20 waiver for this board read only.

**Verdict: REJECTED (pre-registered read: 0.476 or below closes the public arm).** The exposed-cohort reranker gain does not transfer; it is the second exposed-evidence reversal after exp_114 (0.947 exposed → 0.376 board). The public arm is closed and the waiver is spent.

**Next:** nothing more to record. A saved version's Output tab (including `exp135_rerank_report.json`) is the visible run on copies of library spectra, not the scored rerun, so it cannot separate over-trust from a feature mismatch on the hidden set (corrected 2026-11-21). exp_129 followed (0.463, see its results.md).
