# exp_119 v1 — "Nothing fits" detector with gated promotion

Author: J. Reviewed 2026-11-18.

**Hypothesis (idea_189):** a classifier on label-free judge, formula, relative and proposer features flags molecules where no database candidate fits (C3 vs C2 on exp_099), and promoting a generated structure into slot 1/2 only when it fires beats the judge baseline on report.

**Run:** `ckpts/exp_119/v1/20261118-0224`, Colab CPU, casmi code v30 / `6cd1304`, RDKit 2026.03.3. Cells in order, no errors, 8.5 min (plan 5–15). Proposers used: derivative, edit020, qwen_L3 (none skipped). Rule and l2 chosen out of fold on calibration; report scored once.

**Numbers (cell 03, report n=298, C2 157 / C3 141; C1 not measured):**
- Detector report AUC **0.818 [0.770, 0.867]**; single features: relative_gap 0.804, gap12 0.369, fp_tanimoto_top1 0.378, top1 0.238 (inverted 0.762).
- Selected rule: tau 0.9, source edit020, slot 1 (calibration MRR 0.4459, 0 leaders lost).
- Rule on report: flagged 21, promoted 16, MRR 0.4196 → 0.4246, Δ **+0.0050 [−0.0034, +0.0168]**, C2 −0.0032, C3 +0.0142, better 2, worse 1, rank-1 lost 1.
- always_promote: Δ −0.0710 [−0.1030, −0.0389], 57 rank-1 lost. oracle_c3_only: Δ +0.0369 [+0.0168, +0.0604], 11 better, 0 worse.

**Verdict: detector SUPPORTED, promotion REJECTED (PROMOTION_NOT_SUPPORTED).** The detector separates C3 from C2 but adds little over relative_gap alone. The gated rule's CI spans 0 and costs a leader. Even a perfect gate reaches only +0.037, so the proposers, not the detector, set the ceiling, and exp_101's plain judge-score merge (+0.023 [0.0095, 0.039], same benchmark) already beats gated promotion. Decision: do not deploy the gate.

**Eligibility:** competition data, registered COCONUT via exp_099/100, J's own judge, edit/derivative proposers and exp_105 Qwen proposals (Qwen3-0.6B under J's 2026-11-16 clearance, working assumption). No external download.

**Next:** none for this line. Revisit only if a proposer raises the oracle ceiling well above +0.037.
