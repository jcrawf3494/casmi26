# exp_070 — combined measured + synthetic MS/MS fingerprint ablation

**Hypothesis:** Four matched source mixtures improve held-out natural-product MRR@25 ≥+0.03 over CASMI26-only, with paired CI lower bound above zero and no damaging proxy-class regression.

**Good (2026-11-06 UTC, Colab GPU, code v9 `22be9a59a5a1`):** 60 steps/arm, 100 GLACIER synthetic structures, report n=50 (NP 48). NP MRR: base **0.10058**, extra real **0.10959** (Δ+0.00901 CI [−0.00425,+0.03226]), synthetic **0.09782** (Δ−0.00276), both **0.10850** (Δ+0.00792). 11.4 minutes, `ckpts/exp_070/v1/20261106-0441/`. **INCONCLUSIVE (functional smoke only).**

**Better (2026-11-06 UTC, Colab GPU, same code v9):** 1,200 steps/arm, 9,991 GLACIER structures, report n=900 (NP 48), 10.67 minutes. NP MRR: base **0.09215**; extra MassSpecGym **0.11399** (Δ **+0.02184**, paired CI95 **[+0.00213,+0.05164]**); synthetic **0.08786** (Δ **−0.00429**, CI [−0.01029,+0.00060]); both **0.09696** (Δ **+0.00481**, CI [−0.00106,+0.01355]). All three preregistered +0.03 winner gates were **FALSE**. Among all 900: base **0.015294**, +real **0.017364**, +synthetic **0.014493**, +both **0.016280**, with **119/900 reachable** in the restricted pool. Novelty-proxy C1/C2/C3 populations 667/147/86 are **not hidden CASMI class labels**. Training source rows: CASMI26 **1,510,269**, deduplicated MassSpecGym **13,366** (5,055 structures), GLACIER **9,991** (306 shared permitted train keys). Output `ckpts/exp_070/v1/20261106-0455/`, archived notebook `exp_070_combined-ms2-multisource__20261106-0506.ipynb`.

**Eligibility:** registered competition data, approved COCONUT, eligible MassSpecGym and approved MassSpecGym-trained GLACIER; no NIST/FRIGID. Own exp_004 fold 4 withheld from optimizer, fold 3 only for calibration. The upstream GLACIER checkpoint's exposure to evaluation identities is not independently disproved.

**Verdict: INCONCLUSIVE for ≥+0.03 NP gain; measured-only augmentation shows positive unadjusted paired improvement but below gate.** Synthetic and combined recipes show no significant lift over base; do not infer GLACIER can never help. One seed/48 NP identities; the Better run modified `CONFIG['tier']` in the same `revision='v1'` notebook instead of producing mandatory versioned v2, a reproducibility-policy warning. No public LB submitted or predicted.

**Next:** retain real-extra as the leading pilot; test a *separately versioned* real-majority synthetic mixing/pretrain→fine-tune ablation with clean checkpoint provenance and ideally multiple seeds. exp_071 Good may run as a Qwen architecture smoke, not as a head-to-head LB forecast against this weak short-training control.

**Source-control follow-up (2026-11-06):** PR #161 introduced a separately versioned exp_070 v2 Better source notebook and has since merged. No v2 execution is evidenced here; both Good and Better results above are from the originally executed v1 configuration.
