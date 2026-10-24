# exp_020 executed review — 2026-10-16

- Source: `C:/Users/Josh/Downloads/exp_020_analog_graph_edits (1).ipynb`; archive printed: `exp_020_analog-graph-edits__20261016-0409.ipynb`. Compared with original uploaded exp_020.
- Execution: completed evaluation and archive after the drop-in cell repair; no saved error. RDKit 2026.03.3, casmi stamp `bb2d8a0f93b5`, declared CPU High-RAM, Best. Full train-role reference pool = 164,512 structures; report = 300 (first 100 canonical keys/class), fold 2. Best does not mean full report population.
- Hypothesis: at least 5% C2/C3 proposal recall within 256 proposals from training analog graph edits.
- Cell 07: C1/C2/C3/all MRR = 0.0232692308 / 0.0100000000 / 0.0525000000 / 0.0285897436. C2/C3 proposal recall at 128 and 256 = 0.045 (9/200); at 32 = 0.040 (8/200). C3 alone at 256 = 0.08 (8/100); median proposals = 0.
- Formal verdict REJECTED: 9 hits versus the 10 required. Broader generation viability INCONCLUSIVE: one extra hit would cross the gate, and C3 recovery is a positive mechanism signal on this limited convenience sample.
- Repair: evaluation now only pads when fewer than 25 candidates exist, and stops before overfilling; proposal recall is measured before padding. Training-only fallback cannot explain the held-out C3 recoveries.
- WARNING: current run reused signature/proposal caches (proposal generation 0.0 min), so 12.3 min is a resume runtime, not a fresh generation cost or independent replication. Original upload has matching config/results and took 26.3 min, including 8.4 min proposal generation.
- Eligibility: competition-only train-role analog structures, no new external asset. No leaderboard inference.
- Decision: do not repeat the identical cached run. Next: diagnose empty proposal sets and the pre-mass-filter raw edit cap, then evaluate a frozen revision on fresh randomly sampled report molecules. Raising only the final proposal cap is unsupported by the observed 128-to-256 plateau.
- Deeper audit: only cell 07 source differs between the two uploaded runs; cell 06 explicitly resumes 300/300 cached queries. Proposal cache has no generator/config fingerprint or exact report-key-set check; changing max_analogs, proposal_ppm or edit caps can silently reuse old proposals. No such config change was found in these two uploads.
- Confirmed enumeration limitation: exact uploaded parallel_avenues.py, RDKit 2026.03.3, synthetic 31-atom analog CC(C)CCCC(C)CCCC(C)CCCC(C)CCCC(C)CCCC(C)CCO. For target mass analog minus H2, max_raw=256 returns 264 atom-edit candidates and zero mass-compatible proposals; complete enumeration returns 314 candidates and 28 mass-compatible proposals. Early stopping precedes the bond-edit loop and mass filtering. Real-run affected-query count is unavailable from saved notebook summaries.
- Required before confirmation: version proposal/signature caches by source/config/query identities; prevent edit-order starvation; log eligible analogs, capped edits, mass-filter survival and stagewise oracle reachability; evaluate a fresh report sample with uncertainty. The old mass helper also silently treats unknown adducts as zero shift; affected real-query counts are not printed.

Implementation follow-up (2026-10-16): repaired working notebook is exp_020 v2; it is UNEXECUTED on competition data. Historical outputs and measured verdicts above are unchanged. See PROJECT_STATE.md for the revised run contract.

---

# exp_020 v2 executed review — 2026-10-22 (the frozen v2, run on competition data)

- Source: J's executed `exp_020_analog_graph_edits_v2.ipynb`, archived here as
  `exp_020_analog-graph-edits_v2__20261022-0755.ipynb`. RDKit 2026.03.3, casmi stamp `177b0e50e90b`,
  CPU High-RAM, **Best**, **202.6 min**. Fresh **randomly sampled** report: 3,000 molecules
  (1,000 per C1/C2/C3), fold 3, report_seed 4316. Train-role reference pool 164,512 structures.
  This is the first fresh (non-cached) run of the repaired v2 — the v1 reviews above were a cached
  resume on 300 convenience molecules, fold 2.
- **The v1 early-stop defect is repaired and the repair is confirmed in the stage numbers.** Each
  query generates ~2,100–2,290 raw atom/bond edits and mass-filters to ~5–7 survivors
  (`raw_edits` C1/C2/C3 2262.6/2289.1/2098.5; `bond_edits` 120.0/121.4/99.4; `mass_survivors`
  6.88/6.10/5.27). Complete enumeration happens before mass filtering — the opposite of v1, where
  early stopping preceded the bond-edit loop (264 candidates / 0 mass-compatible).
- **Gate (≥5% C2/C3 proposal recall within 256 proposals, 95% Wilson, straddle = inconclusive):**
  proposal recall C1 0.071, **C2 0.061 CI [0.0478, 0.0776]**, **C3 0.052 CI [0.0399, 0.0676]**,
  **C2+C3 0.0565 CI [0.0472, 0.0675]**, all 0.0613. Point estimates clear 5% and sit well above the
  0.05 KILL line, so **edit-based enumeration is not dead**; but every 95% interval straddles 5%, so
  the formal verdict is **INCONCLUSIVE** (the notebook printed INCONCLUSIVE).
- **The binding constraint is reach, not the proposal cap.** Mean ~5–7 proposals per query against a
  256 cap (`median_proposals` 1.0), so the cap never bound. `answer_mass_in_window` ≈ 0.99 across
  classes, yet `reachable_before_cap` is only 0.071 / 0.061 / 0.052 — the answer's mass is almost
  always in the window, but a single graph edit from a retrieved analog lands the exact metric key
  only ~5–6% of the time. Raising the proposal cap cannot help; depth (more edits) or a learned
  generator could.
- Execution integrity: mass audit clean (0 missing of 3,000); oracle reachability/answer checks run
  only after generation, never as proposer inputs; all report identities absent from training
  spectra. The final Drive auto-archive step raised `TypeError: 'NoneType' object is not
  subscriptable` (the Colab notebook-archive handshake, as in exp_032) — cosmetic: results printed
  to stdout and artifacts saved under `ckpts/exp_020/v2/cd66cb35a7c86d623c4f`.
- Eligibility: competition-only train-role analog structures; no new external asset; no leaderboard
  inference. C1/C2/C3 are inherited pool-membership strata, not a known-library spectrum holdout, so
  these are fold/configuration numbers, not hidden-test performance.
- **Decision:** stage 0 passes its KILL screen — do not abandon edit-based enumeration. It is a
  thin reach channel (~6% on C2/C3), and by exp_037's slot economics ~6% recovery is only worth
  banking if those candidates reach **lead** slots, which is exactly what the exp_038 pool-failure
  router gates. Lifting reach (edit depth, more analogs, or the learned generator, plan stage 3)
  is the lever, not the proposal cap.
