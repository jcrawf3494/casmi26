# exp_028 v1 path A executed review — 2026-10-19

- Author: J · Kaggle offline, internet off · casmi stamp `712fcee01708` · 18.8 min (projected 0.39 h on 1,500 spectra) · inputs: competition data, casmi26-wheels, casmi26-exp004-keys, casmi26-ranker-a.
- Hypothesis: Layer A + the exp_027 path-A ranker under confidence-gated fusion scores above Layer A's 0.149.
- Execution: 13 cells, in order, no errors; 400/400 molecules filled to 25; validate() passed.
- Fusion: `routed_layer_a` 400, `routed_ranker` 0 (cell 09). Every test molecule has a library hit with top similarity ≥ τ = 0.7, so the ranker never led; it only took alternate slots from rank 4 down.
- **Public LB 0.148** vs 0.149 for Layer A alone: −0.001, smaller than one molecule (≈0.0076, idea_049).
- **Verdict: REJECTED, as expected by construction.** The path-A pool is train structures, which Layer A already reaches (C1 proxy 0.93); hidden class-2/3 answers are not in it, so the ranker can only reshuffle Layer A's ranks 4–25. τ = 0.7 is also not a gate for entropy similarity on a 2.4M-spectrum library: it routed 100% of molecules.
- NOTE: CONFIG keeps `train_ppm_quality=20`, not v7's `None`; both configs scored 0.149, so this does not explain the result.
- Next: do not resubmit path A fusion. Before exp_028 path B, calibrate τ on CV (top-similarity distribution of C1 vs held-out C2/C3 proxies) so the ranker can lead where the library match is weak.

# exp_028 v1 path B executed review — 2026-10-20

- Author: J · Kaggle offline, internet off · casmi stamp `712fcee01708` · 18.6 min (projected 0.38 h on 1,500 spectra) · inputs: competition data, casmi26-wheels, casmi26-exp004-keys, casmi26-ranker-b.
- Setup: identical to the path A run except `external_data=True` (the only CONFIG diff). Ranker pool 704,172 structures (train ∪ COCONUT), window median 107 vs 78 on path A.
- Execution: 13 cells, in order, no errors; 400/400 molecules filled to 25; validate() passed.
- Fusion: `routed_layer_a` 400, `routed_ranker` 0, as on path A. Layer A's top 3 lead every list, so the ranker only contributes at ranks 4, 6, 8 and below.
- **Public LB 0.237** vs 0.149 Layer A alone and 0.148 path A: +0.088, about 12 molecules' worth (≈0.0076 each).
- **Verdict: SUPPORTED.** The gain comes entirely from the pool: COCONUT holds many hidden-test answers that the train pool cannot, and the ranker places them in its top few. Even capped at rank 4 that is worth +0.088, which a rank-4 hit (0.25) would need on roughly a third of molecules.
- Tension with exp_030 (REJECTED): its CV said Layer A should keep leading at τ 0.7. On the public test the ranker evidently carries more than that CV credits, so the gate needs a direct LB probe, not more CV.
- Next: probe the ranker leading every list (`fusion_tau=1.01`, `fusion_lead_ranker=3`), one CONFIG change to this notebook.

# exp_028 v1 path B, ranker first — 2026-10-20

- Same as sub-1020-1 except `fusion_tau=1.01, fusion_lead_ranker=1`: every list is ranker #1, Layer A #1, ranker #2, Layer A #2, and so on. Routed 400/400 to the ranker. 20.1 min, no errors, 400/400 full.
- **Public LB 0.215** vs 0.237 with Layer A's top 3 leading: −0.022, about 3 molecules.
- **Verdict: REJECTED.** Layer A's first picks hit more often than the ranker's, so pushing them to rank 2 costs more than lifting the ranker gains. sub-1020-1's order (A1 A2 A3 then the ranker's top 4) stays the best.
- Next: Layer A #1 first, then the ranker (`fusion_tau=0.0, fusion_lead_a=1`: A1, R1, R2, A2, R3, A3, …).

# exp_028 v1 path B, Layer A #1 then alternate — 2026-10-20

- Same as sub-1020-1 except `fusion_tau=0.0, fusion_lead_a=1, fusion_lead_ranker=1`: every list is Layer A #1, then ranker #1, ranker #2, Layer A #2, ranker #3, Layer A #3, and so on after dedupe. Ran on Kaggle in about 19 min. The executed notebook was not archived to the repo.
- **Public LB 0.218** vs 0.237 with Layer A's top 3 leading (−0.019, about 2.5 molecules) and 0.215 with the ranker first (+0.003).
- **Verdict: REJECTED.** Layer A's #2 and #3 are worth more in slots 2 and 3 than the ranker's #1 and #2. The three orders scored so far rank A-leads-3 (0.237) > A1-then-alternate (0.218) > ranker-first (0.215), so sub-1020-1's order stays and the gate is settled on the LB as exp_030 said on CV.
- Next: the gains left are in reach, not order: the PubChem NP slice (exp_033) for fixed slots and the analog channel (exp_032).
