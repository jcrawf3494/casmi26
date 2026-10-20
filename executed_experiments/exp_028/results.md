# exp_028 v1 path A executed review — 2026-10-19

- Author: J · Kaggle offline, internet off · casmi stamp `712fcee01708` · 18.8 min (projected 0.39 h on 1,500 spectra) · inputs: competition data, casmi26-wheels, casmi26-exp004-keys, casmi26-ranker-a.
- Hypothesis: Layer A + the exp_027 path-A ranker under confidence-gated fusion scores above Layer A's 0.149.
- Execution: 13 cells, in order, no errors; 400/400 molecules filled to 25; validate() passed.
- Fusion: `routed_layer_a` 400, `routed_ranker` 0 (cell 09). Every test molecule has a library hit with top similarity ≥ τ = 0.7, so the ranker never led; it only took alternate slots from rank 4 down.
- **Public LB 0.148** vs 0.149 for Layer A alone: −0.001, smaller than one molecule (≈0.0076, idea_049).
- **Verdict: REJECTED, as expected by construction.** The path-A pool is train structures, which Layer A already reaches (C1 proxy 0.93); hidden class-2/3 answers are not in it, so the ranker can only reshuffle Layer A's ranks 4–25. τ = 0.7 is also not a gate for entropy similarity on a 2.4M-spectrum library: it routed 100% of molecules.
- NOTE: CONFIG keeps `train_ppm_quality=20`, not v7's `None`; both configs scored 0.149, so this does not explain the result.
- Next: do not resubmit path A fusion. Before exp_028 path B, calibrate τ on CV (top-similarity distribution of C1 vs held-out C2/C3 proxies) so the ranker can lead where the library match is weak.
