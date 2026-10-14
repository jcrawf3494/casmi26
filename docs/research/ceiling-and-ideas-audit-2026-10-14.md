# Layer A ceiling, ideas audit, and the database hold (2026-10-14)

Source: the "other competitions / research" thread, 2026-10-14 (cmsg_01QfdRbXiSJ7A82qXrHaCpsj).
Synthesis only. Ledger rows and verdicts for exp_002 v5/v6/v7 belong to the Notebook reviews thread;
nothing here duplicates them. Nothing here is a decision.

## 1. Why the score sits at 0.149
- In-library share of the hidden test: about 16% (the ~84% remainder is C2/C3).
- C1-proxy MRR@25 for Layer A: 0.9306 (exp_002 v4 run).
- Ceiling for library matching alone: 0.93 x 0.16 = about 0.149. This is where the leaderboard sits.
- Window and filter changes (ppm 30, `train_ppm_quality` None) reorder candidates within the
  library or add spectra for molecules already in it. Neither can add a molecule that is not in
  train, so neither can move this ceiling.

## 2. What 0.5 would require
- To reach 0.5 overall, the 84% out-of-library share would need MRR about 0.40 on average
  (0.5 - 0.16 = 0.34; 0.34 / 0.84 = 0.40).
- A ranker over a train-only pool cannot return a structure that is not in train, so C2 and C3
  recall from train alone is effectively zero.
- The public notebooks at 0.34 and above, and the 0.491 leader, rank a COCONUT/PubChem candidate
  pool. Their own review (docs/competitor_review_2026-10-11.md) reports C2 recall near 1.0 with
  train plus COCONUT in the pool.

## 3. Ideas audit: which ideas reach the missing 84%
- Competitor ideas (idea_041 to idea_049) and the other-competition ideas (idea_022 to idea_030,
  proposed in docs/research/proposed-ideas.md): none reaches out-of-library structures on a
  train-only pool. They rank or validate what is already in the pool. Derivative enumeration on
  library analogs was measured by the competitors as not helping.
- The only idea in either set that creates new structures is de novo generation (idea_011,
  idea_030), which is blocked on licence/runtime checks.

## 4. Training paths still open on competition data only
- De novo decoder (Layer C), reusing the exp_015 spectrum-to-fingerprint model with formula-constrained
  decoding, trained on the ~275k train structures. The only competition-data path to new
  structures. Published natural-product top-1 is roughly 3 to 14%, so the expected gain is a few
  hundredths, not a jump.
- Test-time adaptation, self-labelling of test spectra, and ranker tuning: each worth hundredths.

## 5. Database hold (reconfirmed 2026-10-14)
- J tapped "Keep on hold" on the decision card in this thread at 2026-10-14 00:37:08 UTC. This
  reconfirms the holds of 2026-10-07 and 2026-10-11. The database (COCONUT, CC0; PubChem, public
  domain) stays parked until J says otherwise.
- Under the hold, the remaining route is de novo (section 4). A 0.5 target is not reachable on
  competition data alone.
