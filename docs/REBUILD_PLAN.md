# Rebuild plan — from 0.244 toward the 0.465 base (2026-11-04)

**Author:** J · **Decided:** 2026-11-04 (J: "Lets rebuild.") · **Deadline:** 2026-12-14

## Why we're rebuilding
- **We've been stuck at 0.244** (exp_028 v4) since ~10-21. Over that stretch roughly 25 experiments were built, and most changed one thing against a ±0.005 bar.
- **The gap is the base pipeline, not tuning.** The public 0.480 notebook's base pipeline already scores **0.465** before its tuning knobs, which are worth ≤ 0.012 in total (11-03 reading, ideas only).
- **Re-ordering the champion's candidates is exhausted** (exp_057). RRF scored +0.0001 and the swaps +0.0004/+0.0005, so exp_058 is not submitted.
- **On test-like chemistry, the scorer is the binding term.** On `enveda-np-examples`:
  - **Reach is 0.98:** COCONUT holds the answer for 236 of 240 molecules (exp_042, exp_054).
  - **Ranking given reach is only 0.45** (exp_054 unseen arm, n = 47).
  - On our CV mix, reach is low (0.22 on not-in-library rows) because COCONUT doesn't cover that chemistry. That is a property of the CV mix, not of the test (exp_054: our bar was 3.7x harsher than it should be).
- **What the 0.465 base has that we don't:** a learned ranker over many evidence features per candidate. Ours sorts on one fingerprint score plus a binary external prior and fixed 3/3 interleaving.

## Shape of the new pipeline
One **learned evidence ranker** decides the final order. Every other component becomes a *feature
column* or a *candidate source* for it, never a hand-tuned rule.

```
spectra of one molecule
  ├─ candidate sources (union, deduped by InChIKey14) ───────────────┐
  │    ranker window top-N (train ∪ COCONUT)                         │
  │    Layer A library hits top-K                                    │
  │    [later] PubChem mass window gated by documentation prior      │
  ├─ evidence features per (molecule, candidate) ────────────────────┤
  │    fingerprint ranker score / z / rank / gap / prior-adjusted    │
  │    Layer A similarity / rank / gap to top / molecule's top sim   │
  │    mass error, source (train/external), window size              │
  │    formula: element counts, DBE, isomer-group size and rank      │
  │    fragment explanation share (own bond-cut model)               │
  │    [later] exp_046 fingerprint predictor, exp_050 forward        │
  │            evidence, DreaMS embedding similarity, doc prior      │
  └─ LightGBM LambdaRank, trained fold-safe on held-out molecules ──► top 25
```

**Why this order:** the ranker is the one piece every later improvement plugs into. A new signal
then costs one feature column and one retrain, and its value is read straight off the paired gain
and the feature importances. It also replaces the routing gate: the model sees Layer A's top
similarity and learns when to trust it. exp_057 found the gate costs not-in-library rows 0.012.

## Build order

| # | exp | what | runs on | adds | status |
|---|---|---|---|---|---|
| 1 | **exp_059** | Evidence ranker v1: deeper slate (ranker top 100 ∪ Layer A top 50 ∪ champion 25) + LightGBM LambdaRank | Colab T4, 35 min | the learned ranker and the deeper slate | **ran 2026-11-04: REJECTED at +0.02** (+0.0037 [0.0004, 0.0073]; NP +0.0133, CI crosses 0). The slate lifts NP not-in-library reach 0.708 → 0.833, but training was in-library heavy and stopped at 40 trees |
| 2 | **exp_060** | **Part A**, ranker v2: class-share group weights, ndcg@25 stopping, on exp_059's saved slates. **Part B**, DreaMS `ssl_model.ckpt` embeddings as 5 feature columns, v2 vs v2 + DreaMS on identical molecules | Colab L4, ~1–2 h (A in ~10 min) | the fixed ranker; a second spectral engine | **built 2026-11-04** |
| 3 | exp_061 | Kaggle offline inference of exp_060's shipped model on the test. First leaderboard read of the rebuild. With DreaMS, its code and checkpoint go into a Kaggle Dataset | Kaggle | the deployment path | after exp_060 ships a model |
| 4 | exp_062 | Feature additions: exp_046 fingerprint predictor scores, exp_050 forward evidence, both already trained by us (exp_056 folded in) | Colab GPU | stronger scorer features | after exp_060 |
| 5 | exp_063 | Second candidate source: PubChem mass window gated by our own documentation/NP prior (idea_047), with the learned ranker absorbing the density that sank whole-PubChem before | Colab | reach beyond COCONUT | after exp_062 |
| 6 | exp_064+ | De novo (Layer C) as a deliberate bet, only once 1–5 are on the board | — | class-3 credit | December |

Each step ships as **one Colab notebook plus at most one Kaggle notebook**, and the leaderboard is
used freely (5/day): a jump from 0.25 to 0.40 is far above the ~0.004 per-molecule noise of the
public split.

## Rules for the rebuild
- **Bars.** Each rebuild step pre-registers **+0.02** weighted CV (class shares 0.16 / 0.45) and
  reports the NP arm beside it. A component that clears on NP but not on the CV mix is still a
  candidate for the board (exp_054). The board decides between candidates; CV alone does not.
- **Fewer, bigger notebooks.** No diagnostic-only notebook unless a rebuild step is blocked on its answer.
- **Shelved:** exp_053 (three changes at once), exp_056 (folded into #3), the unrun pre-10-25
  queue, and fusion-order tuning (closed by exp_057).
- **Unchanged:** no competitor weights or code, no NIST, no hashing, RDKit 2026.03.3, offline
  submissions, J is the author, J merges.

## Risks
- **A rebuild means a week or more without a board gain.** Mitigation: #2 is a board read of #1 within days.
- **We may land at ~0.35, not 0.45.** The 0.465 is theirs, built with a lot of engineering.
- **The learned ranker trains on CV chemistry, not test chemistry.** Mitigation: the NP arm, and
  features that transfer (scores, ranks, gaps) rather than identities.
