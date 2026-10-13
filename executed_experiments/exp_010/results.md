# results.md — exp_010 (Layer A tuning sweep, v3)

- notebook: `exp_010_layerA-sweep_v3__20261012-2122.ipynb` (archived here, rules §3.3)
- date/time: 2026-10-12 21:22:55 · elapsed 49.3 min · tier=Best · runs_on=colab
- environment: colab · rdkit 2026.03.3 (pin OK) · **matchms 0.21.1 (ModifiedCosine)** · casmi stamp `cc5610978193`
- hardware: Colab CPU High-RAM
- eligibility: competition train data only (OK). No external asset, no competitor artifact.

## Hypothesis (pre-registered)
A coordinate sweep over similarity → curation → fusion → adduct → ppm window lifts cross-instrument
C1 MRR@25 on the dev set by ≥ +0.020 over the inherited baseline (exp_003 setting, 0.8840).

## Key numbers
- dev molecules: **240** (`enveda-np-examples`), candidates exclude `enveda-np-examples`
- baseline MRR@25 **0.8840** · retrieval@25 0.9792
- best MRR@25 **0.9202** · retrieval@25 **0.9792** · lift **+0.0362** (bar +0.0200)
- configs scored: 14 · 2,821 s in cell 06
- winning config: `{'similarity': 'entropy', 'top_n': 128, 'floor': 0.0, 'sqrt_transform': False, 'fusion': 'max', 'same_adduct': True, 'ppm_window': 20}`
- **matchms needed offline for the winner: False** → exp_011 (matchms wheels Dataset) is OFF the submission critical path
- per class: C1 0.9202 · C2 n/a · C3 n/a (Layer A returns library structures only, so it cannot reach C2/C3 at all)

Stage by stage (incumbent in brackets):

| stage | change | MRR@25 | Δ | retrieval@25 | adopted |
|---|---|---|---|---|---|
| baseline | modified_cosine, top_n=64, max, same_adduct, ppm=10 | 0.8840 | — | 0.9792 | — |
| similarity | cosine_greedy | 0.8840 | +0.0000 | 0.9792 | no |
| similarity | **entropy** | 0.9121 | **+0.0281** | 0.9792 | yes |
| curation | top_n=32, floor=0.0, sqrt=False | 0.9149 | +0.0028 | 0.9792 | yes |
| curation | top_n=128, floor=0.0, sqrt=False | 0.9163 | +0.0014 | 0.9792 | yes |
| fusion | mean | 0.9145 | −0.0018 | 0.9792 | no |
| fusion | noisy_or | 0.9159 | −0.0004 | 0.9792 | no |
| adduct | same_adduct=False | 0.9093 | −0.0070 | 0.9792 | no |
| ppm_window | **ppm=20** | 0.9202 | **+0.0039** | 0.9792 | yes |

## Verdict
**SUPPORTED** — +0.0362 vs the pre-registered +0.0200 bar (cell 07).

The lift is carried by one knob: **entropy similarity, +0.0281 of the +0.0362** (cell 06, line
"entropy … +0.0281 <- adopted"). On 240 molecules one molecule moving from rank 1 to rank 2 is
worth ~0.002 MRR, so the three other adoptions (+0.0028, +0.0014, +0.0039) are each within a
couple of molecules of noise and should not be reported as findings on their own. They are kept
only because they are the sweep's pre-registered incumbents and none of them hurt.

Two further observations from the same table:
- **`cosine_greedy` scored 0.8840, identical to `modified_cosine` to four decimals.** The mass-shift
  term buys nothing on a dev set that is precursor-matched and same-adduct — exactly what idea_033
  predicted from exp_003 cell 04 (modified == greedy wherever precursors agree). The shift term is
  not where Layer A's value is.
- **retrieval@25 was 0.9792 for all 14 configs, without exception.** Every gain here is pure
  reordering inside an already-retrieved candidate set; nothing in this sweep changes *what* is
  retrieved. Layer A's recall ceiling on this dev set is 0.9792 and no knob in this sweep moves it.

## Review notes (2026-10-13)
- **Execution integrity: clean.** Nine code cells, execution counts 1–9 in order, zero error outputs,
  runtime guard printed `runtime: colab (colab marker=True, kaggle marker=False)`, `paths.ENV` assert
  passed, rdkit pin assert passed, cell 00 stamp `cc5610978193` matches the repo.
- **Setup validity: no leakage.** The query library `enveda-np-examples` is excluded from the candidate
  side (cell 03 `EXCLUDED`), so no molecule can match its own source spectra. Nothing is tuned on the
  visible `test.parquet`, which exp_009 showed is copied train data.
- **WARNING — matchms 0.21.1, not 0.33.1.** Cell 02 printed `matchms=0.21.1 (ModifiedCosine)`. The
  constraints file introduced in v3 (PR #45) pins every already-imported package to the version the
  kernel holds; matchms 0.33.1 needs a newer matplotlib than Colab's startup import, so pip backtracked
  to the last matchms that satisfies the old pin. The `modified_cosine` and `cosine_greedy` baselines
  were therefore computed with a four-year-old matchms. This is a WARNING and not a blocker **because
  the winning configuration does not use matchms at all**: `entropy` is `casmi.layer_a.entropy_similarity`,
  dependency-free (`src/casmi/layer_a.py:221-235`), and `needs_matchms_offline` is False. What the
  downgrade can affect is only the baseline the lift is measured against, and a stale matchms would if
  anything understate the baseline, i.e. flatter the lift — so the +0.0281 entropy gain should be treated
  as an upper bound until the baseline is recomputed on 0.33.1. Nothing in the notebook asserted the
  version, so it passed silently; fixed in this PR (cell 02 pins `matchms==0.33.1`, lets matplotlib float,
  and asserts the imported version).
- **Shared upstream finding: 33,631 library spectra (~1.3%) silently dropped.** Cell 03 printed
  `library 2,389,544 spectra / 272,714 structures (33,631 rows had no cached canonical key, dropped)`.
  The cause is upstream in exp_004 cell 03, which does `drop_duplicates('inchikey14')` before caching,
  so only one `normalized_smiles` per raw key gets a canonical key; train rows carrying any other SMILES
  for the same key find nothing in the lookup and are dropped. The same loss shows in exp_014. It is
  small and is not leakage, but it shrinks the library for free and should be fixed by keying the cache
  on `normalized_smiles` (logged as a next action).

## Caveats (as written by the notebook, kept)
- C1-only: `enveda-np-examples` is ~97% in-library (idea_032), so this says nothing about C2/C3.
- Coordinate descent, not a grid: it can miss a knob pair that only wins together.
- Nothing here is tuned on the visible test file.

## Next actions
1. Put the winning config into exp_002's `CONFIG` and resubmit (one change per submission, idea_049).
2. exp_011 is OFF the critical path — do not build the matchms Kaggle Dataset for this submission.
3. Recompute the `modified_cosine` baseline on matchms 0.33.1 when the next Layer A sweep runs, so the
   entropy gain is measured against a current scorer.
