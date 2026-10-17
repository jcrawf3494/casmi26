# Official metric v13 vs `src/casmi/metric.py` — verification, 2026-10-17

Source: the official scorer notebook (`kaggle.com/code/metric/casmi-mean-reciprocal-rank`),
supplied by J. Marie Killian confirmed the live scorer is identical to published v13.
This closes the PROJECT_STATE §3 item "Metric code replicated locally with pinned RDKit".

## Verdict

**The match rule is identical.** Both sides do, in this exact order:

```
Chem.MolFromSmiles(s) -> Chem.RemoveStereochemistry(mol)
  -> rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
  -> Chem.MolToInchiKey(mol)[:14]
```

The official docstring even carries the same regression case our `_self_test` uses
(`C=C(C)C1CCC2CCC(=O)C=C2C1` vs its `[C@@H]` form, UMCVTKGFWFSNGJ against PUSIBJUZNMNGHT) and
gives the same reason: `TautomerEnumerator` will not move a double bond pinned by a neighbouring
stereocentre, so stereo must be stripped *before* canonicalization rather than left to fall out
of the InChIKey14 truncation. **Our implementation and reasoning match the host's.**

Scoring is `float(np.mean(scores))` over the molecules in the *solution*, with a molecule absent
from the submission scoring 0 rather than erroring. Our `mrr_at_25` iterates `answers.items()`
and uses `predictions.get(mol_id, ())`, so it agrees.

## Divergences found

| # | Official v13 | `src/casmi/metric.py` | Impact |
|---|---|---|---|
| 1 | Splits on `;`, `.strip()`s each guess, then **drops empty entries** before ranking | `reciprocal_rank` enumerates `predictions[:25]` positionally; an empty entry consumes a rank | Local CV only — our builder cannot emit one |
| 2 | `len(parsed) > max_rank` raises **ParticipantVisibleError** | silently truncates with `[:MAX_GUESSES]` | Local CV only — `submission.validate` already asserts `<= 25` |
| 3 | Solution may carry **several acceptable SMILES**, comma-separated, matched as a set | single answer SMILES | None today; our CV answers are single structures |
| 4 | Whitespace stripped from each guess | not stripped | Negligible |
| 5 | Heavy-atom-composition gate before canonicalization (speed only) | none | None — pure optimization, cannot change a score |

**No past leaderboard number is affected by any of these.** Items 1 and 2 would only bite a local
CV run whose prediction lists were assembled outside `submission.build`.

Note on the gate (#5): it excludes H and ignores charge deliberately, because protomers and
zwitterions share an InChIKey14 while differing in H count and charge — a full-formula gate would
wrongly reject them. Worth knowing if we ever add our own pre-filter.

## The "filler poisons a row" claim is NOT supported by the code

Victor alexandre reported in 742088 that padding rows with junk SMILES scored 0.000 twice, and
inferred that "invalid entries appear to be counted as ranked guesses at the grader."

Reading v13: a non-empty unparseable guess **is** counted as a ranked guess — it occupies a
position, `canonicalize_smiles_to_ik14` returns `None`, and it simply never matches. So the first
half of his inference is right. But **nothing in the scorer zeroes a row because it contains
filler.** Filler wastes ranks; it does not poison.

The actual hard-failure path is different and worth knowing: **more than `max_rank` guesses raises
`ParticipantVisibleError`**, which fails the submission outright. Padding that overshoots 25 — or
a miscount — is the plausible cause of a hard zero, not the junk itself. Empty entries and a
trailing `;` are filtered before that count, consistent with David's "a trailing `;` is not a
guess."

**Consequence for us: filling all 25 slots is safe.** Our `submission.validate` already asserts
`1 <= len(guesses) <= 25` and that every guess parses, which is stricter than the scorer on both
counts. No change needed.

## Other facts from the scorer source

- RDKit is pinned at 2026.03.3 and installed from a wheel at scoring time; a version mismatch
  only emits a warning, it does not fail. Our pin matches.
- The solution frame carries a `Usage` column with `Public`/`Private`, confirming the split.
- `molecule_id`s in the submission that are unknown to the solution are printed, not fatal.
- Duplicate `molecule_id` raises. A molecule with no guesses at all raises.
- A semicolon cannot occur in a valid SMILES, so splitting on it is safe; whitespace would not
  be, because RDKit reads `"CCO ethanol"` as ethanol with a name attached.

## Probe data from the same thread (competitor measurements, not host statements)

**Victor alexandre**, four probe submissions on an analog-propagation + HistGBR pipeline with a
~712k pool (train + COCONUT + ChEBI/LIPID MAPS, ±8.5 ppm):

- Library twin alone at rank 1: **0.275** (twin correct in 110/400).
- Ranker's #2 alone at rank 1: **0.055** (22/400).
- Original ranks 3–25 promoted: **0.059** (~24 answers live there).
- Normal top-25: **0.324**.
- So the **perfect-rerank ceiling of that pipeline's top-25 is ≈0.40**; he extracts 81% of it,
  and leaders at 0.36x extract ~90%. **Pure reordering fights over at most +0.076.**
- Reordering ranks 2–25 by Tanimoto-to-twin instead of ranker probability scored **0.324 again,
  an exact tie**, while the selected tail sets differed in ~90% of rows — an argument for
  blending the two signals rather than choosing between them.
- **Ranker seed noise is ±0.006**; LB differences under ~0.01 are noise.

**DancingLumberjack**, replying:

- Quotes forum class shares of **16 / 45 / 39** (C1/C2/C3). A retrieval-only solution therefore
  cannot exceed **0.16 + 0.45 = 0.61** even with a perfect pool and perfect ranking, and their
  measured class-2 ranking lands near **0.44**.
- Their held-out class-2 decomposition: rank-1 0.580, rank-2 0.070, ranks 3–25 0.051, truth in
  the top 25 for **96%** of queries, extracting 73% of that ceiling, recall failures 1.6%.
- **The methodological warning that applies directly to us:** "our held-out structures are 99.6%
  COCONUT-covered by construction, so our CV literally cannot measure database coverage." Our
  exp_015/016 CV has the identical blind spot with the train-only pool — it is built from
  structures the pool contains, so it can never see the coverage failure that decides the real
  score.
- **They measured PubChem expansion: +0.002 as a full candidate source, +0.001 restricted to tail
  slots 16–25. Both inside resubmission noise.** At ~6,000 candidates per query their scorer
  reaches MRR 0.27 on its own.

These are competitor claims, unverified by us. But two independent teams now report that adding
PubChem did not convert into score, and the 39% class-3 share is reachable by no database at all.
