---
name: notebook-review
description: Post-run analysis of an executed Jupyter/Colab notebook for the CASMI 2026 project. Always use this skill whenever the user uploads, attaches, or points to a run/executed .ipynb and wants insights, a review, "what did this show", whether the hypothesis was proved or disproved, whether the experiment was set up correctly, or what else can be learned from it — even if they just say "here's the notebook from today's run" or "check this run". Also use it when asked to fill in a Verdict, write a results.md, or update ideas.md from a finished run.
---

# Notebook Review (CASMI 2026)

You are auditing an EXECUTED experiment notebook. Your job: extract what it actually
demonstrated, judge the hypothesis, catch setup errors that invalidate the result, and
surface secondary findings. Ground every claim in the notebook's **outputs** — never in
what the code "should" do. If rules.md / ideas.md / PROJECT_STATE.md are available in the
project, read them for context (hypothesis conventions, class definitions, idea links).

## Output discipline (read first — this bounds everything below)
Reviews burn tokens; keep the written footprint tight.
- **The breakdown goes in the chat reply, not in a file.** Give the full analysis —
  verdict, blockers, secondary findings — as your message to the user.
- **Never create a review-only document.** No `review.md`, no audit file, no separate
  write-up that exists only to hold the review. The only files a review writes are the
  ledgers that already exist in the workflow: `results.md`, `experiments/experiments.csv`,
  `ideas.md`, the root `results.md` index, and (submissions only) `scored_notebooks.md`.
  If a finding matters, it becomes a line in one of those, not a new document.
- **`results.md` stays short.** Hypothesis in 1–2 lines, the numbers as the notebook
  printed them, verdict + the decision it drives, one next-action line. No re-derivations,
  no mechanism walk-throughs, no multi-paragraph reasoning — that depth goes in the chat
  reply, which is not saved to disk.
- Look just as hard as before: the depth is in the *checking*, not in what gets written
  down. A blocker caught is worth more than a page describing it.

## Step 1 — Parse the notebook
Load the .ipynb as JSON. Collect per cell: source, `execution_count`, outputs
(stream text, results, errors/tracebacks). Extract the header contract (exp_id,
**hypothesis and the decision it drives**, idea_NNN link, runtime plan Good/Better/Best,
dataset eligibility line, Verdict line) and the `CONFIG` dict. If there is no hypothesis
header, that alone is a finding: the run can be described but not judged — say so and
reconstruct the implied hypothesis from the code, clearly labeled as reconstructed.

## Step 2 — Execution integrity (did it actually run, completely and in order?)
- All code cells have non-null `execution_count`, strictly increasing top-to-bottom?
  Out-of-order or missing counts ⇒ the visible outputs may not reflect this code.
- Any error output / traceback anywhere? Where did execution stop?
- Cells with no output (violates project rules — an output-less cell is unverifiable).
- Elapsed times printed vs the header's runtime plan; note the tier actually used.
- Truncation signs: last cells unexecuted, partial loops, missing final log cell.

## Step 3 — Setup validity (can the result be trusted?)
Check, citing cell numbers:
- **Seeds & pins:** SEED set for random/numpy/torch; `rdkit==2026.03.3` installed.
- **Setup:** `casmi` came from the stamped cell 00 (its printed version is the code the run used;
  note it in results.md), the cell 02 runtime guard passed, and outputs went to Drive-backed paths
  (Colab) or `/kaggle/working` (Kaggle).
  No GitHub clone/pull/token requirement is valid for notebook execution.
- **Schema source of truth:** use the verified columns in [docs/DATA.md](docs/DATA.md); train is keyed by `inchikey14`, test by `molecule_id`, and test must never read label columns like `normalized_smiles` or `inchikey14`.
- **Config↔hypothesis match:** does CONFIG actually test what the hypothesis claims
  (right similarity function, right data slice, right ppm window)?
- **Evaluation correctness:** metric is MRR@25 on InChIKey14; candidates deduped by
  InChIKey14 BEFORE scoring; reported per novelty-class proxy (C1/C2/C3) AND overall.
- **Leakage — the big one.** For C2/C3 proxies: are the held-out structures truly absent
  from the spectra library / candidate DB used? Same InChIKey14 appearing on both sides
  of a split invalidates that class's number. Was anything tuned on the evaluation set?
- **Data eligibility:** header's eligibility line present; every dataset/model used is
  in the licensing register and passes: publicly available + equally accessible,
  commercial use allowed, redistribution allowed, not NIST or NIST-derived (weights
  checked separately from code). An ineligible asset ⇒ BLOCKER regardless of score.
- **Hardware honesty:** if a "Good" (subsampled) configuration was run, could the
  subsampling plausibly change the conclusion? If yes, downgrade confidence and say
  which tier the rerun needs.
Label each issue: **BLOCKER** (result invalid — hypothesis cannot be judged from this
run), **WARNING** (trust reduced), **NOTE** (hygiene).

## Step 4 — Hypothesis verdict
One of: **SUPPORTED / REJECTED / INCONCLUSIVE / INVALID-SETUP**.
- Quote the deciding numbers from specific cell outputs ("cell 14: MRR@25 all=0.31,
  C1=0.62/C2=0.18/C3=0.02 vs baseline 0.27 in exp_009").
- Judge against the decision the hypothesis said it would drive, not vibes. If no
  comparison baseline exists in the notebook or ledgers, say the verdict is relative
  to nothing and mark INCONCLUSIVE.
- Be suspicious of too-good results: run the leakage checks of Step 3 again before
  calling anything SUPPORTED. A surprising win with an un-ruled-out leak is
  INCONCLUSIVE, not SUPPORTED.
- INVALID-SETUP whenever any BLOCKER stands; state exactly what to fix and whether the
  rerun needs different hardware, data, or split.

## Step 5 — Secondary findings (what else did this run prove?)
Scan ALL outputs, not just the final metric, for things demonstrated incidentally:
- per-class asymmetries (e.g., a method that moved C1 but not C2 — routing signal);
- runtime/scaling facts (actual wall time per stage → future Good/Better/Best plans);
- data-quality discoveries (ppm-error outliers, adduct imbalances, noisy libraries);
- side-by-side numbers that answer a question nobody asked yet;
- negative results worth recording so they aren't re-run by accident.
For each: what the evidence is (cell #), how confident, and whether it warrants a new
`idea_NNN` entry or a PROJECT_STATE note. This step is mandatory — "no secondary
findings" must be stated explicitly if true.

## Step 6 — Ledger updates (the ONLY files a review writes)
These five ledgers are the review's entire disk footprint. Do not write anything else —
no separate review document (see Output discipline). Keep each entry concise.
1. The filled **`Verdict:`** line for the notebook header.
2. A **short results.md** entry per rules.md §3 (or corrections to an existing one):
   hypothesis (1–2 lines), the numbers as printed, hardware used vs estimate, the
   eligibility attestation, verdict + the decision it drives, one next-action line. A
   caveat on a number is one sentence, not a section. The full reasoning lives in the chat
   reply, not here.
3. **ideas.md** updates: the executed idea's row (status `executed → exp_NNN`, Valid?,
   Why in one line) + proposed NEW idea rows from Step 5, each with a Revisit-when if
   blocked.
3b. **The `experiments/experiments.csv` row** — notebooks never write it (rules.md §3.4),
   so review owns it. Append one row: `exp_id, date, approach, cv_c1, cv_c2, cv_c3,
   cv_all, lb_public, predicted_lb, notes` (10 fields; leave CV cells empty for an EDA
   run). Match the header exactly — a short row silently misaligns every column after it.
4. If this was a Kaggle submission notebook: a **scored_notebooks.md** row (sub tag,
   notebook name, datasets pinned, predicted LB, LB blank until it returns).
5. **Next actions**, prioritized: rerun-with-fix (if INVALID-SETUP), follow-up
   experiment, or proceed — each tied to the evidence above.

## Output format — this is the CHAT REPLY, not a file
Deliver the breakdown as your message to the user, concise, every claim citing a cell
number. Sections in this order:
**Run summary** (2–3 sentences) → **Execution integrity** → **Setup validity**
(BLOCKER/WARNING/NOTE list) → **Hypothesis verdict + evidence** → **Secondary findings**
→ **Next actions**. The ledger edits from Step 6 happen on disk; do not paste their full
contents back into chat — name what you changed in a line.
Do not soften BLOCKERs. A beautiful score from a broken setup is a broken score.
Do not create any file other than the Step 6 ledgers.
