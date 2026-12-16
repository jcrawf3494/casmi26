# CASMI 2026 — PROJECT STATE

## December 14, 2026 · Independent experiment sources

The [December source archive](experiments/dec14_source/README.md) preserves Python implementations and tests from the independent experiment series. Local IDs overlap several existing experiments, so the archive keeps its own paths. It contains no generated Kaggle notebooks, trained checkpoints or datasets.
## Repo sync of staged notebooks, December 14
- Pushed the work that was sitting in the project folder but not in git: the exp174–177 Apex/one-shot Kaggle variants (plus the exp177 paste cell), exp_178 v3, the exp179–185 NLC/ICE-GL/agreement variants, exp186/exp187 timsTOF notebooks with their add-on cells, exp_192 v2 and v5–v9, the exp_195 Enveda NP exporter and exp_202 de novo judge training v1. Branch `claude/project-thread-7ft9uc`, PR opened for J to review; nothing merged.
- The exp_192 v4 file is byte-identical to the one on open PR 221, so the two add the same blob.
- October drop-in cells, roadmap plans, compliance notes and the Codex-review response are copied under `archive/project-folder-2026-12-14/` with their original names, as reference copies rather than new outputs.
- Left out as duplicates of tracked notebooks: the `run_queue_*`, `runnable_*` and `_RUN_THIS` staging copies, the superseded exp_088/exp_107/exp_118/exp_123 copies, and the 40–49 MB executed exp_014/exp_032 notebooks already tracked in `executed_experiments/` in smaller form.
- The exp_202 id collision (coverage portfolio vs de novo judge) is resolved in the combined branch: the de novo judge keeps exp_202 (exp_203 depends on it) and the coverage portfolio was renumbered to exp_204.

## Exp_202/203 give the Qwen rescue a judge that reads the peaks, December 13

- J asked for the de novo spectrum-to-SMILES model to be used as a **judge** of Qwen's guesses
  rather than as a second generator. The reason is exp_123's own split: it wrote the exact absent
  structure for 14.64% of its cohort and ranked it first among its own proposals for 1.79%. The
  missing half is picking, and picking a structure that is handed to you is one forward pass.
- **exp_202 trains the judge, ours from scratch.** A ~12M-parameter transformer: sinusoidal
  (m/z, intensity) peak embedding with the precursor prepended, 4-layer encoder, 4-layer SMILES
  decoder, atom-level regular-expression tokenizer (no external tokenizer asset, no hashing).
  `train.parquet` with `ingest_lib != 'enveda-180'` dropped at ingest, then a structure-disjoint
  validation split on top of that. One bounded pass; the checkpoint is rewritten at every
  validation, so a Kaggle session that runs long still leaves the best model so far.
  **v2 (same evening):** v1 died on Kaggle at `from casmi import external_pool` with
  `No module named 'rdkit'`. Nothing on the training path calls RDKit, but the import chain
  `external_pool → experiment_validation → ownweights → metric → rdkit` reaches it anyway, so
  cell 02 now installs the pinned wheel from `casmi26-wheels` before any `casmi` import and
  asserts 2026.03.3. The lesson is cheap and general: "this path does no chemistry" says nothing
  about what the package's imports pull in.
  [Notebook](notebooks/exp_202_denovo-judge-train_v2.ipynb) · `src/casmi/denovo_judge.py` ·
  `configs/exp_202.json`. Output `exp202_denovo_judge.pt` → J publishes it as the private Dataset
  `casmi26-denovo-judge-v1`.
- **The number exp_202 reports is pick accuracy, not generation accuracy**: the true structure
  against ~24 mass-matched decoys drawn from the same validation split, which is the shape of the
  job the judge does in the rescue. Chance is read off the lists actually built. These are held-out
  TRAIN structures, so it is **not** a hidden-board number and carries no novelty-class split.
  Cell 05 prints a gate: below about twice chance the judge has nothing to add and exp_203 runs at
  `denovo_weight = 0`.
- **exp_203 is one cell inserted into exp_201**, immediately before its step-2 admission cell and
  therefore after the STRAT cell. All 63 inherited cells -- the scored 0.526 pipeline and exp_201's
  own two cells -- are byte-identical; the precheck reports the same 216 errors / 25 warnings /
  11 notes as the exp_201 notebook and nothing in the new cell.
  [Notebook](notebooks/exp203_denovo-judge-rescue_kaggle.ipynb) ·
  [cell](notebooks/exp203_judge_cell.py) · `tools/denovo_judge_notebook.py` · `configs/exp_203.json`.
- **How the two opinions are combined.** Per molecule, the existing score and the judge's
  `log p(SMILES | spectrum)` are each standardized over the union of that molecule's list
  candidates and its proposals, then blended as `(1 - w) * existing + w * denovo`, `w = 0.5` by
  default. Standardizing per molecule keeps exp_201's comparison intact -- `admit` only ever
  compares inside one list -- and makes `w = 0` reproduce exp_201's ordering exactly, which is the
  fixture that pins it. The list candidates are rescored too, not just the proposals: a threshold
  and a candidate measured on different scales is not a comparison.
- **Failure behaviour is the point.** The cell rewrites only the two tables the generator wrote,
  and only after every molecule has been scored; the pre-judge tables are kept beside them. A
  missing `casmi26-denovo-judge-v1`, a `casmi26-code` version without `casmi.denovo_judge`, an
  out-of-memory GPU or any exception leaves those tables -- and therefore `submission.csv` -- as
  exp_201 left them, so the run falls back to the submission it would have produced anyway.
- Local fixtures (CPU, 9 checks) cover the tokenizer, the checkpoint round trip, a complete tiny
  training run, rescoring at weights 0, 0.5 and 1, a list the generator never scored, and exp_201's
  own `admit` running on the rescored tables with rank 1 still locked. A synthetic 1,200-spectrum
  training run exercised the whole exp_202 path on CPU.
- Built, not run. No submission, no leaderboard claim, and no number here is measured on the board.
## Exp_204 spends the weak group's ranks 2-25 on coverage, December 13

- J reported that none of exp_197, exp_198 or exp_199 beat the 0.526 base, asked why, and then
  asked for a large change bound only by the competition rules. Diagnosis from the four uploaded
  notebooks:
  - **exp_197 never ran.** One code cell has an execution count; every later cell has none. **exp_199
    stopped after seven.** Neither wrote a `submission.csv`.
  - **exp_198 ran and its mechanism did nothing:** `qwen_admission: no_eligible_pairs, generated: 4`,
    weak-group rollback `changed: 0`, analog insert `inserted: 0, moved: 0`, external library
    `hits 0`, and `top1_changed: 0` from NPX, APRIOR and the network stage. That is the commit run
    over the 12 visible molecules; the admission gate only ever writes at rank 2.
  - **The arithmetic.** On 400 molecules +0.010 MRR is four answers newly at rank 1 or eight moved
    from rank 2 to rank 1. All three act only in ranks 2-25 or flip a switch measured at one or two
    leaders (exp_139: 2 shared leaders, −0.0017), so none could clear board rounding.
  - **Their base is not the scored path.** The scored 0.526 carries 21 verbatim upstream cells; the
    variants carry 17-18, exp_199 replaces the whole Stage 7 cell with 539 lines of its own, and
    every inherited stage runs inside `locked_fusion_runtime.optional()`, which catches every
    exception, restores the previous `submission.csv` and records a quiet `fallback`.
  - Correction to an earlier read in this thread: the slot-dedupe idea is already in the base
    (`ENABLE_K14_DEDUP = True`, `OUTSIDER_FILL = True`), so there is no free gain there.
- **Exp_204** is the large change. Rank 1 is where every public arm competes; the unspent surface is
  the 270 x 24 places below it, since the weak group's ranks 2-25 measure at about 0.001 on every
  board read here. Those places stop ranking one hypothesis and start covering several: one add-on
  cell refills them round-robin from the isomers of the list's own top three formula hypotheses
  (leader's formula first) plus exp_201's generator proposals when that cell ran. A supply that is
  wrong costs a share of the depth instead of all of it.
- Rank 1 is copied across untouched everywhere, so top-1 cannot move. `check_leaders_intact` refuses
  a moved leader, a shortened list, an unparseable entry or a duplicate metric identity, and any
  failure leaves the notebook's own file standing. A pool with a formula column is read directly;
  one with only SMILES is indexed with RDKit for the hypothesised formulas alone.
- [Notebook](notebooks/exp204_coverage-portfolio_kaggle.ipynb) · [cell](notebooks/exp204_tail_portfolio_cell.py)
  · `src/casmi/tail_flood.py` · `tools/exp204_notebook.py` · `configs/exp_204.json` · PR #229.
  All 63 inherited cells byte-identical; precheck 216 errors / 25 warnings / 11 notes, the same as
  the untouched scored notebook, nothing in the new cell. 53 tests.
- **Known weakness, stated not hidden:** within one formula every isomer has the same mass, so
  ordering inside a stream is source priority and otherwise arbitrary. Attach the natural-product
  pool ahead of any general catalogue. Planning estimate on that ordering: about +0.016 if the
  portfolio reaches the answer for 20% of the weak group at a middling rank, nearer +0.04 if the
  ordering puts it in the first few places. Unmeasured.
- Not built and still open: the held-out reach diagnostic that would say whether reach or ordering
  is the binding constraint, and a coverage merge across independently scored public submissions,
  which the competition rules permit and J's own standing no-competitor-weights rule forbids. J was
  asked for that waiver explicitly and has not given it.
- Built, not run. No submission and no leaderboard claim.

## Locked-fusion startup preflight repair — 2026-12-12

- Removed the unconditional release flag from the four variant builders. The generated notebooks inspect the Kaggle competition files, compatible attached metric wheel, forward-runner files, GPU count and Qwen inputs. The builder reads the worker pin from the frozen reference's own assertion.
- The supplied 0.526 still requires RDKit 2025.03.6 in the forward workers. Its frozen source reports a fragment-scoring difference with 2026.03, and the inherited model eligibility review is unresolved. The diagnostic preview saves a preflight receipt and skips ranking. An incompatible scoring rerun stops with the specific finding.
- Regenerated the four local drafts. CPU fixtures verified an input set with compatible pins, a preflight-only preview, scored rejection of incompatible workers, and the complete Exp_197 diagnostic path. No Kaggle rerun or submission occurred.

## Four 0.526 variant definitions — 2026-12-12

- [Combined local builder](notebooks/exp197_200_build_locked_fusion_variants.ipynb) and individual notebooks generate guarded drafts from the supplied 0.526 input. The branch contains project source and experiments only. The reference notebook embeds upstream analog weights and is an input supplied locally.
- Requested order is Exp_197 NPX rank-one promotion off, Exp_199 candidate-specific measured ExtLib shield, Exp_198 independent-view Qwen admission at rank two, and Exp_200 analog widening to the top 75% of the eligible set. Exp_200 tracks the additional quartile's survival through fusion and rollback. Local fixtures cover fallback and placement. Eligibility and the inherited RDKit worker version are unresolved. Scored runs are pending.

## Project website and public review

- The interactive report is in `site/`. It uses three measured caffeine spectra by Stravs, Schymanski and Singer (Eawag), from [MassBank 2026.11](https://github.com/MassBank/MassBank-data/tree/2026.11/Eawag), under CC BY. Records EA030303–EA030305 are used for illustration.
- The report includes 96 experiment IDs with archived write-ups and 103.7 recorded wall-clock hours from 111 notebook sessions. The manual Pages workflow publishes the site directory. Project documentation uses artifact filenames in place of workstation paths.

## Exp_201 puts our exp_123 Qwen generator into the scored 0.526 notebook, December 12

- J asked whether the Qwen rescue can be built on the 0.526 submission (V66AG + weak-group split + six-model
  isomer fusion). It can, and the weights already exist: J's private `casmi26-exp123-qwen-v2`, the exp_123 v2
  package exp_192 Stage D ran on Kaggle. The exp_117 `casmi26-qwen-generator-v1` (exp_105) is not used.
- **Two cells, inserted into the scored download; every inherited cell is byte-identical.** Step 1 sits
  immediately before the pre-overlay snapshot cell, so the lists it scores are the ones the STRAT cell
  restores for the weak group. Step 2 sits immediately after the STRAT cell, which it must: STRAT hands the
  weak group its pre-overlay list back, so anything inserted earlier is erased for exactly these molecules.
  The notebook precheck reports the same 216 errors / 25 warnings / 11 notes as the untouched base and
  nothing in either new cell. [Notebook](notebooks/exp201_qwen-rescue_kaggle.ipynb) ·
  [step 1](notebooks/exp201_step1_generate_cell.py) · [step 2](notebooks/exp201_step2_admit_cell.py) ·
  `src/casmi/qwen_rescue.py` · `tools/qwen_rescue_notebook.py` · `configs/exp_201.json`.
- **Target: the weak group only** (cell 56's helper — no library match at 0.825, the external library left
  rank 1 alone, positive spectra only). `qwen_rescue.weak_group` is a port of that helper, because step 1
  runs before the notebook defines it; every file it reads is frozen by then, so the sets agree, and step 2
  is gated on the notebook's own helper as the authority. In that group the answer is at rank 1 or missing,
  with ranks 2-25 worth about 0.001, so an insert at rank 2 is nearly free and a recovery earns 0.50.
- **Generation** shards the group over the GPUs, one isolated subprocess each (exp_192 Stage D's
  arrangement): a worker that runs out of memory, crashes or overruns is recorded, the other shard's
  proposals are still merged, and `submission.csv` is only read. Conditioning is the exp_100 judge's
  predicted fingerprint, the exp_122 corrected-mass formula hypotheses and one judge relative. 96 samples,
  3 hypotheses, float32.
- **Admission is ours, not Qwen's order:** exp_123 wrote the exact absent structure for 14.64% of its cohort
  but ranked it first among its own proposals for 1.79%. One proposal per list enters at rank 2 if it beats
  every judged candidate from rank 2 down by the package's own margin, inside a 10 ppm window, with the
  list's own top-5 formula consensus preferred. Rank 1 is never touched, lists stay at 25 unique official
  keys, and the file is replaced atomically only after every check passes.
- **Measured evidence, from the finished exp_123 run J supplied** (A100, 527 min, stage 2 selected step 250
  on a validation plateau): L3 absent recall 0.1464, report delta **+0.0182 [0.0081, 0.0309]**, C3 0.0384,
  **0 rank-1 losses**, 18.26 s/molecule at 256 samples; L1 +0.0307 with 3 rank-1 losses. That is 3x
  exp_105's +0.0057. It is a benchmark report cohort, not the board, and the 0.526 lists are stronger than
  the ones it was measured against, so expect less here.
- Budget: the pipeline runs about 6 h of an 8.48 h cutoff and the fusion adds up to 25 min, so step 1 takes
  a 45-minute budget and keeps 45 minutes in reserve; at exp_192's 96 samples on two T4s this is roughly
  150-250 weak molecules. Below three minutes left it does not start. The commit run generates for 4
  molecules, which proves the whole path during Save Version.
- Overlaps PR #226's exp_198 (merged from the ChatGPT side the same afternoon), which does the same thing
  with a background generator, a pair-verification step and `release_verified` still false, but drops ten
  figure cells, relaxes the cell-60 analog assertion and wraps 20 inherited stages in a helper that
  swallows exceptions, so its base is not the scored path. J chooses which arm to run.
- Built, not run. No submission, no leaderboard claim.

## Exp_178 v4 trains the isomer ranker on real candidate lists, December 12

- J asked for a v4 training slot ("nothing to lose and potential to gain") after exp_196's flat replay. Built, not run. [Notebook](notebooks/exp_178_timstof-isomer-ranker_v4.ipynb) · `src/casmi/timstof_lists.py` · `configs/exp_178_v4.json`. Colab, GPU, author J. v3's `timstof_isomer` is untouched, so exp_186, exp_187 and exp_196 still read the same code.
- Four changes, each against a measured failure of v3 (83% contested top-1 on held-out train molecules against 16% on Enveda natural products; exp_190 saw the same collapse):
  1. **Negatives are a real ordered list.** Each example is one retrieved, scored, ordered list of 25 structures with the true structure as the positive and a softmax over the list, not 31 random same-formula isomers. Retrieval is a 10 ppm neutral-mass window over train structures plus the registered COCONUT pool; the ordering is label-free — a binned cosine (peak m/z and neutral-loss channels) against the timsTOF spectra of *other* structures, a pool prior and a mass-accuracy term. A molecule never scores its own structure, so the truth gets no library credit it would not have at inference. Lists that did not retrieve the answer are counted and dropped.
  2. **The base's opinion is a feature:** base rank, base score, library max, same-formula-as-the-leader flag and mass ppm, through a small head added to v3's two-tower score.
  3. **The epoch is picked on a natural-product validation split:** the connectivity holdout restricted to structures the COCONUT pool holds, with a counted fallback to the plain holdout if that is too small. `enveda-np-examples` stays the report role, read once at the end.
  4. **The gate is relative:** the report role's contested top-1 must beat the base ordering's own by 0.02 and the paired MRR@25 delta's bootstrap lower bound (2,000 draws) must clear 0. The random-order comparison is gone.
- Intended use if it passes: a seventh voice in the six-model same-formula fusion in ranks 2-25 at weight 0.08-0.10, rank 1 locked; no rank-1 override, since every one measured has lost points. A deployment notebook is not part of this build.
- Expectation is low and was stated to J before building: exp_196 read +0.0051 with the interval straddling zero on 46 molecules, and on that cohort 40 of 46 lists already hold the answer in the top 25, so ordering is the prize rather than reach. Runtime fits the Monday deadline — list building benchmarked at about 3 minutes for 20,000 lists in the worst case, so the run is the usual read-and-canonicalize pass plus 1-3 h of training.

## Exp_196 replays the exp_178 ranker in ranks 2-5 of our own NP lists, December 12

- Before any more GPU time on v4, one paired replay. Our own pipeline (the four exp_076 v2 checkpoints with the exp_077 blend weights, the exp_190 cohort of held-out `enveda-np-examples` molecules) ranks the labeled Enveda queries from the Exp_195 Drive export; its ordered top 25 are written first under opaque query ids. The frozen exp_178 checkpoint then reorders, inside their own slots, the candidates at ranks 2-5 that share the leader's formula, reading spectra and candidate SMILES only (every label column is dropped before it is handed over). The known structures are joined last.
- Reads: paired MRR@25 against the unchanged ordering with a 2,000-draw bootstrap over molecules, overall, on the eligible lists and per proxy class; how many correct answers moved up and down; how many lists were eligible. Rank 1 is locked, so top-1 is identical by construction and only the tail can move — an answer pushed from rank 2 to rank 5 costs 0.30 on that molecule.
- Both halves are held out: the exp_074 split kept these molecules from the base models, and exp_178 holds every `enveda-np-examples` structure in its report role. exp_178's GO gate (report contested top-1 0.45, lift 0.20) is recorded, not enforced, because this is a local diagnostic and not a submission; exp_178 read 83% contested top-1 on held-out train molecules against 16% on these natural products, and exp_190 saw the same collapse, so the expected delta is around zero or negative. exp_186 and exp_187 are one source of evidence on this checkpoint, not two.
- **Run 2026-12-12 (RERANK_FLAT):** paired delta **+0.0051, 95% CI [-0.0152, +0.0261]** on 46 held-out molecules; base 0.4482 reproduces exp_190's 0.4482 exactly, reranked 0.4533. Eligible 40 of 46 lists (the other 6 had fewer than two same-formula candidates at ranks 2-5), 39 reordered, yet only 8 answer ranks moved: 5 up, 3 down, 32 unchanged of the 40 answers inside the top 25. Eligible-only 0.3905 -> 0.3963. exp_178's own gate still fails (contested top-1 0.158 vs 0.45, lift 0.099 vs 0.20), and the ranker is permuting mostly non-answers. **No board slot for an exp_178-driven tail rerank**, and this says nothing about exp_186's rank-1 mode, which is the riskier half. Colab GPU 9.1 min, code v50 (2271b07).
- Headroom on this cohort is ordering, not reach: 40 of the 46 lists already hold the answer in the top 25, so perfect ordering of what we retrieve is worth 0.870 against today's 0.448, while finding all six missing structures is worth at most 0.13 even if each landed at rank 1. Weigh the v4 generation arm against that bound.
- [Notebook](notebooks/exp_196_np-rerank-replay.ipynb) · [results](executed_experiments/exp_196/exp196_results.md) · `src/casmi/np_rerank_replay.py` · `configs/exp_196.json`.

## Exp_176 scored 0.487; Exp_177 one shot built on the public 0.520 notebook, December 6

- **Exp_176: 0.487 public** (J, 2026-12-06), −0.022 against Exp_164's 0.509. Exp_174 and Exp_175 were not submitted, so the ExtLib2 and cross-adduct effects cannot be separated. Likely cause: Apex Stage 7 moves any external match at cosine ≥ 0.80 on 4+ peaks to rank 1 and pins the old leader at rank 2. ExtLib2 adds 490,840 spectra (3,359 NIST rows skipped by the screen), many of them natural-product isomers that share fragments. The commit preview already forced 7 rank-1 changes on visible data. Stage 7 took 71 s, so runtime is not the cause. The Apex author had left both switches off as unvalidated. Keep both off.
- J asked for a one-shot notebook aimed at 0.585, bound only by the competition rules, with J's own extra rules lifted for it (2026-12-05).
- **Exp_177** runs the public `kozykappa/casmi26-lb-0-520-v66ag-overlay-ice-gl` (0.520 public; V66AG reproduction plus NLC, formula-consensus overlay and ICE+GL) verbatim, then our Exp_164 family and catalogue overlay as failure-safe cells. Any setup error, overlay error or timeout keeps the base list. The deadline counts from the kernel's start (8.5 h). No ExtLib2, no cross-adduct. `tools/one_shot_notebook.py` assembles any base and writes a single paste-in cell for a Copy & Edit of the base. Tests in `tests/test_one_shot_notebook.py`.
- No component in hand is measured to add to 0.520. The base's final ICE+GL stage runs until about 8.67 h, so our overlay only acts if the base finishes early. Expected score is about the base's 0.520.
- J rejected Exp_177 as a copy of a public score and asked again for 0.585. Told J plainly that no notebook in hand is expected to reach it, and named the two remaining routes: a team merge by the Dec 7 deadline (J's call) and our own timsTOF isomer model.
- **Exp_178** (`timstof_isomer.py`, Colab A100) trains that isomer ranker: timsTOF train spectra only, same-formula negatives from train and COCONUT, enveda-np-examples held out as the report set and never used as a decoy. Pre-registered GO for a Kaggle rerank read: report contested top-1 ≥ 0.45 and MRR lift over random ≥ 0.20. Needs the PR merged so `casmi26-code` carries the module.
- J then asked to at least beat 0.520. **Exp_179–182** (`tools/base_variants.py`) are one-change variants of the 0.520 notebook for today's five submissions with Exp_177: NLC rank-1 rule on, ICE+GL weights 1.0/1.0, agreement bonus 1.0, and all three. Each edit must match once; nothing else changes. The commit preview showed ICE+GL moved no leader at 0.5/0.5 and NLC found losses on 1 of 12 molecules, so these act on few molecules. Picking the best of five public scores carries some selection luck into the private board.
- J asked for better odds. **Exp_183–185** put every slot on the ICE+GL forward-simulation stage, the one signal measured positive on this line: weights 1.0 and 2.0 with rank 1 locked in that stage (Exp_183, Exp_184), and 0.75 with rank 1 free (Exp_185). No public notebook above 0.520 was found on December 6. Suggested order for the remaining slots: Exp_183, Exp_180, Exp_185, Exp_184, Exp_182; Exp_179 and Exp_181 likely tie 0.520.
- J asked for large jumps. **Exp_186 / Exp_187** (`tools/exp186_notebook.py`, `timstof_isomer.apply_submission`) put our own exp_178 ranker in charge of same-formula decisions in the 0.520 lists: rank1 mode with a 0.5-nat margin, and group mode with margin 0. One guarded add-on cell; a failed loader, gate, error or timeout keeps the base list (checked in a fake Kaggle layout). Waits on J's exp_178 Colab run and a casmi26-exp178-ranker Dataset holding `exp178_package`.
- Review of the December work (J, 2026-12-06), checked against the ledgers: the exp_114/135/118/129/137/144/147 board results and the Exp_176 cause stand as stated. **Exp_177's 8.5 h deadline is likely already past when the base finishes** (its last stage may run to ~8.67 h), so it most likely submits the 0.520 list unchanged. Exp_186/187 moved to 8.85 h (their step takes about a minute). **Exp_178 v2** fixes three real defects before any run: 5 of 12 adducts read, fingerprints not on the canonical tautomer, charged structures dropped.
- J asked why the exp_076/077 models scored ~0.8 locally but would land far lower on the board, and for a local read without a submission. **Exp_190** (`np_holdout_eval.py`, Colab T4/L4) scores the same four checkpoints and blend on the held-out enveda-np-examples (Enveda spectra only) and reads both cohorts with an honest external pool. The combined local score J asked about already existed: exp_077 blend 0.812 vs singles 0.767–0.798. **Run 2026-12-07 (SUPPORTED except the honest-pool part):** the blend falls from 0.812 on the report set to 0.448 [0.341, 0.558] on 46 held-out Enveda NPs, and 0.441 honest, because COCONUT or ranker-b holds 45 of 46 answers. Report molecules that COCONUT holds also score 0.458, so NP chemistry, not reachability, explains the gap. On NPs the blend equals Qwen 42 alone (0.448). Recall@25 0.87 but top-1 0.28. The four-model line does not earn a solo submission (expected ~0.45 vs 0.520 on the board; exp_079 fused it for no lift).

## December 6 · Spectrum retrieval (Exp_188 and Exp_189)

The original local and Kaggle labels were Exp_178 for the one-shot spectrum search and Exp_179 for V4B with PubChem promotion. GitHub assigns these notebooks Exp_188 and Exp_189 because the earlier IDs are in use. The archived Kaggle notebook and outputs retain their original labels.

Josh reported .278 and later referred to .269 for the Exp_188 notebook under its original label. The score-to-version mapping remains open. The visible run finished in 51.84 minutes on GPU with seven checkpoints and 400 molecules. Its 400 IDs and calculated masses match the visible test file, and 395 winners have spectral similarity of at least .99999. The notebook clock only logs elapsed time. The archive lacks a hidden submission ID and leaderboard score. Exp_164 remains the 0.509 scored comparison. Exp_189 uses the V4B primary engine, with its documented training inputs, and omits the legacy second engine. It is a different submission from Exp_164.

Exp_189 searches the base PubChem tier at 10 ppm with fold-0 FPNet. The selected rank-one promotion requires library similarity below 0.90, a candidate missing from the primary top 60, catalogue score at least 5 and log-documentation sum at least 5. The reference ranking inserts new PubChem identities starting at rank four. The paired local audit on 125 molecules changed MRR@25 from 0.4746 to 0.6995 for the pool-removal simulation, from 0.9776 to 0.9669 with other references retained, and from 0.9885 to 0.9778 when all references were removed but the structure stayed in the pool. The three scenarios reuse the same molecules. The baseline weights may have seen the panel, and aggregate results from an earlier rule were inspected. [Audit results](experiments/exp_189_panel.json).

Local integration used the full V4B weights, trained fold-0 checkpoint, four ranker boosters, the full 710,701-row candidate pool, and RDKit 2026.03.3. The reduced test used two visible queries, a constructed reference library, and a small PubChem index. A second pass executed the packaged scoring and export cells for one visible query. Both produced 25 valid and distinct metric keys per query. A full Kaggle run and the hidden score are pending.

The December 5 waiver of project-specific restrictions applies to these one-shot notebooks. Input review for Exp_189: competition spectra, official RDKit wheel, Özer’s MIT V4B code and competition/COCONUT pool (CC BY 4.0), DreaMS fine-tuning (MIT / CC BY 4.0), Gluzdov’s fold-safe FPNet and original training program, and the PubChem base tier, structure fingerprints and PubChem-generated documentation counts. The runtime reads no panel answers or external spectral library. All version pins, author credits, and source links appear in [the submission notebook](notebooks/exp_189_spectrum_supported_pubchem.ipynb).

Exp_188 uses the competition spectra, the official RDKit wheel, Özer’s MIT code and competition/COCONUT pool, the five published fold-safe FPNet checkpoints, the PubChem index and documentation, Sanpier v1 and Popwenman v80, and LOTUS CC BY 4.0. The notebook records original sources, training recipes and usage terms. [Exp_188 submission](notebooks/exp_188_one-shot-spectrum-search.ipynb).


## Exp_174–176 built to clear 0.512, December 5

- J asked to be above 0.512 today and approved anything within the competition rules (2026-12-05). Three notebooks, each one change from the scored Exp_164 (0.509) so the board reads are paired. All three keep Exp_164's overlay and inputs, and an overlay timeout now keeps Apex's own list instead of failing the run.
- **Exp_174** switches off the inherited linked-analogue stage. Another team reports 0.512 for this public line without it and 0.509 with it ([Acceleratorer](https://github.com/Acceleratorer/enveda-casmi26)). Predicted 0.512.
- **Exp_175** adds Apex's optional Source C, `casmi26-extlib2` (GNPS2, MassBank, MSnLib), which our copy had switched off. Rows whose provenance column names NIST are skipped at load (host rule 750330); without a provenance column, Source C is skipped. A commit-time cell checks the attachment and counts NIST rows. Synthetic Stage 7 test: the NIST-only match is ignored and the clean match leads. Predicted 0.515.
- **Exp_176** also turns on Apex's cross-adduct library matching. Predicted 0.517.
- `tools/apex_board_notebooks.py` reads CONFIG `apex_edits` and applies each edit to the inherited cells only when it matches exactly once. Assembled from the supplied Apex notebook with edit pilot 22123236, mined edits 22479661 and code 23412992. Precheck findings equal the Exp_164 assembly's apart from cell numbering. No Kaggle score yet.

## Exp_165 and Exp_166 tied the public control, December 4

- J reports 0.509 public MRR@25 for each. Exp_161, Exp_163, Exp_164, Exp_165 and Exp_166 now all display 0.509. Exp_164 remains the paired control. C1/C2/C3 and full-precision deltas are unavailable. [Exp_165 results](executed_experiments/exp_165/exp165_results.md) · [Exp_166 results](executed_experiments/exp_166/exp166_results.md).
- Both downloaded notebooks have the same 45 inherited Apex cells (indices 3–47) as Exp_164. Both load fa82a48a and the expected variant on the original inputs with the updated code version. Their commit previews skipped the final overlay. The true scored changes cannot be inferred from their saved output. The comparison writer accepts a zero-difference result.
- Exp_165 required an unresolved molecule, a candidate already at ranks 6–25 and a margin against every contender plus unique-fragment support. The 24 limit was an upper bound. Exp_166 reused the family and catalogue signals and changed their order and measured locks. Skip the remaining weight-only Exp_167 unless new evidence supports it.
- In Exp_170–173, the generator merge throws out every identity already listed and requires new identities to win the fragment comparison for rank 1 or 2. Prioritize one paired check of independent spectrum-predicted fingerprint support for listed and unlisted candidates before spending more slots. The historical Exp_088 replay counted 196 of 512 answers below first on one C2 proxy, with known exposure. It is a direction, not a hidden gain estimate. [Scoreboard](scored_notebooks.md).

## Exp_168–173 chemistry generators, December 4

- Exp_168 trains our own mass-conditioned SMILES decoder using competition spectra. Exp_169 stages official pretrained generators and shared offline dependencies. Exp_170 runs MS-GPT 50M, Exp_171 runs FRIGID October, Exp_172 runs our decoder, and Exp_173 scores a single union. All four inference notebooks branch from the same reported 0.509 Exp_164 and protect measured-reference locks.
- Both published arms use real-only MassSpecGym MIST and two formula hypotheses selected from measured mass and fragment evidence. Exp_172 uses measured precursor mass and spectra directly. The combined arm uses one InChIKey14-deduped pool and one physical merge. [Setup and notebook inputs](docs/CHEMISTRY_GENERATORS.md).
- Exp_169 defaults to FRIGID. The exact October MS-GPT 50M decoder and tokenizer redistribution terms remain to confirm before enabling MS-GPT on the board. The locally assembled notebooks reuse Exp_164 inputs and add the two model dataset slugs as applicable. No hidden score or training run yet.

## Exp_165–167 paired Kaggle comparisons, December 3

- Built three independent variants of J's scored Exp_164. Exp_165 keeps the accepted family, measured and targeted leaders and allows up to 24 additional winners from ranks 6–25. Exp_166 runs the catalogue first and fixes measured-reference winners and measured incumbents inside the subsequent family assignment. Exp_167 changes the family edge weight from 1.25 to 1.75.
- Each run reconstructs Exp_164 on the same Apex lists. Both orders share the reference search, catalogue fit and identical per-molecule inferences. Each records final rank-one and list differences, each promoted leader's rank in the control and superseded stage decisions. The fast commit reports setup only.
- The assembler can read the scored Exp_164 notebook directly. Use its original input pins and update the attached `casmi26-code` to the build containing `apex_variants.py`. The validated `submission.csv` is the competition file. Existing assets only. No new Kaggle score or full-runtime measurement.

## Exp_163 and Exp_164 built for direct Kaggle scoring, December 3

- J reported **0.509 public MRR@25 for each**. Exp_163 ties Exp_161 and is +0.007 versus the reported 0.502 Apex reference. Exp_164 is flat versus Exp_161 at leaderboard precision. The estimates were high by 0.016 and 0.026.
- Both downloads are clean fast commits, around four minutes, with code at `4852f4c` and identical input versions. Exp_163 uses the v1 scoring policy with a compatible loader. Exp_164's family settings match the scored Exp_161 source. The final overlay cell in each download reports `fast_commit_preflight` and `changed: None`. Neither captures the scored decision counts, so keep Exp_161 as the comparison point and avoid spending slots on identical reruns. [Scoreboard](scored_notebooks.md).
- J reported **0.509 public MRR@25** for Exp_161 against the reported 0.502 Apex reference. The saved fast commit identified code v42 at `b180cb1`. Hidden prediction changes and timings are unavailable.
- Exp_163 v2 reuses the 0.502 Apex ranking and retains the targeted v1 decision rules. A measured reference or a supported structure absent from the list can take rank 1, and rank 2 can win on learned and unique-fragment evidence. Planning estimate 0.525.
- Exp_164 applies the exact scored Exp_161 family settings, then gives ranks 2–5 and new proposals a joint comparison. It protects measured leaders, screens the complete tie at the mass cutoff, reserves independently localized products for the full comparison, and records each promotion relative to the Exp_161 list. Planning estimate 0.535. Both estimates are unmeasured.
- Both builds use the same Apex inputs and existing project datasets. The normal main-merge Action publishes the required code. Run Exp_163 first, then Exp_164 against 0.509. [Kaggle run instructions](docs/EXP163_164_KAGGLE.md).

## Exp_161 code packaging, December 3

- Exp_161 jointly scores related spectra against candidate pairs connected by measured, localized structural edits. It can promote an existing candidate or a new proposal to rank 1. Exact measured library hits protect the matching leader.
- The attached main-branch code at `563e124` predated the three Exp_161 modules. The v3 assembler checks package compatibility before Apex runs and skips Parallax during the fast commit. The Colab uploader publishes and verifies the prepared private code package independently of the main-branch publication workflow. [Deployment](docs/EXP161_KAGGLE.md).
- Planning estimate 0.516 conditional on the reported Apex 0.502. Kaggle scoring is pending.
## exp_153 built: our mined edits inside the public notebook's virtual NP tier (PUBLIC BASE) — December 2

- J: "get me to .575 scored", then "look at the .502 public notebook then look at all our experiments and see what it does not have that we could add on to it."
- **Honest read given to J:** 0.575 is not supported by anything measured. Score ≈ 0.16·C1 + 0.45·C2 + 0.39·C3 (shares unverified) with C3 ≈ 0 on both the 0.481 and the public stack. The public line's ~20 layers added +0.028 over 0.481 in total, and its class 3 layer (VT) +0.004. Reaching 0.575 from 0.509 needs C3 MRR ≈ 0.17. Our best offline C3 is 0.074 (exp_121), and it lost on the board when our judge ranked it (exp_129). Best defensible target by 2026-12-14: about 0.52–0.54, and only on the public base.
- **Public notebook vs our ledger:** it already has our ranking-side ideas (network, analogues, APRIOR, NPX, E180X, mass prior, library overlay), whose own versions were neutral or negative on the board six times. It lacks (1) learned edits: its VT applies one fixed single-step transform table to its pool, while exp_121's mined edits reached 2.4× the absent answers of a fixed table (0.236 vs 0.100) and include two-step products; (2) a de novo generator (exp_123, still training, L3 unmeasured). The timsTOF offset (exp_122) is already covered by its −1.5 ppm mass centre.
- **Waiver (J, 2026-12-01 ET, decision card):** "Waive for a PUBLIC BASE arm". Scope: exp_153 only; recorded in CLAUDE.md.
- **exp_153 (`vt_mined_tier.py`, paste-in cells A/B for J's Kaggle fork of the public notebook):** our judge's 20 relatives → `casmi26-mined-edits-v1` products (exactly exp_129's proposer), the best 300 per molecule inside the tier window (+1 ppm) written in the tier's row layout (`mt_mass/off/smiles/pc.npy`), handed over through the tier's own `VT_CFG['EXTRA']` option (pattern `../working/exp153/exp153_tier/mt_mass.npy`, checked against the tier's finder rule). VT's own scorers and merge gate rank them; nothing of ours decides a rank. Runs in a subprocess (the public kernel imports its own `casmi`), capped at 30 min and never past 7.25 h; any failure in the scoring rerun leaves VT_CFG untouched. Cell B writes `exp153_participation.json` (lists holding our rows, our leaders, rank histogram).
- Checked: 13 tests (layout against the documented contract, window edges, selection, finder pattern, participation, end-to-end build with the tiny judge/mined packages); a simulated public kernel ran cells A and B in fast-commit, smoke-commit and rerun modes; notebook precheck clean. `casmi_code check` flags no loader cell 00, deliberately (paste-in cells; flagged in the header). Not run on Kaggle; no score.
- Predicted LB: control + 0.003 (−0.005 to +0.010). The board (~125 public molecules, ±0.035) cannot resolve that alone; read it with the smoke-commit participation counts. Close if ≥ 0.01 below control or no list holds one of our rows.
- Run order for J: merge → `casmi26-code` republishes → fork the public notebook, attach the four Datasets, paste cells A/B, `COMMIT_MODE='smoke'`, Save Version → submit; control = the same fork without A/B. exp_123 keeps training (the only lever large enough for class 3). exp_150/151 are superseded on this base (it already has APRIOR).

## exp_150–152 revised after J forwarded a GPT review — December 1

- J forwarded a review of PR #210 (public notebook 0.502 by J's report; 0.509 cited for an earlier stack). Each finding was checked against the code and all held. Fixed in the same PR:
  - **Linked analogues could not win in exp_152.** Every mock list held the answer and the insert skips listed keys, so the replay could only stay flat or lose. Now a masked group (answer removed; counts new exact answers in the top 25) and an answer-present group (what rank-3 insertions displace). Seeds are a neighbour's own leader only when our library search matches that exact structure (the old rule used the molecule's best library score anywhere on its list).
  - **COCONUT membership was wrong.** `sprint_data.build_pool` keeps the competition row when a structure is also in COCONUT, so `source == external` missed every train natural product; NPX positives and the E180X set used it. Now read from `casmi26-coconut-pool` `canonical_key`; enveda-180 structures are matched by metric key.
  - **E180X passed by construction.** Held-out answers were removed from the set it demotes. The set is now always the deployment set; exp_150 counts Enveda answers inside it and correct leaders it buries on the frozen lists.
  - **APRIOR tested only on shuffled decoys.** exp_150 now replays every rule on the archived 0.481 lists of the exp_089 union (rank 1 fixed), helped/hurt and paired MRR, with `observed` (reward observed adducts only) against `full` (Bernoulli, penalizes missing ions) chosen on calibration and the report role read once. Exp_145/147 is why: decoy AUC 0.818, then 0.463 on the board.
  - NPX leader swap off by default; NPX must beat APRIOR alone. Library search filters same-adduct precursor mass (20 ppm) before keeping top hits. The board writer always runs strict validation and requires parseable, unique keys on every row, never shorter than the baseline row.
- exp_151 now defaults to `layers=['aprior']` (predicted 0.484): the first board slot is one interpretable change against 0.481. Linked analogues are the next research priority, judged by new exact answers next to exp_121's reach.

## Public-line layers reimplemented as our own: exp_150, exp_151, exp_152 built — November 30

- J uploaded a public notebook (rajrajak99 "Apex v2450" lineage) that scored **0.509 public** and chose **"Reimplement their method"**: its ideas only, our code, our fits, no other team's files (rules.md §0.7). J then said "build all". UNIQ was left out: exp_139 found 2 shared leaders and −0.0017.
- **exp_150 `np_priors.py` (Colab CPU):** APRIOR (four gradient-boosted adduct classifiers on enveda-180, Bernoulli log-likelihood of the adducts a molecule shows, ranks 2–25), NPX (COCONUT vs enveda-180 classifier, ranks 2–25, leader swapped only below p 0.02 for a COCONUT p > 0.6 in ranks 2–5), E180X (enveda-180 structures not in COCONUT to the end). Fit with the 250 Enveda keys excluded; AUC against same-formula decoys and a replay. Pre-registered: AUC lower CI > 0.55 and replay > 0; E180X sinks no truth.
- **exp_152 `set_network.py` (Colab CPU):** `network` (N-1c: matched test molecules' top 5 vote by Tanimoto, rank 1 locked unless `network_lock1` False), `anchors` (D-L1 library half: k best train spectra of other structures vote, half weight off edit masses, rank 1 locked), `mass_sync` (one neutral mass from both modes, wrong-mass ranks 2–25 sink), `library` (adduct-aware train-library match: cosine ≥ 0.80 and 15 ppm to rank 1, 0.72–0.80 to rank 2), `linked` (one edit of a confident neighbour's leader at rank 3). **"Our own GNPS/MassBank library" is train.parquet itself:** GNPS, MassBank, MoNA, RIKEN and MS-DIAL are already train libraries (exp_055: 99.73% of MassSpecGym keys in train), so a download would add almost nothing; exp_152 counts hits per source library on the 250 to show what it would.
- **exp_151 `layer_board.py` (Kaggle):** the reproduced 0.481 lists, then CONFIG `layers` in order network, anchors, mass_sync, library, linked, aprior, npx, e180x. `network` and `linked` read the hidden molecules together (idea_185) and refuse to run without CONFIG `host_ruling`; the default leaves them out. Canary: ≥ 20 lists changed, ≤ 15% leaders changed. Predicted LB 0.487.
- Next: J runs exp_150 and exp_152 on Colab, sets exp_151 `layers` to the union of `layers_passed`, then one board read.

## Exp_123 v2 training in progress at last report, November 30

- [Notebook](notebooks/exp_123_qwen-scaled-generator_v2.ipynb). PR #208 published the shared code used by this revision. J's latest log shows stage 1 on Colab G4, batch 64, with 702,714 real and 1,000,000 virtual training structures. The run reported zero virtual matches to the masked absent answers.
- The 12-hour gate passed at 22/100 exact recoveries with the true formula and fingerprint (L1, 64 draws, minimum 10%). Validation loss reached 0.3028 at step 92,000. Completion, predicted-input L3 recall and a paired MRR gain are pending. The L1 check measures generation given true inputs, and the leaderboard decision depends on L3 and net gain after candidate displacement.

## Exp_147 v2 Enveda taxonomy scored 0.463, November 29

- [Exp_147 results](executed_experiments/exp_147/exp147_results.md). J reported 0.463 public MRR@25 versus the 0.481 control, down 0.018 and below the predeclared 0.478 stop threshold. Cell 03 confirms taxonomy-only, Enveda, lambda 0.02, depth five. The visible run matched exp_137's logged baseline output identifier and changed 18/400 lists, with two new leaders. Hidden changes and receipt remain unverified. Close this Enveda reranker and retain 0.481 as control.
- Kaggle T4 x2 offline, RDKit 2026.03.3, code f255b3f, 158.2 minutes. Both packages passed preflight. Class-3 promotions remain unevaluated by this run. The exp_147 loader log confirms the code package from PR 208 was published and includes exp_123 v2.

## Exp_146 class 3 ranker reviewed, November 28

- [Exp_146](executed_experiments/exp_146/exp146_results.md) completed on Colab CPU in 7.4 minutes with code v39/b33ec9d, RDKit 2026.03.3 and exp_145 v2. The full ranker picked 15 of 134 absent answers with proposals versus 13 for the judge (+1.5 percentage points, 95% CI -1.5 to +4.5). The top-30 proposals contained 33 of 141 report absent answers.
- RANKER_NOT_BETTER / PROMOTION_PAYS. The +0.0198 simulated MRR gain [0.0085, 0.0323] extrapolates an uncapped proxy to about 230 moves. Exp_147 defaults to 100 moves. Use a cap-matched replay and address mixed-polarity scoring before acting on the class-3 result. Hidden and paired MRR gains are unmeasured.
- Kaggle accepted the upload request for casmi26-class3-ranker-v1. Both packages later passed exp_147 preflight. The review does not map the attached dataset-version IDs to individual packages.

## Exp_145 v2 taxonomy package built and reviewed, November 26

- [Exp_145 v2](executed_experiments/exp_145/exp145_results.md) completed in 34.5 minutes on Colab CPU, code v39/b33ec9d and RDKit 2026.03.3. All 151,885 LOTUS structures keyed; 17,682 standard and metric keys differ (88.36% agreement). LOTUS-only family+genus AUC 0.818 [0.783, 0.852] versus 0.819 in v1. The exact LOTUS snapshot's CC BY 4.0 licence is confirmed on Zenodo.
- Selected Enveda lambda 0.005 gives 0.7571 to 0.7571 MRR@25 on 128 exposed C2-proxy report molecules with zero Enveda examples and zero leaders changed. Consensus replay +0.0013 [0, 0.0039] is weak and stays gated on a host ruling. The Enveda lambda 0.02 used in exp_147 v2 has no measured lift from this run.
- Exp_146 used the validated revision-2 Drive package at ckpts/exp_145/v2/20261126-0633/package. Exp_147 later passed the Kaggle package check.

## Test-set families and glycoside cover reviewed, November 26

- [Exp_148](executed_experiments/exp_148/exp148_results.md) FAMILIES_SOME. 48 of 250 Enveda examples were seedable in one step and 38 had a spectral partner found at cosine 0.7. Exact-edit pair recall was 23/31 and precision 23/39. The scenario at 50% partner solve rate was +0.0102 versus the +0.005 follow-up bar. All 250 had the same key in another training library. Next is a masked-absent replay with baseline-predicted seeds and incremental reach versus exp_121.
- [Exp_149](executed_experiments/exp_149/exp149_results.md) COVER_NARROW. 36 of 250 had a usable cover with the true sugar blocks, median three keys. The common-loss flag's 27.8% false-positive rate missed the 10% bar. Keep the standalone arm parked. Revisit with charge-aware loss evidence and blinded aglycone selection.
- Both completed on Colab CPU with code v39 at b33ec9d and RDKit 2026.03.3. Runtime was 1.3 and 0.9 minutes respectively. Both are diagnostics on training-library examples. CV MRR and leaderboard gains remain unmeasured.

## Two class 3 checks built: exp_148 test-set families, exp_149 glycoside cover — 2026-11-25

- J asked for larger, out-of-path gains and chose two short Colab CPU checks from the options ("build these two"). Both measure on the 250 `enveda-np-examples` structures, the host's examples of the hidden set's chemistry, and neither touches the board.
- **exp_148 `set_families.py` (idea_096):** every ordered pair whose exact masses differ by one step (hexose, deoxyhexose, pentose, hexuronic, methyl, oxygen, acetyl, malonyl, coumaroyl, caffeoyl, feruloyl, galloyl, sulfate, prenyl, H2), the step applied at every site of the seed (add templates, or one single-bond cut), seedable when the partner's metric key is among the products; k and E[RR] of the products; label-free pairs from observed neutral masses (10 ppm) and modified cosine, recall and precision at 0.5–0.8; scenario 0.39 × seedable-and-found × solve rate × E[RR] from slot 2. Pre-registered: FAMILIES_COMMON (seedable ≥ 0.20) build the in-test seeding arm; FAMILIES_SOME (0.08–0.20) build only if the scenario at cosine 0.7 and solve rate 0.5 is ≥ +0.005; FAMILIES_RARE closes idea_096.
- **exp_149 `glycoside_cover.py` (idea_112):** sugar rings and glycosidic bonds (O, aromatic C, N), one aglycone plus sugar blocks (a block keeps its chain, so rutin is quercetin plus one rhamnosyl-glucose block), aglycone in `workflow/pool_v1` and its formula's pool count, the cover of the true blocks over every eligible site (k, answer in cover), aglycone ion visible in the molecule's own spectra, the sugar-loss flag's false-positive rate. Pre-registered on the usable share (database aglycone, answer in cover, k ≤ 12, not capped): COVER_WORTH_BUILDING ≥ 0.15; COVER_NARROW 0.05–0.15 builds only with flag FPR ≤ 0.10; COVER_RARE keeps idea_112 shelved.
- The metric key strips stereo, so glucose, galactose and mannose share a key, as do rhamnose and fucose (checked on phenyl glycosides); a site cover needs no sugar identity beyond the block's formula class.
- Both notebooks are independent and can run at the same time after the PR merges and `casmi26-code` republishes. Keying products with tautomer canonicalization costs 0.05–0.3 s each on a glycoside, so both use `workers` (8, capped at the runtime's cores).
- exp_126 audit (J, 2026-11-25): exp_126 and exp_135 were implemented as designed. The +0.044 came from public neural columns that remember training identities (the public arm's density slope −0.0008 vs −0.0497 clean) and was a net 7 leaders of 128 on exposed C2, so it could not transfer to the hidden set. Of the public columns only FPNet is fold-safe.

## exp_145 reviewed: the organism prior is informative, the replay was a no-op — 2026-11-25

- exp_145 (`ckpts/exp_145/v1/20261125-0314`, Colab CPU 6.2 min, code v37 `7768232`) INFORMATIVE. Information test on 225 `enveda-np-examples` structures, leave one out, against same-formula pool decoys: family+genus AUC 0.819 [0.784, 0.853] among LOTUS decoys (0.770 all decoys), truth top among LOTUS candidates 0.294 vs 0.109 random, membership alone 0.743. [results](executed_experiments/exp_145/results.md).
- The enveda profile is not concentrated at the top (top-10 family share 0.355 vs 0.349 background); the signal is in the tail, and genus adds most of it.
- Replay on the exp_089 union: report is 128 C2-proxy molecules with no Enveda chemistry. Enveda arm chose λ 0.005, which cannot move a leader (largest shift 0.03 < the 0.05 slot 1/2 gap), so delta was exactly 0. Consensus at λ 0.02 +0.0013 [0, 0.0039], no leader changed. The declared rule's taxonomy condition is not met; the packaged setting would read 0.481.
- LOTUS is keyed by the standard InChIKey first block, which equals the metric key for 0.889 of structures; metric-key lookups miss the other 11%.
- Board read choice put to J: λ 0.02 through `taxonomy_override` (T is a log likelihood ratio; ΔT > 2.5 is the slot 1/2 break-even at the assumed 0.74 / 0.06 rank shares), fix the keys first, or skip taxonomy.
- `casmi26-taxonomy-v1` publication requested (create); record its integer version once processed. exp_146 can run now.
- J chose "fix the 11% key gap first", then read at λ 0.02 (2026-11-25). J also set a standing rule the same day: build nothing unless J says to.
- exp_145 v2 built (`notebooks/exp_145_taxonomy-prior_v2.ipynb`, taxonomy_prior revision 2): the metric key of every LOTUS structure is computed from `structure_smiles_2D` and the table is indexed under both keys; the background still counts each structure once. Republishes `casmi26-taxonomy-v1` with a `metric_key` column; revision-1 packages are refused.
- exp_147 v2 built (`notebooks/exp_147_plateau-board-read_v2.ipynb`): `taxonomy_override` {'lam': 0.02}, asserts taxonomy_prior revision 2, predicted LB taxonomy 0.485, class3 0.483, both 0.487. Order: merge, casmi26-code republishes, exp_145 v2, exp_146, exp_147 v2.

## exp_120 reviewed: class 3 losses are generation and seed retrieval, not the judge — 2026-11-25

- exp_120 (`ckpts/exp_120/v1/20261125-0314`, Colab CPU 10.7 min, code v37 `7768232`) SUPPORTED. 280 absent molecules: recovered top 25 0.289, generated but ranked out 0.050, judge would rank the truth out 0.014, no pool relative at Tanimoto ≥ 0.7 0.421, relative not among the judge's 50 0.136, close relative not edited 0.090 (small 0.029, large 0.061). [results](executed_experiments/exp_120/results.md).
- The judge ranks the true structure top-1 0.768 (top-25 0.979) against the database window, so class 3 is lost in generation and in the pick among proposals. Formula hypotheses hold the true formula for 0.664 (top-1 0.504), a ceiling for formula-conditioned generators.
- `recovered_top25` pools FRIGID and Qwen with the edits; exp_147's class 3 path runs mined edits only, so its reach is lower (exp_121 mined recall 0.236).
- idea_195 closed as executed; idea_208 (seed retrieval beyond the judge's top relatives) added, gated on exp_146.
- exp_145: the first upload on 2026-11-25 carried no outputs; the executed run was reviewed the same day (entry above).

## Plateau plan built: exp_145 taxonomy prior, exp_146 class 3 ranker, exp_147 board read — 2026-11-24

- J asked for new ways past 0.481 built on the 0.481 lists ("build all"). Repo check first: no organism or taxonomy term exists anywhere in the 0.481 pipeline or in `src/casmi` (the supplied notebook has only the `np_lotus` membership flag in `pool_popularity.csv`); idea_185 (family consensus) was never executed; exp_120 (class 3 reach) is built and never run.
- **exp_145 `taxonomy_prior.py` (Colab CPU High-RAM):** downloads the LOTUS frozen metadata (Zenodo 19360665, CC BY 4.0) once into Drive, builds a key → organism family/genus table, and scores a candidate by log mean enrichment of its families (plus w_genus × genera) in a source profile against all of LOTUS (Rutz et al. 2019 TIMA reweighting moved top-1 from 46% to 72%). Information test on all `enveda-np-examples` structures (leave-one-out, truth vs same-formula decoys ±10 ppm, also restricted to LOTUS decoys and against membership alone). Replay on the exp_089 union's actual 0.481 lists with arms enveda / library / consensus / both, settings chosen on train+calibration, report read once. Publishes `casmi26-taxonomy-v1`.
- **exp_146 `class3_ranker.py` (Colab CPU):** per fresh mined-edit proposal: judge, fragment share explained (exp_143's `duel.explained`), seed similarity, frag and judge gain over the most similar judge relative (the seed), the seed's taxonomy term. Ridge logistic on calibration absent molecules (grouped OOF), Platt q, π = exp_136 gate p shifted to the hidden C3 rate 0.39, slot 1 / slot 2 / none by π·q against (1 − π)·m·L, m chosen on calibration by simulated board gain. Publishes `casmi26-class3-ranker-v1`.
- **exp_147 `plateau_board.py` (Kaggle):** baseline reproduction, then arm `taxonomy`, `class3` or `both`. Predicted LB taxonomy 0.486, class3 0.483, both 0.488 (to update from the exp_145/146 reads). The consensus and both taxonomy sources refuse to run without CONFIG `host_ruling` (transductive use of the hidden set, idea_185).
- LOTUS registered: PROJECT_STATE §7 row and `REGISTERED_ASSETS['lotus']`; `casmi26-taxonomy-v1` added to `EXTERNAL_OWN_DATASETS`. Licence read from the Zenodo record listing; zenodo.org is blocked from the agent container, so confirm on the record page before exp_145 runs.
- exp_137 correction for the arithmetic: about 16 of its 50 slot-2 proposals fell in the public split and none hit, which has probability about 0.3 at the benchmark π·g. It is weak evidence against the router and none against a better pick, which is what exp_146 tests. The class 3 arm still rests on the judge's proposals and gate (six judge-derived reads were neutral); exp_146 decides whether it reaches the board.
- Not built: moving to a newer public base notebook (0.487–0.496). That needs J's rule decision under the Nov 8 scoped authorization, which covered exp_072–080 only.
- Run order: exp_120 can run now (Colab CPU, already built); after this PR merges, exp_145 → exp_146 → exp_147 (taxonomy first if exp_145 is INFORMATIVE).

## exp_144 scored 0.481: duel closed; judge-derived levers on the 0.481 lists closed — 2026-11-24

- exp_144 (`ckpts/exp_144/v1/20261123-0604`, Kaggle T4 x2, code v36) public LB 0.481 (J-reported) = control, predicted 0.483. 25/25 swaps at p ≥ 0.733. Helped and hurt cancelled on the hidden set (benchmark report: 12 helped, 4 hurt). idea_206 closed.
- Six board reads built on our judge or models trained on its lists are now neutral or negative: exp_113, exp_118, exp_129 v1/v2, exp_137, exp_144. Judge-derived signals are closed as levers on the 0.481 lists.
- Next: exp_125 `cut1` (hidden hit@1), to see how much of 0.481 is already at rank 1 before choosing anything else.

## exp_137 scored 0.481: router closed — 2026-11-24

- exp_137 (`ckpts/exp_137/v1/20261124-0236`, Kaggle T4 x2, code v36) public LB 0.481 (J-reported) = control, predicted 0.483. 50/50 gate-flagged lists got a mined proposal at slot 2. No effect: idea_200 closed, no slot-1 read.
- Fourth neutral-or-worse read for judge-scored proposals on the 0.481 lists (exp_113, exp_118, exp_129 v1/v2, exp_137). Direction decision pending with J. exp_144 still to run.
- Feasibility check (2026-11-24): a fold-safe retrain of the 0.481 pipeline's ranking stages is NOT feasible before 2026-12-14. Its rank decisions come from several full-data third-party models (public spectrum model, v80 scorer, fold-safe FPNet, Engine 1/2 rankers), and we hold training recipes for few of them. A clean replay needs every one retrained per fold plus about 2.6 h of pipeline per fold. The supplied notebook's own history shows 7 own-FPNet retrains losing on the board (0.418–0.443 on a 0.456 base) despite +26.5% offline Tanimoto. Recommendation withdrawn. Next board reads: exp_144 (built, 0.483 predicted), then exp_125 `cut1` (hidden hit@1: how much of 0.481 is rank 1, so how much reordering could still gain).

## exp_141 reviewed: FRIGID stays off the submission path — 2026-11-24

- exp_141 (`ckpts/exp_141/v1/20261123-0601`, Colab GPU, Good tier without blend25) NO_ARM_BEATS_REFERENCE. Gated absent recall: base 0.080, token 0.080, per_spectrum 0.104 (+0.025 [−0.010, 0.060]; promotion +0.0076 [−0.0010, 0.0175]; 4.10 h hidden, over budget).
- base and token produced the same 2,826 structures, so the token model probably did not reach sampling. Check the driver before crediting it.
- FRIGID's torch 2.6 / CUDA 12.4 venv fails on GPUs that build does not support ("no kernel image"). Use an A100, H100, L4 or T4.
- Decision: FRIGID at one hypothesis caps near +0.003 on the board. C3 needs a stronger generator. Refinement stays gated on `iceberg_cleared`.
- Kaggle runs exp_144 and exp_137 failed twice at cell 00 because Datasets were not attached. Add Input shows titles (CASMI26 exp101 edit pilot, CASMI26 exp121 mined edits, CASMI26 exp136 router gate, CASMI26 exp143 duel model), not slugs.
- Next: exp_144, then exp_137, both with all Datasets attached; run cell 00 alone before Save Version.

## exp_129 v2 scored 0.465: judge-scored tail insertion closed — 2026-11-23

- exp_129 v2 (`ckpts/exp_129/v2/20261121-0430`, Kaggle T4 x2, code `21560f7`) public LB 0.465 (J-reported), −0.016 vs 0.481, predicted 0.481 (0.474–0.488). Leader protected: 0 leaders changed, 384/400 lists changed, 4,955 proposals inserted and 4,955 baseline candidates pushed out of the 25.
- Read (pre-registered ≤ 0.476): judge-scored insertion into the 0.481 lists is closed. v1 − v2 = −0.002, so v1's −0.018 was mostly the tail too, not the open leader.
- Decisions: exp_138 (margin ladder) not run; idea_199 and idea_202 closed. exp_144 (top-two swap, no insertion) is the next board read; exp_137 (router, one slot-2 insertion on 50 lists) after it at lower confidence, since it uses the same judge on the same lists.
- Next: exp_144; exp_137; exp_141 Good tier without blend25.

## exp_136 and exp_142 reviewed: router worth a slot-2 read, relative fingerprints closed — 2026-11-22

- exp_136 (`ckpts/exp_136/v1/20261122-2143`, Colab CPU, code v36 `51e4ccb`) ROUTER_WORTH_BOARD_READS; RELATIVE_CONDITIONING_WEAK. Router report AUC 0.802 [0.751, 0.849]; π at K 50 0.94 [0.81, 1.00], K 100 0.84 [0.76, 0.92]. But the best mined proposal is the answer on only 0.06–0.10 of flagged class 3 molecules (the 0.24 used in the discussion was any-rank recall), so slot 2 pays small (+0.005 at K 50, +0.008 at K 100, both splits) and slot 1 is not trusted (report PAYS at K 20/50 on few molecules; calibration MAYBE/NO). `casmi26-router-gate-v1` publication requested; record its integer version before exp_137.
- Relatives vs MIST on absent molecules: relative top-1 Tanimoto 0.353 vs adapted MIST 0.457 (−0.112 [−0.138, −0.087]); even the label-chosen best of 10 relatives is 0.488.
- exp_142 (`ckpts/exp_142/v1/20261122-2144`, Colab GPU) DELTA_FP_NOT_BETTER_THAN_MIST: report model 0.351 vs MIST 0.437 (−0.090 [−0.121, −0.059]); +0.014 over the relative.
- Decisions: relative-conditioned FRIGID (idea_201) is closed; MIST stays the conditioning fingerprint. exp_141: Good tier without `blend25` (base, token, per_spectrum), `delta_fp` skipped. exp_137 runs as built (K 50, slot 2).
- exp_143 (`ckpts/exp_143/v1/20261122-2155`, Colab CPU) DUEL_WORTH_BOARD_READS: report pair AUC 0.971 [0.958, 0.982], accuracy 0.890 vs judge-only 0.840; judge top-two swaps at K 25 +0.0135 report (12 helped, 4 hurt), +0.0101 calibration. Only 22–30 lists clear p > 0.5, so exp_144 stays at K 25 (predicted 0.483). `casmi26-duel-v1` publication requested. A first attempt hit a Drive dropout (Errno 103) at the first file read; remount and rerun was enough.
- exp_139 (`ckpts/exp_139/v1/20261122-2144`, Colab CPU) HEDGE_TOO_SMALL: 14 of 271,458 training labels in the pool mismatch the metric key (0.005%), the hedge recovers 4, about 0.006 hidden molecules against a threshold of 2; 21 of 20,000 pool SMILES not idempotent. Distinct answers: 2 benchmark molecules share a leader, 1 swap, report −0.0017. idea_184 and idea_187 closed; exp_140 is not run.
- Next: exp_144 and exp_137 once their Datasets are processed; exp_141 Good tier without blend25; exp_129 v2 then exp_138.

## Aggressive ideas built: exp_136–144 — 2026-11-21

- Request (J, 2026-11-21, project thread): discuss aggressive ideas to move the score, then "find more aggressive ideas. C3 is where we have the most room but C2 is still losing points. and did we use frigid correctly?", then "build all the notebooks needed for these … and put it in a PR". Nine notebooks, one builder (`tools/build_aggressive_notebooks.py`), tests `tests/test_aggressive_ideas.py`. Nothing run.
- FRIGID review against the pinned repo (5adba44): our decoding settings (max_peaks 10, threshold 0.187, n_required 10, max_attempts 100, batch 16) match FRIGID's own MassSpecGym config. What we never ran: the NGBoost token-length model ("FRIGID-base requires an NGBoost model") and ICEBERG-guided refinement (`IcebergSampler`); we also average MIST probabilities over spectra and drop negative-mode spectra. A correction to the thread: an earlier message said n_required/max_peaks deviated; they do not.
- Board arithmetic used throughout: MRR = 0.16 m1 + 0.45 m2 + 0.39 m3, 0.481 → m2 ≈ 0.74, m3 ≈ 0. Slot 1 on a flagged molecule pays when π·g > (1 − π)·L1 with L1 = Σ p_k (1/k − 1/(k+1)) over the 0.481 non-C3 rank shares (assumed in exp_136 CONFIG, L1 ≈ 0.38–0.40, break-even ≈ 0.62); slot 2 when π·g/2 > (1 − π)·L2 (L2 ≈ 0.015). exp_125's cut probes would replace the assumed shares.
- Built (`notebooks/`):
  - exp_136 `slot1_checks.py` (Colab CPU): router on Kaggle-computable features, π/g/break-even per K (20/50/100) and slot, restated at base rate 0.39; judge top-relative Morgan-4096 Tanimoto vs exp_103/104 MIST L2 on absent molecules; publishes `casmi26-router-gate-v1`.
  - exp_137 `router_board.py` (Kaggle): baseline, then the best fresh mined edit into slot 2 (or 1) on the K gate-ranked molecules only; raises if <80% of K promoted. Predicted 0.483.
  - exp_138 (Kaggle): exp_129 v1 with `delta_override` 4.0 (new key in `mined_pilot.apply_to_baseline`; absent = packaged rule, so exp_129 is unchanged; REVISION stays 1). Predicted 0.474.
  - exp_139 `list_arms.py` (Colab CPU): metric-key mismatch between label and pool SMILES on real training labels, idempotence, hedge recovery; distinct-answers delta on benchmark judge lists.
  - exp_140 `list_arms.py` (Kaggle): one arm per submission, `hedge` / `distinct` (refuses without `host_ruling`, it uses the hidden spectra jointly) / `variant_bag` (seed bagging does not apply to the supplied fixed models; RRF of its V1/V2/CUSTOM variant files, leader kept).
  - exp_141 `frigid_plus.py` + `frigid_driver.py` modes `train_length`, `refine` and settings `fp_mode`, `fp_blend`, `fp_override`, `token_model` (Colab A100): exp_130's gate and promotion; arms base, token, per_spectrum, fp_max, blend25/50, delta_fp, canopus, refine, refine_seeded (relatives + mined edits before round 0), refine_seeded_blend. Tiers Good 4 / Better 7 / Best 11 arms. The token model is fitted on our own structures.
  - exp_142 `delta_fp.py` (Colab GPU): relative bits + judge fp/z → truth Morgan-4096, trained on exp_100 adaptation molecules, output for exp_141 `delta_fp`.
  - exp_143/144 `duel.py`: top-two duel (judge scores, window ranks, own RDKit bond-cleavage fragment explanation), trained on truth-vs-hard-negative pairs; exp_144 swaps ranks 1/2 on the K = 25 most confident 0.481 lists, raises if <60% swapped. Predicted 0.483.
- Provenance gates (J to decide; arms skip with the reason printed): the canopus MIST encoder (`canopus_cleared`; mist_encoders is registered for mist_msg_aug only) and FRIGID's MassSpecGym-trained ICEBERG checkpoints (`iceberg_cleared`; not in the frigid register row). ms-pred caches ICEBERG predictions internally with its own key function; that is library code, and no project code adds hashing.
- Untested here: the frigid-ice venv (pip, not conda as in FRIGID's merge_env.sh; probe stops the run on failure) and every GPU/Kaggle path. Static prechecks are clean on all nine notebooks.
- Not rebuilt: exp_123, exp_124, exp_125 and exp_129 v2 already exist.
- Next: exp_136, exp_139, exp_142, exp_143 first (cheap; each names the board read it unlocks).

## exp_129 scored 0.463: opening the leader loses; v2 with the leader protected built — 2026-11-21

- exp_129 v1 (`ckpts/exp_129/v1/20261120-2007`, Kaggle T4 x2, code `21560f7`, exp_128 open rule δ 2.0, λ 0, floor −10) J-reported public LB **0.463**, −0.018 vs the 0.481 control (about 7 reciprocal-rank units, the same as 14 correct leaders pushed to slot 2); predicted 0.487 (0.476–0.500). REJECTED for the open leader. The canary passed, so the mined edits did change the scored lists.
- Likely cause, not measured: δ 2.0 was chosen on the judge's own lists, where the slot-1 bar is the judge's own top pick. On the 0.481 lists the bar is the best-judged candidate of a list the judge did not choose, and mined proposals (relatives of the judge's best pool seeds) clear it more easily, displacing leaders the 0.481 pipeline had right. Same mismatch as exp_118 (there Qwen's lower scores gated everything out). Rule from here: a slot-1 margin counts only if calibrated on the 0.481 lists themselves.
- The upload is an 80-second snapshot, and a saved version's Output tab is the visible run, so the hidden changed-leader count is not recoverable.
- exp_128 (`ckpts/exp_128/v1/20261120-0507`, Colab CPU) recorded now in experiments.csv: paired mined − edit020 +0.0098 [−0.0043, +0.0244]; 34/66 reached absent answers are homologs of their seed; replay protected δ 1.0 +0.0231 [0.0125, 0.0356], 0 lost; open δ 2.0 +0.0278 [0.0138, 0.0422], 1 lost, 42/296 leaders changed.
- Built: `notebooks/exp_129_mined-edits-submission_v2.ipynb` (revision v2, `protect_leader` True, exp_128's protected rule δ 1.0; same attachments and versions as the scored v1). Predicted 0.481 (0.474–0.488): +0.015 if the replay transferred at a one-third class 3 share, centred on no change because tail insertion has never moved the board (exp_113 v3, exp_118). Read: ≥0.486 the tail pays and v2 becomes the control; 0.477–0.485 tail insertion is not a score lever; ≤0.476 judge-scored insertion into the 0.481 lists is closed. v1 − v2 is the cost of opening the leader. No code change; builder `tools/build_mined_pilot_notebooks.py`, test covers the protected path.
- Next: exp_129 v2 if J spends the slot. exp_133 ideas still await J's go; their value depends on the same tail-versus-slot-1 question.

## exp_135 scored 0.399: the public-arm reranker does not transfer — 2026-11-21

- exp_135 (`ckpts/exp_135/v1/20261120-2055`, Kaggle T4 x2, code `21560f7`, refit bag, tau 0.5) J-reported public LB **0.399**, −0.082 vs the 0.481 control; predicted 0.470. Pre-registered read (≤0.476) → REJECTED: the public arm is closed and J's 2026-11-20 waiver is spent. The canary passed, so the score is a read of the reranker.
- Second exposed-evidence reversal (exp_114: 0.947 exposed → 0.376 board; exp_126: +0.0437 exposed → −0.082 board). Rule of thumb from here: nothing trained or selected on the exp_088 cohort with the pipeline's own neural columns counts as evidence for the hidden set.
- The uploaded notebook and log are 2-minute snapshots. A saved version's Output tab (including `exp135_rerank_report.json`) is the visible run on copies of library spectra, not the scored rerun, so it cannot say how many hidden leaders changed; not needed. A −0.082 drop is about 33 reciprocal-rank units over 400 molecules, which needs dozens of correct leaders pushed down.
- Next (superseded 2026-11-21): exp_129 scored 0.463, see above.

## PUBLIC ARM reranker board read built: exp_134 (Colab) and exp_135 (Kaggle) — 2026-11-20

- Decision (J, 2026-11-20, project thread): "Build it but make a note that it is public arm". J waived the no-competitor-weights rule for the exp_126 public-arm board read only (exp_134/135). The waiver does not extend to any other submission; a clean (own-feature) version needs no waiver and is the follow-up if the read is positive. Recorded in CLAUDE.md "Scoped November 20 waiver".
- `reranker_submission.py` (REVISION 1). Both notebooks refuse to run unless CONFIG carries `public_arm` = the PUBLIC ARM label and the `public_arm_waiver` line; the label is in the header banner, CONFIG, the package manifest, the printed report and results.md.
  - exp_134 (Colab CPU High-RAM, ~15–40 min): rebuilds exp_089's union features with the Kaggle code path (baseline 25 ∪ pool 10 ppm window, `post079_data.union_rows`, mass error, `post079_data.neural_features`, `union_reranker.add_features`) and requires equality with `ckpts/exp_089/v1/20261115-2121/features.parquet` on every row and model column; re-scores exp_126's report role with the saved public bag and requires its saved scores (0.8008); refits the same 17-column model (100 rounds, 5 seeds) on all 512 molecules; publishes `casmi26-union-reranker-public-v1` (refit and evaluated bags, the 074 pool, manifest with training coverage and changed shares).
  - exp_135 (Kaggle T4 x2, exp_113 v3 baseline inputs + the package): baseline, then per molecule neutral mass from the test spectra (074 cache encoding), the union, the features, the refit bag and tau 0.5, top 25; no-mass molecules keep their list. It raises with no submission.csv if a model column was not exported, neural coverage of baseline candidates drops >15 points, <90% of molecules are reranked, changed lists fall below half of exp_126's share, or changed leaders exceed 3× exp_126's share (floor 30%).
- Predicted LB 0.470 (range 0.44–0.50): +0.029 if the exposed-C2 gain transferred to C1/C2; centred below 0.481 because the gain most likely rides memorised neural columns (public density slope −0.0008 vs −0.0497), cf. exp_114. Declared read: ≥0.486 transfers (build the clean version), 0.477–0.485 no effect, ≤0.476 public arm closed.
- Refactors, behaviour unchanged: `post079_data.candidate_union` now loops over `union_rows`; the neural merge moved from `post079_workflow.union` into `post079_data.neural_features`.
- Tests: `tests/test_reranker_submission.py` (9) pass on a synthetic union (reproduction, tamper refusal, refit, hidden rerank with fallbacks, missing export and coverage-drop refusals, canary). Full suite: 960 pass; the 25 failures/errors here all need `transformers`, which this container lacks. Prechecks and loader checks clean. Builder `tools/build_reranker_notebooks.py`.
- Run order: merge → casmi26-code republishes → exp_134 → wait for the Dataset → exp_135. exp_129 (mined edits) stays the next submission on our own evidence; exp_135 is a separate slot.

## exp_126 reviewed: the public reranker gains +0.044 on exposed C2 — 2026-11-20

- exp_126 (`ckpts/exp_126/v1/20261120-0547`, CPU 0.6 min, rerun without legacy evidence because exp_098's run holds only `raw/`): public arm 0.801 vs baseline 0.757 on 128 report C2 molecules, +0.0437 [0.0131, 0.0758], leaders +9/−2, tau 0.5. Clean arm −0.109 is a mass/window-only ranker: no 076 model is identity-disjoint on the exp_089 cohort.
- Caveat: the cohort is training identities the public scorers may have seen (exp_114: exposed 0.947 vs 0.751, board 0.376 vs 0.481). Public density slope −0.0008 is likely the same exposure; clean −0.0497 reproduces exp_048.
- Decision pending (J): a submission would train our reranker on the 0.481 pipeline's rank and run-time neural predictions (competitor checkpoints incl. fold-safe FPNet), which needs an explicit waiver of the no-competitor-weights rule, not an extension of the Nov 8 exp_072–080 scope. Recommended to J: keep the rule; exp_129 needs no waiver. J waived it for this one board read on 2026-11-20 (exp_134/135, above).

## exp_130 reviewed: gated FRIGID is fast enough but adds almost nothing at slot 1 — 2026-11-20

- exp_130 (`ckpts/exp_130/v1/20261120-0540`, A100 Good tier, 184 min) NOT_SUPPORTED, pre-registered. Gate AUC 0.804, 78% of report C3 in half the set. h1 (1 hypothesis, exp_122 formulas) 23.2 s/mol vs 75.6, gated absent recall 0.090 vs 0.104; promotion +0.0029 [−0.0026, 0.0095], and only +0.0067 even when promoting on true C3. Mined edits (comparison) beat every FRIGID arm: recall 0.179, merge +0.028, promotion +0.0144 [−0.0011, 0.0317] with 3 leaders lost, so exp_128's protected tail rule stays the deployment.
- Decision: FRIGID with MIST's fingerprint is off the submission path; exp_131 (package) and exp_132 (submission) are not run. FRIGID returns only with a better conditioning fingerprint (relative-conditioned FRIGID, proposed to J 2026-11-20, awaiting go).
- Next: exp_129. Record exp_126 when its rerun (without legacy evidence; exp_098's run holds only `raw/`) finishes.

## FRIGID gated sweep and offline package built: exp_130–131 — 2026-11-20

- J read exp_104 (L3 recall 0.118 on absent, +0.018 [0.007, 0.031] merged, 14 better / 0 worse, but 75 s/mol) and asked to try a faster gated FRIGID and to make it more accurate. Built, unexecuted:
  - exp_130 gated sweep (`frigid_fast.py`, Colab A100): a base-feature nothing-fits gate (exp_119 features without proposers; calibration out-of-fold, threshold at `gate_share` 0.5) picks which molecules FRIGID runs on. Arms change one or two of exp_104's settings at L3 with the exp_104 encoder: `ref_exp104` (exp_104's own rows, no GPU), `h1` (1 hypothesis, exp_122 formulas), `h1_a40`, `h1_s8` (8 spectra), `h1_n25` (25 structures), `h1_t15` (fp threshold 0.15), `h2_a50`, `h1_f099` (exp_099 formulas). Tiers Good/Better/Best = 3/5/8 arms. Per arm: recall, the exp_100 delta merge, and slot-1/2 promotion on flagged molecules (tau and slot on calibration, report once), plus projected Kaggle time (400 × share × s/mol × an assumed T4 factor 2.5). Pre-registered: the arm with the best calibration promotion MRR within 4 h; SUPPORTED if its report lower bound > 0 with no rank-1 lost. Writes `exp130_selection.json` (arm, gate coefficients and scaler, promotion rule) for the Kaggle path.
  - exp_131 offline package (`frigid_package.py`, Colab GPU): relocatable CPython 3.10, every wheel, FRIGID source, both checkpoints and `mist_adapted.pt` into the private Dataset `casmi26-frigid-v1`; before publishing it rebuilds the venv with `pip --no-index` from the package (the Kaggle path, `frigid_package.offline_environment`) and runs one benchmark job.
  - `frigid_bridge.driver` takes an optional file prefix; the environment import probe is now `_probe`.
- Why promotion and not the merge: exp_118 showed tail insertion moved 1 leader in 400 on the 0.481 list, so only slot-1/2 promotion on flagged molecules can transfer.
- Not built: exp_132, the Kaggle submission on the 0.481 baseline with gated FRIGID. It follows exp_130's selection (arm, gate share, slot) and attaches exp_131's Dataset.
- Tests: `tests/test_frigid_fast.py` (4) pass; the class 3 / nothing-fits / board-plan tests pass except `test_class3.py::test_end_to_end_benchmark_judge_proposers_gate`, which fails the same way without these changes. Prechecks and loader checks clean. Builder `tools/build_frigid_fast_notebooks.py`.

## Mined-edits submission built: exp_128 (Colab) and exp_129 (Kaggle) — 2026-11-19

- `mined_pilot.py` (idea_199). exp_128 (Colab CPU High-RAM, ~10–20 min) reads only the exp_101 and exp_121 runs on disk: paired bootstrap mined_edit minus edit020 on report; the absent-cohort hits split into homologs of their seed (chain length, methyl/alkyl/OH/OMe for H, OH↔OMe) vs other swaps, with plans re-derived and a generic-scaffold check; and the Kaggle tail rule replayed on the judge lists with δ/λ chosen on calibration, leader protected and open. It refuses to continue if it cannot reproduce exp_121's +0.0328, then publishes `casmi26-mined-edits-v1` (library + both rules).
- exp_129 (Kaggle T4 x2, exp_113 v3 baseline inputs + `casmi26-edit-pilot-v1` + `casmi26-mined-edits-v1`): baseline, then judge encode/relatives (GPU), proposals on 4 spawned CPU workers with a deadline 30 min before `maximum_seconds`, judge scores, tail rule (leader open by default). Before writing submission.csv it prints changed lists, new leaders, inserted proposals, baseline ranks moved, and each phase's runtime against the 9 h; it raises with no file if under 5% of lists change or under 50% of molecules got proposals.
- Predicted LB 0.487 (range ~0.476–0.500): +0.033 on a half-absent benchmark → ~+0.022 at a one-third C3 share → discounted 50–75% for the stricter tail rule, the 0.481 lists not being the judge's, and benchmark answers likely being closer to the pool than real C3. To be revisited after exp_128's homolog split and tail replay.
- Run order: merge → casmi26-code republishes → exp_128 → wait for the Dataset → exp_129.

## exp_121 reviewed: mined edits are the best class 3 proposer so far — 2026-11-19

- exp_121 (`ckpts/exp_121/v1/20261118-2121`, CPU High-RAM 423 min): absent recall 0.236 vs edit020 0.100; report MRR@25 +0.0328 [0.0173, 0.0492] (edit020 +0.0230, FRIGID L3 +0.024); C3 0.074, C2 0.792 vs 0.7964; 1 rank-1 lost; 10.6 s/molecule. On these numbers it clears every Gate 1 criterion; exp_107 v2 confirms. 1M virtual structures written, so exp_123 can start (with `use_formula_v2` True).
- Gate 1 note: `union_deployable` sums the runtimes of all deployable proposers, so including FRIGID L3 (115 s) fails the union's runtime even if mined edits pass alone.
- Kaggle path if it passes: package the library (174,664 rows) and run the proposer on CPU beside the 0.481 baseline (~20 min on 4 cores), merged by the judge as in exp_113.

## exp_103 reviewed: FRIGID L3 ties edits on recall, best delta, too slow — 2026-11-19

- exp_103 (`ckpts/exp_103/v1/20261117-1600`, L4 then A100 after a resume at job 1,929): deployable L3 absent recall 0.100 (@1 0.061), report MRR@25 +0.024 [0.010, 0.042], 0 rank-1 lost, 115 s/molecule (Gate 1 limit 20). L2 (true formula, MIST fingerprint) 0.104; L1 (true fingerprint) 0.857. The fingerprint, not the generator, is the bottleneck; L1 may include FRIGID training exposure.
- Next: exp_104 (MIST adaptation, A100) now; exp_107 v2 after 104/121/123. New idea_197 (judge fingerprint into FRIGID) and idea_198 (FRIGID speed).

## Plan notebooks built: exp_124–127 — 2026-11-19

- J discussed the aggressive "0.9" plan (thread 2026-11-19) and asked for the notebooks it needs. Built, unexecuted, for the parts recommended in that discussion. None of the plan's rule waivers is assumed: pre-registered reads and the project bars are kept, no new competitor asset is used, nothing is downloaded or scraped.
  - exp_124 vendor catalogue coverage (`catalogue_coverage.py`, Colab CPU): pool coverage of `enveda-np-examples` and `enveda-180` outside the Enveda libraries, formula presence for absent structures, and overlap with any vendor files J places on Drive (`vendor_files`). Read: share of pool-absent `enveda-180` structures in the vendor union; CATALOGUE_LEAD at Wilson lower ≥ 0.10, NO_LEAD at upper < 0.10.
  - exp_125 board reads (`board_reads.py`, Kaggle 2×T4): one arm per submission. `cut1/cut3/cut10` keep the first k guesses of the reproduced 0.481 list and fill with sub-100 Da decoys (hidden hit@1, MRR@3, MRR@10). One-stage ablations (`no_fragment_check`, `no_doc_prior`, `no_mass_v8`, `no_pin_old_leader`, `no_neural_fusion`) set the supplied configuration cell's own switches through the new opt-in `sprint_baseline.run(config_overrides=...)` (no supplied source edited; unknown switches raise). Predicted LB per arm in CONFIG.
  - exp_126 union reranker (`union_reranker.py`, Colab CPU): seed-bagged LambdaRank over the exp_089 union, arms `clean` (own 076 scores, mass, timsTOF-corrected mass) and `public` (plus baseline rank, public neural, exp_098 legacy). Rounds and the leader rule (tau, reranker takes slot 1 only when it beats the baseline leader by tau z) chosen on calibration; report scored once; density slope by thinning windows, compared with exp_048 v2's −0.0493.
  - exp_127 FPNet recipe (`fpnet_recipe.py`, Kaggle CPU): inventories the attached `casmi26-fold-safe-fpnet` Dataset, copies text files only, lists weights by name and size and never opens them, flags NIST mentions. The retrain notebook is written from its output.
- Evidence surfaced while building: the supplied notebook's own history records 7 own-FPNet retrain swaps that all lost on the board (0.418–0.443 on a 0.456 base) despite +26.5% offline Tanimoto, and freer neural rank-1 weights scoring 0.359–0.448 on a 0.472 base. Both bear on the plan's parts 3 and 5.
- Not built: a reranker submission notebook (depends on which exp_126 arm wins), any scraping or universe-index notebook (needs J's scripted-download decision and the vendor licensing answer), the 120M decoder and GLACIER shard (deprioritised in the discussion). exp_104, exp_121 and exp_123 already exist.
- Tests: `tests/test_board_plan.py` (10) pass. Full suite 936 passed, 5 skipped; the 23 failures/errors all import `transformers`, which this container lacks. Prechecks and loader checks clean. Builder `tools/build_board_plan_notebooks.py`.

## exp_118 scored 0.481: the delta 2.0 margin never reaches rank 1 — 2026-11-19

- J reports public LB **0.481** for exp_118 v1, equal to the baseline it reproduces at the supplied precision. The run was clean: 247 min, 400 rows, 25 slots, 0 unparseable. Qwen really ran (cell 03): 400/400 molecules sampled, 28,087 samples, 4,751 formula-matched, 4,462 proposals, 384 molecules with proposals, 885 insertions across 289 changed lists, **changed_leaders 1**. Policy δ=2.0, λ=0.0, formula_floor −10.0, relative_band 150 Da, protect_leader False. Load 1,428 s, Qwen 5,211 s total, 9.45 s per generated molecule; the baseline reproduction took 153 of the 247 min.
- **How δ gates slot 1** (`qwen_pilot.insert_proposals`): `threshold` is the *reverse running maximum* of the baseline's judge scores, so the bar at position *i* is the largest judge score anywhere from *i* to the end of the 25-slot list. At *i*=0 that is the maximum over the whole list. With λ=0 a proposal therefore takes slot 1 only when `judge_score − δ > max(baseline judge scores)`. The baseline list is not ordered by judge score, so this bar is the best-judged candidate anywhere in the list, not the leader's own score — strictly harder than "beat the leader". Deeper slots are easy because the suffix maximum falls away, which is why 884 of 885 insertions landed in slots 2–25.
- **The δ that would admit anything is recoverable exactly, with no rerun.** Per molecule the slot-1 threshold is δ\* = `top_adjusted + 2.0 − baseline_best_score`; a proposal takes slot 1 iff δ < δ\*. Both columns are in `ckpts/exp_118/v1/20261118-2326/exp118_qwen_execution.parquet`, so `#{δ\* > δ}` gives the whole leader-change-versus-δ curve, and `exp118_qwen_proposals.parquet` (judge_score, adjusted, inserted per proposal) gives the matching tail-insertion curve. Caveat: `top_adjusted` is taken before proposals already present in the baseline are dropped, so δ\* is an upper bound where the best proposal duplicates a baseline candidate. The baseline candidates' individual judge scores were never saved (only `b.score.max()`), so a counterfactual "beat the leader only" rule cannot be evaluated from this archive.
- **δ was calibrated against the wrong list.** δ=2.0 comes from exp_105's calibration against the *judge's own* candidate list, not the public 0.481 list; the two have different judge-score distributions, so the margin was never on the right scale for this baseline. exp_117 already showed the consequence and it was missed: its `leader_free` and `leader_protected` arms returned **identical** numbers (+0.0023 [0, +0.0067], 2 better, 0 worse, 0 rank-1 lost), which can only happen if no proposal cleared the slot-1 bar on any of the 298 benchmark molecules. exp_118's 1/400 is the same rate, not a new failure.
- **Were any of the 885 insertions correct?** Not answerable on the scored cohort: the hidden test has no public answers, and nothing in the archive carries truth. What the score does bound: at 3-decimal display, |Δ| < 0.0005 means the net reciprocal-rank change over 400 molecules was under 0.2, so at most about one correct insertion at rank 5 or better, and nothing correct was pushed down by a measurable amount. Taken with that bound the single leader swap was neutral — a correct baseline leader demoted to slot 2 would cost 0.00125 on its own and would have shown as 0.480.
- Nearest measurable substitutes, in order of usefulness: (1) the labeled exp_099 benchmark via `qwen_pilot.replay` (Colab, ~18 min), which already answers it at δ=2.0 and would answer it for any δ sweep; (2) the visible-run archive, whose 400 molecules are exact `enveda-180` copies (exp_009) so their structures are recoverable offline — but that cohort is all library hits at MRR ≈ 0.996, so insertion correctness there says nothing about class 3, and those are not the insertions that scored.
- **Decision: do not spend another Kaggle slot on the margin policy.** The margin is not the binding constraint. exp_105 measured L3 absent-recall at 0.032, so the generator proposes the true structure at all for about 3% of molecules whose answer is missing; even perfect slot-1 placement caps this line near +0.016 and the labeled measurement is +0.0023 with a CI touching zero, for 1.9 h of an 8 h budget. Any further δ work belongs on the labeled benchmark first, and the open class-3 lever is recall (exp_121/123), not the gate.

## exp_122 reviewed: timsTOF offset lifts formula top-1 by 7 points — 2026-11-18

- exp_122 (`ckpts/exp_122/v1/20261118-2121`, code v31, CPU 28.2 min): arm `offset` chosen on calibration timsTOF. Report top-1 formula on timsTOF 0.568 vs 0.495 recorded (+0.073 [0.026, 0.120]), all molecules +0.047 [0.010, 0.084]; non-timsTOF unchanged. The isotope term hurt (timsTOF 0.453) and is dropped.
- Decision: exp_123 runs with `use_formula_v2` True (J sets it in cell 01). exp_104 keeps exp_099 hypotheses so it stays comparable with exp_103 (frigid_bridge has no override). Gate 1 and exp_120 still read exp_099 hypotheses for merge features and formula rank.
- exp_118 v2 built (renamed `_v2`, unexecuted): the same Qwen check on the 0.481 baseline, with formula hypotheses from exp_122's `offset` scorer on timsTOF-corrected masses (`qwen_pilot.infer(..., formula_folder)`, `formula_v2.load_scorer`). J uploads `casmi26-formula-v2` (the two exp_122 files) to Kaggle first. Predicted LB 0.481–0.487, point 0.483. The 0.481 pipeline itself does not use our formulas, and exp_085 showed its mass retrieval is not where it loses answers.

## Class 3 round 2 built: exp_120–123 and Gate 1 v2 — 2026-11-18

- J asked for the class-3 lever plus the aggressive generator plan. Built, unexecuted, all Colab:
  - exp_121 mined edits (idea_188, `mined_edits.py`, CPU High-RAM): learns substituent swaps from allowed pool structures (support = distinct contexts), applies them to the judge's top 20 relatives, two steps only from the 300 most frequent, and writes up to 1M virtual structures for exp_123.
  - exp_122 timsTOF formula (idea_193, `formula_v2.py`, CPU High-RAM): five arms (recorded, retrained, offset, isotope, offset+isotope) chosen on calibration timsTOF top-1, reported once on report. Proposers read the result only with `use_formula_v2` True.
  - exp_123 scaled Qwen (idea_196, `qwen_scaled.py`, **G4**): exp_105's model on all allowed pool structures plus the virtual ones, LoRA r64, batch 64, 30 h time budget with 30-min checkpoints (`resume_run` resumes), killed at 12 h if L1 recall on 100 calibration absent molecules is below 10%. Ladder at 256 samples.
  - exp_120 reach (idea_195, `class3_reach.py`, CPU): buckets every absent-cohort answer by where it is lost. Label-using diagnostic.
  - exp_107 v2 (renamed `_v2`): Gate 1 now also reads `mined_edits` and `qwen_scaled`, missing stages allowed.
- Run order: 121 and 122 in parallel (CPU) → 123 on G4 after 121 → 120 and 107 v2 after 123 (120 can also run earlier and be rerun).
- Tests: `tests/test_class3_round2.py` runs mining, the reach buckets, the formula arms and the stage-1 resume and kill check end to end on the tiny benchmark. `test_class3.py::test_end_to_end_benchmark_judge_proposers_gate` fails in this container before and after these changes (the derivative proposer returns nothing). Other failing tests are `transformers`-dependent; transformers is not installed here.

## Track A checks reviewed (exp_106, 108, 109, 110) — 2026-11-18

- exp_109 (`ckpts/exp_109/v1/20261118-0513`, CPU 2.1 min) SUPPORTED, narrowed: median precursor residual on timsTOF is +0.707 mDa positive (n=1,850) and +0.204 negative (n=717); enveda-180 +0.718 and enveda-np-examples +0.672 positive; all other libraries −0.03 to +0.17. The host-thread report is confirmed in size but is instrument-specific, and the test is 100% timsTOF. About +2 ppm at 348 Da, so the 10 ppm candidate window is barely affected, but formula hypotheses and fragment annotation should subtract it. Fragment medians are lower bounds (nearest-subformula assignment).
- exp_110 (`ckpts/exp_110/v1/20261118-0511`, CPU 2.6 min) SUPPORTED on timsTOF: satellites on 0.797 of strong positive peaks at 0.90× the 1.07%×nC expectation (negative 0.535 / 0.65); test spectra 0.735 label-free. pluskal_ms2, masaryk and Orbitrap are largely deisotoped (0.02–0.06).
- Both notebooks print only `MEASURED`; J printed `metrics.json` afterwards, as for 106 and 108 below.
- exp_106 (`ckpts/exp_106/v1/20261118-0510`, CPU 8.2 min): exp_019's data path is CLEAN on 20,000 labels (no stereo, no tokenizer gaps, formula mask never rejects a true prefix), so exp_019 failed in the model or decoding. 6.2% of label strings are not metric-canonical; raw `inchikey14` differs from the metric key for 1.6% (as exp_004 found). Audit closed.
- exp_108 (`ckpts/exp_108/v1/20261118-0511`, CPU 23.6 min) REJECTED as a lever: salt/charge cleanup moves 3,399 of 704,174 pool keys (0.48%, all COCONUT), matches 0 new train answers and moves 0 label keys (labels are charged but never salts). No cleanup step.
- Remaining run order: 118 and 116 (Kaggle); 103 → 104 → 107.
- New idea_193 (offset correction plus carbon-count term for timsTOF formula hypotheses) and idea_194 (strip satellites before spectral matching; parked).

## exp_117 and exp_119 reviewed — 2026-11-18

- exp_117 (`ckpts/exp_117/v1/20261118-0219`, code v30, 18.2 min) QWEN_PACKAGED: the replay reproduced exp_105's report +0.0057 exactly; the exp_118 tail rule keeps +0.0023 [0, 0.0067] on report with the leader open or protected (identical), 0 leaders lost. fp32 smoke on the packaged weights: 33 formula-matched unique from 402 samples (exp_105 45), 9.6 s/molecule on Colab GPU, overlap with exp_105's structures 1/33, so a fresh draw proposes mostly different structures. `casmi26-qwen-generator-v1` uploaded; J runs exp_118 once Kaggle finishes processing it. exp_118 is a canary check, predicted 0.481.
- exp_119 (`ckpts/exp_119/v1/20261118-0224`, code v30, CPU 8.5 min): detector SUPPORTED (report AUC 0.818 [0.770, 0.867]; relative_gap alone 0.804), promotion REJECTED (tau 0.9/edit020/slot 1: +0.0050 [−0.0034, +0.0168], 1 leader lost; always-promote −0.071; oracle +0.037). exp_101's plain judge merge (+0.023) already beats gated promotion, so the gate is not deployed and idea_189 is closed.
- Remaining run order: 118 (Kaggle) → submit; 103 → 104 → 107; 116 (Kaggle); CPU 106/108/109/110.

## Qwen check submission and the "nothing fits" detector built — 2026-11-17

- J asked whether exp_113 did the edits correctly, for a Qwen submission "just to check", and for idea_189. exp_113 v3 is mechanically correct on the visible run, but its per-molecule fallbacks are silent, so its 0.481 cannot show whether the edits ran on the hidden set. The leader is protected and tail inserts can earn at most 1/2 per molecule.
- Built exp_117 (Colab L4): replays exp_105's own merge, which must reproduce +0.0057, then the exp_101 tail rule with the leader protected and open. It smoke-tests the packaged weights in fp32 and publishes the private Dataset `casmi26-qwen-generator-v1` (Qwen3-0.6B snapshot with its Apache-2.0 LICENSE, stage-2 LoRA and prefix, peft/accelerate wheels).
- Built exp_118 (Kaggle 2×T4, offline): reproduces the baseline without the exp_101 edits, then runs judge, formula hypotheses, top-1 relative and exp_105 L3 sampling per molecule, and judge-scores the tail rule (δ=2, λ=0 from exp_105's calibration). `protect_leader=False` by default, so a proposal that beats the whole list takes slot one. Canary: the run raises if Qwen sampled for fewer than 50% of molecules, on both the visible and hidden runs, so a returned score proves Qwen ran. Predicted 0.481 control, best case about 0.485.
- Built exp_119 (Colab CPU), idea_189: a ridge logistic "nothing fits" detector (C3 vs C2 on exp_099) from label-free judge, formula, relative and proposer features. The penalty and the promotion rule (τ, source, slot 1/2) are chosen on out-of-fold calibration, and report is scored once with always-promote and oracle diagnostics. Judge baseline, not the 0.481 list.
- Shared code: new `casmi.qwen_pilot` and `casmi.nothing_fits`; `edit_pilot.unpack_pilot` takes an optional manifest name (defaults unchanged); `sprint_io.finish` takes an optional `prefix` for rules.md §1c names (default unchanged). Builder `tools/build_qwen_check_notebooks.py`.
- Run order: merge the PR → 117 on Colab L4 → wait for Kaggle to process the Dataset → 118 on Kaggle (exp_113 v3 attachment versions plus the new Dataset) → submit. 119 can run any time after the merge (CPU).
- exp_111 DROPPED (J, 2026-11-17): its NPAtlas download returned HTTP 403 on Colab (URL never verified, as the runbook warned), and the count could not change a decision, because the pool-addition axis was already closed on 2026-11-02. Remaining run order: 117 → 118 (Kaggle), 103 → 104 → 107, 116 (Kaggle), CPU 119/106/108/109/110.

## exp_091/092/093 reviewed; Qwen3-0.6B cleared and staged — 2026-11-17

- exp_093: J cleared the Qwen3-0.6B provenance gate on 2026-11-16 with four documented `provenance_evidence` entries (official card + Apache-2.0 LICENSE; the Qwen3 Technical Report names no NIST or spectral data; the host gradient-path test; J's greenlight with the residual undisclosed-corpus risk retained). Run `ckpts/exp_093/v1/20261117-0402` is `PRETRAINED_ASSETS_STAGED` (official snapshot + 60 offline Python 3.13 wheels). A one-run session patch bypassed two wheel-checker bugs: setuptools' vendored `.dist-info/METADATA`, and a `manylinux2010` wheel under a `manylinux2014` target. Both are fixed in `sprint_assets.missing_linux_dependencies` and `sprint_baseline.glibc_platforms` in the same PR as this entry, so 096's packaging needs no patch once it merges and `casmi26-code` republishes. §7 has the Qwen row.
- exp_092 REJECTED at this budget: report C2 MRR 0.087 / 0.114 (seeds 42/1337) vs 076 0.642–0.705 and baseline 0.757 on the same 64-candidate shortlist. exp_091 INCONCLUSIVE: 12 arm×seed runs at best calibration MRR 0.134–0.157 (random 0.084, 076 0.60–0.68, baseline 0.787). Causal/bidirectional, single/multi-spectrum and hard/random contrasts are all within seed spread. Both used 2,000 steps × 4 molecules, about 1/480 of 076's budget; 091 ran in about 1h40m on a Colab G4, not the estimated 8–36 h.
- Decision: do not scale 091/092 as built. Run 094 small tier first (seeds [42], 500 steps) and compare it with 091's scratch Qwen at step 500 (0.1454 / 0.1308). If 094 also lands near 0.15, stop the post079 training line; 095 is then expected to fall back to the baseline. New idea_190 records the shortlist-matched, 076-scale alternative.
- exp_098 ran clean (`ckpts/exp_098/v1/20261117-0525`, LEGACY_EVIDENCE_SCORED, ~18 min on G4). It prints no metrics by design; its features feed exp_090, which is now unblocked.
- exp_094 ran at Best tier (`ckpts/exp_094/v1/20261117-0526`, ~3 h on G4): best calibration MRR frozen 0.139/0.161, LoRA 0.148/0.189, vs 076 0.60–0.68 and baseline 0.787. LoRA beats frozen in both seeds, but every arm is near random. Per the decision above, the post079 training line is stopped. Run 090 and 095 on CPU to close it; if 095 falls back to the baseline, skip 096/097 (they would only rebuild the 0.481 submission). Cell 04 output is missing (a `runtime.unassign()` cell was added after it), but the completion pointer 095 reads was written.
- exp_095 (`ckpts/exp_095/v1/20261117-1539`, stages 091/092/094, 090 skipped) returned KEEP_BASELINE. The post079 line is closed: 096/097 are skipped because they would only rebuild the 0.481 submission. 103 failed inside FRIGID's venv on both a G4 and an L4. The cause was not the GPU: FRIGID's own pins do not import together (safe-mol 0.1.13 imports GPT-2 docstring constants that transformers 4.56.2 removed, and wandb 0.13.5 needs setuptools' pkg_resources). On Colab a third failure followed: the kernel's MPLBACKEND=module://matplotlib_inline.backend_inline is inherited by the venv, whose matplotlib rejects it. `frigid_bridge` now installs safe-mol 0.1.14 (docstring-only change) and setuptools<81 over the pins, runs FRIGID processes with MPLBACKEND=Agg, checks `import safe` at setup, and relays the subprocess output so FRIGID's own errors show in Colab. Every FRIGID import the driver makes was checked in a venv built from the pins; a full generation run was not (checkpoints unreachable from the agent container). Run 103/104 on an L4: torch 2.6.0 may still lack Blackwell kernels on a G4 (untested). 105 is unaffected.
- exp_105 (`ckpts/exp_105/v1/20261117-1534`, Best tier, ~2.5 h on G4) MEASURED. The deployable L3 recalls 3.2% of absent answers (L2 5.4%, L1 with true inputs 6.4%) vs exp_101's recorded ~10% (idea_188). Report MRR@25 0.4196→0.4253 (C3 0→0.012), CI lower bound 0, no damage, 2.3 s/molecule. Gains came only from close-relative molecules, and stage 2 overfit after 500 steps. Expected to fail Gate 1's recall condition. Generator round 2 is parked as idea_191.
- Outstanding run map (sent to J 2026-11-17): start now 094, 098, 103, 105 (GPU), 106/108–111 (CPU), 116 (Kaggle). Then 090 after 098, 104 after 103, 107 after 103/104/105, 095 after 090/091/094, 096 after 095 and this PR's merge, 097 after 096. PR #185 (an older exp_113 v3 fix) was superseded by merged #186 and is left out of this PR.

## exp116 leader-gate submission built for review — 2026-11-15

- J read the exp115 v1 review, decided to score the intervention anyway for an empirical read, and asked for a submission. Built notebooks/exp_116_leader-gate-submission.ipynb, src/casmi/leader_submission.py and src/casmi/leader_runner.py, plus an opt-in core43 hook in sprint_baseline. Pushed claude/project-thread-8s34t0 and opened a PR for J approval; not merged. Shared-code publication is required before the notebook can run.
- One Kaggle run produces both leaders: our child runner executes every frozen cell unchanged and copies the cell-43 (core43) predictions aside — the same cutoff exp114 scored at .376 — then the run continues into the exp113 v3 baseline-plus-edits submission that reported .481. The gate promotes the earlier leader into slot1 only where the exp115-frozen rule simulators_and_neural fires; surviving final candidates keep their relative order and every other list and tail is published unchanged. CONFIG switches to the always_early_leader control arm; no rule is selected, tuned or scored in this notebook.
- Decision evidence is the pipeline's own candidate-feature and public/v80 scorer exports from the same run; no exp088 archive, labels or cached predictions. Per-spectrum evidence is not produced on this path, so the family's spectral rules stay inactive, which is the family's own missing-evidence behaviour. Missing evidence, an unusable earlier list or an exhausted budget publish the baseline submission unchanged, so the gate can lose the intervention but never the submission. maximum_seconds stays a deadline, with gate_reserve_seconds held back for the gate.
- Recommended arm to J: the selected simulators_and_neural rule, not always_early_leader. On the hidden set the earlier ranking scored .376 against .481, so unconditional promotion is a large swing in the direction the hidden set says is wrong and would measure early leaders in general rather than the gate. The narrow rule bounds the downside, but because it fires on only a few percent of molecules the scored delta will sit below leaderboard resolution: this run is a mechanism check and a fire count, not a verdict on the gate.
- Validation: 12 new focused tests pass (frozen-family acceptance, saved-policy agreement, leader-only promotion with the final tail intact, 25-slot cap, excluded molecules, verify rejecting a disturbed tail or an unannounced change, the runner-swap hook, and the three fail-safe paths through run()). Notebook static checks 0 errors/0 warnings (4 duplicate-import notes), generated loader check clean, metric self-test passes. The remaining repository failures are torch-absent collection errors in this container, unrelated to the change. No Kaggle inference performed and nothing submitted.

## New output filenames must identify the experiment — 2026-11-15

- J requests a binding forward-only naming rule and a PR for approval. New experiment output filenames use expNNN_<description>.<extension>, e.g. exp088_baseline_audit_evidence.zip and exp089_candidate_scores.parquet. Applies to reports, metrics, logs, receipts, checkpoints, predictions, exports and project-controlled archive members even inside experiment-specific directories. Existing notebooks/artifacts, published interfaces and old readers are not renamed.
- rules.md §1c is authoritative; synchronized AGENTS.md, CLAUDE.md and notebook-authoring/precheck/submission skill guidance. Kaggle submission.csv and other names required by a consuming tool/format are documented technical exceptions. Shared repository ledgers retain canonical filenames; source/archived notebooks retain established exp_NNN names and run-directory layout stays unchanged. New generic report examples resolve to expNNN_results.md.
- Documentation-only policy change: no notebook, template, shared runtime helper, old output, Dataset or competition run changed. Reviewed diff and whitespace; no tests needed for the prose change. Pushed codex/experiment-output-names and opened [PR188](https://github.com/jcrawf3494/casmi26/pull/188) for J approval; not merged.

## exp115 selective leader test built for repo review — 2026-11-14

- Pushed codex/selective-leader-gate and opened [PR187](https://github.com/jcrawf3494/casmi26/pull/187). Await J merge and automatic casmi26-code publication before Colab execution; no integer version guessed.
- J asks how to test retaining earlier first guesses selectively and to push the work. Built notebooks/exp_115_selective-leader-gate.ipynb, config, leader_gate helper and docs/LEADER_GATE_RUNBOOK.md. ColabCPU, completed088v4 ZIP only; reads small named data files directly without unpacking1.6GB or reexecuting foreign code. Provisional5–30min; actual experiment not run. No training or baseline rerun.
- Compare full final leader, always promoting core43 leader into the same final tail, and a fixed small evidence-rule family. Absent earlier leaders explicitly add a candidate/drop tail; source membership tracked. Select only on128calibration with scaffold-disjoint128report;256train roles never select. Missing evidence defaults final, ties final; minimum5calibration interventions/zero correct leader losses. Report paired scaffold-bootstrapMRR/CI, leaders gained/lost, C1/C2/C3nulls and per-molecule disagreements; declared development gate delta>=.005,lower95CI>0,zero lost correct leaders.
- Inputs contain molecule-level library_max, not candidate-specific library proof. Rules combine context with main-top1/neural evidence; other gates use paired public/v80 margins, source votes, paired simulators or full multispectrum scores. Feature function receives no labels; frozen policy is saved before report effects. Existing088 is previously inspected/exposure-unknown C2development; even a positive verdict stays deployable=false and needs fresh confirmation. No LB forecast or new asset clearance.
- Focused validation5tests passed, including end-to-end synthetic cache and report-selection isolation; notebook static0errors/0warnings (3duplicateimport notes), generated loader check clean; actual088 experiment unexecuted. Original archive shape/roles/scaffold separation preflight inspected only. Updated114score/receipt records travel in this branch; existing113v3 work from main preserved.

## exp114 completion verified; selective leader decision remains open — 2026-11-14

- Supplied audit/receipt match400IDs, all400leaders/prefixes preserved,0duplicates removed;375lists already25,25short lists append257candidates to reach25. Receipt complete/stop43, PubChem missing0; fusion/later overlays false. Tail completion does not displace original answers. No correctness labels or candidate scores supplied; hidden score-run linkage remains unverified. Archived alongside exp114 review.
- J correctly notes0.376 beats earlier own0.244/0.248 systems. Blanket replacement of0.481 failed, while selective preservation remains an untested option. Need paired labeled earlier/final lists and evidence to learn when a change improves expectedMRR; score margins, library evidence and multispectrum agreement are hypotheses, not chosen thresholds. Aggregate scores do not prove complementary errors. Retain0.481 control; no new run or code change.

## exp114 scored0.376; retain full0.481 baseline — 2026-11-14

- J reports publicLB0.376 for exp114, -0.105 (~21.8%) versus reported073/0790.481. The pre-fusion replacement hypothesis fails this comparison. Earlier512-C2 exposed088 core43 diagnostic0.947064 did not transfer; do not infer all later stages hurt or convert diagnostic MRR into an LB forecast.
- Supplied exp114-hard-baseline-replay.ipynb matches all authored cell sources; ordered counts1–5, no errors, final READY_FOR_SCORING. Saved run400molecules,25slots each,prefixes preserved,8942.609645s (2h29m03s), InternetOFF,RDKit2026.03.3; codefc74ad95f95e359c04663bf1eb9b3ed02f35817a built2026-11-14T04:37Z. Exact code Dataset integer not printed. T4 accelerator/isGpuEnabled=false metadata conflict leaves hardware count unresolved. Hidden scoring runtime/receipt not supplied; no independent hidden-output verification.
- Preserve0.481 control. Inspect completion_audit/execution_receipt/raw/validated predictions and same-run assets before attributing loss to ranking versus coverage or scheduling another long run. Score cannot isolate fusion from forward rescoring/later overlays or estimateClass3. No new experiment, training, external asset or Kaggle action. Existing v9 eligibility/exposure assumptions retained.
- Archived supplied notebook unchanged with [review](executed_experiments/exp_114/results.md); updated ideas/scoreboard/experiment/result ledgers. Artifact directory announced /kaggle/working/ckpts/exp_114/v1/20261114-0516; outputs and exact submission version/receipt remain to be recovered.
## exp113 v2 hidden-rerun exception fixed; v3 built — 2026-11-14

- J submitted exp_113 v2 (Kaggle fork `fork-of-exp-113-offline-baseline-a89529`) and Kaggle returned **"Notebook Threw Exception"** on the scoring rerun. The visible run was completely clean: six cells, no traceback, verdict EDIT_PILOT_FULL_INFERENCE, 400 molecules all with 25 slots, submission.csv written, 169.1 min (baseline 157.4, edits 11.1). The only error text in the log is pip's routine dependency-conflict notice. So the failure is specific to the hidden rerun, not to any code path that ran visibly. The rerun log is not exposed to us, so the cause is inferred from what differs.
- **What differs:** the visible test is a format example whose molecules are copies of training spectra — the run logged `library-hit molecules 400`, `merge stats {'untouched': 400}`, `outsider fills 0`, `LOTUS Backfill 0`, `dedup_swaps 0`. Every candidate-exhaustion and fallback path of the supplied pipeline was unexercised, and three of OUR wrapper checks can only fail on real chemistry.
- **The leading cause is already measured in this project.** exp_088 v4's 512-molecule replay of the same supplied pipeline produced **two final lists with only 2 guesses** (JXTHNDFMNIQAHM, NUYUOVYMORENER) against 510 with 25 — recorded in PROJECT_STATE on 2026-11-13. v2's `sprint_baseline.run` raises `ValueError('Baseline output has incomplete lists')` on exactly that, and `casmi.submission.validate` additionally raises on an unparseable candidate or on two candidates that collide under the official tautomer key. On the hidden test either is enough to throw away the whole run.
- **v3 fix (`notebooks/exp_113_edit-pilot-submission_v3.ipynb`, `edit_pilot.REVISION == 2`).** Three failures that the visible example cannot produce no longer end a scored run; each is repaired or recorded per molecule and that molecule keeps its reproduced baseline list: (1) a supplied list shorter than 25 slots is recorded, never padded; (2) a baseline candidate RDKit cannot parse, or that shares an InChIKey14 with another under the competition's tautomer canonicalization, is dropped from that list so it wastes no slot and the insertion policy keeps its unique-baseline contract; (3) a per-molecule edit failure is caught, named in `edit_execution.parquet` (`status=EDIT_ERROR` with the exception text) and summarized in the manifest. `maximum_seconds` became a deadline handed to the edit loop instead of an exception raised after all the work finished — molecules still unprocessed when it passes keep their baseline list and the run completes with a submission.
- **What stays an absolute hard failure:** coverage of exactly the test molecule set, baseline leader protection, unique official keys within a list, the ≤25 cap, the package/interpreter/RDKit checks, and a baseline that did not complete full inference. Nothing is padded, invented or truncated to fit time.
- The full-visible forcing and its receipt proof now apply to the **visible run only**. Kaggle's scoring rerun already runs the supplied pipeline in full (its cell 5 decides `IS_RERUN` from the env marker and the test signature), so v3 leaves a real rerun's namespace and environment untouched rather than re-forcing them.
- Verdict is now `EDIT_PILOT_FULL_INFERENCE` only when every molecule was edit-processed; otherwise `EDIT_PILOT_PARTIAL_INFERENCE`, with counts in `edits.fallback_counts`, `edits.budget_stopped`, `edits.edit_errors` and the new `baseline_audit` / `submission_audit` blocks. **Read `submission_manifest.json` before recording any score:** a partial verdict means some molecules carry the baseline control, not the edit pilot, so the LB number is not a clean read of the pilot.
- Runtime is the remaining unquantified risk. 169 min on the visible 400 is not a hidden-test measurement: with no library hits the supplied pipeline does more work per molecule, and the hidden set size is not known to us. The deadline now protects completion rather than the run aborting at the end.
- Tests: 6 new cases cover short and tautomer-duplicate baseline lists, a per-molecule edit failure, an empty supplied row, the budget deadline, the final-file audit, and an unforced scoring rerun that keeps a short hidden list while the visible run still refuses one. Suite 884 passed, 9 skipped; 3 failures are pre-existing missing optional dependencies in this container (scipy, peft) and fail identically on main. Metric self-test OK. No Kaggle run, publication or submission performed from here.

## exp113 v2 `AssertionError: runner.py` fixed — 2026-11-14

- J's Kaggle run of exp_113 v2 stopped in supplied cell 14 (`materialise_sources`): our full-visible patch rewrote `MODULES['runner.py']`, and the supplied notebook verifies each helper module against its pinned copy before running it.
- Fix in `sprint_baseline.run`: leave the supplied modules untouched; after cell 5 records the real run mode, set `KAGGLE_IS_COMPETITION_RERUN=1` in the parent environment (restored afterwards). The supplied `run_stage` copies `os.environ` into each child, so the frozen pipeline takes its full path. Receipt and 25-slot checks unchanged. Also covers exp_114 (`post079_inference`).
- New test reproduces the old failure and passes with the fix. Rerun exp_113 v2 unchanged after the PR merges and `casmi26-code` republishes.
- Known separate issue: `tests/test_class3.py::test_end_to_end_benchmark_judge_proposers_gate` fails in this environment on main too (edit proposals empty on synthetic data); not touched here.

## exp114 pre-fusion submission built — 2026-11-13

- Published for J review as [PR183](https://github.com/jcrawf3494/casmi26/pull/183). Not merged; casmi26-code publication awaits merge. Download copy: notebooks_ready_20261113/exp_114_prefusion-submission.ipynb in the main workspace. Refresh code attachment after publication; no further testing run.

- J requests a scored notebook preserving the earlier ranking. Built notebooks/exp_114_prefusion-submission.ipynb, config, prefusion/prefusion_runner shared helpers, tests and docs/PREFUSION_SUBMISSION_RUNBOOK.md on codex/exp114-prefusion-submission. Executes original frozen prefix through43; retains Engine2 upstream candidate computation for simulator fidelity, then stops before45fusion and all later overlays. No073/079changes, newtraining or newexternal assets.
- Fresh current-input full visible/hidden inference, no087/088truth or prediction inputs. Compile/preflight and query schema checks precede expensive work. Own/foreign casmi namespace isolated; prior Engine2 explicit-empty contract reused. Save raw list, preserve valid leaders/metric-unique prefix, append nearest-mass pool candidates to25 (stable pool order for unavailable mass). Main/model/channel failures fail closed, publication requires matching current-input receipt; timeout kills child group, failed fresh runs remove intermediate submission.csv. Existing nonfresh outputs are preserved and run refused.
- Baseline attachments same as088 minus hard-benchmark. Refresh casmi26-code after merge/publication; old code lacks new helpers. Fresh2T4,internetOFF,Save&RunAll then submit successful version.4–6.5h around512molecules is an estimate;8hguard, realruntime unmeasured. Original eligibility/v9 assumption retained. Prior088.947064 is exposedC2diagnostic, not newCV or forecast; predictedLB.481 is control reference. No Kaggle run/publication/submission performed.
- Validation before J requested less testing:11finalnewtests,7Engine2contracts,109policy/loader tests passed,2skipped; static/loader0errors/0warnings (2duplicateimport notes), metricselftestOK. No fullGPUrun. Additional testing stopped at J's request; remaining work packaging/history only.


## Current pre-fusion submission history checked — 2026-11-13

- User asks whether the earlier correct leaders were ever submitted unchanged. Search covered8scoreboards,876notebook source copies acrossworkspace/worktrees/archives,23historical scoreboard revisions acrossall locally available refs, and experiment/results/source records. No recorded scored current core43-only submission found.073.481 runs fullsource;079.481 adds challenger fusion. Older002library-only.127/.149 and028ranker-first.215 are different systems;028still alternated candidates. This does not inspect liveKaggle or establish that an unrecorded submission never occurred.
- Recovered historical053LB.248 (sub-1104-2,Nov4) from46f6b55 and restored its scoreboard row with provenance; later built-only053notes were stale. No newscore/submission/code change. Current core43 is model-ranked main/PubChem output, not an arbitrary first database entry. A controlled scored comparison preserving that list remains unrecorded. See scored_notebooks.md.


## exp088 v4 evidence: ranking regression localized — 2026-11-13

- New baseline_audit_evidence (1).zip matches run20261113-1633/code89c0cefd1d39;complete=true,512molecules/4996spectra,reference exclusion4996rows/512keys. All512C2 proxies;C1/C3 n0/null. Final MRR.7477838161,307top1,503recall25;196answers ranks2–25,9missing. Report128 MRR.7571090368,81top1,126recall; calibration128MRR.7870768229. Saved trace agrees with JSON. No newLB.
- Recorded core43→45 (Engine2 fusion plus forward rescoring) MRR.9470641121→.7509338155,470→291top1;185correct leaders lost/6gained,202RR worse/9better. Does not isolate fusion from rescoring. Automatic rank2 overlay delta-.012188; combined later documentation/mass/tail block-.015621; final mass-lead adjustment+.005859 overall/report0. Prioritize controlled component ablation using saved evidence and inherited-reference exposure audit; do not deploy a report-selected winner or forecast0.947LB.
- All9misses have observed structure-source witnesses, not proof of query-mass retrieval;2were in earlier baseline lists then lost. No missing-universe/class3 inference. Engine2 explicit empties:2unknown neutral masses and1empty window. Two final lists only2guesses (JXTHNDFMNIQAHM,NUYUOVYMORENER);510have25. Fix project full25 completion before production; completed audit does not certify full25.
- Evidence review now supplies requested interpretation; no more input files or088rerun needed. Existing ZIP can feed089; generation track remains a separate benchmark. Selected archive data inspected without executing bundled code;2.16GBsource_windows not scanned. Code/weights/submission unchanged, original asset eligibility/exposure assumptions retained. Details: executed_experiments/exp_088/results.md.


## exp088 v4 completed; result artifact review pending — 2026-11-13

- Supplied v4-exp-088-hard-baseline-replay.ipynb completes all five ordered code cells and LOG & PERSIST, AUDIT_COMPLETE, no exceptions. Run20261113-1633,code89c0cefd1d39,RDKit2026.03.3; offline Kaggle.27,018.662873s (7h30m19s), within7–9h plan. Preserved executed v4 and concise results in executed_experiments/exp_088. Prior failure notes below remain history, not current run status.
- Full512molecules/4,996spectra; Engine2 returns512 responses per model (explicit empties possible), PubChem512; public/v80 per-spectrum widgets each512/512. Library-hit flags173/512 vs prior081128/128; not correct-identification counts. Rank2 overlay339insertions; PARALLAX180rows/6leaders; documentation prior508lists; final mass lead10moves. Stage changes are not measured gains and are not additive.
- New /kaggle/working/baseline_audit_evidence.zip announced after successful finalization. Exact final MRR/top1/recall25 and C1/C2/C3 are saved, not printed. Request that new ZIP, or evidence.json from ckpts/exp_088/v4/20261113-1633 first. Existing Downloads ZIP independently identified as old081128-molecule evidence; do not reuse it as088. No rerun indicated; no hidden-score/C3-generation claim. Imported model/library exposure and original asset assumption remain.

## exp113 v1 full-visible run failed; v2 repair — 2026-11-13

- J's executed exp113 v1 reached baseline inference with code commit `89c0cefd`; it ran ~20 minutes and wrote400 output rows, but only12 rows had25 candidates. The strict baseline validation correctly stopped before edit scoring. The supplied failed notebook is preserved at `executed_experiments/exp_113/exp_113_v1_failed__20261113.ipynb`. No submission-ready CSV, pilot result, or leaderboard result was produced.
- Root cause: v1 forced the outer notebook wrapper into full mode, but its separate child process re-evaluated the frozen baseline's Kaggle run-mode guard and still used the 12-molecule fast path. The output's `OK: 400 molecules, 12 with all25 slots filled` was a smoke result, not full inference.
- V2 source fix propagates the explicit full-visible request to the child runner, requires an execution receipt showing every test molecule was processed, and reports row counts plus example IDs if any list is incomplete. It does not pad lists. [PR182](https://github.com/jcrawf3494/casmi26/pull/182) is open on `codex/exp113-full-visible-replay`; merge triggers updated `casmi26-code` publication. The paired exp112 package remains valid; after code publication, run v2 with the same pinned baseline datasets and processed exp112 Dataset.
- V2 notebook: `notebooks/exp_113_edit-pilot-submission_v2.ipynb`; it is built but unexecuted. Runtime and real 400-molecule inference remain unverified. User-reported baseline0.481 is not independently reproduced or improved by this failed run.

## exp112 edit-pilot package completed — 2026-11-13

- J's Colab run completed in33.4min with published code v22 (`89c0cefd`). It exactly reproduced exp101 on the saved595-molecule cohort and evaluated the production insertion policy on298 report molecules: MRR25 delta+.012672, paired95% CI[.004650,.021814],10 improved/2 worsened, zero of110 baseline rank1 answers lost. This clears the declared pilot evidence gate on previously inspected development identities; it is not fresh confirmation or measured public-baseline CV.
- Private `casmi26-edit-pilot-v1` publication was requested successfully. At notebook completion the integer processed version was null; exp113 requires the completed integer version. The package contains four evaluated076 models, original074 pool,099 formula scorer and Python3.13 offline wheels. No retraining, competition submission or leaderboard result.

## exp088 v3 late coverage failure; v4 repair — 2026-11-13

- Supplied512-molecule/4,996-spectrum v3 notebook and full logs fail at inner48 after~23,309.7s (6h28m30s): Engine2 returned509 lists, completeness assertion expects512. Main512-row output and ICE/GL/N1 stages completed; no final benchmark MRR, complete088 ZIP or LB. This is a distinct failure after earlier schema/memory repairs. Executed notebook/log preserved in executed_experiments/exp_088; intermediate files not supplied, so no resume is established.
- Source omits output keys for empty Engine2 candidate slates. V4 now records explicit empties only after verifying every input was attempted and no nonempty slate lost scores; validates score dimensions/finiteness and subprocess completion immediately after Engine2. Original cell48/50 assertions retained; original nonempty rankings, all512 queries, fusion rules and eligibility unchanged. Separate empty reasons recorded (unknown neutral mass or empty mass window); logs alone do not identify the three omitted molecules.
- [PR181](https://github.com/jcrawf3494/casmi26/pull/181) merged as `89c0cefd1d399d2645de8a53564fc47c5a0c3f53`; the automatic code publication Action succeeded, producing code Dataset v22. Corrected v4 notebook is available locally in notebooks_ready_20261113; fresh Kaggle run pending.
- Carried earlier post079 label-schema and bounded source-window streaming fixes forward to latestmain4e8d631. New v4 loader requires baseline_engine2 and baseline_audit revision2, so update published code before running. Frozen-source adaptation is compiled before expensive work; any later failure saves exp088_failed_evidence.zip clearly marked incomplete, not usable as089 evidence or a restart checkpoint.
- Validation:25 final focused tests pass (real Engine2 child wrapper success/empty/incomplete/NaN cases, native streaming child import, legacy-label workflow, generated loaders). Initial combined suite148passed/2skipped; six notebook-version/Windows fixture failures were repaired and pass in the focused rerun. Streaming512-query million-row memory, output parity, failure safety and baseline/post079 regressions passed in that combined run. Notebook precheck and loader check0errors/0warnings; official metric self-test passes. No real Kaggle rerun. Full runtime remains~7–9h provisional, not the original short forecast. No087 regeneration needed. Code/notebook in isolated branch codex/exp088-coverage-repair; existing source and user downloads preserved.


## exp101-only pilot built: exp112/113 — 2026-11-13

- J requested submission notebooks after reviewing completed101/102/107. Supplied native101: 5,347 unique proposals, absent recall10%, report delta+.022997 CI[.009508,.038917],13 improved/2 worse,n298,0 of110 correct leaders lost. Native102:13,294 unique,3.214% absent recall,delta+.006544 CI[.000671,.015604],4 improved/0 worse.107 combineddelta+.022829,FAIL_recall; no measured combination advantage. Recall summaries pool calibration/report; report-only gate did not clear +.02 over edits. Sources are J's supplied outputs, not independently read Drive tables. No LB inference.
- Built notebooks112 (Colab replay/export/private Dataset publication) and113 (Kaggle offline baseline+edits), configs, edit_pilot helper and runbook docs/EDIT_SUBMISSION_RUNBOOK.md. No new training, external assets or Kaggle competition submission. Four evaluated076 development models and099 formula scorer are retained; no078 refit substitution or102 derivatives.
- Production insert rule is NEW: protect baseline leader and surviving original order; add edits only above a tail whose judge scores are all lower than adjusted edit evidence (margin1/formula weight1). Native101 full reranking is not production CV.112 exactly replays native saved evidence and checks all benchmark embeddings; new-policy development CI must have positive lower bound and zero rank1loss before publication. Fresh confirmation remains unperformed by J's choice of a pilot.
-113v1 was run by J, but only baseline inference was reached; the v2 repair and correct run order are recorded above. It is designed to force full visible/hidden inference, validate full25 official-key lists, save baseline/control and per-molecule model/fallback/change records, and remove submission.csv if inference fails. Runtime and actual T4 memory remain unmeasured; baseline3–7h+edits10–60min provisional, hard8h guard. Prediction0.481 is a planning reference. Existing scoped baseline/v9 working assumption extends to this expressly requested continuation; original review gates unchanged. No FRIGID/MIST/pretrained Qwen use.
- [PR180](https://github.com/jcrawf3494/casmi26/pull/180) merged before the exp112 execution; its code is included in code Dataset v22. Exp112 has now packaged the pilot as recorded above. Exp113 v1 failed; see the v2 repair entry above.
-Validation: both original notebooks had prechecks/generated loaders with zero errors/warnings; official metric self-test passed. New pilot tests covered synthetic scoring, native replay then production math, ZIP layouts, empty edits, ties, metric deduplication, full25 coverage and failure cleanup. Regression run:123 passed,2 skipped with one existing path-seeded Class3 fixture deselected; that unchanged fixture independently fails on this Windows sandbox path because it produces zero edits. Final new-path/no-hashing run:103 passed,2 skipped; dtype-warning fix then replay regression passed. Exp112 has since completed and its package publication was requested; exp113v1 exposed a nested-runner mode defect. V2 is built on merged PR181 source; new code PR publication is required before rerunning.


## Class 3 generator plan built: exp_099–111 — 2026-11-12

- J asked to "Build all those notebooks" for the final plan that assumes Qwen, LoRA and FRIGID are cleared. Built 13 Colab notebooks, configs, ten new `src/casmi` modules, tests and [the runbook](docs/CLASS3_GENERATOR_RUNBOOK.md). Nothing executed on competition data; no weights downloaded; no submission. Code needs the PR merged and casmi26-code published before the notebooks run.
- Benchmark (099) draws held-out molecules only from 074 calibration/report roles, so the 076 development models are identity-disjoint. Absent cohort = structure removed from pool, relatives, seeds and generator training by metric key (tautomers and stereoisomers included); present cohort = class-2-like damage control. Proposers see opaque ids and no labels. Groups: close relative vs none, FRIGID-excluded vs unknown, ionization. Formula hypotheses from the exp_018 v3 scorer retrained on train-role molecules only.
- Shared judge (100) = mean logit of the four 076 models; adaptation molecules give real out-of-sample predicted fingerprints for decoder adaptation. Proposers: 101 exp_020 v2 edits on shared seeds (the bar), 102 derivative reactions, 103 FRIGID unchanged with our hypotheses (L1/L2/L3 ladder), 104 MIST encoder adaptation, 105 Qwen3-0.6B LoRA ladder. 107 Gate 1: absent recall beats edits by 0.02, report paired CI lower bound >= 0, rank-1 loss <= 1%, <= 20 s/molecule. A failed gate stops that implementation, not class 3.
- Track A: 106 exp_019 data-path audit, 108 pool key hygiene, 109 m/z offset, 110 isotope satellites, 111 NPAtlas off-database count.
- Assets: FRIGID, MIST encoders and NPAtlas added to §7 and `REGISTERED_ASSETS`, used under J's 2026-11-12 working assumption; NIST provenance and host rulings remain OPEN. Host question drafts (Qwen3-0.6B; FRIGID 10-21 release) are in the runbook for J to post. The conservative final excludes FRIGID and Qwen.
- Deferred on purpose: the Kaggle integration notebook (Nov 26–Dec 5). It depends on which proposer passes Gate 1 and on measured offline packaging of FRIGID's Python 3.10 stack.
- For J: 099 and 103/104 download third-party files from github.com (exclusion CSV, source archive; no clone or auth). If that conflicts with the "notebooks do not clone or pull from GitHub" rule, put both on Drive and point CONFIG at them.

## Post079 experiment suite built — 2026-11-11

- Published for J review as [PR178](https://github.com/jcrawf3494/casmi26/pull/178), branch codex/post079-experiment-suite. Not merged; code Dataset publication waits for merge.

- J requested all notebooks implementing the strategy review. Built exp087–098 (12 notebooks), matching configs, reusable post079 modules and [runbook](docs/POST079_EXPERIMENT_RUNBOOK.md). No competition-data training, pretrained-weight download or Kaggle submission executed locally. Existing0.481 control and all old notebooks/checkpoints remain unchanged. New notebook execution requires this code PR to merge and casmi26-code to publish.
- Run087→088→089. Then091/092/098 in separate GPU runtimes;090 consumes098.093 metadata review is independent;094 additionally needs ready093.095→096→097 finish selection/refit/publication/full offline inference. All-stage default selection refuses missing runs; an explicitly smaller comparison can list only its completed stages.
- Benchmark freezes scaffold groups before predictions, offers exact instrument holdout, exports original full spectra and excludes benchmark identities from COMP/train spectral references. Default512 replay molecules bound runtime, with256 baseline-mining train and128cal/128report; own neural training samples the entire scaffold-training074 cache, mixed with baseline-mined examples. Public weights/bundled-library exposure remains unknown. C1/C3 proxy groups may be empty. Training budget2000updates/arm/seed is initial; actual distinct identities and calibration history recorded. No convergence or hidden-score claim. Frozen and LoRA Qwen arms preserve common prefix/head initialization by isolating adapter RNG.
- Candidate union is baseline final25 plus the full observed-mass window, using official metric identities and no injected answer. Existing four076 models score every union candidate; new candidate-aware models use a baseline-preserving64 shortlist. All accepted spectra contribute at evaluation. Six attention/aggregation/negative controls, two-seed compact cross encoder, frozen-pretrained versus LoRA Qwen arms and earlier046/050 evidence are implemented. Exposed tabular evidence remains diagnostic and cannot silently win production selection.
- Selection uses calibration only, then positive paired-report confirmation (+.005 default and lower95%CI>0), otherwise baseline. Production refit makes all074 identities eligible at the frozen duration; observed training coverage is recorded. Offline097 runs full visible and hidden inference on2T4, records every model's completion, fusion participation and leader/tail/list changes. No submission downloads; no new own-artifact hashing.
- External asset register: official Qwen/Qwen3-0.6B card/LICENSE checked at https://huggingface.co/Qwen/Qwen3-0.6B (Apache2.0, derivatives permitted). General-purpose pretraining corpus undisclosed; no-NIST gradient evidence remains UNRESOLVED. Registered as metadata-review-only qwen3_06b.093 defaults to metadata review and MODEL_PROVENANCE_PENDING, does not download weights;094 refuses until explicit evidence supports clearance. This is not a claim of host approval. Prior baseline v9 working assumption is preserved for the requested continuation.
- Validation: notebook static and loader checks, numeric/Qwen/LoRA tiny-model forward/backward, all-cache training and interrupted-validation resume, original-spectrum/reference-exclusion, publication layouts and full inference/fusion fixture. Final validation:147 targeted/regression tests passed,2skipped; all12 notebooks have zero precheck errors/warnings; official metric self-test and git diff whitespace check pass. Tiny fixtures emitted2 pandas/NumPy cast warnings; no test failure. Real A100/T4 memory, timings, full upstream baseline parity and actual pretrained snapshot remain unmeasured.


## Strategy review after079 tie — 2026-11-11

- Fetched GitHub main26ac438 (PR177 merged). Actual076/078 Qwen is random-init Qwen3Model,4layers,width192,~3.67m parameters; no pretrained weights/tokenizer. Peak encoding uses96 strongest peaks, numerical masses/losses plus metadata; candidates use2048-bit Morgan fingerprints through anMLP;192D cosine matching. Training uses one spectrum peridentity perbatch,16 sampled negatives from128 same-formula/near-mass candidates plus fingerprintBCE. Inference averages all accepted spectral embeddings. Fixed704174 pool/10ppm retrieval and two-stage rank fusion limit its role; no candidate-conditioned attention or generation.
- Source-level finding: sprint_models docstring says bidirectional, but Qwen branch supplies a normal2D padding mask to pinned Transformers4.57.3 Qwen3Model, whose forward constructs create_causal_mask. Compact branch is bidirectional. This is a real comparison-design distinction, not proof of score loss; test causal versus bidirectional spectrum attention under matched budgets before claiming architecture advantage. No existing trained weights should be changed at inference only.
- Proposed order: instrument full-cohort model completion/fusion/rank changes; establish molecule/scaffold/instrument-separated hard slates with upstream exposure labels; score the union of baseline candidates and our retrieved candidates using existing models; mine baseline/current-model same-formula hard negatives; test molecule-level multispectrum training and candidate-conditioned reranking. A compact evidence ranker is the fast control; pretrainedQwen3-0.6B candidate-conditioned LoRA is a bounded experimental arm, not an adopted asset or guaranteed improvement. Official modelcard Apache2.0 checked, full competition provenance review still needed before use. No newweights downloaded.
- Keep0.481 baseline and current weights. New-model success means positive paired held-out change versus the integrated baseline with coverage and runtime accounted for, not beating only the compact model or the exposed128-query diagnostic. Imported baseline exposure may remain unknown; mark those comparisons diagnostic, not clean. Avoid scaling synthetic generation:070's real-extra pilot was more promising than its synthetic/both arms; revisit only with controlled validation. Missing-pool structures require separate candidate expansion/generation, never ordinary reranking. These are proposals, not implemented changes.

## Current decision and verification gap — 2026-11-11

- Reported public best remains0.481: reproduced073 control and079 challenger blend tie at the supplied precision. Both Qwen models demonstrably execute in079's visible two-molecule smoke; execution on the scored hidden cohort and influence on submitted rankings are not independently verified by the supplied files. Model execution, inclusion in fusion and changed final ranks are separate checks. Do not characterize this as proven Qwen failure or proven hidden-run inactivity.
- Before another integration submission, add fail-closed completion checks for every selected model on the full query cohort, explicit fusion participation records, and baseline-versus-final leader/rank2–25 change counts. Record missing candidate windows separately from failed model execution. These are proposed follow-up work, not implemented by this records-only PR. Hidden-run logs may remain inaccessible; successful enforced checks would provide stronger evidence than visible smoke alone.
- Diagnostics082–086 are complete (083v2 supersedes its failedv1). They provide no demonstrated production improvement on the small, exposed library-hit cohort.085's selected5ppm setting confirms62/64 report answers, with one additional unresolved, versus63/64 at10ppm. Keep production unchanged; prioritize harder independently held-out evaluation rather than blind extra training or report-driven weight/window tuning.
- This PR consolidates pending run reviews, experiment/idea ledgers and score attribution. It changes no inference code, model weights, notebooks or competition submissions.

## exp_079 supplied archive/logs remain visible setup — 2026-11-11

- Inspected results.zip (49entries), download (13).txt and exp-079-winning-offline-inference.log without executing bundled code. All refer to run20261111-0056, SETUP_ONLY,hidden_rerunFalse. Root submission.csv has400rows and one unique SMILES list, exactly equals setup_placeholder_preview.csv. Four runtime records each cover2molecules/231candidate rows; identity repairs0. No baseline_current_hidden.csv or submission_manifest.json exists in archive. Logs reach setup/HTML-export completion around171s; not hours-long scoring logs.
- User supplies notebook link jcrawf1077/exp-079-winning-offline-inference?scriptVersionId=368243857. Record as supplied version association; web tool could not access page, so competition submission linkage/receipt not independently confirmed. ReportedLB.481 retained. Do not infer that the placeholder was scored, hidden ensemble was skipped, or predictions were unchanged. No hidden rerun execution failure established.
- Same notebook Output download cannot resolve scored-run model/fusion effects from these artifacts. Remaining useful verification is competition submission entry linking score to this version, plus scoring-run logs if Kaggle exposes them. Avoid repeated requests for the already inspected visible outputs or blind weight/training changes. A controlled full visible integration replay can measure baseline/challenger influence on visible data, but cannot recover hidden outputs or estimate generalization on the memorized visible cohort.

## exp_079 v2 user-reported LB0.481 — 2026-11-11

- J reports exp079 scored0.481, equal to reproduced073 at supplied precision; predicted0.481. No demonstrated leaderboard lift; equality does not establish identical predictions, exact unrounded scores, or no hidden-run model effect. Keep073 control. Exact kernel/version, receipt and hidden-rerun diagnostics remain unavailable.
- Supplied exp-079-winning-offline-inference.ipynb is the visible Save Version execution: five ordered cells, final SETUP_ONLY/hidden_rerun=False; metadata duration158.14s, not hours-long hidden runtime. Code7575d1bb93a1(v17),RDKit2026.03.3,internetOFF. Both cuda:0/1 TeslaT4 devices print14.6GiB. Package preflight confirms704174 pool rows and compact1337/42+Qwen1337/42,internal weights.25. All4 models finish the2-molecule/231-candidate-row smoke with valid25-slot output; compact~4.5s/model,Qwen~27.9s/model. No fatal notebook errors; optional-package resolver warnings do not stop execution. Runtime CUDA evidence takes precedence over contradictory metadata isGpuEnabledFalse.
- Configuration is fixed.75 baseline/.25 challenger. Visible smoke proves model loading and scoring only; it does not verify full hidden scoring or final baseline/challenger differences. No inference failure is established. Next obtain actual submission detail/hidden-run logs if available, then compare same-run baseline/final leader and rank2–25 changes, candidate overlap and fallback counts. Do not increase training or tune blend from the unchanged rounded score alone. Existing asset/v9 working assumption unchanged; no new external assets.

## exp_085 report summary reviewed — 2026-11-11

- Supplied mass_summary.parquet contains120 unique role/policy/ppm/offset rows,64 molecules per row; bound ordering valid. Frozen calibration choice median5ppm/0offset gives report recall_lower.96875 (62/64),upper.984375 (63/64),mean7583.453125 source rows. Calibration64/64 does not transfer unchanged. One further answer is unresolved under the captured-identity bounds, not a confirmed additional miss.
- Report median zero-offset10/15/30ppm each confirm63/64; mean11279.9375/15304.359375/27486.875 source rows. 5ppm reduces rows32.77% versus10ppm;30ppm costs2.44x10ppm with no observed recall gain. No reranking or measured runtime gain; source rows are not unique structures. No rule reaches64/64 on report in this captured-source experiment; does not prove absence from the full baseline/database.
- Observed-adduct union yields the same zero-offset answer bounds as median but more rows. Alternative-adduct policy at5ppm confirms61/64 (upper62),mean29974.375;10–30ppm confirms62/64 with higher cost. This policy recomputes centers from its configured hypotheses rather than necessarily preserving every observed center; do not infer that adding candidates to a true union loses answers. Negative offsets at5ppm confirm63/64, but selecting an offset on report would invalidate held-out selection. Inspect per-molecule mass/identity and adduct cases before any new preregistered comparison.
- Decision: no production window/adduct change based on this small exposed cohort; no085 rerun needed. Next inspect mass_per_molecule.parquet if investigating individual failures, and use harder held-out evaluation plus079 actual score. This supersedes missing-report notes above/below.

## exp_086 confidence diagnostic complete — 2026-11-10

- Supplied exp_086_confidence_disagreement.ipynb executes five ordered code cells, no errors; final DIAGNOSTIC_RULE_SELECTED. Codev18/ff8e2be90d3b,RDKit2026.03.3,ColabCPU;run ckpts/exp_086/v1/20261111-0454. Six library/margin rules all have calibration delta0; selected keep_baseline. Report n64,delta0,CI[0,0],0 improved/0 worsened. All128 descriptiveMRR.99609375,top1 127/128,recall25 1;C1/C2/C3 n0/null;deployable=False.
- This compares the existing public/v80 baseline scorers, not the new Qwen/compact ensemble. No rule improves calibration; zero score delta does not by itself establish whether gates fired or non-answer candidates moved. Confidence_features.parquet/reliability.parquet are needed for gate activation and detailed reliability analysis. No086 rerun or production rule change justified. Existing exposed all-library-hit cohort has almost no answer-ranking headroom; next experiments need harder independently held-out identities/spectra and explicit baseline-model exposure controls. Await079 actual score;085 mass_summary remains pending. Existing asset/v9 working assumption unchanged; no new LB.

## exp_083 v2 and exp_085 reviewed — 2026-11-10

- Both supplied notebooks execute five ordered code cells and complete, codev18/ff8e2be90d3b,RDKit2026.03.3,ColabCPU. 083v2 run20261111-0412 ends DIAGNOSTIC_COMPARISON; originalJSON restored physical processing. Control processes128 rows in7.47s,25 changed lists/36 adjacent swaps,0 leader changes,no budget expiry. Control final equality gate and physical-stage guards pass; all7 removal arms complete. Every arm MRR.99609375,top1 127/128,recall25 1,paired deltas0 in64-query calibration/report. This supersedes v1 INVALID-SETUP for v2 only. No gain/harm to answer ranks established on exposed all-library-hit cohort; not a reason to remove components in production. No further083 rerun needed.
- 085v1 run20261111-0414 ends RETRIEVAL_DIAGNOSTIC. Calibration-selected median neutral mass,5ppm,0offset: recall bounds1/1,n64,mean9353.90625 source rows (not distinct identities). Grid uses5/10/15/30ppm,offsets-3/-1.5/0/1.5/3 and three policies. No reranked MRR or held-out summary is printed. Need mass_summary.parquet from that run to evaluate report split and compare alternatives; no production narrowing justified yet. No085 rerun needed. Both reuse existing public assets/v9 working assumption; no new LB. Next086 and079 result; harder independent cohorts needed for generalization.

## exp_083 v2 repair and original input recovery — 2026-11-10

- Downloaded original e004_candidate_inputs.json from user-supplied Kaggle version368076878 Output link; signed URL is not retained in repo. Saved locally in ignored .smoke_cache/exp083_recovery/. Validated128 molecule IDs against supplied081 ZIP and all4613 engine2/3175 PubChem captured candidate ranks. The original ZIP itself lacks this file; no081 rerun needed now it is recovered.
- Built083 v2: stage original input into every arm, validate cohort, reject physical error/budget/coverage fallbacks including per-molecule failures, and refuse old cached success. Newv2 output folder preserves failedv1. Original ranking/physical code unchanged. ColabCPUHighRAM; updated casmi26-code with baseline_replay.REVISION2 required. Upload recoveredJSON to MyDrive/casmi26/workflow/e004_candidate_inputs.json; keep existing081 ZIP. Then Run All.
- Validation:18 diagnostic tests passed including real upstream replay, missing-input early failure, caught-error rejection and stale-cache rejection;73 policy tests passed,2 skipped. Notebook precheck zero errors/warnings; generated module index refreshed. Full real-data083 replay not run locally. No079 changes or submission needed.

## exp_084 complete — 2026-11-10

- Five ordered cells, no errors; DIAGNOSTIC_COMPARISON. Codev17/RDKit2026.03.3,ColabCPU; run20261111-0351. All_equal,quality_weighted,adduct_balanced,single_best_quality and full-baseline context yield MRR.99609375,top1 127/128,recall25 1; paired calibration/report deltas0,CI[0,0]. C1/C2/C3 n0/null.
- Valid diagnostic with no demonstrated gain in this fixed-candidate, leader-protected tail experiment; it cannot measure aggregation gains at rank1. The exposed all-library-hit cohort further limits conclusions. No need to rerun084; no production aggregation change justified. Uses separate analysis code, unaffected by083 staging bug.

## exp_083 component replay review: INVALID-SETUP — 2026-11-10

- Supplied exp_083_baseline_component_ablations.ipynb runs five ordered code cells and ends DIAGNOSTIC_COMPARISON, but workflow logs contain seven caught FileNotFoundError tracebacks. Control and six nonphysical-removal arms cannot read e004_candidate_inputs.json from their replay folders; physical_overlay_failed/control_restored fallback continues. remove_physical intentionally disables that stage. Zero notebook error outputs does not mean successful stage execution.
- All eight arms report identical answer metrics:128 molecules,MRR.99609375,top1 127/128,recall25 1; calibration/report64 each have delta0,CI[0,0],no improved/worsened answers. Secondary candidate rankings do change. Control final-list equality passed, but does not certify physical-stage execution. INVALID-SETUP for the intended complete component comparison, especially remove_physical; no production component should be removed from this evidence. Exposed all-library-hit cohort/C1–C3 unassigned further limits conclusions.
- Source inspection: baseline_replay.replay copies only three required raw files and optional outsider features, omitting e004_candidate_inputs.json although the081 exporter includes it. Original outer stage catches the failure, and replay does not reject that diagnostic before caching complete=True. Repair must stage dependencies, fail on unexpected fallback and invalidate old replay caches; then rerun083 only using preserved081 evidence. No source repair or rerun performed in this review. No evidence this replay-specific staging defect affects079's normal baseline execution.
- ColabCPU,RDKit2026.03.3,codev17/7575d1bb93a1; run ckpts/exp_083/v1/20261111-0321. Existing external asset/v9 working assumption unchanged; no new LB. 084 uses a separate frozen-candidate aggregation analysis, not this outer replay helper; this finding alone does not invalidate084–086.

## exp_082 retrieval funnel complete — 2026-11-10

- Supplied exp_082_candidate_retrieval_funnel.ipynb executes five code cells in order, no errors, final FUNNEL_COMPLETE. Colab CPU, RDKit2026.03.3, codev17/7575d1bb93a1; run ckpts/exp_082/v1/20261111-0320. Uses completed081 evidence ZIP; no new models/assets or score.
- All128 answers present at retrieved, shortlist, core_final and final stages. Final descriptive MRR.99609375,top1.9921875 (127/128),recall25=1; hence the remaining answer is rank2. C1/C2/C3 n0/null. Prior081 evidence identifies an all-library-hit training cohort with possible public-model exposure; this is not hidden-test retrieval validation or evidence of near-perfect generalization.
- source_mass_index observed=3 means all listed source coverage available for only3 molecules; answer_present=128 means at least one inspected source contains each answer. unknown=0 refers to union answer presence, not complete coverage of every source. No contradiction, but labels need this distinction. No first-stage retrieval loss is demonstrated here; per-source counts require saved branch artifacts. Continue083–086; harder held-out/non-library cohorts are needed to prioritize hidden-test retrieval improvements. No082 rerun needed.

## exp_080 publication reviewed — 2026-11-10

- Supplied exp_080_publish_and_score.ipynb executes six cells in order without errors; final PUBLICATION_REQUESTED. All four model ZIPs, pool.zip, selection/config/package metadata and attribution upload successfully to casmi26-transformer-winner from ckpts/exp_078/v1/20261110-1934/package. Run ckpts/exp_080/v1/20261110-2335, Colab CPU, RDKit2026.03.3, codev16/8380b91043ee. submit_baseline=False; no inference, score or competition submission occurred.
- Dataset processing completion and integer winner version are not printed. Confirm it is available in Kaggle before079. PR175 independently verified merged; code publication succeeded as casmi26-code v17, commit7575d1bb93a1. Attach v17 to079 v2 with processed winner package and existing073 baseline dependencies; choose2×T4/internetOFF. No080 rerun needed merely because publication used codev16. Preserve existing asset eligibility working assumption.

## Combined review PR — 2026-11-10

- At J's request, PR #175 is the single review branch for #171 (081 namespace repair), #172 (081 receipt dependency and complete v2 notebook), #174 (076 results) and #175 (079 offline dual-T4 inference). All three source branch tips are retained in its ancestry; no source branch is deleted. Conflicts preserve the completed 075–078/081 records and retain earlier failed-run reports as history rather than reverting status.
- Regenerated `src/casmi/README.md` with the supported stamp command to fix the existing notebook-static CI failure. The audit namespace fix, original receipt dependency regression and dual-T4 inference remain active. PRs #171, #172 and #174 are closed as superseded; GitHub confirms #175 is the only open PR and has no merge conflicts. J still reviews and merges #175. Main and Kaggle submission state are unchanged.
- Combined validation: 129 tests passed, 2 skipped across audit diagnostics, production inference, reproduction workflow, no-hashing policy and code packaging/loader tests. 081 v2 static precheck reports zero errors/warnings; loader check, metric self-test and diff whitespace checks pass. Actual dual-T4 runtime and hidden score remain unmeasured.

## exp_079 v2 offline two-T4 inference — 2026-11-10

- Publication: J authorized pushing the complete update as one PR. [PR #175](https://github.com/jcrawf3494/casmi26/pull/175), branch `codex/exp079-dual-t4`, contains the notebook, helper code, validation and project records. Awaiting J's review/merge; no automatic merge. After merge, update the attached code dataset before running079.
- Built `notebooks/exp_079_winning-offline-inference_v2.ipynb` for Kaggle 2×T4, internet OFF. Independent queues put one compact and one Qwen model on each GPU. Shared CPU query features and .5 GiB candidate embedding cache per active model; float32, stored batch sizes, all spectra and full candidate windows retained. Baseline runs first with its original execution flow; no claim of doubling whole-pipeline speed.
- Preflight validates completed production models before baseline execution and supports Kaggle folder ZIP publication. Fresh prediction keys use the unchanged official metric; duplicates retain highest score. Final output requires current molecule IDs and 25 valid distinct identities each. Original pool/features/weights unchanged. Empty challenger slates preserve baseline rankings.
- Visible Save Version retains upstream SETUP_ONLY behavior and separately smoke-tests all four models on two molecules, preserving the root setup placeholder. Submit to Competition runs the full hidden baseline plus fixed .75 baseline/.25 challenger rank fusion. Internal model weights remain .25 each. Predicted .481 is an unmeasured planning estimate. C1/C3 unavailable; .811771 belongs to the earlier C2-proxy development ensemble, not integrated production.
- Local validation: 25 production/reproduction tests passed, including exact serial/parallel CPU scores, real tautomer repair, zipped checkpoint loading, worker failures, empty-window fallback and smoke isolation. Notebook precheck zero errors/warnings; loader check and metric self-test pass. Global/per-molecule fusion parity and policy/loader checks also pass (86 passed/2 skipped; three sandbox-specific loader failures passed on unsandboxed retry, all15 loader tests green). Actual two-T4 parity, hidden runtime and score remain unmeasured. Rough estimate 3–7h, target ≤6h within 9h; smoke is not a full runtime benchmark.
- Next merge code PR, attach newly published casmi26-code and processed 080 `casmi26-transformer-winner` plus existing baseline inputs. Record exact versions and submission receipt. No new assets, publication or submission performed; v9 eligibility remains the previously accepted working assumption.

## exp_078 production refit complete — 2026-11-10

- Supplied exp_078_production_refit_package.ipynb ends REFIT_PACKAGED. All scalar training histories reach selected budgets: compact1337 30k, compact42 23k, Qwen1337 38k, Qwen42 37k. Full cache offers 273,833 identities; encountered counts 273,826/273,743/273,833/273,832 respectively. No exception outputs; downloaded execution counts null and widget progress stale, so full elapsed time unavailable. Colab A100 High-RAM metadata, CUDA true, RDKit 2026.03.3, code v16/8380b91043ee.
- Production package: /content/drive/MyDrive/casmi26/ckpts/exp_078/v1/20261110-1934/package. Source selection exp_077/v1/20261110-1702; all four models retain .25 rank-fusion weights. calibration_mrr=None is intentional during full-data refit. Development report .811771 does not become a fresh validation score for production weights. Remote files not independently opened.
- Next080 Colab CPU internet ON: exact package above, publish=True, dataset_ref=casmi26-transformer-winner; declare path B (external_data=True, external_assets=[coconut]), leave baseline submission disabled. Wait for processing before attachment. Fresh079 identity reconciliation, offline loading, output validation and runtime checks remain outstanding. No publication/submission/new LB performed here. 082–086 remain independent.

## Uploaded081 evidence inspected; tie/fallback behavior — 2026-11-10

- Read selected ZIP JSON/Parquet records directly without executing bundled code. evidence.json complete=true/AUDIT_COMPLETE;128 labeled training molecules,1,177 spectra. Final MRR.99609375,top1 127/128,recall25 128/128; C1/C2/C3 UNASSIGNED(n0/null). This is exposed diagnostic performance, not clean validation or a new LB.
- Candidate records show core_43 all128 at rank1; core_45 and all subsequent captured finals have127 rank1 and audit_00038 rank2. Frozen source cell45 contains two-engine rank fusion. One regression is localized to that transition; no claim that removing the stage helps hidden molecules. Source-membership coverage is incomplete (pubchem unknown125/128); unknown is not absent. Archive includes candidate/stage decisions, source windows and per-spectrum evidence for082–086.
- New ranker breaks exact score ties by ascending candidate_key, both individual ranking and fused output; no confidence-based secondary chemistry score. Fresh inference with empty challenger slate preserves attached/recomputed baseline choices. Weak nonempty slates are still ranked: no calibrated abstention threshold. Remaining slots use deterministic pool-order filler; this is format completion, not meaningful identification. Missing structures cannot be invented by the Qwen ranker. These behaviors were inspected, not changed.

## exp_077 exact selection reviewed — 2026-11-10

- Supplied selection.json confirms winner among23 candidates: .25 rank-fusion weight each for compact42/1337 and Qwen42/1337. Calibration MRR.812890205; report MRR.811770879,top1 .722,top3 .893,recall25 .963. All1000 report queries are C2 in-pool proxies;C1/C3 n0/null. Frozen best single qwen1337 report .793307995; delta+.018462884,paired95% CI[+.005835795,+.031047224],126 improved100 worsened774 unchanged. BLEND_SUPPORTED gate passes. No .481 baseline comparison or new LB implied.
- Compact models remain selected despite lower individual scores. Four-way calibration .812890 exceeds best two-Qwen blend .796171; exact held-out marginal contribution is not isolated. Ranking improves while recall25 falls by four answers vs qwen1337 (963 vs967). Do not tune weights further on report.
- Next078: selection_run='ckpts/exp_077/v1/20261110-1702', Colab A100 High-RAM; selected durations compact42 23k,compact1337 30k,Qwen42 37k,Qwen1337 38k, all source files from workflow/exp076_metric_reconciled_v1. Refit includes former report identities. Production scoring still needs the075 identity correction before079. No training launched here; corrected model weights and original0.481 control preserved. This supersedes the missing-selection-json note below.

## exp_081 and exp_077 completed — 2026-11-10

- Source xp-081-baseline-execution-audit-v2 (1).ipynb. Hypothesis: instrumentation exposes stages, costs and decisions. AUDIT_COMPLETE, five ordered cells, no exceptions. Kaggle CUDA/RDKit2026.03.3, code8380b91043ee; both adapter repairs verified. 128 molecules/1177 spectra, metadata elapsed1h50m44s. Inner baseline102.9min; engine2 1901s, forward models1259s, PubChem901s. Public/v80 per-spectrum passes128/128,46s each; completion follows parity checks. Documentation prior reorders124 secondary lists; Parallax25rows/38swaps;0 leaders changed by these layers. Mass prior touches73 lists,469 penalties; final mass lead0 moves. Rank2 insertions0, LOTUS backfills0, final outsider fills0. All128 library-hit flags limit generalization; no MRR or C1/C2/C3 values printed, no LB. Existing scoped assets/v9 assumption retained. Run ckpts/exp_081/v2/20261110-1512. ZIP announced at /kaggle/working/baseline_audit_evidence.zip; contents not independently opened. Transfer to MyDrive/casmi26/workflow/baseline_audit_evidence.zip, then082–086 may run concurrently. Do not submit081.
- Source exp_077_evidence_selection.ipynb. Hypothesis: calibration-selected blend improves report ranking. BLEND_SUPPORTED with final logging complete and no errors; execution counts/timestamps null. Colab CPU/RDKit2026.03.3, codev16/8380b91043ee. Corrected pair workflow/exp076_metric_reconciled_v1, no legacy/forward/additional evidence. Gate requires report delta>=.005 versus calibration-selected best single and paired95% lower bound>0 (2000 draws). Exact winner, weights, MRR and interval not printed; selection.json required from /content/drive/MyDrive/casmi26/ckpts/exp_077/v1/20261110-1702. Prior report source all1000 C2 in-pool proxies, C1/C3 absent. No gain over0.481 measured. Competition/registered COCONUT retained, no new assets. Verdict SUPPORTED per blend gate; exact result review pending. Next inspect selection.json then078; carry identity correction into production before079. No training rerun needed.
- These are independent diagnostic/selection tracks. Exact077 selection review precedes078;082–086 need the081 ZIP transferred once. No new competition score. Existing original notebooks retained unchanged; results recorded under executed_experiments.

## exp_075 completed after identity repair — 2026-11-10

- J supplied exp_075_candidate_failure_report.ipynb. Workflow finishes and final logging reports COMPARISON_COMPLETE; no error outputs. Download execution counts are null and progress widget is stale, so no execution-order or wall-time claim. Colab CPU, RDKit2026.03.3, codev16/8380b91043ee; run ckpts/exp_075/v1/20261110-1352.
- Repair processes159,390 unique prediction SMILES; each model reports51 changed key rows and3 collapsed duplicate rows, with official validation and equal candidate-coverage checks retained. Original answer keys/scopes/weights preserved. Corrected report MRR compact .766871/.770542, Qwen .798467/.793308, unchanged to printed six decimals; exact equality needs raw JSON. This supersedes the pending repair concern for these scored tables. All1000 report queries remain C2 proxies; C1/C3 n0/null. Qwen's approximately+.02718 mean advantage survives; no hidden-LB or blending gain claimed.
- Next077 on Colab CPU High-RAM: set CONFIG['pair_run']='workflow/exp076_metric_reconciled_v1' at the end of its CONFIG cell. Use corrected evidence, not the original076 folder; optional legacy/forward evidence remains unset. Original075 CONFIG output still prints a placeholder, but its workflow overrides/persists the correct path before comparison. No074/075/076 rerun needed. Refit/inference code still needs the same prediction-identity handling before deployment; this run repaired saved evidence, not all future producers. Keep0.481 control.
- Full results: executed_experiments/exp_075/results.md. No legacy/public-model comparison or model-disagreement findings are inferable from the printed aggregate table; inspect saved failure/candidate artifacts or run077 for paired blend evaluation. Future authored075 must version its manual repair. Supplied executed notebook retained unchanged.

## exp_075 mismatch reproduced — 2026-11-10

- Reproduced all five supplied mismatches locally on RDKit2026.03.3. For the first structure, the saved SMILES direct InChIKey is XGRQAXUOAZGIGK, while metric canonicalization returns JMQYFTJDWNIOMZ; RDKit reports max-transform exhaustion. A serialized tautomer representative is not reliably a fixed point under the bounded canonicalizer. This is an output identity error, not a dependency-version mismatch.
- Recovery reevaluates emitted candidate SMILES with the unchanged official metric, keeps the original answer/training-scope keys derived from raw training labels, deduplicates candidate identities by highest score, and updates window-presence flags from complete rescored slates. Write a separate corrected evidence package; retain original weights and results. The five supplied cases plus a duplicate-highest-score fixture pass the existing validator locally. Full live-data repair remains pending, and earlier report accuracy remains provisional. No identity check is disabled and no claim of full-data validation is made.

## exp_075 metric identity mismatch — 2026-11-10

- The corrected 076 path loads, but comparison stops because at least one saved candidate_key differs from metric.smiles_to_inchikey14(saved smiles). No offending rows or mismatch count are available yet. Both producer chemistry() and metric() strip stereo then canonicalize tautomers; the producer stores a serialized canonical SMILES, which the validator reparses. Serialization/canonicalization stability, input corruption and runtime differences remain hypotheses, not established causes.
- Keep validation enabled and preserve all training artifacts. Request a bounded sample of mismatched rows plus actual RDKit version from the live runtime before any repair. Relabeling candidate keys alone could invalidate answer keys, deduplication or training-scope checks. Treat reported 076 MRR and the Qwen advantage as provisional pending identity reconciliation; no retraining or successful 075 completion claimed.

## exp_075 input-path correction — 2026-11-10

- J's first comparison attempt stops before reading any model evidence because CONFIG still contains SET_EXACT_EXP_076_RUN. This is a configuration-path error, not missing 076 training output. Completed input is ckpts/exp_076/v2/20261110-0235.
- Provided a replacement workflow cell that sets that exact input, checks queries.parquet, updates the current 075 output's config.json, and runs the existing comparison. Run the final LOG & PERSIST cell afterward. No cache/model files are deleted or retrained; successful 075 execution remains unverified.

## exp_076 v2 completed; report results reviewed — 2026-11-10

- J supplied the completed exp_076_qwen_compact_training_v2.ipynb, then pair_results.json. All five code cells execute in order without error; final TRAINED_EVALUATED. Code v16/8380b91043ee; Colab A100 High-RAM metadata, CUDA true, RDKit 2026.03.3. All four 40k-step runs completed, each seeing 219,066 distinct training identities. JSON best steps/counts match the notebook; remote Drive checkpoints/per-molecule scores were not independently opened.
- Report MRR@25, compact42/1337: 0.766871/0.770542; scratch Qwen42/1337: 0.798467/0.793308. Seed-matched advantages +0.031596/+0.022766; mean individual-model advantage +0.027181 (not ensemble MRR). Top1 compact 66.3%/66.3%, Qwen 70.7%/69.9%: net 44/36 more correct leaders. Qwen configuration advantage is SUPPORTED on this report proxy; paired uncertainty, complementary errors and gain over the 0.481 baseline remain unmeasured.
- All 1,000 report molecules are explicitly in-pool C2 proxies; overall=C2, C1/C3 n=0/null. The development candidate pool includes held-out structures, with their spectra/identities excluded from optimizer positives/negatives. This tests closed-universe ranking, not independent database reach or hidden-class generalization. Qwen uses random-initialized architecture, not pretrained LLM weights, and has 3,671,232 parameters versus compact 3,087,872 (~19% more); the experiment does not isolate architecture from capacity.
- Calibration bests remain compact .770140/.770990 (23k/30k), Qwen .785555/.788995 (37k/38k). Qwen1337 is the calibration-selected best single despite Qwen42's higher report score; preserve calibration-only selection, not report-driven seed choice. CSV report columns represent qwen1337 (C2/all .7933079949859745).
- Each model has 23 mass-window misses and no database-missing failures in this pool. Qwen42 has 707 leaders,257 answers ranks2–25,13 below25; loss from perfect MRR is .023 window plus .178533 ranking. Qwen1337 has 699/268/10/23 in the same categories. Ranking accounts for most measured residual loss; new database coverage cannot explain the gains in this known-answer pool.
- Preflight: 2,440,569 spectra,273,833 identities,704,174 candidates ; 1,000 calibration+1,000 report. Observed loops compact27:44/27:40, Qwen40:46/41:15, total 2:17:25; initial staging 25:05. Full session duration unavailable. Existing 074 inputs and eligibility records retained; no new external asset, model weights or executable notebook changes. Supplied files remain unchanged; working notebook verdict and existing ledgers updated.
- Permanent run: /content/drive/MyDrive/casmi26/ckpts/exp_076/v2/20261110-0235. Next 075 on Colab CPU High-RAM with pair_run='ckpts/exp_076/v2/20261110-0235', optional legacy/forward inputs unset for four-model comparison; then 077 fixed calibration-only selection/report bootstrap. Do not rerun 074/076, change the grid based on report results, or production-refit before selection. 081 is independent; 0.481 remains the reproduced control. Details: executed_experiments/exp_076/results.md.

<!-- Earlier repair entries below are historical; completed v2 above supersedes rerun-pending status. -->

## Complete exp_081 v2 notebook replaces manual repair cells — 2026-11-10

- J requests a full notebook after two failed audit attempts. Replaced exp_081_baseline-execution-audit.ipynb with exp_081_baseline-execution-audit_v2.ipynb; same experiment, author J, credits and original inference flow. Setup automatically applies/verifies both known adapter repairs before expensive work: eager adduct constants and original preflight28/receipt50 retention for overlay52. Only terminal inventory receipt54 is skipped.
- The setup compatibility shim works with the existing attached casmi26-code as well as permanently fixed helpers. It edits only extracted diagnostic-helper source and records runtime_repairs.json; numerical baseline source/models remain unchanged. No separate user repair cells or code-publication wait are required to use this notebook. Generated loader, CONFIG v2, final archive and same offline Kaggle attachments are retained.
- Fresh Kaggle T4 session, internet OFF, Run All. Earlier closed-runtime calculations cannot be restored from logs; retained Output files remain the only possible recovery source and were not inspected. Full real-asset rerun remains pending.

## exp_081 second failure: required cell-50 receipt restored — 2026-11-10

- J's closed-runtime excerpt reaches cell 52 after cells 48/49/51 completed, then fails on missing e004_verification.json. Cell 49 reported one changed molecule, zero changed leaders; no accuracy was measured. Runtime duration/code version/run folder for this second attempt were not supplied. No completed audit bundle or new score is claimed.
- Cause: our adapter wrongly skipped cell 50, which supplies required same-run control evidence to cell 52. The fixed runner retains original cell 50, executes original cell 28 with only its input-path assertion adapted to the explicit diagnostic cohort, and skips only terminal inventory receipt 54. Numerical ranking code and cell 52's original control checks are retained. Receipts/factorial/rank-2 reports are copied into the final evidence.
- This repair branch includes the earlier eager adduct-constant import fix as well; PR171 was not yet on origin/main when this follow-up started. One combined immediate cell is in docs/EXP_081_RECEIPT_FIX_2026-11-10.md, to run after Setup and before Workflow in a fresh session.
- Regression now executes actual original cells 28→50→52, under an upstream-only casmi package, rather than using pass for the dependency chain. All 13 diagnostic tests pass locally. Real-asset GPU rerun remains pending. Ended runtimes cannot be restored from logs alone; retained failed-version Output files may contain recovery inputs, but availability has not been inspected.

## exp_081 v1 failure diagnosed and import repaired — 2026-11-09

- J supplied two exported logs after the Kaggle runtime ended. Code 8380b91, Best 128 molecules/1,177 spectra, runtime folder ckpts/exp_081/v1/20261110-0205. Engine 2 and PubChem completed 128 lists, library cache built and main models initialized. At ~3,144 seconds (~52.4min), observer source_windows failed on its first molecule: ModuleNotFoundError: No module named casmi.sprint_data.
- Root cause is our lazy neutral_mass import after the upstream engine takes the name casmi. Adduct constants now bind at initial own-module import, before namespace release. No mass constants or model/ranking mathematics changed. The old CPU fixture released the package name without installing a conflicting upstream package; the strengthened regression does both. All 13 diagnostic tests pass.
- Fresh-runtime drop-in cell is in docs/EXP_081_NAMESPACE_FIX_2026-11-09.md. It patches the extracted helper after Setup and before Workflow, so no code-publication wait is necessary for that workaround. Permanent repair is in src/casmi/baseline_diagnostics.py. No notebook source was edited; existing 081 uses the repaired code once published.
- The ended runtime cannot be restored from text logs. Failed-version Output files, if retained by Kaggle, may contain reusable artifacts; availability was not inspected. No evidence ZIP, completed 081, MRR or score is claimed. The separate completed 074 Drive outputs remain the training inputs. See executed_experiments/exp_081/results.md.

## Six 0.481 baseline diagnostics BUILT — 2026-11-09

- J requested the execution/decision audit, retrieval funnel, outer component removals, spectrum aggregation, mass/adduct robustness, and confidence/disagreement experiments. Built exp_081–086 with thin notebooks, individual configs, generated loaders, J bylines/credits and final archive cells. See docs/BASELINE_DIAGNOSTICS_RUNBOOK.md.
- 081 runs the existing attributed baseline on a visible labeled training cohort (128 default, all spectra of selected raw identities) in a fresh Kaggle GPU session, internet OFF, same attachments as 073. A diagnostic subprocess routes only the cohort input and replaces path-bound observers/receipts; numerical engine/ranking source is preserved. Read-only hooks capture retrieval/shortlists and stage decisions. Runtime/observer timing and fallback logs are saved; a final evidence ZIP excludes model weights and training parquet. The root prediction output is renamed audit_predictions.csv.
- Original public/v80 model APIs export per-spectrum scores in resumable model/molecule parts. Equal-weight means must match the original scorers within float32 tolerance before evidence becomes complete. Source-neighborhood identities have a configurable bounded audit (64 unique structures/source/query default); remaining identities are unknown. No full candidate-bank recanonicalization. Mass analyses report recall bounds and source-row counts rather than treating unknown identities as misses or metric-deduplicated counts.
- 082–086 run on Colab CPU from that one ZIP and may run independently in parallel after transfer to Drive workflow/baseline_audit_evidence.zip. Archive extraction is locked/reused. They do not depend on 074/076. 083 first requires exact cached-control list reproduction, then removes only selected outer layers while frozen inner engines/retrieval stay fixed. 084 is a matched fixed-candidate neural-tail experiment; full baseline is context. 085 excludes truth-only witness rows from operational retrieval, constrains requests to captured neighborhoods, and reports adduct/instrument/mass strata. 086 selects a small conservative rule grid on calibration and reports paired molecule-bootstrap effects separately.
- Exposure: v80 trained on the competition corpus and other public-model exposure is not fully enumerated. All training-cohort accuracy is descriptive, not independent validation. Unknown C1/C2/C3 proxy strata are explicitly null; no guessed hidden-class labels. No deployment gain or new LB score is asserted. J's existing public-asset reuse and recorded v9 working assumption explicitly extend to these requested diagnostics; no new data/model adopted.
- Validation: linked regression suite 127 passed, 2 skipped; final dedicated diagnostic suite 13 passed, including original packed PubChem buffer/offset decoding and per-spectrum arithmetic/rejection/resume. Six notebook prechecks have zero errors/warnings. Actual source outer-layer replay and its mismatch gate, actual observer subprocess/package-name isolation, cohort feature-label separation, uncertainty handling and report-only label perturbation were exercised with CPU fixtures. Full real-asset Kaggle GPU execution remains unrun. No experiment execution rows fabricated.
- Next: J merges the PR and waits for casmi26-code publication. Run 081 on Kaggle T4; download its evidence ZIP once to the documented Drive path; run 082–086 on separate Colab CPU sessions. 076 can continue independently.

## exp_076 v2 correctness and runtime review — 2026-11-09

- J confirms 076 has not started and will run on Colab A100. V2 retains four 40k-step runs (compact/Qwen × seeds 42/1337), batch 96, 96 peaks, float32 coordinates/computation, the same losses, negatives, full mass windows, evaluation spectra and validation frequency. No pretrained Qwen weights are used; it is a random-initialized Qwen3 backbone comparison.
- Removed repeated whole-training-list conversion, vectorized spectrum gathering and fingerprint unpacking, and share the same training-only negative pools across models. Exact cache arrays optionally preload into RAM (8 GiB budget and at most half available RAM); otherwise bounded memory maps remain. Local staging copies only required completed cache/pool files, excludes 074 recovery backups, checks free disk and resumes by path/size/mtime.
- Preflight checks cache/pool shapes, row counts, full-input status, query roles and cached-identity coverage. Training saves state before validation and every 15 minutes, including pending-validation status, optimizer/RNG state and partial loss history. Interrupted validation is repeated on resume without repeating saved training steps.
- A proposed validation rebatching optimization changed near-tied ranks despite tiny float32 differences; rejected. V2 preserves original spectrum/candidate batch shapes and scoring operations, caching only identical candidate batches within one evaluation. No precision reduction, candidate truncation or weakened validation adopted.
- CPU microbenchmark on 220k keys: original list-based sampling selection ~68.16 ms/batch versus cached array ~0.07 ms/batch on this host. This measures one operation, not overall GPU speed. Actual A100 train and validation timings are printed by the notebook; full-run timing remains unmeasured.
- Validation: 112 targeted tests passed, 2 skipped; exact CPU score/rank parity and interrupted-training parameter parity pass for both architectures. Notebook precheck zero errors/warnings. No A100 performance or new accuracy claim.
- Review/test evidence and launch instructions: docs/EXP_076_REVIEW_2026-11-09.md. J merges the PR, waits for casmi26-code publication, then runs v2 on Colab A100 High-RAM using existing 074 outputs. No need to rerun 074.

## Completed 073/074 records supplied by J — 2026-11-09

- **Public baseline: 0.481**, user-reported from exp_073. Supplied notebookdade458e72.ipynb has code commit 4a46f5a, correct v80 model attachment detected, six executed code cells and SETUP_ONLY output. The saved ~69-second setup run is not hidden-inference timing. Exact submission receipt/version and hidden stage diagnostics remain unavailable; do not infer component contributions or private score.
- **074: CACHE_READY**, supplied exp_074_shared_spectral_cache.ipynb; code v12/972971a, Drive run ckpts/exp_074/v1/20261108-1934. Recovery preserved canonicalization, retained 704,174 candidates, rejected two invalid structures and reported zero cached identities missing. Final archive cell completed. Execution counts are absent in the download; results are supported by its visible final outputs, not independently opened Drive artifacts.

## exp_072 v3 rebuilt for the 073 handoff — 2026-11-08

- V3 applies J's explicit working assumption only to reproduction-assets v9/source ID 21343139. Original pending review/no-NIST fields and producer caveats remain unchanged. The shared 073/079 validator accepts the same recorded assumption; a recorded NIST conflict, changed version, or another unresolved asset still blocks.
- Defaults: Colab CPU, internet ON, reuse wheels from the completed v2 run, revalidate pins/dependencies, publish the private source package. Successful preparation reports READY_FOR_073_WITH_WORKING_ASSUMPTION. PUBLICATION_REQUESTED means Kaggle must still finish processing before attachment; it is not a completed version or score.
- Validation: 104 targeted tests passed, 2 skipped; notebook precheck zero errors/warnings. Synthetic handoff and publication tests passed; no new Colab execution, live publication, or score is claimed.
- Run the new notebook after J merges the code change and casmi26-code publishes. Attach the updated code and the resulting source package to 073 alongside the pinned original assets. 074 is running per J; 076 follows 074, and 075 requires completed 076.

## exp_072 v2 completed; v9 baseline bundle retained by working assumption — 2026-11-08

- J directs the project to **retain and use** `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` v9, assuming its eligibility is acceptable under the host's open noncommercial-data rule. This is a project working assumption, not an organizer certification or a claim that the unresolved producer records were independently verified. The bundle stays in the baseline; do not remove it solely because those questions are open. If direct evidence of NIST-derived training or another host-rule conflict appears, stop and reassess.
- J supplied the executed `exp_072_public_baseline_assets_v2.ipynb`. All eight code cells completed on Colab CPU with `casmi26-code` v13 (`main`, commit `99cdef3f60b3379e2442b4ec55748778b266e4a5`), run folder `ckpts/exp_072/v2/20261108-2132`. Nine pinned source versions checked; 32 target wheels staged; publication was not requested; no training, baseline prediction, or leaderboard score was produced.
- Recorded notebook verdict remains **PREPARED_NOT_READY_FOR_073** because the current manifest's conservative eligibility gate does not encode J's new working assumption. It is not a failed run. Next, align the v2 manifest/gate with this explicit user assumption while keeping the provenance caveat visible, then run exp_073 to reproduce and score the supplied baseline. Do not label the asset as organizer-approved or claim a score until that run is complete.
- The unresolved records concern only the legacy second-engine checkpoint/export chain and ranker-feature cache producers inside this v9 aggregate bundle; the published `fp_bits.npy` selector code was found. Other eight pinned assets passed the current source/pin review; `sanpier/catalogue-experiment-saner` remains excluded because the supplied notebook says it is unused.

## exp_072 v2 rebuilt and verified — 2026-11-08

- **Deliverable:** notebooks/exp_072_public-baseline-assets_v2.ipynb replaces v1; Colab CPU, internet ON, no GPU. Author J, upstream credits preserved, generated loader, CONFIG v2 and final archive retained.
- **First-run repair:** installs bundled factual source records; automatically backs up and upgrades only the untouched v1 blank template. Edited user records are preserved. No unreviewed model is self-certified.
- **Preparation:** checks all nine original source IDs via public metadata without copying the original model/data bundles. Saves input snapshot, partial pin checks, resolved manifest, source/credits/review notes, ATTACHMENTS.md and readiness. Wheels explicitly target Kaggle Python 3.13/Linux; metadata closure fills Linux-only dependencies even when prepared on another OS/Python.
- **Publication:** fixed the shared helper to use Kaggle 2.x authenticated dataset listing rather than removed dataset_view; new datasets remain private. V2 skips publication of an unready package and records the reason, then completes archival. The downstream asset gate also rejects a v2 manifest whose pin checks/readiness are false. No 073/079 component changes were made.
- **Verified:** targeted suite **103 passed, 2 skipped**; actual v2 orchestration cells 03–07 complete in a fresh fixture and archive pending status. Precheck **0 errors / 0 warnings**, metric self-test passes, bundle tests include new module/resources. Live metadata checks passed all nine pins; real binary-wheel staging/validation passed with **33 wheels**, including the Linux-only hf-xet dependency missed by the producer OS markers.
- **Practical limit:** current legacy second-engine producer questions remain unresolved. V2 can finish preparation and report PREPARED_NOT_READY_FOR_073; it does not falsely clear 073. No full Colab execution, actual publication, checkpoint loading, competition prediction or new LB score occurred.
- **Next:** J merges the repair branch, waits for casmi26-code publication, opens v2 and runs all on Colab CPU. Work on the remaining component evidence is separate; 074/076 remain independent.

## Public training-source inspection narrows the exp_072 concern — 2026-11-08

- **Correction:** full inspection of ahmedberatozer/casmi26-training-code v2 found the fp_bits.npy producer: scripts/04_make_split.py calls casmi/structs.py select_bits (seed 0, up to 200k rows, frequencies 0.005–0.995). The earlier claim that its generation recipe was missing was too broad. Published code is established; exact released-array regeneration has not been run.
- Missing seeds/byte-identical retraining are not a separate host requirement. An unanswered participant question is not an organizer ruling. Remaining legacy second-engine checkpoint/export/cache-producer gaps need component-level assessment, not blanket rejection of the primary engine. [Detailed correction](docs/PUBLIC_ASSET_REVIEW_2026-11-08.md).
- Next: finish the factual producer/input checks and repair the preparation path; retain documented primary/independent neural and forward evidence. Regenerate/retrain or omit only a genuinely unresolved legacy component. Exp_074 then exp_076 can proceed independently in parallel with that work. No new model run, publication, score or executable v2 repair is claimed.

## exp_072 first-run preparation error inspected — 2026-11-08

- J requested a single replacement cell after the blank asset template stopped preparation before any downloads. No training or score was lost. Source/wheel staging can be separated from eligibility clearance; publication/model use remain gated.
- All nine original source pins are now factual, checked against public version redirect/output IDs. LOTUS owner resolved; unused catalogue input identified; actual v80 output shows best epoch 52 and full-data refit 52, not the original kit’s 16 epochs. See [review](docs/PUBLIC_ASSET_REVIEW_2026-11-08.md) and [records](docs/public_assets.reviewed.json).
- J explicitly confirmed: follow the host’s rule allowing open noncommercial data, resolving the pasted AGENTS.md commercial-use conflict. Aggregate public-model lineage remains pending; no blanket certification.
- This update records metadata/source review only. No checkpoint execution, publication, new score or completed v2 notebook is claimed.

## Reproduction + full transformer workflow BUILT — 2026-11-08

- **Launch correction:** setup-only baseline commits preserve `submission.csv` and copy a preview, so Kaggle can launch the full hidden rerun. It remains SETUP_ONLY, never scored/real predictions. Targeted launch regression passes; runbook corrected.

- **User authorization:** J requested all stages and explicitly permits eligible public notebooks/assets, overriding the previous own-competitor-artifacts-only rule for exp_072–080. Attribution and original source notices are retained. Competition rules, no-NIST gradient provenance, exact versions and no-agent-merges remain binding.
- **Nine new notebooks:** exp_072 asset/source/wheel preparation; exp_073 supplied baseline reproduction; exp_074 float32 shared cache/pool/splits; exp_075 candidate-level failure report; exp_076 full Qwen3 versus compact transformer; exp_077 exposure-aware evidence selection; exp_078 production refit/package; exp_079 fresh-hidden-query combined offline inference; exp_080 publication and score receipt/readback. [Runbook](docs/REPRODUCTION_TRANSFORMER_RUNBOOK.md).
- **Training design:** random Qwen3 and compact bidirectional backbones, same numerical inputs/objectives/candidates, 40,000 updates × two seeds each by default, molecule-disjoint train/calibration/report, optional scaffold split, no truth insertion in validation windows, float32 peak caches, source scope manifests, resumable optimizer/RNG checkpoints. Best/Better budgets are checked; Good smoke models cannot enter production selection.
- **Existing evidence:** native adapters for our ranker-b and the separate archived final046/forward050 package; additional score tables require common metric-key candidates and the same query cohort. Unknown/overlapping training exposure remains diagnostic, never clean stacking. Selection and production adapters support these native models when verified disjoint.
- **Production:** selected new models refit at calibration-selected training duration; older selected models remain frozen; packages carry scope/selection/code records and attribution. Inference recomputes public baseline on the current hidden queries, uses fixed predeclared challenger RRF, rejects attached visible prediction CSVs, and validates full-25 output. Source runtime and complete hidden GPU budget remain unmeasured.
- **Source review:** supplied public executable cells match across the 0.482-title and 0.481-report downloads. Source is preserved verbatim as an attributed resource; its inherited checks are unchanged. Saved outputs are setup-only; 0.481 is source-author-reported, not ours. The original sanpier kit is 16 epochs, not completed v80 evidence; diagnostic .4844 guaranteed-answer ranking is not LB. [Credits](docs/ATTRIBUTION_REPRODUCTION_2026-11-08.md); [conversation notes](docs/CONVERSATION_DECISIONS_2026-11-08.md).
- **Eligibility register addition — PENDING, not cleared:** `public_baseline` covers the supplied Gold Apex source and the individually enumerated public inputs in [asset template](docs/public_assets.template.json). Exact version numbers, licences/derivative rights and checkpoint no-NIST evidence must be completed before loading. LOTUS dataset owner/version and original input-version mapping are unresolved; no invented pins or licence clearance. J's reuse permission is not checkpoint certification. Original resource retains embedded upstream attribution.
- **Verification:** full local suite **745 passed, 2 skipped**; metric self-test passes; nine notebook prechecks have zero errors/warnings; code bundle includes the reference resources. CPU fixture trains/resumes both backbones, scores truth-free windows, compares/selects, refits, reloads packages and writes full-25 output. Windows-only fixture escaping/UTF-8 and guarded legacy os.sync calls were repaired while preserving Linux behavior. A Linux CI workflow repeats the relevant checks.
- **Not executed:** full competition preparation/training, real-weight legacy adapter parity, GPU benchmarks, public asset downloads/publication, baseline Kaggle submission or new LB scoring. No experiment execution rows or fabricated scores added. Code/notebooks must merge and casmi26-code publish before platform runs. No model weights from the supplied training ZIP are committed.
- **Next:** complete reviewed asset pins, publish the source/wheel package, run exp_073 and score its committed Kaggle version; independently prepare exp_074 and run exp_076. Fill exact printed upstream run paths before exp_075/077/078.

## exp_047 v3 RAN: the formula hard filter is REJECTED and NEGATIVE; the oracle ceiling is confirmed — 2026-11-07

- **exp_047 v3 executed and reviewed (Colab, 4.0 min, tier Better, `casmi26-code` v11 commit `a17707b6bec8`, run `ckpts/exp_047/v3/20261107-1924`).** All 8 code cells ran in order with no traceback. Both printed verdicts are **REJECTED** (`verdict_ceiling`, `verdict_deployable`), and the deployable arm is not merely short of the bar — it is **negative**. [results](executed_experiments/exp_047/results.md)
- **The deployable (predicted) arm, measured for the first time with a real input: −0.0072 raw [−0.0117, −0.0028] and −0.0299 given reach [−0.0508, −0.0126] on n=936.** The whole 95% interval sits below zero, so it fails exp_054's +0.0203 reach bar in the wrong direction. Given reach: mass **0.4295** → predicted **0.3997**.
- **The oracle ceiling reproduced v2 almost exactly: +0.0166 raw [0.0137, 0.0198], and +0.0694 given reach [0.0568, 0.0821]** (mass 0.4295 → oracle 0.4989), against v2's +0.0173 / +0.074. v2's figure was rescaled by hand on 573 reachable; v3 computed it **in-run** on 936. **The ceiling is now measured twice on independent draws — wrong-formula candidates really do cost ~0.07 of ranking given reach, so the lever is real.**
- **The input was sound, which is what makes this a result rather than another null.** `formula_report` resolved to `ckpts/exp_018/v3/20261107-0518/report_formulas.parquet`, 3,988 molecules; **top-5 formula recall on this query set 0.8302**, against the 0.8235 exp_018 v3 reported on its own 4,000 keys. 3,905 queries of 3,988 drawn keys (83 dropped for no usable adduct), **936 reachable against the floor of 300** (coverage 0.2397), pool 654,295 honest, unusable pool formulas 0.0058. v2's null-input defect did not recur in either of its forms.
- **Why a hard window loses, from the run's own numbers.** Two mechanisms: (1) the ~17% of queries whose true formula is outside the top-5 get a window that **cannot** contain the answer, so `lost_answer` is **152 (3.9%)** against **1 (0.03%)** for oracle, and each one falls to reciprocal rank 0 from a reach-conditioned base of 0.43; (2) a top-5 **union** of formulas is a looser window than the oracle's single one — median **16** pool rows vs **11**, shrink 0.3462 vs 0.2645 — so the arm collects well under the oracle's gain even where the formula is right.
- **The finding that closes the row: break-even for a hard filter is `r x 0.0694 = (1 - r) x 0.4295`, i.e. about 86% top-k recall merely to reach zero and ~92%+ to clear the bar** — and that arithmetic credits the predicted arm with the oracle's tighter window, so it is the optimistic version. The measured 0.8302 is below break-even, which is where the arm landed (`0.83 x 0.069 - 0.17 x 0.43` ~= −0.016, the right sign and order for the observed −0.0299). **Another few points of formula accuracy cannot rescue this: the defect is the instrument, not the model.**
- **exp_018 v3 is NOT invalidated.** It cleared its own gate (top-5 0.8235, retention 0.9393) and its export was correct and asserted in-run. What exp_047 v3 establishes is that 0.82–0.83 formula accuracy is **not** the operating point at which a *hard* window pays — a fact about the filter, not about the formula model.
- **Decision: idea_114 closes in its hard-filter form, and no further revision of exp_047 is proposed.** What the confirmed ceiling licenses, and what this run did **not** measure, is a non-destructive use of the same signal: formula agreement as a **ranking feature or rank boost** (no lost-answer tail by construction), or a window **gated on formula confidence** with a mass-window fallback when the model is unsure (`empty_windows` 514 says an abstain population already exists). Both are scoring-only and cost minutes. **Neither is built, neither is approved, and nothing was started on them** — J's standing rule is asked-for work only.
- **Caveats that hold.** One pool, one scorer, one query mix, so these are filter values and **not** hidden-test estimates. The oracle arm reads the true `molecular_formula` for its truth only and never as a query feature. The 936 reachable molecules come from the CV libraries, not `enveda-np-examples`, so ranking given reach on the test's own chemistry may differ. No submission, no Kaggle upload, no leaderboard number: best confirmed board remains exp_061 **0.247**.
- **One cosmetic defect, logged and not fixed:** the final cell printed `verdict INCONCLUSIVE` while `metrics.json` carries `verdict_ceiling: REJECTED` / `verdict_deployable: REJECTED`. `n72.finish` does not read the dual-verdict keys and fell back to its default. The archived metrics are correct; only that log line misleads. **A one-line fix in `src/casmi/next72.py` is not in this change** (asked-for work only) — raise it if the next run's log should read true.
- **This change is ledgers only, no code and no notebook logic:** the executed notebook archived to `executed_experiments/exp_047/exp_047_formula-window_v3__20261107-1928.ipynb`, `executed_experiments/exp_047/results.md` (v3 section added above the v2 one, which is unedited), `experiments/experiments.csv`, root `results.md`, `ideas.md` (idea_114), and this file. `configs/exp_047.yaml` already matched the executed CONFIG exactly and needed no edit. No `src/casmi/` change, so the publish Action republishes nothing.

## exp_018 v3 SUPPORTED: the formula model clears its gate, and exp_047 v3 is built to price it — 2026-11-07

- **exp_018 v3 executed and reviewed (Colab, 13.2 min, tier Better, `casmi26-code` v11 commit `a17707b6bec8`, run `ckpts/exp_018/v3/20261107-0518`).** All 11 code cells ran in order with no traceback. **Unconditional top-5 formula accuracy 0.8235 against the pre-registered gate of 0.50, and enumeration retention 0.9393 against 0.65, over n=4,000 fold-4 report keys** with `enveda-180` excluded. Top-1 0.6678; unconditional top-k 0.6678 / 0.7398 / 0.7788 / 0.8060 / 0.8235 for k=1…5. **SUPPORTED on both gates.** [results](executed_experiments/exp_018/results.md)
- **Per exp_004 scaffold-proxy class, top-5: C1 0.8257 (n=3018) · C2 0.8025 (n=648) · C3 0.8443 (n=334) · NP `enveda-np-examples` 0.8333 (n=12).** Flat across novelty, which is what formula identification should do — it reads composition and losses, not scaffold similarity. Read this as a sanity signal, not a finding. These are **proxies, not the hidden C1/C2/C3.**
- **What fixed v1 was the ENUMERATION, not the model.** v1 scored 4/300 top-5 with **295/300 truncated**; the enumeration now joins a mass-sorted CHNO table against the small S/P/F/Cl/Br table so every carbon count is covered before any candidate cap, and `max_nodes` caps only the right-hand side. Truncation fell to **257/4000 (6.4%)**. Anyone quoting v1's 4/300 as evidence about formula scoring was quoting a budget bug.
- **v3's own contribution is the per-candidate spectral term v1 and v2 lacked.** v1/v2 scored every candidate of a query with the *same* seven spectral numbers, so the spectrum could condition a composition prior but could not say which formula the peaks support. v3 adds a neutral-loss composition subset match at 5 mDa with no hydrogen-shift allowance, **chance-corrected** against the identical computation on the same losses shifted 0.5 Da — because exp_025 measured that loose tolerances plus H shifts let unrelated formulas explain ~95% of fragments. Measured true−decoy contrast **+0.2422** overall (+0.2446 / +0.2374 / +0.2317 by C1/C2/C3), so the term carries signal and is not a size prior dressed as evidence.
- **Leakage checks done on review, nothing found.** The truth formula is joined for labels only and never reaches `fm.candidate_features`; `enumerate_formulas` is never told the answer; `pick_candidates` never inserts it; training slates are capped by `|mass error|`, a model-free criterion; cell 03 asserts train/calibration/report fold disjointness at the molecule level. Training retention 0.9610 of 6,000 keys; best calibration CE 1.06538, falling every one of 6 epochs.
- **The export contract is asserted inside the run, so v2's defect cannot recur silently.** `report_formulas.parquet` is long format `canonical_key` / `formula` / `rank` (+ `log_prior`, `neutral_mass`, novelty, instrument, adduct, is_np), 39,225 rows, and cell 07 calls `formula_window.hypotheses()` on the frame itself — it read **3,988 of 4,000** keys. v2 wrote a single JSON-string column that consumer cannot read at all.
- **MRR@25 is n/a and must not be read as zero.** This notebook emits formulas, not SMILES. exp_047 is what converts a formula restriction into ranking, and **formula accuracy implies no leaderboard score.** Best confirmed board remains exp_061 **0.247**.
- **exp_047 v3 built (not executed) for the deployable arm: `notebooks/exp_047_formula-window_v3.ipynb`.** Three changes, all forced by this run:
  1. `formula_report` `exp_018/v2` → **`exp_018/v3`**. v2's value matched no file because exp_018 v2 never ran, which is why exp_047 v2's predicted arm read 0.0000 / REJECTED / −0.0997 — **a null input that must never be quoted.**
  2. **Cell 04 now reads the hypotheses before it draws, and draws from the intersection of the NP-eligible holdout with exp_018's 4,000 report keys** (`formula_report_keys_only`). exp_018 capped its report below the fold-4 NP-eligible population, so an independent redraw overlaps it only partly and every non-overlapping query would get an **empty** predicted window scored 0.0 — v2's defect returning by a different route. The restriction is a sub-sample of the same population, not a filter on difficulty, and all three arms stay on identical molecules. `max_queries` 2,500 → 4,000 to use the whole intersection; at v2's measured reach (573 of 2,447) that is ~900 reachable against the floor of 300.
  3. **Cell 06 prints ranking given reach itself** (`METRICS['reach']`, with the paired bootstrap on the reachable subset and exp_054's `reach_bar` 0.0203). v2's +0.0173 raw had to be rescaled to +0.074 by hand afterwards; that read is now in the run's own output.
- **exp_047 v2's oracle numbers stand and v2 is not edited** (it has executed): oracle +0.0173 CI [0.0132, 0.0213] raw over 2,447 queries, which given reach is mass **0.426** → oracle **0.500**, **+0.074**, ~3.7× exp_054's NP bar. **That oracle is the ceiling the predicted arm is bounded by.** Cell 00 of v3 is the generated `casmi26-code` loader (rules.md §1.3b): v2's embedded 686 KB cell is what froze Colab's renderer, and §1.3b.8 freezes v2 rather than converting it.
- **What the predicted arm will actually settle.** Top-5 recall 0.8235 and the oracle's +0.074 given reach bracket it: a predicted gain near +0.074 means the formula model is close to done and the lever is real; a gain near zero at 0.82 recall means the ~18% of queries whose window is non-empty but **wrong** cost about as much as the filter buys, and the next move is top-1 accuracy (0.6678) rather than more candidates. Neither outcome is forecastable from the formula accuracy alone.
- **Next action: J merges, the publish Action republishes nothing (no `src/casmi/` change in this PR), then run `exp_047_formula-window_v3.ipynb` on Colab — ~5 min with the v2 pool-formula cache still on Drive.** Read the **given-reach** block first, then `verdict_deployable`. No submission, no merge, no Kaggle upload in this change.
- **Validation of this change:** `tools/casmi_code.py check` passes, `notebook-precheck` reports **0 errors, 0 warnings**, and `tests/test_no_hashing_rule.py` passes (55 passed, 2 skipped). The full `pytest tests/ -q` could not run in this container — it has no `rdkit` or `torch` — but **no `src/casmi/` module is touched by this change**, so the suite is unaffected. Ledgers updated: `executed_experiments/exp_018/results.md`, `experiments/experiments.csv`, root `results.md`, `ideas.md` (idea_061 closes as SUPPORTED, idea_114 stays open on the deployable arm), `configs/exp_018.yaml` (was stale at v2 with the wrong folds), `configs/exp_047.yaml` (was stale at v1).

## exp_070 Better replay versioned to v2 — 2026-11-06
- **Source-only reproducibility fix, NOT executed:** `notebooks/exp_070_combined-real-synthetic-fingerprint_v2.ipynb` replaces the old unversioned Good-default notebook. Version is `v2`, default tier is Better, source pinned to completed exp_069 `v1/20261106-0247`; requires >=9,000 valid spectra, >=900 held-out report identities, and >=1,200 steps/arm. Header includes a Changelog.
- **Historical evidence unchanged:** exp_070 Good and Better were executed under modified v1 settings. Better recorded 9,991 synthetic, n=900, and NP real-extra +0.02184 MRR below the +0.03 gate. A v2 rerun and Drive contents were not independently validated. The exp_069 synthesis notebook itself still needs its separately versioned recovery-code fix.
- **No PR merge or Kaggle submission.** This update changes source control and static tests only, not model weights or reviewed results.

## exp_070 Better reviewed: real extra helps NP ranking modestly; synthetic not helpful in tested mix — 2026-11-06 UTC
- **Uploaded executed notebook:** `exp_070_combined-ms2-multisource__20261106-0506.ipynb` (Colab, `casmi26-code` v9 commit `22be9a59a5a1`), Better tier **1,200 steps/arm**, all four arms completed in **10.67 min**, all nine code cells executed in order without traceback. Run `ckpts/exp_070/v1/20261106-0455/`; Colab prints successful Drive archiving (Drive files not opened independently).
- **Training data:** CASMI26 1,510,269 source spectra across 164,512 training structure identities; deduplicated eligible MassSpecGym 13,366 rows / 5,055 keys; GLACIER-derived COCONUT 9,991 usable structures (306 overlap permitted measured-training identities). exp004 fold4 withheld from optimizer and fold3 used for checkpoint selection only; upstream GLACIER training-identity exposure remains unverified.
- **NP heldout n=48 MRR@25:** base **.09215**; +MassSpecGym **.11399** (Δ **+.02184**, paired CI95 **[+.00213,+.05164]**); +GLACIER **.08786** (Δ **−.00429**, CI crosses zero); +both **.09696** (Δ **+.00481**, CI crosses zero). **All +.03 NP winner gates FALSE.** Full report n=900, only 119 structurally reachable (13.22%); all-query base **.015294**, +real **.017364** (Δ+.002070 CI [.000768,.003664]). exp004 novelty-proxy strata 667/147/86 do **not** measure hidden C1/C2/C3 class scores.
- **Verdict:** source-integrity, four-arm training and validation pipeline supported; **accuracy hypothesis INCONCLUSIVE at +.03 threshold**. Real-extra shows positive unadjusted NP improvement but does not clear threshold; synthetic-only and both add no demonstrated incremental gain under 20–30% source mixing. Single seed, 48 NP, limited reach; no leaderboard score or production uplift claimed.
- **Reproducibility warning:** executed Better notebook changed tier CONFIG while retaining `revision='v1'`; project's notebook-building rule requires a versioned `_v2` + Changelog. The source-only v2 fix is now on main (PR #161), but was not executed and does not retroactively reversion this historical v1 run. Do not overwrite the archived execution. Next valid training ablation should address small synthetic mixture, e.g. real-majority ≤5–10% synthetic, or synthetic pretraining then measured fine-tuning, with multiple seeds. At this review's date Qwen exp_071 Good was only unblocked for model-wiring smoke, not a fair accuracy verdict; exp_071 v2 Better was subsequently executed and reviewed separately. GitHub review PR #156 includes both Good and Better ledger entries.

## exp_070 Good executed: four-arm data/training pipeline passed, NP gain NOT established — 2026-11-05
- **Executed uploaded Colab notebook:** `exp_070_combined-ms2-multisource__20261106-0451.ipynb`, code `casmi26-code` **v9** commit `22be9a59a5a12ba649fea79f7b378978a879d619`, Good tier; cells 00–08 executed in order, no errors, 11.4 minutes wall. `ckpts/exp_070/v1/20261106-0441` contains reported metrics, four model best checkpoints, paired fold4 reports and filtered extra/synthetic data; Drive archive printed results/notebook success (Drive files not independently read).
- **Four arms (60 matched steps, same init):** CASMI26 base; plus eligible/deduped MassSpecGym; plus GLACIER-synthetic COCONUT; plus both. Exp_069 Better *available* 9,991 valid synthetic spectra, but Good `synthetic_cap=100` admitted **only 100** synthetic structures. After identity controls, source rows: base **1,510,269**/164,512 keys; MassSpecGym **13,366**/5,055 keys (from 176,670 exp055 eligible, source/cap dedupe); synthetic **100**, 5 overlap permitted train keys. Holdout fold4 excluded from training, fold3 used only for calibration; no hidden test labels.
- **Heldout NP MRR@25** n=48 (full report n=50): base **0.10058**; +real **0.10959**, gain **+0.00901** CI95 **[−0.00425, +0.03226]**; +synthetic **0.09782**, gain **−0.00276** CI95 **[−0.01400, +0.00795]**; +both **0.10850**, gain **+0.00792** CI95 **[−0.01188, +0.03396]**. All winner gates **FALSE** (target ≥+0.03 with CI lower bound positive). C1/C2/C3 novelty proxy counts **40/6/4**: **not measured hidden classes and C2/C3 are badly underpowered**. No leaderboard result. **Verdict INCONCLUSIVE for accuracy, SUPPORTED as smoke**; this does NOT justify adopting/suppressing synthetic training.
- **Historical next step:** create versioned `exp_070 ... _v2.ipynb` with Changelog for Better (≥9,000 valid exp069 synthetic, ≥1,200 steps/arm and ≥900 report keys). The Better v1 run was later reviewed above; the v2 source is now on main but has not been rerun. `exp_071` Good may now run to test Qwen wiring against this completed exp070 Good run, but **do not treat 60-step comparative MRR as a meaningful Qwen benchmark**. Pretrained Qwen still prohibited pending provenance review; FRIGID parked.
- **Ledger review pending J:** `executed_experiments/exp_070/results.md`, `experiments/experiments.csv`, `ideas.md`, root `results.md` updated on a review PR, no code/experiment uploads.

## exp_071 v2 Better completed with corrected exp070 Better upstream — 2026-11-06 UTC
- **Executed user-uploaded notebook:** `exp_071_qwen3-ms2-substructure__20261106-0624.ipynb`, all code cells 00–08 executed in order without traceback, 10.2min total (2.3min GPU train), `casmi26-code` v9 commit `22be9a59a5a1`, Drive output `ckpts/exp_071/v2/20261106-0615/`. Drive archival reports success; actual Drive files not independently opened.
- **Previously broken v1 upstream selection FIXED:** exp071 v2 `tier='Better'` explicitly loads exp070 `20261106-0455` Better, and checked fingerprint-control `steps=1200`, `synthetic=9991`, `report=900`, same exp004 fold4 report and fold3 calibration. 13,366 eligible deduplicated MassSpecGym extra observed rows; training identities separate from report/calibration.
- **Model:** scratch Qwen3 (6,269,952 params) predicting RDKit MACCS167 bits from 0.25Da numeric m/z bins with max48 peaks; 1000 steps batch32 (60% base/20% real extra/20% GLACIER), best calibration MRR **.125067 at step1000** after .1050/.1094/.1155 at step250/500/750; convergence unverified. No pretrained Qwen model/tokenizer, NIST or FRIGID.
- **NP heldout n48:** Qwen **.101672** vs exp070 Better real-extra (strongest NP control) **.113989**, **Δ−.012317 CI95 [−.064845,+.038719]**; vs base .092150 Δ+.009522 CI crosses0; vs combined .096962 Δ+.004709 CI crosses0. **All +.03 NP winner gates FALSE**. All900 Qwen **.018933** vs real-extra **.017364**, Δ+.001570 CI [−.004261,+.007675] crosses0; only 119/900 structurally reachable (NP 47/48). Novelty class **proxies** C1/C2/C3 n667/147/86, NOT hidden labels; proxy C2 Qwen .006706 vs extra real .010980, gain −.004274 CI crosses0. No public leaderboard score.
- **Verdict:** training and setup now **SUPPORTED**, comparative accuracy **INCONCLUSIVE_OR_NEGATIVE**. Matched upstream data/evaluation is not matched learning budget: Qwen1000 vs fingerprint1200 steps and MACCS vs Morgan objective. Do not ship or scale Qwen on these results. Main path remains leak-safe integration of exp046/050 scores into production learned ranker. Ledger review PR #158 includes v1 and v2, notebook fix in PR #159 (user to merge).

## exp_071 Qwen3 scratch model trained, but Best-tier comparison used exp_070 Good — 2026-11-06 UTC
- **Reviewed executed notebook:** `exp_071_qwen3-ms2-substructure__20261106-0512.ipynb`, `casmi26-code` v9 commit `22be9a59a5a1`, Colab GPU, 3k steps ×32, 6,269,952 parameters and 11.65min end-to-end. All code cells 00–08 succeeded, checkpoint and archives printed under `ckpts/exp_071/v1/20261106-0501/`. No pretrained official Qwen model, weights or tokenizer; random-init Transformers Qwen3 architecture, own RDKit MACCS targets, no NIST or FRIGID.
- **Critical silent setup mismatch:** although `CONFIG['tier']='Best'`, `CONFIG['upstream_070_run']=None` selected `exp_070/v1/20261106-0441` **Good** (100 synthetic, report 50, base fingerprint 60 steps), NOT `exp_070/v1/20261106-0455` **Better** (9991 synthetic, report 900, fingerprint baseline 1200 steps). Qwen ran from ~05:01 while exp070 Better was still in progress until ~05:06, so latest-complete selection fell back to Good. No minimum source/report gate catches this. This is an **invalid experimental comparator**, not an error during Qwen optimization.
- **Qwen NP n48 MRR@25 .121311**, vs Good base .100579 (Δ+.020732 CI95 [−.024427,+.069630]) and Good both .108496 (Δ+.012815 CI95 [−.025222,+.056489]); C2/C3 novelty-proxy n6/4, all decision gates false. Best calibration MRR .17749 at step 3000, steady improvement vs step500 .1317. These are NOT a verified gain over exp070 Better real-extra nor shipped LB .247.
- **Source imbalance:** Best 96,000 sampled spectra at 60% base/20% MassSpecGym/20% GLACIER; ~19,200 synthetic draws from just 100 molecules (~192 per source molecule), increasing repetitive exposure. Current Qwen input bins 0.25Da, keeps 48 peaks, targets MACCS167 not candidate pairwise ranking, so model capacity/structure discrimination may also be limited.
- **Verdict:** scratch Qwen training/archiving SUPPORTED; Best-tier comparative claim **INVALID_SETUP** and accuracy **INCONCLUSIVE**. Before scaling, create versioned v2 with Changelog and `upstream_070_run='20261106-0455'`, assert min 9000 source spectra and min 900 report rows and include exp070 Better `report_real_extra.parquet` as comparator; run multiple seeds and a true same-slate NP ranking test. Existing exp046/050 integration remains higher priority for 0.4 target. Review PR pending J; no merges or submissions.


## exp_070 + exp_071 built: combined real/synthetic MS/MS and scratch Qwen3 spectral model — 2026-11-05
- **Draft stacked PR #152** (against open PR #147, not main): `notebooks/exp_070_combined-real-synthetic-fingerprint.ipynb` and `notebooks/exp_071_qwen3-spectrum-substructures.ipynb` plus `src/casmi/combined_train.py`, `src/casmi/qwen_spectra.py`, tests, generated module inventory, CI, and [run order](docs/EXP070_071_RUN_ORDER_2026-11-05.md). **No full Colab execution, new Kaggle Dataset upload, leaderboard submission, or PR merge performed.**
- **exp_070 (Colab A100):** exactly four matched-step own Morgan-2048 models: (A) CASMI26 train, (B) + exp_055 eligible/deduplicated MassSpecGym measured spectra, (C) + exp_069 GLACIER-synthetic COCONUT, (D) + both. Source-balanced sampling means small extra sources are actually seen. Frozen exp_004 fold4 reports, fold3 calibration; all new training pairs exclude these identities. Writes per-C1/C2/C3-proxy, NP and overall MRR@25 and paired bootstrap intervals against A on *the same heldout candidate pool*. exp_069 **CORPUS_READY** is a hard prerequisite; Good >=50 synthetic, Better >=9000.
- **exp_071 (Colab A100/L4):** a **small newly initialized Qwen3ForSequenceClassification architecture**, deterministic quantized MS/MS tokens (m/z, neutral loss, intensity, adduct) and our own RDKit MACCS-167 labels, BCE multi-label training with base/extra/GLACIER source mix. Compares its exact-candidate MRR@25 with exp_070 A and D on exactly the same report molecule IDs/pool. **No pretrained Qwen weights or tokenizer or external training corpora**; official weights require checkpoint-level NIST-gradient-path, rights and reproduction review before any usage. This is *scratch Qwen3 architecture training*, not pretrained Qwen fine-tuning or a natural-language SMILES-answer model.
- **Validation state:** official loader-generator parity, notebook semantic precheck, Python/nbformat and in-repo data-leak/encoding regression tests pass. A Qwen3 tiny-model CPU forward+multi-label BCE backward smoke passed using pinned Transformers 4.57.3 + CPU PyTorch 2.8.0; GPU Colab and finished training still unverified. The existing direct GLACIER exp_065 public LB **0.229 user reported** remains rejected; simulation-as-training is a distinct hypothesis.
- **Strict run chain:** J merges #147 → its code Dataset publishes; J merges #152 → new code Dataset publishes; exp_069 Good→exp_070 Good→exp_071 Good. Run independent exp_053 Kaggle/exp_067 CPU/exp_068 CPU/exp_066 separate GPU concurrently as resources allow. Better-tier behavioral revision must be versioned as _v2 before execution. No FRIGID or NIST assets, no hidden test answers.


## User-reported exp_065 public LB 0.229; C2/C3 notebook build PR #147 — 2026-11-05
- **exp_065:** J reported **0.229 public LB** on 2026-11-05. This is **−0.018** against exp_061 public LB 0.247 and **−0.019** vs 0.248 best. **Reject exp_065 production adoption**, keep the exp_061 baseline until an independently scored submission beats it. The precise Kaggle version and executed output have **not been returned/archived** here; mark the 0.229 as *user-reported*, not verified by an API or an executed notebook.
- **PR #147 notebooks built (not executed):** `exp_066` real additional MassSpecGym spectrum ablation (Colab GPU); `exp_067` C2-specialist LightGBM vs exp_060 on exact exp_059 slates (Colab CPU); `exp_068` pool-absent NP transformation proposal exact-reach pilot (Colab CPU); `exp_069` COCONUT→GLACIER synthetic-spectrum generator (Colab GPU, first Good smoke). Run matrix: [docs/C2_C3_NOTEBOOK_RUN_ORDER_2026-11-05.md](docs/C2_C3_NOTEBOOK_RUN_ORDER_2026-11-05.md).
- **Validation:** official generated cell-00 consistency check and notebook-precheck each 0 errors/0 warnings; Python syntax + nbformat 4.5 schema checks; new C2/C3 helper CPU tests passed after fixing mutation valence and the test's seed-mass threshold. CI status must remain green on the final PR commit; full Colab/Drive/GPU execution still untested.
- **Blockers raised:** GitHub #148 = no demonstrated OOF 046-final/050 per-candidate features for true C2 multimodel v3 (leak-control); #149 = exp_051 archived separate source needs porting to the canonical loader. Neither blocker is bypassed. No FRIGID data, weights, code or checkpoints are used. **exp_053 Kaggle forward-comparison notebook remains an existing, separately ready leaderboard probe**; its dataset v1 was already published. No new `submission.csv` generated by these Colab notebooks.

## C2/C3 0.450 sprint: evidence integration now, own generation in parallel — 2026-11-04
- **Historical planning snapshot (2026-11-04):** subsequent exp_069/070/071 executions and reviews above supersede the initial statements that augmentation remains untested.
- **User priority:** reach public LB **0.450** as quickly as a reproducible, compliant experiment allows; last *confirmed* own scored notebook is **exp_061 0.247**. Existing exp_065 GLACIER is not yet scored in the repo. The +0.203 gap demands **new discrimination and eventually new exact structures**, not fusion-coefficient tweaks. Full plan: [docs/C2_C3_FAST_PATH_TO_045_2026-11-04.md](docs/C2_C3_FAST_PATH_TO_045_2026-11-04.md).
- **Do C2 immediately:** exp_053a has already published `casmi26-forward-comparison-v1` v1, so `exp_053` Kaggle replacement experiment is **READY, unscored**; idea_127's "blocked on upload" text is outdated. Compare its results with exp_061 and stage an ensemble preserving the library/ranker baseline. Integrate previously trained 046-final inverse and 050 forward fragment evidence into a **leak-safe** 32-feature exp_060 LightGBM ranker v3 on the fixed deep slate; add deployable formula/fragment confidence and conditional GLACIER scores only as validated columns. Do not train v3 on scores from 046/050 models that saw those same molecular identities; cross-fit upstream weights or use demonstrably disjoint calibration/model groups.
- **Real-spectra ablation first:** exp_055's **~176,670 permitted MassSpecGym rows** include only **78 structurally new molecules** and may have duplicates with train; the value of extra *measured spectra* was **never tested**. Identity-disjoint dedupe/balanced source ablation precedes the GLACIER 10k→50k COCONUT synthetic pilot. Neither the synthetic pilot nor a MIST-like retrain is a result yet.
- **C3 immediately, but no FRIGID assets:** build a pseudo-C3 challenge with all correct identities truly absent from the frozen pool and from our own training sources. Run the existing, unexecuted exp_051 assembly against exp_020 v2 edits; add controlled NP biosynthetic mass-shift transformations with fragment localization. Measure **exact-structure** recall@25/@100 and generated-only MRR@25, not formula-only hits. Promote generated candidates into top ranks only after tested evidence and C1/C2 preservation. Research FRIGID's published fingerprint+formula → structure-only decoder → forward-model refinement **method** only; no FRIGID weights, data, code or checkpoints, and no checkpoint-compliance project until J reopens it.
- **Class-share arithmetic, not a forecast:** conditional 16/45/39 and C1~0.93, targets C2=0.60 plus C3=0.08 imply LB~0.450; alternatively C2~0.669 without C3. Neither class share nor target score is measured on hidden labels. Stage actual scored LB milestones 0.30/0.35/0.40/0.45.
- **Status:** planning/ledger update only, no notebook build, model training, new dataset attachment or scored submission. Draft PR authored for J review; no agent merge.

## Historical C3 roadmap — SUPERSEDED by C2/C3 0.450 plan (2026-11-04)
- **Plan (not executed):** [docs/C3_GENERATION_PLAN_2026-11-04.md](docs/C3_GENERATION_PLAN_2026-11-04.md). Two parallel experiments: (A) new structure generation via official corrected FRIGID against existing unexecuted exp_051 assembly and measured exp_020 local edits; (B) a stronger spectral fingerprint/ranking model trained with matched ablations of exp_055's ~176,670 permitted (not necessarily distinct) extra measured spectra and GLACIER-generated COCONUT/approved-PubChem synthetic spectra. Keep a separate baseline, true-formula *oracle only* diagnostic, and a fully deployable inferred-formula arm.
- **Compliance gate:** Official FRIGID checkpoint clearance was conditional on public training code/data (host 744556); FRIGID code is Apache-2.0. The revised MIST implementation has MIT code and reproducible training recipes, but the Zenodo October-2026 released model-file redistribution license is **not yet verified** and its model checkpoints are not approved for use by this plan. Audit MIST, ICEBERG, SAFE and token-model dependencies before introducing any new weights; otherwise train our own using eligible sources. NIST and competitor-trained artifacts remain forbidden. The older FRIGID test-formula-informed synthetic encoder must not be used.
- **Evaluation gate:** held-out exact connectivity recall@25/@100, generated-only MRR@25, baseline-preserved C1/C2, molecule-level bootstrap CIs; read pseudo-C3 as *simulation*, not a measured hidden C3 class. Pre-register reach@100 ≥0.15 and standalone pseudo-C3 MRR@25 ≥0.08 for expensive scaling; no claims those targets are achievable. Kaggle GPU ≤9h, Internet OFF, published asset datasets/version pins before any submission.
- **No build or data download performed** as part of this documentation; no new model weights licensed, trained, packaged or submitted.

## exp_065a GLACIER GO; exp_065 Kaggle GPU rerank built — 2026-11-04
- **exp_065a executed on Colab L4:** GLACIER inference succeeded after adding the missing PyG `torch_scatter` wheel and requiring `--sparse-out`; a separate sparse-HDF5 export recovery fixed the broken 0-worker reader. The 40-molecule / 9-decoy-each feasibility gate returned **MRR@10 0.6468** (random 0.2929; GO bar 0.4000), 0 missing and 0 zero predictions. The corrected runner, packed Python 3.11 GPU environment and official **MassSpecGym-trained** GLACIER checkpoint were published privately as **`casmi26-glacier` v1**. These are values from J's uploaded executed Colab notebook, **not** a Kaggle LB result.
- **exp_065 built, not executed:** `notebooks/exp_065_glacier-rerank.ipynb`, Kaggle GPU / Internet OFF, uses the exp_061 v2 **0.247** learned-order candidate lists unchanged as the baseline. For eligible [M+H]+ molecules without high-confidence Layer A library hits, score their 25 candidates with GLACIER and blend `z(-rank) + 0.55*z(GLACIER cosine)`. The test parquet has no train-style collision energies; fixed predictions at 20 and 40 eV are a documented approximation, not measured CE. Per-molecule baseline fallback for unsupported/incomplete/flat predictions. Chunked, resumable and monitored GPU inference with an early 8h budget probe; expanded environment kept isolated from RDKit 2026.03.3 main Python.
- **Submission guard:** `submission_baseline_exp061.csv`, `submission_control_exp028.csv`, `submission_candidate_glacier.csv` are preserved; `/kaggle/working/submission.csv` is written **only** when a valid candidate changes an ordering. Attach six private datasets incl. `casmi26-glacier` v1 plus the competition data. **No automatic leaderboard submission.** Compare new LB to exp_061 0.247 and overall best exp_053 0.248. The predicted 0.260 is speculative.

## exp_053a RAN: `casmi26-forward-comparison-v1` version 1 published (2026-11-04 18:18, 0.76 GB, 12 files match the meta, 50 s upload)

## exp_053 ready for Kaggle (v2 + publisher exp_053a); ranker v3 (exp_062) designed — 2026-11-04
- **exp_053a (Colab CPU, ~10–40 min):** unpacks exp_052's ZIP from Drive, checks every file against
  `comparison_meta.json` and publishes the private Dataset `casmi26-forward-comparison-v1` with the
  Kaggle API. Each packaged `*.zip` is uploaded as `*.zip.bank`, because Kaggle unpacks ZIPs and
  exp_053 reads `saved_fragments.zip` as a ZIP.
- **exp_053 v2 (Kaggle T4, Internet OFF, est. 2–6 h):** new cell 02b copies the package to local disk
  under its original names (restoring `.bank`, or rebuilding the ZIP if a browser upload left a folder),
  checks every size against the meta, and points `input_root` at that copy. Tested locally on both
  layouts. Nothing else changed. Attach `casmi26-forward-comparison-v1` + `casmi26-wheels` + the
  competition data only. Dry run first; `write_submission=True` needs integer `dataset_versions`.
- **exp_053 is the replace shape** (046-final + 050 forward evidence, no ranker-b), so a score below 0.247
  is not evidence against forward evidence. The ensemble shape is folded into exp_062 rather than built twice.
- **exp_062 (ranker v3) design, not built:** score every exp_059 slate candidate with the 046-final
  inverse models and the 050 forward model and add them as feature columns; retrain LambdaRank.
  **Leak rule found today:** 046/050 kept all NP identities out of supervised training, so the NP arm is
  clean, but their 6,000 training identities come from train and can overlap exp_059's fold-4 molecules.
  v3 must load those identity lists from Drive and drop them from v3's training and report halves.
  Needs the 046/050 scoring code ported from `submission_comparison_20261028/src/casmi` into `src/casmi`
  (published via casmi26-code) and a matching Kaggle inference notebook (exp_063).

## exp_061 SCORED: public LB 0.247 (sub-1104-1), new nominal best — 2026-11-04
- Champion + exp_060 `ranker_v2` learned order: **0.247** vs 0.244. That is +0.003, under one
  molecule, and exactly the prediction. 0/400 fallbacks, 22 min on Kaggle CPU.
- **Read:** the hidden set does not behave like the NP not-in-library arm (that predicted ~0.26),
  and the in-library cost did not dominate either. Re-ordering the same candidates, learned or hand
  tuned, is worth about +0.003 (exp_057, exp_061).
- **Decision (pre-registered in the header):** the learned ranker is the base. Every next step adds an
  evidence column or a candidate source to it: idea_127 (submit exp_053 in replace and ensemble
  shapes, blocked on J's upload of `casmi26-forward-comparison-v1`), then idea_128–131.

## exp_061 v2: ready to submit — 2026-11-04
- v1 dry run on Kaggle passed: 40 min, 0 of 400 fallbacks, both files full-25, 400 molecules
  re-ordered, 0 new leaders (expected: the visible test is in-library), projected 0.82 h.
- v2 fixes cell 07: a recursive glob matched `ranker_meta.json` twice under Kaggle's
  `datasets/<user>/<slug>/<slug>/` layout. It sets `write_submission=True`, the reviewed CV record
  (exp_060), `predicted_lb` 0.247, and Dataset versions as "latest as of 2026-11-04", because the
  exact numbers were not read from the Input panel.
- **Next (J):** import `notebooks/exp_061_evidence-ranker-submission_v2.ipynb` on Kaggle, attach
  the same five Datasets plus the competition data, then Save Version and submit. Tag `sub-1104-N`
  and fill in the LB in experiments.csv.

## exp_061 built: ranker_v2 on Kaggle (publisher + offline submission), both run end to end here — 2026-11-04
- **exp_061a (Colab, ~2 min, CPU):** copies exp_060's `ranker_v2` from Drive, with its meta and a
  LightGBM 4.6.0 wheel, into the private Kaggle Dataset `casmi26-evidence-ranker`, and records the
  version number. Tested with a stand-in Kaggle API on both the create and the new-version paths.
- **exp_061 (Kaggle, offline, CPU ~35–75 min):** exp_058's champion code path kept verbatim as the
  control, plus exp_060's learned order as the single change. It builds the same slate as exp_059
  and pads with the champion's padding. Each molecule falls back to the champion on any error,
  and the whole file falls back if validation fails.
- **Attach:** casmi26-code, casmi26-wheels, casmi26-exp004-keys, casmi26-ranker-b,
  casmi26-evidence-ranker, plus the competition data.
- **Run end to end here** against a mock `/kaggle/input` with every Dataset in its real format (a
  real `casmi26-code` bundle, the real RDKit wheel, a ranker Dataset from `export_dataset`, the
  exp_004 key cache, the evidence Dataset with the LightGBM wheel, competition-shaped parquets):
  - The learned slate's champion list matched the champion on 24 of 24 molecules, with 0 fallbacks.
  - Both files validated full-25.
  - The LightGBM path was tested with 4.5.0 preinstalled: it installs 4.6.0 from the Dataset
    before any import.
- **The DreaMS test was re-audited before moving on** (see the chat summary). It is valid for what
  it tested (SSL embeddings as similarity features). One use was not tested: the answer in a
  not-in-library row has no library spectra, so DreaMS could never score it directly.
- **Next step is J's:** run exp_061a on Colab. Attach the new Dataset and do a dry run of exp_061
  on Kaggle (`write_submission=False`). Then fill `dataset_versions`, `reviewed_cv_record`
  (exp_060) and `predicted_lb`, set `write_submission=True`, and submit.

## exp_060 RAN: ranker v2 NP-ONLY (ships to Kaggle); DreaMS SSL features REJECTED — 2026-11-04
- Colab A100, 24.3 min, code v5. In-session cells 08d (checkpoint class names) and 09b (pickle
  saves) were added; both fixes are now in PR #140.
- **A, ranker v2: NP-ONLY.**
  - Report half +0.0026 [−0.0015, 0.0070]; NP +0.0176 [−0.0066, 0.0467].
  - **NP not-in-library +0.0572 [0.0088, 0.1171]** clears the bar.
  - It trades in-library rank (NP 0.861 → 0.810) for not-in-library rank (0.390 → 0.447).
  - Per the pre-registered rule, **exp_061 ships `ranker_v2` to Kaggle** as the board probe of
    which population the test resembles.
- **B, DreaMS: REJECTED.**
  - −0.0007 on the report half; −0.0319 [−0.0698, −0.0021] on NP not-in-library.
  - Alone it is weaker than entropy Layer A (in-library 0.810 vs 0.886; analog Tanimoto 0.200 vs
    0.210).
  - Real weights confirmed: smoke cosine 0.122, 310,708 spectra embedded in 4.8 min.
  - DreaMS stays off the submission path. Revisit only as an encoder initialisation (idea_076).
- **Standing signal:** the plain ranker alone still beats every learned order on not-in-library
  rows (NP 0.4745 vs v2 0.4471). The learned models do not yet route as well as "trust the ranker
  when the answer is not in the library".
- **Correction:** I blamed the parquet failure on a pyarrow upgrade. The run printed pyarrow
  21.0.0 both in memory and on disk, so that was wrong, and I could not reproduce the failure
  here. Most likely another Arrow copy loaded by a DreaMS dependency (pyopenms is the suspect).
  The pickle save is what fixed it. PR #140's no-upgrade installer is still a sound safeguard but
  does not address this.
- Review: `executed_experiments/exp_060/results.md`.

## exp_060 v2: pinned to casmi26-code v5, whole notebook run against real DreaMS — 2026-11-04
- v1's Colab run stopped five times in cells 08–09 on DreaMS mismatches I could not test from here:
  matchms rename, API entry point, torch 2.6 safe loading, DreaMS's own pickled classes, and the MGF
  reader breaking on pandas 3. J's fork of DreaMS (`jcrawf3494/DreaMS`) made it installable in this
  session, and every fix is now in casmi26-code **v5** (PR #138).
- **v2 pins cell 00 to v5**, so a session cannot load older code again. Cells 05–15 were run end to
  end here against the real DreaMS package, with a full-size replica checkpoint built from
  `pre_train.sh` (random weights, so the run checks the code path, not the embeddings), on the
  synthetic world. Part A ships v2 as NP-ONLY, unchanged. Remaining unknown: the real
  `ssl_model.ckpt` file, which the same training code saved.
- J: delete any v1 drop-in cells; run v2 fresh.

## exp_059 RAN (REJECTED at +0.02); exp_060 built: ranker v2 + DreaMS — 2026-11-04
- **exp_059 v1, Colab T4, 35.4 min.** The gate reproduced exactly (0.1952 / 0.8871 / 0.1185).
  - **Report half:** model vs gate +0.0037 [0.0004, 0.0073], not-in-library +0.0080
    [0.0008, 0.015]. Real, but 5x under the bar.
  - **NP arm (48):** +0.0133 [−0.0012, 0.0274], not-in-library +0.0246 [−0.0066, 0.0532].
  - **The deeper slate works for reach:** NP not-in-library 0.708 → 0.833, report 0.220 → 0.241.
  - **The model under-uses it:** the ranker alone beats it on not-in-library rows (report 0.1305;
    NP 0.4745 vs model 0.4146 vs gate 0.3900). Two causes in the outputs:
    1. **In-library-heavy training.** Only groups that contain their answer train, so ~770
       in-library vs ~600 not-in-library groups trained it, against a 0.16 : 0.45 target.
    2. **Early stopping read ndcg@1**, because LightGBM sorts `eval_at`; it stopped at 40 trees.
  - Review: `executed_experiments/exp_059/results.md`.
- **exp_060 built (Colab L4 High-RAM, Better ~1–2 h), reusing exp_059's saved slates** (no Layer
  A recompute).
  - **Part A, ranker v2:** class-share group weights (`evidence_ranker.scenario_weights`) and
    ndcg@25-only stopping. Scored vs gate and vs v1. Saved to `part_a.json` before any DreaMS step.
  - **Part B, DreaMS:** `ssl_model.ckpt` ONLY. `embedding_model.ckpt` is refused by name.
    - Code installed `--no-deps` from GitHub, adding only the imports it reports missing; torch and
      rdkit are asserted unchanged. The checkpoint is fetched once from Zenodo into Drive
      `assets/dreams/`.
    - The embedder adapts to the installed API's signature and smoke-tests on real spectra, so an
      API mismatch stops at cell 09 with the listing.
    - Five features: best cosine to each candidate's library spectra from another library, plus
      rank, top, gap and presence. The answer is removed in the not-in-library scenario.
    - v2 vs v2 + DreaMS on the same molecules and split. Diagnostics: a DreaMS-alone order, and
      analog quality (Tanimoto of the answer to the top-1 hit, Layer A vs DreaMS).
  - **Decision:** exp_061 (Kaggle) ships v2 + DreaMS only if it adds over v2 and clears the gate;
    else v2 if v2 clears; else no Kaggle step.
- **Infrastructure:**
  - **Old stamped notebooks are FROZEN** (rules §1.3b.8 tightened). `stamp.staleness` now judges
    cell 00 only against itself (a hand edit, or a missing import), never against today's src. A
    `src/casmi/` edit no longer turns every old notebook stale. Tests updated; no notebook changed.
  - `dreams_ssl` is registered in `REGISTERED_ASSETS`, mirroring the §7 ✔ row.
  - REBUILD_PLAN renumbered: exp_060 is v2 + DreaMS, exp_061 is Kaggle inference.
- **Checked here:** exp_060 precheck 0 errors. Cells 05–15 ran end to end on a synthetic world:
  exp_059's cells built the upstream run, with a fake DreaMS API. New tests: `test_dreams_channel.py`
  (11) and evidence_ranker weights / helpers (+6).
- **Next step is J's:** merge, then run `notebooks/exp_060_ranker-v2-dreams.ipynb` on Colab L4 or
  A100 High-RAM, tier Better. Part A prints in ~10 min. If cell 09 stops on the DreaMS API, send
  me its printout.

## Rebuild started: docs/REBUILD_PLAN.md, and exp_059 (learned evidence ranker) built — 2026-11-04
- **Nothing was run.** One plan doc, one new module (`casmi.evidence_ranker`, 14 tests), one
  notebook, one idea row (idea_125). The first notebook on the new loader cell 00 (rules §1.3b),
  which mounts Drive first (§1.3d).
- **The plan (J: "Lets rebuild").** One learned evidence ranker decides the order, and every other
  component becomes a feature column or a candidate source. Build order: exp_059 ranker → exp_060
  Kaggle inference (first board read) → exp_061 exp_046/exp_050 features → exp_062 DreaMS →
  exp_063 PubChem with a documentation prior → de novo last. Each step's bar is +0.02 weighted
  CV, with the NP arm reported beside it. **exp_056 is folded into exp_061; exp_053 and the old
  queue are shelved.**
- **exp_059 (Colab T4 High-RAM, Better ~60–100 min).** It uses exp_057's exact split, so the gate
  must reproduce exp_057's 0.1952 / 0.8871 / 0.1185 within 0.005, else INCONCLUSIVE.
  - **Slate:** ranker top 100 by prior-adjusted score ∪ Layer A top 50 ∪ the champion's own 25,
    so the slate is always a superset of the champion's candidates.
  - **Features (32):** fingerprint score/z/rank/gap with and without λ, Layer A sim/rank/gap/top,
    mass error, source, formula composition, isomer group and rank, own fragment share.
  - **Training:** LightGBM LambdaRank on exp_057's calibration half plus 700 more fold-4 molecules
    per class. Every `enveda-np-examples` molecule is excluded from training.
  - **Verdict rule:** SUPPORTED at +0.02 with CI > 0 → exp_060. NP-ONLY if only the NP arm clears
    → exp_060 anyway. Otherwise REJECTED.
- **Checked here without Colab:** precheck 0 errors. Cells 05–14 ran end to end on a synthetic
  world (fake pools, real RDKit, real LightGBM). The dry run caught two bugs, both fixed: the
  slate missed the champion's nearest-mass filler, and `fit` failed on an empty validation set.
  Full suite 670 passed, 2 skipped.
- **Stamp test changed, no notebook changed:** `test_experiment_design_repairs` compared old
  notebooks with the whole current package, so any new module failed it. It now uses
  `stamp.staleness` (each notebook against the modules it carries), the precheck's own check
  (§1.3b.8: old notebooks are never re-stamped). `src/casmi/README.md` regenerated with
  loader-era wording.
- **Caveat to read the result with:** in the not-in-library scenario the answer is always an
  external (COCONUT) structure, so the model learns a source preference from the CV mix. Training
  groups are ~22:78 in-library to not-in-library against the board's assumed 26:74, so roughly the
  right mix, but the NP arm is the check.
- **Next step is J's:** merge the PR (the Action publishes the new module), then run
  `notebooks/exp_059_evidence-ranker.ipynb` on Colab T4 High-RAM, Better.

## exp_057 RAN: RRF and gated isomer swaps REJECTED; exp_058 is not submitted — 2026-11-04
- Colab GPU, 16.8 min (estimate 35–60). It reproduced exp_030's baseline exactly (0.8949 / 0.1018).
  On the report half, weighted 0.16 in-library + 0.45 not-in-library: **A** RRF vs gate +0.0001
  [−0.0011, 0.0013]; **B** gate+swaps +0.0004 [0.0000, 0.0008]; **C** RRF+swaps vs RRF +0.0005
  [0.0001, 0.0010]. All three are below the 0.005 bar. `submit: false`, so the gate stays.
- **What it settles:** re-ordering the champion's existing candidates is exhausted. RRF changes
  rank 1 on only 1.2% of rows, and the swaps are real (CI above 0) but worth thousandths.
- **Secondary:** on not-in-library rows the ranker alone (0.1305) beats the gate (0.1185), because
  Layer A's 3 lead slots go to wrong library hits. A perfect in/not-in-library router is worth only
  ~+0.0055 weighted, so routing is not the lever either. Reach on not-in-library rows is 0.22,
  and MRR given reach is 0.757: **the answer is usually not in the list, and when it is we usually
  rank it well.** This agrees with exp_043 v2 and points the rebuild at reach plus scorer strength.
- Review: `executed_experiments/exp_057/results.md`.

## Rule: new Colab notebooks mount Drive first (rules.md §1.3d) — 2026-11-04
- **J:** mount Drive as the very first thing "so I can get it done and look away without risking it
  not going." Every prompt (Drive authorisation, then the Colab Secrets grant) now happens in the
  first seconds of Run All; no later cell may open a new prompt. Exempt only for a technical reason
  (Kaggle notebooks: no Drive).
- Built into the generated Colab loader (cell 00 now mounts before the secret read, the pip install
  and the code download) and enforced by `tools/casmi_code.py check`. Template regenerated.
- **Scope (J):** notebooks already made or already run are NOT changed.
- Same PR also fixes the second publish failure: `dataset_status` answers 403 while Kaggle
  processes a new Dataset, so `publish` and the loader read the version from the listing.

## Code loading redone: casmi26-code Dataset + a ~50-line loader replaces the stamped cell 00 — 2026-11-04
- **Why (J):** the embedded cell 00 had reached ~220 KB even `--minimal` (exp_057: 5,000+ lines in
  one cell) and ~690 KB whole-package (the template alone carried 463 KB), and Colab froze rendering
  it. Every `src/casmi/` change also forced re-stamp PRs across 14–16 notebooks.
- **New design (rules.md §1.3b rewritten):** a merged PR touching `src/casmi/` triggers
  `.github/workflows/publish-code.yml`, which runs `python tools/casmi_code.py publish` and pushes
  `casmi.zip` + `code_info.json` (commit, build time, modules) as a new version of the **private**
  Kaggle Dataset `<owner>/casmi26-code`. Cell 00 is generated by `python tools/casmi_code.py cell`:
  Colab downloads the latest (or a pinned) version with the KAGGLE_API_TOKEN Colab Secret; Kaggle
  checks every Dataset in `CASMI_ATTACH` is attached and stops naming the missing ones. Kaggle
  headers carry an `Attach on Kaggle:` line the precheck compares with `CASMI_ATTACH`. Runs save
  `code_version.json`. Template converted (15 KB, was 478 KB).
- **Scope (J):** only new notebooks use the loader; old stamped notebooks are left as they are and
  still pass the precheck through `casmi.stamp`. Nothing new is stamped.
- **Checks:** loader exercised locally on a mock `/kaggle/input` (zip and Kaggle-unpacked layouts,
  missing Dataset, missing module) and on a mocked Colab + Kaggle API; publish tested against a fake
  API for both create and new-version. 16 new tests; full suite 653 passed, 2 skipped.
- **J's one-time step before the first publish:** add the repository secret `KAGGLE_API_TOKEN`
  (GitHub repo → Settings → Secrets and variables → Actions). After merging this PR, run the
  Action once from the Actions tab ("publish casmi code" → Run workflow) — this PR itself touches
  `tools/` and the workflow, so the merge also triggers it. Not yet verified against real Kaggle.
- **Next:** the rebuild plan (`docs/REBUILD_PLAN.md`) and the first rebuild notebook, on the loader.

## exp_043 v2 ARCHIVED: the headline reproduces, and reach is the binding limit — 2026-11-03
- **The headline is a REPRODUCTION, not a discovery, and that has to be said first.** exp_043 v2's
  `+0.233` same-formula gain over random and `+0.226` over the spectrum-blind order were already
  quoted verbatim in `ideas.md` (idea_113, idea_114) and exp_047 v2's whole design rested on them.
  What was missing was the archived record, which this file's own open item named. This run closes
  it and reproduces the earlier execution to every quoted digit: **0.23310 CI [0.18402, 0.28181]**
  against the quoted +0.233 [0.184, 0.282]. Colab GPU, 12.9 min, code `8372a7380cbf`, run folder
  `ckpts/exp_043/v2/20261103-2333`. Verdict DIAGNOSTIC_ONLY, which is the notebook's design.
- **NEW #1 — the spectrum-blind baseline is worthless, and on NP chemistry it is harmful.**
  `blind_vs_random` is **+0.0070 CI [−0.0201, 0.0369]** overall, crossing zero, and **−0.0620 CI
  [−0.0972, −0.0269]** on the NP report — *significantly worse than random*. Expected direction,
  worth stating plainly: a "what is common" prior points away from natural products. **This retires
  v1's defect for good.** v1's "blind" order sorted same-formula isomers by mass then key and they
  tie on mass, so it was a second random order; v2's real prevalence baseline turns out to be no
  better than the thing it replaced. So `+0.226` vs blind is not a weaker claim than `+0.233` vs
  random — the two baselines are the same baseline.
- **NEW #2 — half the cohort never lets the scorer try, and that answers exp_054's question.** Of
  327 molecules, **55 (16.8%) have ZERO same-formula candidates** in the window and score a
  guaranteed **0.000** mean RR whatever the scorer does; 16 have exactly one (mean RR 0.5625); only
  **164 (50.2%)** have the answer present among ≥2, which is the analysed set. exp_054 asked which
  revived target has headroom — formula-side or same-formula-isomer discrimination — and this
  resolves **toward reach**. Stated carefully, because it is the claim most worth attacking: it does
  **not** prove isomer discrimination is maxed out. It shows the ranker beats both available
  baselines by a wide margin there, while 16.8% of queries are unreachable by construction. Those
  are different kinds of evidence and only the second is a hard ceiling.
- **NEW #3 — size groups (vs blind):** 2–5 +0.1488 [−0.0298, 0.3214] **not significant**; 6–10
  **+0.3241** [0.1839, 0.4663]; 11–25 **+0.3041** [0.1370, 0.4624]; 26+ +0.1967 [0.1281, 0.2708].
  Peaks mid-size, weakest where the group is smallest and there is least to discriminate.
- **NEW #4 — the prior's price, both sides.** C2 external-only all-queries 0.2120 (λ=0) →
  **0.2441** (λ=1.0) n=327; NP 0.3564 → **0.3926** n=27; C1 spectrum holdout 0.6645 → 0.6453 n=26,
  `c1_cost_side` **−0.0192 CI [−0.0442, 0.000]**. So `prior_lam` 1.0 buys +0.032 C2 / +0.036 NP and
  costs −0.019 C1 — the champion's own trade, measured independently, reproducing exp_036. C3 is
  0.0 in every arm, as a deletion proxy with no generation must be.
- **Ledger consequence: idea_107's first trigger is NOT met.** It read "exp_043 shows within-formula
  discrimination weak against the prevalence baseline"; discrimination against that baseline is
  **strong**. idea_107 is left to its second trigger, exp_045.
- **The caveat that matters most:** the same-formula group is defined with the **true formula as a
  labelled oracle**, which we do not have at inference, so +0.2261 measures discrimination ability
  under a condition we do not hold — exactly why it reads as no headroom there. NP n=27 with
  `small_np: True` against the notebook's 60-molecule minimum, so every NP figure including the
  −0.0620 rests on 27 molecules; C1 has only 26 eligible. `experiments.csv`'s cv columns carry the
  λ=1.0 operating point and are **proxies, not the honest CV**.

## exp_055 RAN AND IS REJECTED: MassSpecGym adds 78 structures against a bar of 5,000 — 2026-11-03
- **The pre-registered expectation held, and it held hard.** 28,817 of MassSpecGym v1.5's 28,895
  structures are **already in `train.parquet`** — 99.73% overlap, added share **0.27%**, **78 added
  structures** against a pre-registered bar of 5,000. That was written down before the run because
  all four of its sources (MoNA, MassBank, GNPS, the authors' in-house MSnLib) are already ingest
  libraries there as `mona`, `massbank`, `gnps`, `pluskal_ms2`, so the overlap is structural, not
  incidental. Colab CPU, 15.8 min, code `556a2c66404c`, run folder `ckpts/exp_055/v1/20261103-2019`.
- **Thin on its own terms too.** 310 spectra on those 78, median 2 per structure, 34 singletons.
  Even a bar of 78 would not fund a scorer retrain.
- **The leak guard did real work: 5,830 of the library's own structures are identities we report
  on** — `enveda-np-examples` plus frozen held-out fold 4 — dropped before anything was written
  (54,434 rows removed of 231,104, 176,670 kept). Had they been kept, every honest CV number
  downstream would have been measuring memorisation. This is the count that cell exists to print.
- **Both schema fixes confirmed over all 231,104 rows.** Polarity read off the adduct: **231,104
  resolved, 0 unresolved, all positive** — so the v1 probe's observation did hold, but this run
  *measured* it instead of assuming it, and an adduct with no charge sign would have arrived as
  None and been reported rather than defaulted. Peak parsing: **0 rows dropped, 0 unparseable
  SMILES, no entirely-empty column.** Cell 06 spent 878s of the 15.8 min canonical-keying 231,104
  SMILES.
- **Gate: `PASS-BY-DOCUMENTATION`**, column `None`, four sources, none prohibited. v1.5 still
  carries no source column, so the certification rests on arXiv:2410.23326 read 2026-11-03 and is
  archived in `provenance.json` — the documented route, used as designed.
- **What this closes: MassSpecGym as a source of added training structures.** idea_120 is answered
  with a count, not an argument, and should not be revisited on structure-count grounds. The asset
  is **not disqualified** — eligible, logged, now harmonised — it is redundant with what we hold.
- **What it does NOT test, flagged and not pursued:** 176,670 trainable rows survived the leak
  guard, and every one is an additional *spectrum* on a structure `train.parquet` already holds.
  The bar was pre-registered on added *structures*, so REJECTED answers the question asked;
  whether more spectra per known structure trains a better scorer is untested.
- **Open work after this:** exp_053 (needs the Kaggle Dataset upload J holds), exp_043 v2 as the
  highest-value measurement, and exp_056 — the 0.244 champion with forward evidence as the single
  change — still unbuilt and still awaiting J's go.

## The 0.480 public notebook, mined for ideas; exp_057 and exp_058 built to test them — 2026-11-03
- **Nothing was run.** One new module (`casmi.rank_fusion`, 25 tests), two new notebooks, ledger
  rows. No training, no submission, no external asset, no merge.
- **What the 0.480 notebook is, read as text for ideas only.** It is a fork of the public 0.477
  lineage J supplied on 10-28: a shared public base pipeline that already scores **0.465** (library
  search, two engines, a gated PubChem channel, GLACIER/ICEBERG), plus knobs worth ≤ 0.012 in total
  on a public split of ~125–130 molecules, where one rank-2→1 move is ~0.004. **Our 0.244 → 0.48 gap
  is the base (reach and scorer strength), not their constants.** None of their weights, candidate
  lists, constants or code is used; their datasets are competitor artifacts under §0.7.
- **What transfers, and where it went.** (1) Rank 1 chosen conservatively and ranks 2–25 re-sorted
  harder by reciprocal-rank fusion (idea_117) → **exp_057** RRF arm. (2) Same-formula swaps gated
  by spectral evidence, measured on a frozen slate (idea_118) → **exp_057** swap overlay, built on
  our own `parallel_avenues.fragment_masses`. (3) Ensemble a new scorer, never swap it in: their
  self-trained scorer ensembled gave 0.480, alone 0.460, and a net 26.5% better offline lost on all
  seven board swaps → **idea_124**, aimed at exp_053 / exp_056, not built here. (4) In-list
  InChIKey14 dedup and the 25-slot fill are **already ours** (`ranker_prod.fuse`, exp_028's
  padding). (5) Their documentation prior is idea_047, unchanged.
- **exp_057 (Colab, ~35–60 min T4, Better).** exp_030's two-scenario design and fold-4 split
  exactly, with the champion's ranker (λ +1.0, depth 25) and Layer A top 50, so both new rules are
  ordering-only on the champion's candidates. 216 RRF settings and 9 swap settings are chosen on
  the calibration half. The report half carries three pre-registered paired gains at exp_030's
  0.005 bar: **A** RRF vs the gate, **B** gate + swaps vs the gate, **C** RRF + swaps vs RRF.
  The λ 0 gate must reproduce exp_030's baseline (0.8949 / 0.1018 ± 0.01); a miss is printed, not
  gated. The gain over reachable rows is printed beside each verdict (exp_054's reading). Output
  `exp058_settings.json`, with `submit` false unless something cleared.
- **exp_058 (Kaggle, offline, ~30–60 min CPU).** exp_028 v4 with exp_057's settings as the single
  change. The control file is the champion's own code path, unchanged. A molecule whose new order
  fails keeps its control list, and if the candidate file fails validation `submission.csv` is the
  control; both fallbacks are printed and recorded. Inputs are recorded by path, size and mtime;
  exp_028 v4's content digests are dropped (§0.9). `write_submission` refuses unless exp_057's
  `submit` is true and the versions, reviewed CV and predicted LB are filled.
- **Checks done here, without Colab or Kaggle.** Both notebooks pass the precheck with 0 errors and
  are stamped `--minimal`. exp_057's cells 10–14 ran end to end on synthetic rows. exp_058's
  fusion and validation cells ran on synthetic molecules, and with `fusion_rule='gate'` and no
  overlay the candidate file **equals the control on every molecule**. That proves the key-based
  path reproduces the champion's SMILES path, so any board difference is the ordering rule.
- **Tests: 638 passed, 0 failed, 2 skipped** with rdkit and torch installed in this container.
  Adding `rank_fusion.py` changes the whole-package stamp, so the 14 whole-package queue notebooks
  main keeps current (exp_017–023, exp_042–048) were re-stamped to carry it. No `_vN` bump, since
  their own cells are unchanged (§1.3b.5). Without that re-stamp,
  `test_experiment_design_repairs` fails on exp_017 v3, exp_020 v2 and exp_021 v3.
- **Next step is J's:** run exp_057 on Colab (Better, T4 High-RAM). If `exp058_settings.json`
  says `submit: true`, paste it into exp_058 CONFIG, do a dry run on Kaggle, then fill the versions,
  reviewed CV and predicted LB and submit. If it says false, exp_058 is not submitted and the gate
  stays. Expectation, stated so it can be checked: exp_030 found the gate itself worth only
  +0.0013, so a pass here is plausible but small, a few thousandths, and not a route to 0.48.
## exp_055 RAN to the gate and stopped at the schema — two real schema bugs, both fixed — 2026-11-03
- **The gate works.** `PASS-BY-DOCUMENTATION` on column `None`, four sources
  `['GNPS', 'MSnLib', 'MassBank', 'MoNA']`, none prohibited, and the registry entry resolved, so
  the two blockers that stopped the previous two attempts are closed. v1.5 downloaded at 261.2 MB
  and loaded **231,104 rows**. Run folder `ckpts/exp_055/v1/20261103-1924`.
- **Blocker 1 — no polarity column.** v1.5 ships `adduct` but no `ionmode`, so `column_map` pointed
  at a column that does not exist and the cell-06 guard fired. Fixed by **reading** polarity off
  the adduct rather than inferring it: in the `[M+H]+` notation the trailing sign *is* the ion's
  charge sign, so a library with an adduct column has not omitted polarity, only spelled it
  elsewhere. `ionization_mode_from_adduct` consults **only the charge token after the closing
  bracket**, so `[M+H]` and a bare `M+H` resolve to None rather than defaulting to positive, and
  `add_ionization_mode` returns a report of what it could not resolve, archived as
  `ionization_mode.json`. This matters because `layer_a` selects library rows with
  `mode == query_mode`, **exact string equality**: a defaulted mode silently files a row under the
  wrong polarity, and a None silently removes it from every match. The derived strings are
  lowercase `positive`/`negative`, the train convention.
- **This reverses the "ask J first" note below, and the reason is that the note was wrong.** It
  treated the adduct sign as a proxy for polarity. It is not a proxy; it is the same fact in
  another column. The earlier claim that "every adduct is `[M+H]+` or `[M+Na]+`" was from the v1
  probe and is **not** assumed here — the derivation reports the real distribution over all
  231,104 rows, which is strictly better than a positive-mode-only assumption.
- **Blocker 2 — found by reading ahead, not by a second failed run.** A TSV cannot hold an array,
  so MassSpecGym ships peaks as `91.0542,125.0233,...` strings. `normalise_peaks` called `list()`
  on them, which yields **single characters**, so `np.asarray(..., dtype=float)` would have raised
  on every row. `parse_peak_list` now parses the delimited-string form (`,`, `;`, whitespace,
  optional brackets) and passes sequences through untouched. Unreadable tokens are skipped rather
  than aborting a 231k-row ingest; a row left with no peaks drops, and cell 06 already prints that
  count.
- **42 new tests** in `test_external_spectra.py` (91 in the file, 286 in the suite, no
  regressions; the 12 failures / 25 collection errors are this container lacking rdkit and torch).
  One test asserts the derived strings are exactly what `layer_a` matches on, one asserts an
  internal `+` is never read as a charge, and one runs the whole v1.5 row shape through
  `add_ionization_mode` + `harmonise`.
- **Cell 06 dry-run against the real v1.5 schema and value shapes** resolves both polarities,
  parses both string peak lists, leaves no column entirely empty, and the column-map guard passes.
- **Expectation unchanged and still worth holding:** all four sources are already ingest libraries
  in `train.parquet`, so high overlap and a low added-structures count are the prior, and the
  pre-registered 5,000 bar may well fail.

## exp_052 COMPLETED: the comparison package is built and its parity passed — 2026-11-03
- **Export score parity PASSED**, max absolute difference **1.9e-06** over 2 calibration
  candidates and 16 spectra against exp_050 v2's cached raw scores. The check requires those
  candidates to come from the *packaged* bank rather than be re-enumerated, so a pass confirms the
  shipped `saved_fragments.zip` reproduces exp_050's own features — which is the whole reason the
  81,048-file bank had to travel at all.
- **81,048 vocabularies packaged**, plus both final model states from the exp_046 resumes, both
  screening weight/vector pairs, the mass-sorted pool, the graph-valid mask and the frozen
  calibrated settings. Upload ZIP at
  `ckpts/exp_052/v1-comparison-export/20261103-1306/casmi26-forward-comparison-v1.zip`.
- **All three fixes demonstrably worked.** The listing settled *through* the refusal —
  `['errno 5', 'errno 5', 81048, 81048]` — rather than reporting a missing bank; the probe
  measured **13.1 files/s** on untouched files and projected 103 min against **~55 min actual**;
  local staging made the step resumable and it never needed to resume.
- **Two estimation failures of mine, recorded so they are not repeated.** A latency *simulation*
  predicted 30.9x from concurrency and the mount gave 5.2x. A benchmark that sampled the **head**
  of the sorted list reported 2,215 files/s because every file it timed had already been pulled
  through the mount by an earlier attempt **in the same kernel**. The rule that came out of it:
  measure on the mount, and sample data the run has not already touched — not merely data the
  other trials have not touched. The honest 13.1 is ~2x the 6.77 measured before the per-file
  `stat` was dropped, exactly what removing one of two round trips per file should buy.
- **Next step is J's:** upload as the **private** Dataset `casmi26-forward-comparison-v1`, then
  exp_053 on Kaggle T4 with internet OFF, `dataset_versions` filled with the real integers, full
  dry run at `write_submission=False` first.
- **The caveat that still stands:** exp_053 is **not** an increment on the 0.244 champion. No
  `prior_lam` or `source_prior`, and it loads wildcard-046 finals rather than `casmi26-ranker-b`,
  though it keeps `fusion_tau` 0.7, leads 3/3 and the 20 ppm library. **A score below 0.244 is not
  evidence against forward evidence** — three things differ at once and no difference can be
  attributed. The clean test remains exp_056: the champion with forward evidence as the single
  change, still unbuilt and awaiting J's go.

## MassSpecGym's §7 open item is closed, from the paper — 2026-11-03
- **The data cannot certify itself, and that is now measured.** exp_055's gate returned UNKNOWN:
  `data/MassSpecGym.tsv` carries `identifier, mzs, intensities, smiles, inchikey, formula,
  precursor_formula, parent_mass, precursor_mz, adduct, instrument_type, collision_energy, fold,
  simulation_challenge` and nothing else, `identifier` is a sequential `MassSpecGymID` across all
  231,104 rows, and the auxiliary MGF carries **the same twelve fields** with no original library
  ids. Neither the HF card nor `data/molecules/README.md` describes the spectral composition (the
  card names DSSTox, HMDB, COCONUT and MOSES only for the *pretraining molecule* files).
- **So the register's own specified check applies, and it answers.** §7's open item was always
  "confirm NIST-free composition **from the paper**", not from the file; the per-row attempt was a
  stronger substitute I reached for, and its impossibility does not retire the standing check.
  arXiv:2410.23326 (data collection section, read 2026-11-03): spectra were exhaustively collected
  from **MoNA, MassBank and GNPS**, downloaded 2024-05-27, plus the authors' **in-house MSnLib**.
  NIST appears only in related work as for-purchase and "not available for machine learning due to
  licensing restrictions"; mzCloud is described as not downloadable outside its web interface; no
  vendor library is a source. All four classify permitted. §7 row ticked ✔ 2026-11-03.
- **`certify_from_documentation` is a check, not a switch**, and three properties make it one: it
  accepts **UNKNOWN only** and refuses a FAIL outright, because a prohibited source named in the
  data is not a documentation question; it runs `classify_source` over every source the document
  names, so a documented composition listing NIST fails exactly as a source column would; and it
  demands the complete record — sources, publication, read date, ruling, statement — into
  `provenance.json`, so what was certified and on what basis is readable afterwards. 12 new tests,
  one per required field plus the FAIL, prohibited-source, unreadable-source and grandfathered
  cases. 49 tests in `test_external_spectra.py`.
- **Two corrections to exp_055 while in there.** `hf_files` is now **v1.5**: the card states the
  schema is identical and the content nearly so, differing in `smiles` being re-standardized with
  RDKit instead of PubChem — and our canonical key *is* RDKit tautomer canonicalization, so v1.5
  removes a standardization mismatch at the only step that matters. And cell 05 now binds the
  gate's return value; it previously printed `PROVENANCE['by_source']`, a key the UNKNOWN branch
  never sets, so the cell would have raised KeyError even on a pass.
- **Expectation to hold before the run, not after:** all four of MassSpecGym's sources are
  **already ingest libraries in `train.parquet`** (`gnps`, `massbank`, `mona`, `pluskal_ms2`), so
  high overlap and a low added-structures count are the prior. The 5,000 bar may well fail, which
  is what a pre-registered bar is for.
- **Known gap, SINCE FIXED — see the 2026-11-03 exp_055 section above.** This bullet read: the
  file has no `ionmode` column so `ionization_mode` ingests as None, and "deriving a field rather
  than reading it is a change worth asking for first". Both halves were wrong. Ingesting None is
  not inert — `layer_a` compares modes by exact equality, so None removes every ingested row from
  every match — and the adduct's trailing sign is not a derivation of polarity but a spelling of
  it. Polarity is now read off the adduct, with unresolvable labels left None and reported.

## exp_054 RAN: the bar is 3.7x harsher on the CV mix than on NP chemistry — 2026-11-03
- **Measured, not argued.** Colab GPU, 2.6 min, tier Better, run folder
  `ckpts/exp_054/v1/20261103-1837`. The +0.02 honest bar is **+0.0753 ranking given reach** on the
  honest-CV query mix at coverage 0.2656 and **+0.0203** on `enveda-np-examples` chemistry at
  coverage 0.9833 — **harshness ratio 3.70x**. The NP coverage is measured by this run (0.9792
  unseen, 0.9844 seen) and reproduces exp_042; the 0.2656 is quoted from exp_042, not measured.
- **Honest NP ranking, on molecules the ranker never trained on: 0.4534**, CI [0.330, 0.578],
  n=47. Seen chemistry 0.5873 CI [0.530, 0.645] n=189; pooled 0.5606 n=236. Honest MRR on this
  chemistry 0.4439 = 0.9792 × 0.4534 — **this library only, not a hidden-test estimate**.
- **An independent check it was not asked to pass:** the unseen arm's 0.4534 sits 0.069 from
  exp_029 v2's 0.384 over the 27 molecules exp_029 scored, inside the pre-registered ±0.12, with
  the overlap only partial. Median window 47 against exp_029 v2's 39 honest / 43 inflated.
- **The exposure gate is INCONCLUSIVE and that is about n, not about the arms.** Gap 0.1339, CI
  [−0.0001, 0.269], half-width 0.1347 against a 0.15 tolerance, so the interval straddles the
  tolerance and neither verdict is callable at n=47. Seen chemistry does rank ~0.13 better, the
  direction training exposure predicts. Resolving it needs the per-fold retrain, not more queries.
- **Our rejections re-read, and this is the reason the run existed.** exp_047 v2's formula oracle
  (+0.0173 honest) is **+0.0651 ranking** and clears the +0.0203 NP bar; exp_034 v2's channel
  oracle (+0.0241) is **+0.0907** and clears; exp_035's window (+0.0034 → +0.0127) and exp_030's
  fusion gate (+0.0013 → +0.0049) fail on any rescaling and are now **closed, do not revisit**.
- **Read that honestly: both items that clear are CEILINGS, not gains we hold.** exp_047 v2's is a
  true-formula oracle and exp_034 v2's a channel oracle with only 9 molecules unique to the analog
  arm. The rescaling is arithmetic, not a measurement, and nothing here shows a gain transfers to
  NP chemistry. What it establishes is that both were dismissed against a bar inflated 3.7x by the
  query mix, so the **targets** — formula-side and same-formula-isomer discrimination — are worth
  pursuing, and exp_043 v2 is the diagnostic that says which of the two has headroom.

## exp_055 was unrunnable: I never mirrored MassSpecGym into REGISTERED_ASSETS — 2026-11-03
- **The §5.7 gate was right and my code was incomplete.** exp_055's CONFIG names `massspecgym`
  as an external asset, and `external_pool.check_external_policy` refuses any asset not listed in
  `REGISTERED_ASSETS`, which mirrors this file's §7 register. The §7 row has existed since
  2026-10-11 (MIT code, HF dataset card MIT, host-cleared by name in ruling 742991, aggregate
  licence governing per §5.4/§5.3) — so the register entry preceded use exactly as §5.7 demands,
  and the only thing missing was the mirror line in code. The notebook stopped in cell 02 before
  reading anything.
- **Fixed by registering the asset, not by loosening the gate.** `REGISTERED_ASSETS` now carries
  `massspecgym` with its licence, the clearance ruling and the register date. Nothing about the
  check changed, so a future unregistered asset still stops a run.
- **Re-stamped the 16 notebooks the change made stale** (rules.md §1.3b), measured as the set that
  was clean before the edit and stale after, rather than re-stamping everything: exp_017 v3,
  exp_018 v2, exp_019 v2, exp_020 v2, exp_021 v3, exp_022, exp_023, exp_042, exp_043 v2,
  exp_044 v2, exp_045, exp_046, exp_047 v2, exp_048 v2, exp_054, exp_055. 32 notebooks were
  already stale beforehand and were left alone.
- **Tests unchanged against the pre-change baseline:** 232 passed, 12 failed, 7 skipped, 25
  collection errors both before and after, so the change regressed nothing. The failures and
  errors are this container lacking rdkit and torch.
- **Hand-off cell for the live session:**
  `/mnt/project-files/exp_055_rescue/cell_02a_register_massspecgym.py` patches the in-session
  registry so a running notebook does not need the re-stamped cell 00.

## exp_052 export: the fragment ZIP was a 17-hour serial read of Drive — 2026-11-03
- **The benchmark I sent was confounded and its numbers are void.** It sampled `NAMES[0:800]`,
  the start of the sorted list, and every earlier packaging attempt had walked that same order and
  already pulled the first 1,020 files through the mount **in the same kernel** (`ipykernel_6468`
  appears in both the EIO traceback and the benchmark run), so the files were served from the
  mount's local cache. It reported 2,215 files/s at 1.4 KB average — 3 MB/s, a cache rate, against
  a live cold rate of 6.77 files/s. Two orders of magnitude wrong. **A benchmark must sample data
  the run has not already touched, not merely data the other trials have not touched.**
- **Running it also cost a cell.** The hand-off was three paste-in cells, and the benchmark was
  pasted over cell 04, so `package` never ran and cell 05 then failed on a missing
  `saved_fragments.zip`. A fix that needs the user to juggle cells is a fix that will be
  mis-applied; it belongs in the notebook.
- **Packaging is now resumable, which is the real answer to a slow mount.** `stage_fragments`
  copies the bank to local VM disk, skipping anything already there, and `pack_fragments` zips
  from those local copies — so an interruption at any point costs nothing but the files not yet
  fetched, and re-running cell 04 continues. The whole bank is about **115 MB** (1.4 KB average
  over 81,048 files), so local disk is never the constraint; the per-request latency of the mount
  is the only cost. `probe_read_rate` times 200 files from the **tail** of the pending list and
  prints the projection, and nothing branches on it.
- **Useful number for any future decision:** at 1.4 KB per file the bank is tiny, so the cost is
  entirely per-request. If the mount's cold rate makes even a resumable copy unattractive, the two
  remaining options are the Drive API over HTTP (Colab has internet; subject to Drive's own
  per-user request quotas, which are not known here) or shipping a parity-only subset and letting
  exp_053's `DeploymentBank` enumerate the rest, which the package README already treats as a
  logged difference but which would widen that caveat from uncached candidates to all of them.

- **The x30.9 projection did not hold, and that is the lesson.** With the listing working and 32
  concurrent readers the live run measured **6.77 files/s**, a 5.2x gain over the 1.29 files/s
  serial baseline, not the 30.9x a latency simulation had predicted. The simulation modelled
  independent per-request latency; the real mount appears to cap concurrency around five to ten
  operations, so adding workers past that buys nothing. Projected ETA 3h19 — better than 17 hours
  and still not acceptable. **Do not quote a simulated speedup as a projection again; measure on
  the mount.**
- **One avoidable cost found: two round trips per file.** `read_fragment` stat'ed each file for its
  modification time and then read it, so the step made 162,096 requests for 81,048 files. Nothing
  consumes those timestamps — `DeploymentBank` looks entries up by name and reads only `mass`,
  `features`, `raw` and `censored` — so `fragment_keep_mtime` now defaults to False and entries
  carry the ZIP epoch. The test asserts the names, order, bytes and `ZIP_STORED` still match a
  serial pass in both modes, and the timestamps only under `fragment_keep_mtime=True`.
- **Handed J a benchmark instead of another guess:**
  `/mnt/project-files/exp_052_rescue/cell_bench_drive_reads.py` times 32/64/128/256 readers with
  and without the stat on 160 fresh files per trial, and
  `cell_04c_package_with_measured_settings.py` packages with the winning pair. If the best rate is
  still under ~40 files/s then reading 81k files through the FUSE mount is the wrong approach at
  any worker count, and the open alternatives are the Drive API over HTTP (exp_052 runs on Colab
  with internet, so this is allowed) or shipping a subset and letting exp_053 enumerate the rest.

- **Third failure: the mount will not enumerate that folder at all.** `os.listdir` on the
  81,048-entry bank raised `OSError [Errno 5] Input/output error`, not a short listing. Retrying a
  listing cannot fix that, so the earlier settled-listing work was necessary but not sufficient,
  and the retry loop made it worse by dying on the first `OSError` instead of recording it.
- **The listing is now avoidable, which is the actual fix.** Opening a file *by name* still works
  on a mount that refuses to enumerate its directory. `keys_from_records` derives the bank's
  contents from exp_050's own per-query records — `{calibration,np_report}/{C1,C2,C3}/unary/*.json`,
  a few hundred small files each, whose `states` name every candidate it scored — and checks each
  `<key>.npz` by name. `bank_fragments` prefers a real listing, keeps `fragment_minimum` as the
  guard when it gets one, and when it cannot enumerate at all replaces that count with the derived
  one, printing that it did. An EIO bank with nothing present refuses rather than packaging an
  empty ZIP.
- **Tested against a simulated EIO mount**, which is the only way to test this from outside Colab:
  a fake run directory whose bank raises `Errno 5` on `listdir` but opens files by name, with 20
  scored structures of which 18 have a vocabulary. Asserts the derived set, the ZIP's exact bytes,
  the relaxed minimum, that a readable bank still uses the real listing, and that an empty result
  refuses. The same test also executes the hand-off rescue cell verbatim.
- **Rescue cell for a session already running the older stamp:**
  `/mnt/project-files/exp_052_rescue/cell_04b_bank_without_listing.py` patches `stable_listing`
  in place and re-calls `package`, so a run that already passed cell 03 does not restart.

- **Second failure, same root cause, and the first fix did not cover it.** The next run raised
  `FileNotFoundError` on the bank again: the cold-mount empty listing recurred, and the only
  change made to that path had been a better error message plus manual advice to warm the mount
  by hand. Advice is not a fix. `stable_listing` now reads a directory until
  `listing_confirmations` (2) consecutive reads agree on a non-empty set, up to
  `listing_attempts` (24) reads `listing_retry_seconds` (5) apart, prints every count it saw, and
  raises only once the listing has genuinely failed to settle. Tested against a scripted cold
  mount (empty, empty, partial, complete), a listing that never settles, and one that flaps
  between two answers, which must not be accepted as settled.
- **Every Drive enumeration in the export path is now settled, not just the bank.** The
  `scores/calibration/C2` parity cache and the package folder listing were the same single-read
  pattern; a short package listing would have silently *weakened* exp_053's name-and-size check
  rather than failing. Two further guards: `fragment_minimum` (81,048, the observed bank size)
  refuses a listing that settles short, and the upload ZIP is opened and checked to contain every
  packaged name before it is reported as ready, so a short `make_archive` walk fails here instead
  of on Kaggle after the upload.

- **Observed, not estimated.** A live run reached `1020/81048 [13:19<17:11:52, 1.29it/s]` on the
  `Package original saved fragment vocabulary` step. The two steps before it finished in seconds,
  so the cost was entirely the per-file round trip to the Drive mount, repeated 81,048 times.
- **Not a data problem.** The exp_050 bank is complete: 81,048 `.npz` under
  `ckpts/exp_050/v1/af4c7e22cf2a87c59957/forward_fragments/`, and that is the only run under
  `exp_050/v1`. An earlier `glob('*.npz')` in `package()` returned empty on a cold mount and the
  same glob returned 81,048 a few minutes later, so the first failure was the mount's directory
  enumeration, not a missing bank.
- **Fixed in `comparison_export.package`.** Each file is a few kilobytes, so the wait was latency
  rather than bandwidth. `read_fragments` now keeps `fragment_read_workers` (32) reads outstanding
  at a time in batches of `fragment_read_batch` (1024), and `pack_fragments` stages the ZIP on
  local VM disk and copies it to Drive once, so the archive's many small writes no longer compete
  with the reads for the same mount. A latency simulation measures **x30.9** at 32 workers, which
  puts the step near 35 minutes against the observed 17 hours. Unmeasured on Drive itself.
- **The archive is unchanged.** A test zips the same files both ways and asserts identical entry
  names, order, bytes, modification times and `ZIP_STORED`, across batch sizes that split the set;
  the 14-letter filename guard still fires, and it now runs before any reading. No hashing was
  added (rules.md §0.9).
- **Nothing was run, nothing was submitted, nothing was merged.** The exp_050 and exp_046 source
  directories were never written to. exp_053 is byte-identical; only exp_052 changed.

## External data: the pool axis is closed, the training axis was never opened — 2026-11-02
- **Nothing was run.** One new module, one new notebook, four ledger entries. No download, no
  training, no submission, no merge.
- **The question was "what data sources are we not using", and the honest answer splits by role
  rather than by source.** Candidate-pool assets are priced out: NPAtlas, HMDB, ChEBI and LIPID
  MAPS are all host-cleared by name (rules.md §5) and all sit on the axis exp_048 v2 measured as a
  net loss, **-0.0493 ranking given reach per doubling** of the window. COCONUT already holds
  **236/240** of `enveda-np-examples` (exp_042), so the test's class 2 is close to fully reachable
  and more structures buy reach we already have while selling ranking we need. That lever has been
  priced three times and rejected three times (exp_033 +0.0022, exp_035, exp_048 v2).
- **Labelled spectra are a different axis and were never tried.** None of those results touches
  it: a training spectrum never enters a candidate window, so it cannot dilute one. exp_047 v2 put
  the binding term on the scorer, and a scorer is trained on (spectrum, structure) pairs. Note
  also that most open libraries are already *inside* `train.parquet` — `gnps`, `massbank`, `mona`,
  `riken` and `msdial` are ingest libraries in it and FragHub is documented as overlapping it — so
  the quantity that decides any ingest is **added** structures, never the download's row count.
- **Built: `exp_055_massspecgym-ingest` (idea_120) on new `casmi.external_spectra`.** Colab CPU,
  ~30–90 min, download-dominated. It harmonises MassSpecGym into the `docs/DATA.md` schema, keys
  every structure through the metric's own canonical key, measures what it adds over
  `train.parquet`, and writes `external_train.parquet`. Pre-registered bar **5,000 added
  structures**, and the verdict is **counts only**: SUPPORTED means the training hours are worth
  spending, never that the score will move.
- **The provenance gate is the part that matters, and it runs before any output.** rules.md §5.4
  bans NIST and its derivatives tested on the gradient path to the weights, plus METLIN and the
  vendor libraries — and data we train on is squarely on that path. `provenance_check` reads the
  library's own source labels; `assert_permitted` **raises** unless every one is permitted or the
  grandfathered `GNPS-NIST14-MATCHES`, which is matched ahead of the ban list so the substring
  `nist` inside it does not trip the gate. A missing provenance column returns UNKNOWN and is
  equally fatal: origin we cannot read is origin we cannot certify. **This closes the register's
  standing open item on MassSpecGym** — §7 asked to "confirm NIST-free composition from the paper"
  and this confirms it from the file, which is the stronger check. Tick that row from the run's
  `provenance.json`, not from this entry.
- **The leak guard prints its own zero.** Every identity we report on — the 240 NP report
  identities and the frozen held-out fold — is dropped before `external_train.parquet` is written,
  and the row and structure counts are printed whether they are zero or a thousand, because in a
  parquet those look identical and only one of them means the CV still measures generalisation.
- **Known first-run risk, in the notebook header rather than discovered at runtime.** The Hugging
  Face filenames could not be verified while authoring: this environment's network policy denies
  `huggingface.co`. Cell 03 therefore lists the repository and stops with the listing printed if a
  configured name is absent, so the first run says what to set `CONFIG['hf_files']` to.
- **Also registered, not built:** idea_121 DreaMS `ssl_model.ckpt` (the one eligible *weights*
  asset we hold, register row **✔ verified** since 2026-10-17, never loaded); idea_122 PubChem
  same-formula isomers as training negatives only (idea_110, still unbuilt — no deployment
  candidates, so no density cost, and exp_047 v2 says same-formula discrimination is where the
  scorer loses); idea_123 CFM-ID 4 simulated spectra from COCONUT structures, which the host
  cleared *including the spectra it generates*, with a stated gate on simulator domain shift.
- **Tests: 130 passed, 2 failed, 2 skipped** on the importable subset; the two failures are the
  same `tests/test_stamp.py` subprocess checks that import rdkit, which this container lacks.
  `tests/test_external_spectra.py` is new — **37 tests**, covering every banned source family, the
  grandfathered exception, UNKNOWN-stops-the-run, the peak normalisation contract, the leak guard's
  explicit zero, added-versus-contained counting, and a §0.9 source assertion. Precheck 0 errors on
  exp_054 and exp_055.
- **Not done.** exp_055 is unexecuted, so no `experiments.csv` row (§3.4) and the MassSpecGym
  register row stays unticked. Nothing was downloaded. The ingest produces training rows and three
  counts; using them is a separate experiment, and the external rows should be **weighted rather
  than hard-merged** into training (idea_027).

## The honest bar was measured on the wrong population; exp_054 built to restate it — 2026-11-02
- **Nothing was run.** One new module, one new notebook, and the queue's blocked notebooks made
  runnable. No training, no submission, no external asset, no merge.
- **The finding that drives it, and it is arithmetic rather than a hypothesis.** Every honest-CV
  bar we hold is set on a population that is ~99% `pluskal_ms2` and `gnps`, which COCONUT covers
  at 0.171 and 0.349 (exp_029 v2). Those runs report `coverage x ranking given reach`, so at the
  NP-eligible coverage of **0.2656** (exp_042) roughly three quarters of the queries score 0 under
  every arm and cannot enter a paired difference. A ranking gain of X therefore arrives as
  0.2656*X: the standing **+0.02** honest bar is really a demand for **+0.075 ranking given
  reach**, and on `enveda-np-examples` (coverage **0.9833** on all 240) the same bar is
  **+0.0203**. The exp_047/048 thread re-measured exp_047 v2 under this reading and got
  **+0.074**, CI approximately [0.057, 0.091], over its 573 reachable queries against the
  +0.0173 it had reported over 2,447 — reversing its verdict and reopening idea_114. That run is
  now on main: [results](executed_experiments/exp_047/results.md). Its mass arm reads **0.426**
  against exp_048 v2's independently measured 0.4256, which is what rules out double-counting.
- **Re-read under it, three of our recorded decisions move and three do not.** exp_047 v2 clears
  the bar; exp_034 v2's channel oracle re-reads as +0.091 (a raised ceiling with no mechanism —
  only 9 molecules are unique to the analog arm); exp_036's directly measured +0.068 ranking gain
  now looks like it funds the A100 retrain that was left unfunded. **exp_035, exp_030 and exp_048
  fail on any rescaling** — and exp_048's −0.0493 per doubling is already a ranking-given-reach
  slope, so the dense-pool rejection stands untouched. The **local wildcard track needs no
  correction at all**: it was always measured on the 240 NP identities at coverage 0.98, which
  makes it the better instrument of the two and leaves exp_049's hard-negative null as measured.
- **Why the binding term may not be reach.** Three readings disagree with the harness in the same
  direction: exp_029 v2 puts this library at coverage 1.000 and honest MRR **0.384** (n=27), the
  local track puts its 240 NP identities at C2 **0.3115** with reach 236/240, and the board sits at
  **0.244** where the CV mix predicts 0.20 and this chemistry predicts 0.29. If the hidden test
  resembles this chemistry then reach is largely solved there and class-2 headroom is ranking.
  **Not established:** 0.384 rests on 27 molecules and 0.3115 comes from a codepath whose
  identities we have developed against, so both may be optimistic. exp_054 is what de-risks it.
- **Built: `exp_054_np-chemistry-ranking` (idea_119) on new `casmi.np_chemistry`.** Colab,
  scoring-only, minutes: the existing `casmi26-ranker-b` over `enveda-np-examples` molecules on the
  honest pool, with every query key removed from the train side so reachability is COCONUT-only in
  both arms and `pool_cv.assert_honest` holds. The arms differ in one respect only — whether the
  exp_027 run trained on the query's structure — so the run prices the **training exposure**
  rather than pretending to a 240-molecule honest number that one fold cannot supply (exp_042's
  ROTATION-REQUIRED). LEAK-SMALL licenses quoting the pooled figure; LEAK-LARGE says only the
  held-out fold is a measurement and the per-fold retrain is the only way past its n.
- **The gate is coarse on purpose, and says so in its own output.** A few dozen molecules with
  reciprocal-rank spread near 0.4 give the difference of means a half-width around 0.12, so a
  tolerance tighter than that could never return LEAK-SMALL whatever the data. The pre-registered
  value is **0.15**, `half_width` and `resolvable` print beside the verdict, and
  `test_leak_small_needs_the_tolerance_to_be_resolvable_at_this_n` pins the behaviour so the
  tolerance cannot be quietly tightened later. An INCONCLUSIVE here is a statement about n.
- **Two free by-products.** The whole held-out fold is scored instead of exp_029's report half —
  nothing is selected or tuned in a scoring-only run, so there is no reason to hold half back —
  which roughly doubles the honest n over 27 at no cost. And `np_chemistry.rescale_table` re-reads
  the recorded honest gains in ranking units inside the run, so the correction is in the harness
  rather than in a thread.
- **The queue's blocked notebooks are now runnable: 10 re-stamped, precheck 0 errors on all 10**
  (exp_017 v3, exp_018 v2, exp_019 v2, exp_021 v3, exp_022, exp_023, exp_043 v2, exp_044 v2,
  exp_045, exp_046). Two carried real §0.9 violations in their own cells and both are fixed:
  exp_022 had an unused `hashlib` import, and **exp_023 built its pair cache's validity check from
  a SHA-256** of the source stamp, key list and binning numbers. That is now the identity itself —
  the key list and the three numbers compared for exact equality — which is strictly stronger than
  a digest and leaves no collision to reason about, the same fix `dupcheck` and `ownweights` took.
  A correction to what was said in the thread: the other eight notebooks' apparent hashing was all
  inside their **stale cell 00**, carrying the pre-§0.9 package, so a re-stamp was the whole fix;
  exp_018 v2 in particular needed no cleanup.
- **Tests: 92 passed, 2 failed, 2 skipped** on the importable subset. Both failures are
  `tests/test_stamp.py` subprocess checks that import rdkit, which this container does not have —
  the same environment limitation this container always shows; 25 modules still fail collection
  for the same reason. `tests/test_np_chemistry.py` is new: 19 tests, all passing, covering the
  exposure gate, the unpaired interval, the bar conversion and a §0.9 source assertion.
- **Not done, deliberately.** exp_054 is unexecuted; no `experiments.csv` row until a run is
  reviewed (§3.4). exp_051/052/053 are untouched, so the submission package still needs J's
  export, upload and dry run. The exp_042 fold-rotation decision is still J's, and exp_054 may
  make it unnecessary by supplying the same number.
## The formula lever is real once read given reach — exp_047 v2 — 2026-11-02
- **exp_047 v2 ran (Colab CPU, 2.6 min, tier Better).** Printed: an **oracle** formula window — one
  that reads the answer's true formula and is never deployable — took MRR@25 from the mass window's
  **0.0997** to **0.1170** over all 2,447 queries, paired gain **+0.0173 [0.0132, 0.0213]** against
  the pre-registered **0.02** bar, so `verdict_ceiling` printed **INCONCLUSIVE**. Run folder
  `ckpts/exp_047/v2/20261102-1834` (plain timestamp, §0.9), 2,447 queries of 2,500 NP-eligible
  holdout keys, 621 in the pool, pool 654,295 honest. [results](executed_experiments/exp_047/results.md).
- **Read given reach, the ceiling is +0.074 — about 3.7x the bar.** Only **573** queries had the
  answer in the mass window; the other 1,874 score 0 in every arm and contribute exactly 0 to the
  paired difference. Conditioned on the 573, the mass window ranks **0.426** — reproducing exp_048
  v2's independently measured **0.4256**, which is the check that this is not double-counting — and
  the oracle **0.500**: **+0.074**, CI approx. [0.057, 0.091]. COCONUT holds 236/240 of
  `enveda-np-examples` (exp_042), so the test's class 2 is close to fully reachable and the
  given-reach figure is the one that transfers. **A first draft of this section read +0.0173 as small
  and recommended closing idea_114; that was wrong and was corrected before merge**, after the
  ideation thread ("Find new ways to raise score") flagged that a +0.02 bar on a ~25%-reachable CV
  mix demands ~+0.075 of ranking given reach from any ranking lever.
- **What the oracle does:** median window **70 → 11** (shrink 0.2532), answer lost in **1 of 2,447**.
  So wrong-formula candidates cost the scorer ~0.07 of ranking given reach — a real lever — while
  same-formula isomers cost more (0.50 → 1.0 remains even with a perfect formula). Both are worth
  work; neither is the whole story.
- **Do not quote the predicted arm.** It read MRR 0.0000, gain −0.0997, REJECTED, because
  `CONFIG['formula_report'] = 'exp_018/v2'` matched **0** `report_formulas.parquet` files —
  **exp_018 v2 has never run** (v1 REJECTED 2026-10-14 at 5/300 enumeration retention; v2 repaired
  and unrun). The number is the cost of having no candidates at all.
- **Decision: idea_114 stays open and exp_018 v2 is now worth running.** The pre-registered rule
  ("if the ceiling is small, exp_018 need not run") is not met. `formula_window.py` bounds the
  predicted arm above by the oracle, so a real predictor's value sits under +0.074 given reach, set by
  how often its top-5 holds the true formula; exp_018 v2 plus a re-run of this notebook's predicted
  arm prices it.
- **Pool-side, and where the headroom is.** exp_048 v2 priced pool density as a net loss
  (−0.0493 MRR per doubling — already a given-reach slope, so its REJECTED stands), and with exp_033
  (+0.0022) and exp_035 closed, a bigger pool is not the lever. An earlier draft said class-2 reach
  "has to come from generation"; corrected the same day — that read our CV mix's 0.269 coverage as
  the test's. On the test, class-2 headroom is **ranking given reach** (formula filtering and
  per-candidate spectral evidence such as exp_050's forward fragments, C2 +0.054 CI [0.014, 0.095],
  built into exp_052/053 and not yet submitted); generation is the **class-3** lever only.
- Qualifications that carry: oracle ceiling, not deployable; the 573 come from CV libraries, not
  `enveda-np-examples`; one pool, one scorer, fold 4 held out. `candidate_ppm` 20, `formula_top_k` 5
  and `gain_bar` 0.02 are CONFIG inputs. The true `molecular_formula` column is read only for the
  oracle's truth and never reaches a query feature.

## The pool is not the reach instrument — exp_048 v2 REJECTED — 2026-11-02
- **exp_048 v2 ran (Colab CPU, 2.6 min, tier Better): REJECTED, and the gate fired this time.**
  621 reachable of 2,447 queries drawn from 2,500 NP-eligible holdout keys, against
  `decision_min_queries` 300, n=**573** at every rung. Ranking given reach **0.4256** (median
  window 84) -> 0.3726 (168) -> 0.3203 (336) -> 0.2734 (672) -> 0.2287 (1,344); fit **-0.0493 MRR
  per doubling**, r2 **0.9985**, four real doublings, every paired interval excluding zero.
  [results](executed_experiments/exp_048/results.md).
- **The projection is below today, not merely short of the bar.** At a 3,000-structure window
  (1.158 doublings past the data, not clipped) ranking is 0.1684, so honest C2 projects to
  **0.1011** against **0.1145** today — a gain of **-0.0134** against the +0.02 bar. That is
  granting the generous assumption that a PubChem-density pool lifts coverage 0.269 -> 0.60; a
  pool reaching less would be worse still, so the verdict is robust in the only direction that
  matters. And the padding comes from our own pool, so a chemically foreign database would dilute
  **harder**, not less.
- **The check that makes it citable:** base ranking given reach **0.4256** reproduces exp_029 v2's
  **0.4156** over 9,383 queries, without being asked to. v1's reachable 71 gave 0.5284, ~27%
  better, so that sample was biased and not merely small — and v2's `honest_c2_today` 0.1145 now
  sits with exp_029's population base 0.1104 rather than v1's 0.1421.
- **idea_115 closes, and with it the pool-side levers.** exp_033 killed the PubChem NP slice at
  +0.0022, exp_035 closed the mass window, and exp_048 now prices density itself as a net loss.
  **Reach has to come from generation.** Any future pool proposal (idea_073, idea_111) prices
  itself as `coverage x ranking` against -0.0493 per doubling, never on coverage alone; exp_046 is
  the only thing that could reopen it, and only by showing a scorer whose ranking survives density.
- **What exp_048 v1 was worth:** it decided nothing (71 reachable against the 300 floor, so
  INCONCLUSIVE on sample size and its +0.0054 is not a finding), but it is what exposed the
  whole-holdout query draw that also sat in exp_047 v1. Both notebooks now draw NP-eligible only,
  and cell 04 prints the reachable count against the floor so the same failure cannot pass
  unnoticed again.
- **Still open, and J's:** the fold rotation exp_042 forced (ROTATION-REQUIRED — 27
  `enveda-np-examples` molecules at the full report half against the 100 a bar needs), and
  **exp_047 v2**, which is built, redrawn and unrun.

## exp_048 ran but could not decide; exp_047 and exp_048 redrawn as v2 — 2026-11-02
- **exp_048 v1 ran (Colab GPU, 2.7 min, tier Better): INCONCLUSIVE on sample size, and the gate
  never evaluated the projection.** `pool_dilution.decide` requires n >= `decision_min_queries`
  (300) at the undiluted rung and got **71**, so it returns INCONCLUSIVE before the gain is
  compared with the bar. **The +0.0054 projected gain did not drive the verdict and must not be
  quoted as "a denser pool does not pay"** — that question is still open.
  [results](executed_experiments/exp_048/results.md).
- **What the run does establish, over four real doublings:** ranking given reach 0.5284 (median
  window 85) -> 0.4841 (170) -> 0.4322 (340) -> 0.3998 (680) -> 0.2842 (1,360); fit **-0.0573 MRR
  per doubling**, r2 0.9453, every paired interval excluding zero and widening monotonically, and
  the 3,000-structure projection only **1.141** doublings past the data, not clipped. Dilution
  costs this scorer real ranking and the direction is not in doubt; the n is what blocks the
  decision. The caveat that carries: -0.0573 is close to exp_016's -0.069 while exp_035 found
  shrinking the window 43 -> 24 bought only +0.0034, so §11's warning against converting a
  padded-pool slope into a real-pool score applies to this slope too — and the padding, drawn from
  the existing pool, understates what a chemically different database would do.
- **The cause, which exp_042 had already priced:** cell 04 drew from the whole held-out fold
  (725 usable of 900; coverage of holdout in pool 0.0904). The fold is ~2/3 `enveda-180`, which
  COCONUT covers at **0.0003**, so almost every query was unreachable by construction. The same
  defect sat in exp_047 v1, whose draw was identical.
- **The 71 are biased as well as few:** they rank 0.5284 against exp_029 v2's 0.4156 over 9,383,
  about 27% better. That is why this run's `honest_c2_today` reads 0.1421 (0.269 x 0.5284) while
  the same identity on the population base gives 0.1104. Quote the population one.
- **Both notebooks redrawn, J's go 2026-11-02: `exp_047_formula-window_v2` and
  `exp_048_pool-dilution_v2`.** Cell 04 now draws from the NP-eligible holdout only, through
  `coverage_census.np_eligible` so a scored run and the census cannot drift on what "in an NP
  library" means, and `max_queries` goes 900 -> 2,500. At exp_042's NP-eligible coverage of 0.2656
  that is ~2,000 usable and ~500 reachable at the undiluted rung, clearing the 300 floor with
  margin. Cell 04 now also prints the reachable count against that floor, so a future run cannot
  reach the gate without the number that decides whether it can fire being visible first.
  **The draw changes, so v2 numbers are NOT comparable with v1's** and nothing about the pool
  build should rest on v1.
- **§0.9 confirmed in production.** exp_048 v1 was the first run on the post-§0.9 code and wrote
  `ckpts/exp_048/v1/20261102-0429` — a plain timestamp, no digest in the name, and no
  `hashing input` lines in the output.

## exp_042 ran, and the §0.9 hashing rule is now enforced in code — 2026-11-01
- **exp_042 v1 ran (Colab CPU, 25.8 min, tier Best): CENSUS-VALID and ROTATION-REQUIRED.** The
  agreement gate passed exactly — the census reproduces exp_031 v3's saved coverage 0.2800 over
  its 900 keys and exp_029 v2's 0.2687 over its 9,383, delta **+0.0000** on both, 0 keys outside
  the population — so the reachability identity holds and the full-population table replaces every
  sampled coverage number we hold. Population reach **24,859/274,186 = 0.0907** CI [0.0896,
  0.0917]; NP-eligible (`enveda-180` excluded) **24,815/93,420 = 0.2656** CI [0.2628, 0.2685],
  which confirms exp_029 v2's 0.269 was no sampling artefact. Headline library
  `enveda-np-examples` **236/240 = 0.9833** CI [0.9579, 0.9935], measured on all 240 instead of a
  27-molecule sample. Per-library coverage runs from that 0.9833 down to `pluskal_ms2` 0.1640 and
  `enveda-180` 0.0003 with intervals separated, so the ~99% `pluskal_ms2`+`gnps` CV mix measures
  the libraries COCONUT covers worst while the test's own chemistry is nearly fully reached.
  [results](executed_experiments/exp_042/results.md).
- **The mix decision is ROTATION-REQUIRED and it is J's call.** At the full report half
  `enveda-np-examples` reaches only **27** molecules against the 100 a mix-weighted bar needs, so
  lifting the query cap cannot put a bar on the test's chemistry — only rotating the report fold
  can, and that costs a ranker per fold. Until that is decided, no bar set on the honest-CV mix
  describes the hidden test's chemistry.
- **What exp_042 exposed: rules.md §0.9 had been written down for eight days and not followed.**
  Its cell 02 named the run directory from a SHA-256 of the config, code stamp and four hashed
  input files (`ckpts/exp_042/v1/7f289755124310a3ed44`) and printed four `hashing input` lines.
  The culprit was `experiment_validation.prepare_run`, the live code path for **20** notebooks.
  J, on seeing it: "why the fuck are we still sha256 things… just make sure it is a rule. THAT IS
  FOLLOWED."
- **Fixed at the source and enforced automatically.** `prepare_run` now writes
  `ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>` and records input **paths**, with `source_stamp`
  carrying that timestamp as a run name rather than a content identity; `file_digest` and
  `run_identity` are gone. Also stripped: `ownweights.ensure_manifest`'s `.sha256` marker (the
  row-for-row frame comparison it already did is the stronger check), `training_runtime`'s
  sha256 group signature (redundant with the exact key-set check beside it),
  `ranking_probe.spectrum_digest` and `dupcheck.spectrum_fingerprint` (now the sorted peak list
  itself, so exact equality with no collision to reason about), and `repair_probe.molecule_rng`'s
  crc32 seed (now the SMILES' own code points). **The enforcement is the point:**
  `tests/test_no_hashing_rule.py` fails `pytest tests/ -q` on any `src/casmi/` module that
  imports a hash module, calls a digest function or names a run from a digest, and asserts the
  only modules importing one are the two §0.9 carve-out stamps; `notebook-precheck` raises the
  same as an ERROR on the notebook about to be run. The three carve-outs (InChIKey14, Morgan
  fingerprints, the two source stamps) are untouched and asserted still present.
- **Deliberately left alone.** Already-executed runs and their Drive folder names stay as they
  are (§0.9). Old notebooks were not converted (J, 2026-11-01: "dont fix old notebooks. unless
  they are necessary") — only exp_017/020/021 were re-stamped, because the existing
  `test_new_notebooks_config_and_syntax_are_consistent` fails on a stale cell 00 and would
  otherwise leave the suite red. **19 notebooks (exp_005 through exp_041) now carry a stale cell
  00** and need a re-stamp when next run, which is the normal §1.3b workflow; none of them breaks,
  since `prepare_run` kept its signature. Nine pre-rule notebooks still hash in their own cells
  (exp_004/005/014/015/016/022/023/028/033) and the precheck will stop each one when it is next
  prepared for a run.

## Comparison submission and references built — 2026-10-28
- New exp052 Colab exporter and exp053 Kaggle offline inference: [run order](submission_comparison_20261028/README.md). Existing046 final seeds + calibration-selected05050% learned evidence, independent20ppm lead1, generation off; original packaged screening union retained. Inverse-only/uniform controls saved. Built locally, not run on Drive/Kaggle and no new score. User must export/upload own private package, pin its and wheels' versions, run full offline dry run, then submit learned arm. Champion remains user-reported0.244.
- Cached forward fragments preserved. Uncached candidates use explicit fixed-seed ring-pair order under current no-hashing policy; capped vocabulary can differ. Export includes a required tiny saved-score parity check. No claim of exact new-candidate CV parity or established0.7 route. T4 estimate2–6h unmeasured; hard stop7.5h refuses incomplete scored output.
- [references.md](references.md) cites busyaprime's supplied0.477 notebook and upstream authors; source-level compliance review is qualified. Host-cleared asset categories do not certify particular repackaged checkpoints. Official ms-pred also distributes NIST-trained models; exact training provenance remains necessary. Our project separately forbids all competitor trained artifacts; none adopted.
- Publishes completed050v1/v2 result reviews, full050v2 replay source/notebook, and corrected0.244 champion ledger. PR119 already merged; new branch codex/forward-submission-comparison from main2687529. Current root rules and historical executed notebooks preserved. No merge, Kaggle upload or submission by agent.

## Public0.477 notebook concept comparison — 2026-10-28
- Read J's `lb-0-477-two-0-472-fixes-merged-the-right-way.ipynb`, including its embedded59-cell0.465 base and eight helper source strings, by JSON/AST/base64 inspection only. J confirms competitor publicLB0.477; this is not our score. Visible run is a12-molecule smoke test (remaining rows placeholders), counts1–13/no error outputs,24.5min; hidden-run predictions/timings are unavailable. No competitor code was executed or imported; no weights, predictions, candidate lists, metadata tables or other assets adopted.
- Main gap to our0.244 exp028v4 is the integrated base, reported0.465 before final consensus/physical changes: two feature-rich candidate engines, trained tabular evidence ranking, precise-peak fingerprint models, adduct-shifted library and analog evidence, broader two-cut fragment support, and separate mass-indexed PubChem search with candidate-specific documentation/NP priors. Our submitted ranker still uses two histogram views plus a binary external-source premium and fixed library/ranker interleaving; recent046/050 research is not yet deployed.
- Transferable fusion concepts: choose rank1 conservatively and reorder remaining candidates more strongly; permit same-formula leader promotions only with multiple-spectrum physical/neural/engine support; preserve the original contender order while evaluating independent overlays. Their final merge keeps leader moves computed on V2 ordering and takes the rest from a stronger-tail ordering. Visible smoke has zero leader moves and final equals CUSTOM; authors report0.477 on the hidden rerun, not a smoke accuracy. Neither component attribution nor a0.7 route is established by the overall score.
- Prioritize our own fold-safe candidate-evidence combiner over another unchanged046/049 training sweep; include champion/046/050 learned+uniform scores, library max/mean/margin, mass error, analog and grammar evidence. Broaden grammar and test rank-dependent fusion next; build our own allowed documentation priors for the current pool before assuming a100M PubChem build is required. Existing remote ideas023/028/045/047/048/113 cover much of this; the lifted external-data hold is no longer a sufficient reason to leave047/048 blocked. New local117/118 record rank-dependent fusion and fixed-contender overlay evaluation.
- Important limits: their stronger/larger models sometimes lose in the reported experiment table; exact-formula panel benchmarks use oracle formula and are not deployable MRR; source allows generated candidates but gives no isolated class3 contribution. Current236/240 NP COCONUT coverage remains valid and does not measure hidden reach or spectral-reference quality. No new external asset/licence adopted, notebook/build/training/submission/commit/push/merge performed; source download unchanged.

## Current public baseline corrected to0.244 — 2026-10-28
- J reports **public LB0.244** from `fork-of-fork-of-fork-of-exp-028-fused-sub-fe140c.ipynb`; [reviewed run](next72_20261025/results.md). This is exp028v4: own existing ranker-b, external-source priorlambda+1.0 actually applied, independent entropy20ppm library, gate.7/leads3/3, analog off. It is the current champion, superseding the older0.237 reference. Score is user-reported; submission ID/date unavailable. Observed+.007 over prior best is not a same-run hidden paired comparison.
- Kaggle executed2026-10-25: counts1–13, no error outputs, RDKit2026.03.3/metric self-test, InternetOFF/GPUdisabled,17.9min. Both400-row/full25 outputs validated; appended publishing cell selects prior→submission.csv despite initial dry-run flag. Prediction/CV metadata blank; datasetVersion IDs present but slug/version mapping not recorded. Preserve this historical record; do not reexecute old file/run hashing in a new revision.
- Correct integration order: current0.244 champion versus the same system with final046/050 evidence on matched queries/candidates/reference controls, then calibration-selected fusion. Recent050v2 compares against wildcard046, **not this submitted champion**, so it establishes no measured LB or matched-CV gain over0.244. Do not automatically replace the existing ranker/library3-lead behavior with wildcard/lead1. Earlier0.27 chat forecast was weakly anchored to stale0.237 and is not a calibrated prediction.
- For the0.7 objective, stop unchanged049/046 sweeps; prioritize orthogonal candidate discrimination (including existing independent fingerprint-predictor direction) and051/other spectrally constrained new-structure reach, with answer recall and ranks1–2 reported. Useful050 evidence is a component, not an established0.7 route. Local review/ledger updates only; source notebook unchanged, no new GitHub/Kaggle action.

## exp_050 scoring-only finishing replay completed and reviewed — 2026-10-28
- [Results](forward_finish_20261027/results.md): corrected independent20ppm/lead1 fusion, both final046 seeds, generation off. Calibration-selected50% learned blend gives NP C1/C2/C3 **0.684757/0.365876/0** versus frozen **0.659036/0.311452/0**. C2 +.054424 CI95[.013952,.095231] (~17.5% relative); C1 +.025721 CI[.001702,.051022]. Supported incremental ranking gain under matched evaluation; no hidden-score or established0.7 claim.
- Attribution remains inconclusive: calibration-selected uniform25% C2 **.364872** versus learned50% **.365876**, difference+.001004 CI[-.022167,.023690]. Uniform50% with the same learned background reaches.366337; no demonstrated unique learned-intensity advantage. Tuned grammar-only coverage.359889 also improves over frozen. Fixed learned25% .372294 is diagnostic, not a replacement selected on NP. Keep calibrated50% learned and uniform alternatives; prioritize vocabulary/background work over unchanged intensity-network scaling.
- Original C2 replay exactly matches.3205593576478748; all eight embedded modules match local sourcefd9daf2ab40b, ordered experiment counts and no error outputs. No new result-invalidating defect found in source/reference/control audit and tiny CPU metric/probability checks. C1 is intentionally a new clean spectrum split; priorC1.615088 is not the matched baseline. Original96 calibration/240NP identities remain iterative development; no fresh confirmation. C3 answer-access audit passes and zero remains structural without generation.
- Run `exp_050/v2-evidence-replay/20261027-2213`: forward best/resume/summary preservation and executed-notebook archive both succeeded. A10080GB **210.1min** versus forecast40–120min; C1 scoring152.7min (~73%) dominates. Budget3–5h for similar full replays. Saved metrics/ranker-only/per-query records are on Drive, not all printed in this download.
- Proceed with051/new-candidate reach and matched forward/uniform reranking; no retraining or rerun of050v2 needed for this result. Existing eligible own weights/competition data/registered COCONUT only. User download and source checkpoints unchanged; local ledger updates only, nothing pushed, merged, uploaded or submitted.

## exp_050 scoring-only finishing notebook built locally — 2026-10-27
- [Notebook](forward_finish_20261027/notebooks/exp_050_forward-fragment-evidence_v2.ipynb), [run guide](forward_finish_20261027/README.md): automatically preserves completed050 best/resume/summary files, loads both final046 checkpoints, and compares learned evidence with uniform fragments, learned-background-matched uniform fragments and simple mass support. No training or new candidate generation.
- Original050 candidate lists and saved fragment vocabulary remain fixed/read only. Independent20ppm library/confidence is rebuilt, shared fusion is frozen on calibration, zero forward remains selectable, and learned/control mixtures plus ranker-only/paired reports are saved. C2 query recipe is unchanged and checked against original metrics. C1 uses a new clean row-order exact-array split with rebuilt references, so no claim to reproduce oldC1 exactly. C3 is checked structural zero.
- Existing96 calibration identities were already used to select source weights; no fresh confirmation or hidden-score forecast is claimed. New timestamped plain-path/size/mtime run records follow current no-file-hashing rules; minimal source stamp only. No new external asset or NIST use. A100 High-RAM40–120min estimate provisional; only train parquet, exp004 keys, original046 final checkpoint/meta files and completed050 run are required.
- Built, unexecuted. Notebook/import/config/stamp checks plus tiny synthetic CPU architecture/probability/backup/reopen/cache/library/report checks only; no competition data, GPU run or broad suite. Source training files remain unchanged; no commit, push, upload, merge or submission.

## exp_050 forward fragment evidence completed and reviewed — 2026-10-27
- [Results](large_gain_20261026/results_exp_050.md): positive retrieval-ranking pilot under its recorded evaluation. Calibration-selected25% forward /75% packaged-inverse mixture gives NP C1/C2/C3 **0.641915/0.320559/0** vs **0.619089/0.262340/0**. C2 +.058220 CI95[.031608,.086275] (~22.2% relative), C1 +.022826 CI95[.007657,.041840]. C2 top1 34→47/240, top25 184→199/240. Candidate reach stays236/240; no hidden score or established0.7 route.
- Do not equate this with gain over the stronger final046 baseline .311452: older inverse weights and legacy clipped-library fusion are used in050. Preserve learned weights and do a scoring-only replay with final046 weights, corrected independent20ppm library/confidence, matched candidates/fusion and a zero-forward option. Uniform-fragment/simple mass-support control is also missing, so the learned-intensity contribution versus grammar alone is unresolved. The printed forward-standalone arm still includes production library fusion.
- Training reached6,000 updates with forward-ranker calibration C2 rising .217287→.234048; best is final checkpoint. Recent grammar coverage ~34–35% is square-root-intensity-normalized training weight under a mass-match criterion, not held-out coverage/MRR ceiling. Broader grammar/truncation diagnostics may be useful after matched replay. C3 remains structural zero;051 must supply new candidates before this scorer can help class3.
- A10080GB195.2min (~3h15m), source8f6128791aecmatches authored package; visible training/report outputs complete, no unhandled error outputs. All nine execution counts are null, so fresh execution order cannot be established. Results archive succeeded but automatic notebook-copy failed with handled NoneType TypeError; user download preserves outputs. Run `exp_050/v1/af4c7e22cf2a87c59957`; keep best/resume checkpoints, fragment bank and scores. No retraining needed for archive/evaluation fixes.
- Review updates local ledgers only; no new notebook, training, file/run hashing, commit, push, upload, merge or submission. PR119's earlier snapshot is unchanged by this local review.

## exp_046/047/048 cannot archive their own run — fixed before any of them is run — 2026-10-28
- `next72.finish` (the final LOG & ARCHIVE cell) reads `cfg['archive_timeout_s']`, and the CONFIG cells of
  **exp_046**, **exp_047** and **exp_048** never defined it, so all three would have raised `KeyError:
  'archive_timeout_s'` in the last cell — after the full run, before `results.md` or the executed notebook
  were written. Added `'archive_timeout_s': 45` to the three notebook CONFIG cells and to
  `configs/exp_046.yaml`, `configs/exp_047.yaml`, `configs/exp_048.yaml`, matching exp_043/044/045.
- **exp_028 v4 is NOT affected**, contrary to a first reading: it has its own final cell and never calls
  `next72.finish`. The `cfg['archive_timeout_s']` occurrence in it is inside the cell-00 source copy only.
- Nothing was run. No `src/casmi/` change, so no re-stamp: the three notebooks keep stamp `78f997640de9`.
  Precheck 0 errors / 0 warnings on all three; tests 423 pass, 7 skip, with the same 12 failures and one
  collection error that this container always has for the missing `torch`.
- **Still open (exp_043 v2 CLOSED 2026-11-03, see the section above):** no executed record exists
  on main for exp_042, exp_044 v2, exp_045, or the
  GitHub-track exp_046 / exp_047 / exp_048 — no `experiments.csv` rows, no `executed_experiments/`
  folders, no open PRs. The `exp_046` and `exp_050` rows that `experiments.csv` does carry are the **local
  wildcard namespace**, a different experiment from the fingerprint predictor. Runs reported in chat are
  not recorded anywhere in the repo.

## Local wildcard research published for review — 2026-10-27
- Branch `codex/wildcard-research-update`, based on current GitHub main. [Handoff and notebook index](docs/WILDCARD_RESEARCH_UPDATE_2026-10-27.md) collects original/recovered/finished wildcard, 049 v1/v2, running 050 and unrun 051. Prior next-72-hours work is already on main; it is not duplicated.
- Completed runs remain research snapshots with their original code/configuration and distinct local experiment namespaces. Current root rules and GitHub experiment 046/047/048 remain authoritative. No historical notebook is re-stamped; no model/data assets, cache fixtures, dependency folders or credentials are published.
- Current decision: retain frozen final wildcard weights and corrected independent-library lead1/gen-off baseline. Revised 049 creates real hard subsets but finds no large gain. Review 050 and test 051 candidate reach next; 0.7 remains unestablished. Unrun historical drafts require current-policy cleanup before another run, including rules.md §0.9 no file/run hashing. Do not use the old offline 047 draft as a ready submission.

## Revised exp_049 completed and reviewed — 2026-10-27
- [Results](hard_negative_v2_20261027/results.md): frozen final ensemble C1/C2/C3 **0.615088/0.311452/0**, random **0.617396/0.304393/0**, hard **0.614944/0.303431/0**, wide **0.618769/0.312267/0**. Hard-random C2 -0.000962 CI95[-0.013787,0.011387]; hard-frozen -0.008021 CI95[-0.026571,0.009368]. No large >=.02 hard-negative gain. Tuning chose frozen; confirmation status NO_TUNING_GAIN. Wide's NP gain +.000815 CI[-.017149,.018553] does not justify switching by report-set selection.
- The intended mining contrast worked: 5,118 usable records, median16 negatives, identical hard/random sets3.28%, mean overlap33.7%, mean teacher-score separation+2.85raw units. Same-formula diagnostic n230 frozen .368767 vs hard .354080, wide .369076; no isomer-ranking lift. Both seeds/all six arms completed2,000 updates. Original identical-slate limitation no longer explains failure.
- Corrected common independent20ppm-library/lead1/gen-off fusion; frozen raw C2 .351688 vs fused .311452 at C1 .330854 vs .615088 leaves input-only fusion work. Tuning C2 has32/64 reached answers vs236/240 NP, so selection population mismatch remains. Confirmation is reserved only within this revision; NP and original calibration are previously inspected. No hidden-score estimate or established0.7 route.
- C3 audit confirms0 answer access across neural/library/generated/padding for96cal/240NP; zero is structural for ranking-only, not an unexplained model failure. Keep frozen final baseline, preserve all weights/scores, stop unchanged049 sweeps, and finish/review050/051. Minor duplicate library enrichment reads cached hits and prints audits twice; fusion applies once, no rerun needed.
- Run `exp_049/v2-subset-finals/bf7105993425ab7bcf95`, sourcea66e040c8e34matches authored; counts1–11, no errors, A10080GB56.3min, archive succeeded. Review updates local ledgers only; user notebook and running050 untouched; no commit/push/upload/submission.

## Revised exp_049 built locally — 2026-10-27
- [Notebook](hard_negative_v2_20261027/notebooks/exp_049_hard-negative-ranking_v2.ipynb), [inputs/run guide](hard_negative_v2_20261027/README.md): actual <=16-negative subsets and overlap/hardness diagnostics; matched random/hard/wider-slate fine-tunes from both final 046 seeds, with frozen final controls. Default 2,000 updates/arm, validation every 500, step zero selectable; optimizer/RNG and selected/final checkpoints remain resumable.
- Correct independent 20-ppm library/confidence, generation off, common fusion selected on frozen tuning weights and identical across arms. Deterministic 64 tuning / 32 confirmation subdivision of original calibration (previously inspected, not fresh); NP remains iterative development. Original vector pairs screen, final models rerank. No new external asset or NIST use.
- Investigated original 049 C3=0: answers deliberately excluded from pool/reference access, all chemistry seed counts zero, reported candidate reach 0/240. This is a structural zero in a ranking-only control, not evidence that additional negative training can recover class 3. Revision explicitly audits neural/library/generated/padding answer access and stops on isolation failures; 051 tests generation. No demonstrated 0.7 route.
- Isolated local bundle writes only `exp_049/v2-subset-finals/<digest>`; original 046/049 and running 050 untouched. Needs original export/data plus existing `seed_42/resume.pt` / `seed_1337/resume.pt`, no 050 result/new dataset. A100 High-RAM estimate 1.5–4h provisional; separate GPU/runtime if concurrent with 050.
- Built, unexecuted. Static precheck/import/config/source checks and small synthetic CPU update/resume/cache/metric checks only; no competition data, GPU run or broad suite. No commit, push, upload or submission.

## exp_049 hard-negative ranking completed and reviewed — 2026-10-27
- [Results](large_gain_20261026/results.md): hard C1/C2/C3 MRR **0.623003/0.250746/0**, random **0.629392/0.247795/0**, frozen ensemble **0.619089/0.262340/0**. Hard-random C2 +0.002951 CI95 [-0.010950,0.016831], below predeclared +0.02 scaling target; no large hard-negative gain under recorded evaluation. C2 reach 236/240; same-formula hard .305970 vs random-trained .310890, uniform order .159817 on 230 non-singletons. No hidden-score estimate or established 0.7 route.
- Design limitation: code uses all eligible negatives whenever <=63; median total negatives 35 implies at least half of 5,274 usable mined slates have identical hard/random negative identity sets. Exact overlap needs mined JSONs. Future mining must create a real subset contrast and measure hardness/overlap. This run does not refute hard-negative mining generally. Later calibration checkpoints worsen, so do not simply extend training.
- Both reported policies retain legacy clipped-library/confidence fusion; corrected independent-library replay needed before adoption, without retraining. Hard/random share packaged seed42 warm start; frozen baseline is a two-seed ensemble. NP is iterative development, single seed and 96 calibration identities. Continue 050 and independent 051; preserve selected and final weights, mined records and caches.
- All code counts 1–9, no error outputs, source matches authored 8f6128791aec; A10080GB, BF16 training/FP32 evaluation, RDKit2026.03.3, 41.9min, archive succeeded. Run `exp_049/v1/1079b2d57e211131ed56`; user download untouched. Review updates local ledgers only; no commit, push, upload or submission.

## Wildcard v3 completed and reviewed — 2026-10-26
- Additional deep audit of executed source: no new result-invalidating checkpoint-column, cached-score, metric/dedup or reference-isolation defect reproduced; targeted checks include fresh/cache mapping and independent official-SMILES metric parity across all nine checkpoint views. Missing matched selected-policy generation-off and same-fusion best/final controls can be computed CPU-only from existing scores. C1 loss -0.00829 exceeds the 0.005 calibration allowance on the report and safety is not established; positive C2 CI does not certify minimum +0.02. Cap24 result does not close switch16, final-weight reseeding or bridges; 441 policies on 96 identities create selection uncertainty. Graph-model expressiveness has a synthetic regular-isomer collision, with real NP impact unknown. No further full rerun recommended before the cheap matched controls.
- [Results](wildcard_finish_20261026/results.md): calibration-selected all-four/independent-library/lead-1/direct/offset--1 policy gives NP **C1 0.610798, C2 0.294953, deleted-C3 0.002443**. C2 +0.032613 CI95 [0.012341,0.053407] vs v2 database; C1 -0.008290 CI crosses zero. Supported development gain; no hidden score or established 0.7 route.
- Raw final-ensemble C2 0.351855 vs packaged ensemble 0.313827; preserve all four checkpoints because calibration selected their blend. Confidence correction alone changed no NP scores (zero NP false leads, five per calibration proxy); independent restoration alone slightly worsened NP scores. C3 16/240 proposal reach, six top-25, zero top-3. Expanded cap pilot 1/24 answer before/after, no ordering lift. Networking remains untested: no calibration edges, 63/240 NP C2/C3 nodes connected. Pilot replays 049–051 skipped.
- A100 80GB, 63.0-minute session; source 178489afe2ec plus visible empty-array hotfix, exact v2 replay and FP32 parity passed, archive succeeded. Early execution counts missing, so strict fresh-run order cannot be proven. NP is iterative development. Proceed to 049/050/051; no further 046 rerun warranted by this result alone. Local ledgers updated only; nothing committed or pushed.

## Wildcard v3 finishing notebook built locally — 2026-10-26
- Runtime hotfix identified during execution: a fresh query with zero neural candidates created final-score shape (0,0) instead of (0,2), then failed the shape check. Fix preserves the expected model columns for empty rows; existing library/score caches are reusable. Drop-in runtime patch supplied; no model retraining or cache deletion needed.
- [Notebook](wildcard_finish_20261026/notebooks/exp_046_wildcard-molecular-sudoku_v3.ipynb), [inputs/run guide](wildcard_finish_20261026/README.md): independent 20-ppm library/confidence pairing; exact v2 replay; ranker-only and leads 0/1/3; saved best-versus-final checkpoint comparison on a fixed candidate universe; bounded calibration-only cap audit; network explicitly untested when calibration has no edges. No model training or new embedding.
- Reads original v1 export plus final `seed_42/resume.pt` and `seed_1337/resume.pt`, and reviewed v2 run `16c91d31b29ff96569c0`. Original runs remain read only. Optional corrected replay of completed 049–051 uses original candidates/weights and new output folders; running training jobs need not restart.
- Built, unexecuted; focused static/config/import/stamp and tiny replay/fusion checks only. No full-data/GPU run, broad suite, external asset, commit, push, merge, upload or submission. No new result/scoreboard row. NP remains iterative development, 0.7 unestablished.

## Wildcard v2 completed and reviewed — 2026-10-26
- Follow-up forensic audit qualifies the earlier run-correctness assessment: recovery clips the 20-ppm Layer-A list to the 10-ppm ranker window but still gates fusion on the unfiltered library maximum. Remaining confidence/list mismatch can hurt ranking; affected-query count is unknown. Reported 0.26234 C2 includes production fusion and is not a standalone scorer ceiling. Saved-state fusion/lead/ranker-only controls and proper independent library handling are warranted before final adoption; no retraining is needed to investigate. Calibration had zero network edges, so network-zero selection does not reject joint inference. Source copies in new pilots share this evaluation limitation; trained weights remain usable.
- [Run results](wildcard_recovery_20261026/results.md): A100 80GB, 51.9 minutes, source 9a79585a7477; execution counts 1–9, pinned RDKit, authenticated inputs, no unhandled errors, archive succeeded. Optional BF16 dtype failure safely reverted to FP32.
- Selected NP C1/C2/deleted-C3 MRR **0.616708 / 0.261913 / 0.002334**; corrected database control **0.619089 / 0.262340 / 0**. Generation C3 CI95 [0.000497,0.004787] is positive but tiny; C1 -0.002381, C2 -0.000427 (CI crosses zero), equal-proxy mean slightly lower. Keep database control pending next experiments. No hidden score or established 0.7 route.
- Frozen weights reused: gains over v1 include library fusion and inference changes, not further learning. NP is iterative development. Library-only row includes database padding; its C2 number is not spectral matching. Detailed NP reach/legacy audits are on Drive and absent from printed outputs. No full rerun needed; proceed with 049/050 scoring and 051 broader reach. Local ledgers only; no commit/push/upload/submission.

## Three larger-gain notebooks built locally — 2026-10-26
- At J's request, built [exp_049 hard-negative ranking](large_gain_20261026/notebooks/exp_049_hard-negative-ranking.ipynb), [exp_050 forward fragment evidence](large_gain_20261026/notebooks/exp_050_forward-fragment-evidence.ipynb), and [exp_051 scaffold fragment assembly](large_gain_20261026/notebooks/exp_051_scaffold-fragment-assembly.ipynb). [Inputs/run order](large_gain_20261026/README.md). All unexecuted; no new result or scored row.
- Use original local wildcard v1 export and unchanged existing Drive assets. 049 compares paired random/hard fine-tunes; 050 trains an own forward-intensity GNN with unexplained-peak background and zero-weight control; 051 joins training-only attachment fragments with observed-mass constraints, a matched-ceiling edit control and separate truth-assisted grammar diagnostics.
- Frozen training/calibration/NP identities and candidate screening; all NP identities excluded from supervised training. NP reporting is iterative development. Target remains 0.7 without a demonstrated feasible route. No new external data/checkpoints, NIST assets or services adopted.
- Local A100-oriented build only: focused imports/configuration/cell/source checks and tiny numerical/fragment checks; no full-data run, broad suite or GPU execution. Own model training and candidates save resumable Drive checkpoints. No commit, push, merge, upload or submission; earlier bundles and unrelated changes preserved.

## Wildcard inference recovery built locally — 2026-10-26
- [exp_046 v2 recovery notebook](wildcard_recovery_20261026/notebooks/exp_046_wildcard-molecular-sudoku_v2.ipynb), [run guide](wildcard_recovery_20261026/README.md): Colab A100 High-RAM, loads completed v1 best checkpoints and graph/vector export; no retraining. Separate content-addressed results and per-query resume.
- Corrects scored padding, permits generation-off, compares both saved seeds/ensemble, checks C1 reference retention, reserves proposal sources and explores bounded two-edit mass bridges. Historical checkpoint-selection weakness remains; current NP report is iterative development, not a fresh holdout. No demonstrated path to 0.7 yet.
- A100: cached query encoding, GPU pool vectors, batched frozen scoring, optional BF16 after a small numerical guard. Optional existing cuDF scalar join uses an end-to-end parity/speed check; pandas fallback. cuDF Apache-2.0 verified from its official repository LICENSE on 2026-10-26. No cuML use or new external data/model assets.
- Requested limited verification: notebook imports/order/config/stamp plus tiny CPU scorer parity (max error 5.96e-8), padding/empty-network and mass-bridge checks. No full suite, competition-data execution or local GPU run. Runtime estimates remain provisional.
- Run this recovery before deploying; original exp_047 v1 does not contain the corrected path. No commit, push, merge, upload or submission; unrelated edits and original artifacts preserved.

## Wildcard built locally for chat delivery — 2026-10-25
- Local idea_107: **Molecular Sudoku**, a high-risk one-week attempt toward 0.7 using an own continuous-peak/candidate-graph scorer, bounded virtual chemistry, and input-only joint inference across related queries. Target, assumptions and likely failure points are detailed in the notebook; no claimed path or score is established.
- [Primary notebook](wildcard_20261025/notebooks/exp_046_wildcard-molecular-sudoku.ipynb), Colab A100 High-RAM, trains fresh models and excludes all NP identities from supervised spectra/slates and tuning. [Offline companion](wildcard_20261025/notebooks/exp_047_wildcard-offline-inference.ipynb), Kaggle GPU, Internet OFF, dry run by default. [Inputs](wildcard_20261025/README.md).
- Static import/name/order checks, syntax/stamps and one tiny forward/backward plus mass-valid graft interface check; no full-data run or expanded tests. Captured host rulings and registered competition/COCONUT assets used; no new external dataset, checkpoint or service adopted.
- Current request is local chat delivery. No wildcard commit, GitHub push, merge, Kaggle upload or submission; PR #114 and unrelated edits remain untouched.

## The board sits at 0.70 and we predict 0.237 — three experiments on the two headrooms (2026-10-25)
- **J: "we need more aggressive ideas than that. The leaderboard is sitting at .7."** What follows is the
  arithmetic that turned that into a build order, then the three experiments it bought. Nothing here is a
  run; all three are built and unexecuted.
- **Where our 0.237 goes, read off the board.** Using the recorded (and still **UNVERIFIED**, §9 — it comes
  from a competitor forum post) class decomposition `MRR = 0.16·m1 + 0.45·m2 + 0.39·m3`, and exp_010's
  measured C1 of 0.9306, class 1 contributes `0.16 × 0.9306 = 0.1489` of a 0.237 prediction. The remaining
  **0.0881** has to come out of m2 and m3. With m3 = 0 that is m2 = 0.0881 / 0.45 = **0.196**, and since
  exp_029 measured m2 as `coverage × MRR-given-reach` with ranking-given-reach at **0.4156**, the test-side
  coverage this implies is **0.196 / 0.4156 = 0.471**. Allowing some de-novo credit lowers it: 0.429 at
  m3 = 0.02, 0.367 at 0.05, **0.263 at 0.10**.
- **That kills the "reach is the wall" framing.** On the implied test reach, perfect ranking is worth
  **+0.124** (m2 → 0.45 × 0.471 = 0.212) and perfect reach at today's ranking is worth **+0.099**
  (m2 → 0.45 × 0.4156 = 0.187). The two headrooms are the same size. exp_029's 0.269 coverage and the
  0.78 reach wall we had been quoting are a property of **our CV query mix**, not of the hidden test, and
  were being read as a ceiling they do not establish. Both levers get work; neither is "the" wall.
- **A leader at 0.70 is not compatible with those shares and retrieval alone.** Retrieval-only (m3 = 0)
  caps at `0.16 + 0.45 = 0.61`. Reaching 0.70 needs m3 ≈ `(0.70 − 0.61)/0.39 = 0.23` on top of a perfect
  m1 and m2 — or the 16/45/39 shares are wrong. Either way the number is a reason to **verify the shares**
  (§9 open question) and to stop treating Layer C as optional. Recorded as an inference from an unverified
  input, not a finding.
- **What the audit before building found, and what it ruled out:**
  - **PubChem whole was already priced and it was not useful.** `pubchem_slice` records two teams gaining
    +0.001 to +0.002 from adding all 120M structures: thousands of candidates per mass window and the
    ranker drowns. exp_043 v2 says the same from our side — the ranker's same-formula advantage is largest
    where there are few competitors. So a bigger pool is **not** on the build list as an act of faith.
  - **The contrastive encoder (exp_013) is blocked but its peak transformer is not.** `encoder.py` is
    written and exp_013 is gated on exp_012's cross-instrument key census (1,812 honest keys against a
    5,000 minimum). That gate blocks the **InfoNCE framing**, not the architecture, so the transformer is
    reused under a supervised objective instead of sitting unrun.
- **exp_046 — supervised fingerprint prediction (idea_113, `src/casmi/fp_predictor.py`).** MIST-style: a
  peak transformer reads the spectrum and predicts the Morgan fingerprint directly (per-bit BCE), then
  candidates in the window are scored by Bernoulli log-likelihood or cosine against the predicted bits.
  Tokens carry the precursor as token 0 and sin/cos of both m/z **and neutral loss**. This attacks the
  **ranking** headroom, which the arithmetic above says is the larger of the two. Pre-registered gate:
  beat exp_027's **0.4156** ranking-given-reach by **+0.05** on exp_029's honest pool, same queries, same
  fingerprint space (`assert_same_fingerprint_space` refuses a mismatch). A100.
- **exp_047 — the formula filter, with an oracle arm (idea_114, `src/casmi/formula_window.py`).** Every
  Layer B run so far drew candidates from a ±ppm **mass** window, which admits every wrong formula whose
  mass lands there. Three arms, one scorer, one query set: `mass` (today), `oracle` (window restricted to
  the **true** formula — a **ceiling, never deployable**), `predicted` (restricted to a formula model's
  top-k). Read the oracle first: it prices the entire formula lever in minutes on CPU without training
  anything, and if the ceiling is small then exp_018 does not need re-running at all. Verdicts are reported
  as two separate fields, `verdict_ceiling` and `verdict_deployable`, so the oracle can never be quoted as
  a result.
- **exp_048 — price pool dilution before building one (idea_115, `src/casmi/pool_dilution.py`).** Instead
  of building a 120M-structure pool and finding out, pad each query's real window with mass-nearest pool
  rows at 1×/2×/4×/… and measure MRR against window size. The answer is never removed, so the arms stay
  paired and the only thing that changes is how many wrong candidates the scorer must beat. `fit_decay`
  gives MRR lost per doubling, `project` extrapolates to a target density **and reports how many doublings
  past the data it reached**, and `decide` passes only if `target_coverage × projected_ranking` beats
  today's product by the bar. **It is a projection, labelled one in the output:** SUPPORTED means the build
  is worth its days, never that the gain is real. Explicitly gated behind exp_046 — a scorer that cannot
  hold rank under density makes the answer moot.
- **Built, tested, not run.** Three modules in `src/casmi/`, 61 new tests passing
  (`tests/test_fp_predictor.py`, `test_formula_window.py`, `test_pool_dilution.py`), three 10-cell
  notebooks stamped `78f997640de9`, all precheck clean (0 errors / 0 warnings). Both new experiments that
  score a candidate list use `fusion_gate.reciprocal_rank` on canonical keys, not `metric.reciprocal_rank`
  on SMILES, because the pool's keys **are** the metric's keys.

## PR #114 review fixes — 2026-10-25
- **Review of the merged 72-hour batch (PR #114) found five gaps; all fixed on `claude/project-thread-g9c19i`.** Nothing was run; no results change.
  1. **Main was red on two non-torch tests.** The new modules moved the package hash without re-stamping exp_017 v3 / exp_020 v2 / exp_021 v3 (the PR #107 stamp debt again), and `test_fuse_channels`'s exp_028 cell-01 guard searched for `CONFIG = dict(` while v4 writes `CONFIG = {`, so the test that exists because v2 died on Kaggle in cell 01 no longer covered the notebook going to Kaggle. Seven notebooks re-stamped (`021abdbf384a`); the guard now matches both forms and runs cell 01 with only the torch statements removed, asserts included. v4's CONFIG passes it (`analog_mode='off'`).
  2. **exp_044 → v2: budget that reaches its depth, plus a ladder.** v1's beam let 16 seeds × up to 256 switches spend the whole 2,048-evaluation budget at depth 1, so the nominal depth-2 search never reached depth 2 and late seeds were never expanded. Evaluations and seconds are now split over remaining depths with round-robin across the frontier, `*_depth_reached` is reported, and new cell 05 runs a depth/beam ladder (1/16/512/10 s, 2/16/2,048/30 s, 3/32/6,144/90 s) on 48 seeded NP queries: recall, MRR@3, censoring and seconds per molecule. Worst case +~1.7 h.
  3. **Seeded move order.** 2-switch bond pairs (and legacy edits) were visited in atom-index order with a 256-unique cap, so a truncated expansion was a biased prefix that under-explored bonds on high-index atoms. Both now use a per-molecule seeded permutation (`repair_probe.molecule_rng`).
  4. **exp_043 → v2: a real spectrum-blind baseline.** v1's "blind" order sorted same-formula isomers by mass then key; they tie on mass, so it was a second random order. It is now a Morgan-bit prevalence log-likelihood over the honest pool's train side (`ranking_probe.prevalence_weights`); the old order stays as `keyorder_rr`, and `blind_vs_random` plus per-size `vs_blind` are reported. exp_044 v2 reads exp_043 v2.
  5. **Ledger.** The 72-hour table moved below the ledger preamble, idea_104/105 record their v2 changes, and the surviving ideas from the research-direction review are registered as **idea_107–112** (peak–graph scorer, exp_019 audit + mass-shell decoding, own COCONUT structure prior, PubChem isomers as training negatives, the deferred large virtual pool, glycoside specialists deprioritized), with a note on the FRIGID correction and the rank-1–2 requirement for generated answers.
- **Tests:** 352 pass, 4 skip; the 12 failures are all `ModuleNotFoundError: torch` in this container. New `tests/test_next72_repairs.py` covers the three code fixes. All seven re-stamped notebooks pass the precheck with 0 errors / 0 warnings.
- **Still open, not part of this fix:** exp_042's executed record (results.md row, `experiments.csv` row, executed copy) is not on main yet.
- **Run order unchanged:** exp_028 v4 dry run and exp_043 v2 first (exp_045 independently), then exp_044 v2 on the completed exp_043 v2 run.

## Next 72 hours — built, awaiting execution (2026-10-25)
- Target remains **0.7 MRR@25**; this batch measures the next ranking/repair route and does not establish feasibility. J's exp_042 outputs confirm 236/240 NP-example structures in COCONUT, with both agreement checks passing. This is structure coverage on that library, not a hidden-test estimate.
- Plan and exact inputs: [next 72 hours](docs/NEXT_72_HOURS_2026-10-25.md). Built **exp_028 v4**, **exp_043** (now v2), **exp_044** (now v2), **exp_045**, with reusable helpers and source stamps. All unexecuted; no results or scoreboard entries added.
- exp_028 v4 wires the +1.0 source prior into in-window scoring, shares embeddings with the zero-prior baseline, disables analogs and validates full 25-slot outputs. It defaults to dry run; scored filename requires exact dataset versions, reviewed CV record and a predicted LB. Attach competition, casmi26-wheels, casmi26-exp004-keys including metadata, and casmi26-ranker-b (already contains both weights and the COCONUT union pool).
- exp_043 measures same-formula ranking versus capped random/blind orders, formula seed coverage, fingerprint mismatch and a real spectrum-holdout retained-answer cost control. Original exp_027 training identity is required to authenticate model exclusion. Small NP report sample remains explicit.
- exp_044 follows exp_043 with bounded formula-preserving switches versus legacy edits, local score geometry and oracle nearest-relative/path diagnostics. Censored searches are not impossibility claims; truth-seeded diagnostics remain separate from prediction-input search.
- exp_045 can start independently on A100 High-RAM: paired fresh CE/adduct controls exclude every NP-example identity from supervised training/calibration, including cross-library spectra, then evaluate the full NP report population. One-seed pilot, no production export.
- Validation: imports, cross-cell names/order, source syntax and stamps checked; 34 existing focused checks passed during authoring. J requested reduced pretesting, so no expanded test sweep or added test file. Full competition-data execution remains for Colab/Kaggle.
- Publishing authorized by J: ordinary branch push and PR for J to approve; no merge, Kaggle upload or submission. Existing unrelated local changes preserved.

## Two paths — 2026-10-18 (J)
- **External-data hold lifted as a second path** (Decisions 2026-10-18, rules §0.8). **Path A**: competition data only, pushed to the extreme — a generation engine aimed at C2 and C3 together (class-2 structures are never in train, so path A reaches them only by generating them). **Path B**: external data, starting with COCONUT — a retrieval engine for C2 that also gives generation better building blocks. Both feed one fused 25-slot list. Plan: [docs/TWO_PATH_PLAN_2026-10-18.md](docs/TWO_PATH_PLAN_2026-10-18.md).
- **Built (not run):** `casmi.external_pool` with `check_external_policy` (every notebook from here on sets `CONFIG['external_data']`); `notebooks/exp_005_candidate-db_v2.ipynb` — COCONUT pool keyed by the metric's own key, structure coverage per train library (pre-registered 80% bar on enveda-np-examples), slate density vs train-only and union pools, packaged for a private Kaggle Dataset `casmi26-coconut-pool`. Colab CPU High-RAM, ~1–2 h.
- **Built (not run), the §3 repair:** `casmi.pool_cv` + `notebooks/exp_029_honest-pool-cv_v2.ipynb` (Colab T4, path B). The deployment pool is train minus the held-out fold **plus COCONUT exactly as it is**, so a held-out structure is reachable only where COCONUT happens to hold it; `pool_cv.assert_honest` refuses to evaluate a pool the holdout leaked into. It reports coverage (Wilson), MRR given reach, their product as the honest C2, and the overstatement against exp_027's inflated pool on the same queries. Pre-registered bar: honest C2 >= 0.20, unchanged since before any coverage number was seen. This is the first C2 number of ours that can see a coverage failure. **v2 (2026-10-19):** queries come from the NP libraries only and are reported per library, because exp_005 v2 found COCONUT covers 0.983 of enveda-np-examples but 0.091 of all train structures (enveda-180's drug-like chemistry gets almost no hits, idea_081); measuring over all of train would score chemistry the test set does not contain. Fold 4's two halves are still exp_027's exactly.
- **Built (not run), shared by both paths:** `casmi.ranker_prod` + `notebooks/exp_027_production-ranker.ipynb` (Colab A100; trains the exp_015 two-view ranker on all train but one held-out fold, decoys from the deployment pool, exports `casmi26-ranker-a` or `-b` only when it beats mass ordering by ≥0.020 C2) and `notebooks/exp_028_fused-submission.ipynb` (Kaggle offline; exp_002 v7 Layer A + the ranker under confidence-gated fusion; refuses a ranker Dataset from the other path). Their two LB scores are the idea_075 component-ablation probes against Layer A's 0.149.
- **Defect found while building:** exp_014/015/016 CONFIGs carry `'[M+Cl]-': (-34.969402, 1)`, the wrong sign, so chloride-adduct queries sat ~70 Da from their own structure and never found their window. Chloride is rare (exp_003: 2 spectra in np-examples), so the recorded numbers move little; `ranker_prod.ADDUCT_SHIFTS` has the correct sign and covers all 12 adducts seen.
- **exp_027 path A done (SUPPORTED, 2026-10-18)** — upload `casmi26-ranker-a`, then exp_028 path A.
- **exp_030 ran (2026-10-20): REJECTED, keep exp_028 v1's gate (τ 0.7, leads 3/3) for path B.** Best calibrated gate (τ 0.7, leads 1/5) gains +0.0013 CI [0.0004, 0.0022] weighted MRR@25 on the report half, under the 0.005 bar. τ 0.7 already separates the CV scenarios (87% of in-library rows to Layer A, 7% of not-in-library). Weighted CV 0.189 vs 0.142 for Layer A alone, which matches Layer A's LB 0.148/0.149, so predicted path-B LB ≈ 0.19. Honest-pool ranker MRR on class-2 stand-ins is only ~0.10–0.11 (exp_029 v2 should split coverage from ranking). Test routing (100%) is the visible-test enveda-180 artefact. [results](executed_experiments/exp_030/results.md).
- **exp_028 path A scored 0.148 (sub-1019-1, 2026-10-19): REJECTED, no gain by construction.** The τ 0.7 gate routed 400/400 molecules to Layer A, and the path-A ranker pool holds only train structures Layer A already reaches. Calibrate τ on CV before exp_028 path B.
- **exp_028 path B scored 0.237 (sub-1020-1, 2026-10-20): SUPPORTED, new best (was 0.149).** Same gate (400/400 routed to Layer A), so the +0.088 came from ranker picks at ranks 4+ on the train ∪ COCONUT pool. Next: LB probe with the ranker leading (`fusion_tau=1.01`).
- **Ranker-first probe scored 0.215 (sub-1020-2): REJECTED**, −0.022 vs 0.237. Keep Layer A first; next probe Layer A #1 only, then the ranker (`fusion_tau=0.0, fusion_lead_a=1`).
- **Alternating probe scored 0.218 (sub-1020-3): REJECTED.** All three path-B orders scored: Layer A top 3 first 0.237 (best), alternating 0.218, ranker first 0.215. Layer A wins ranks 1–3.
- **exp_033 ran (2026-10-20): REJECTED, PubChem NP slice not worth packaging.** NP-library coverage gain over COCONUT 0.0022, CI [0.0019, 0.0025], vs the 0.03 bar. Only 6 of 936 SID-Map depositors matched (NPAtlas, BioCyc and 4 labs); LOTUS, NPASS and KNApSAcK are not depositors. 38,458 of the slice's 42,739 keys are already in COCONUT and 4,076 are slice-only, with a median of 0 in a ±10 ppm window. COCONUT already holds the NP databases, so the reach left is non-NP chemistry, which is PubChem-whole density. `casmi26-pubchem-np` was not uploaded. Key reuse by standard InChIKey14 agrees 0.9985 and is a cheap path for any future pool. [results](executed_experiments/exp_033/results.md).
- **exp_027 path B done (SUPPORTED, 2026-10-19)** — C2 0.526 vs mass-only 0.150 on the 704k train ∪ COCONUT pool. Upload `casmi26-ranker-b`, then exp_029 v2 and exp_028 path B. Caveat: COCONUT structures were only ever decoys, so exp_029 is what shows whether COCONUT-only answers rank.
- **exp_005 v2 ran (2026-10-19): SUPPORTED, `casmi26-coconut-pool` packaged on Drive.** COCONUT holds 236/240 enveda-np-examples structures (0.983, Wilson [0.958, 0.994]) vs the 0.80 bar, so path B starts on COCONUT alone and no PubChem slice is needed yet. Pool 454,845 metric keys (150–1,200 Da). All-train coverage is 0.091 because enveda-180 (drug-like) is 0.0003 (idea_081). np-examples ±10 ppm median slate grows 13 (train) → 59 (union). 232 min on Colab CPU (cell 05: 55 structures/s). Next: exp_027 path B (reads the Drive package), exp_029, and upload `casmi26-coconut-pool` as a private Kaggle Dataset. [results](executed_experiments/exp_005/results.md).
- **Run order:** path A exp_024 + exp_025 (CPU, in parallel), exp_026 (A100); path B exp_005 v2 (CPU). Then exp_027 twice (`external_data` False, then True after exp_005 v2 is uploaded), at the default `candidate_ppm` 10 (exp_024 REJECTED widening to 20); then exp_028 once per path on Kaggle. **Next build:** the honest pool CV (structures held out of the pool).
- **exp_026 ran (2026-10-18): INCONCLUSIVE, no useful gain.** Masked-peak pretraining moved C2 MRR@25 by +0.0053, CI [−0.012, 0.023] against a 0.020 bar (seeds +0.009/+0.013/−0.006); probabilities flat. SSL init not adopted. exp_027 does not consume it, so path A proceeds unchanged. [results](executed_experiments/exp_026/results.md).
- **Open:** DreaMS checkpoint (idea_076) is external pretrained weights — not used until J says so.

- **Built (not run), 2026-10-20 — two aggressive probes (J, "we need to be a little more aggressive"):**
  **`casmi.source_bias` + `notebooks/exp_031_ranker-source-bias_v3.ipynb`** (Colab T4, path B) scores exp_029's honest pool with the path-A ranker and the path-B ranker, one pool, one query set, one config, so the only difference is the weights. It tests the hazard exp_027 path B recorded: COCONUT structures were only ever decoys, so the ranker may discount a candidate for its provenance. Primary gate = paired A-minus-B MRR@25 on the molecules reachable only through COCONUT, pre-registered bar +0.020; cell 08 also reads the mechanism directly as the standardised score gap between external and train candidates inside each window. SUPPORTED means one exp_027 rerun with source-balanced decoys.
  **`casmi.analog_pool` + `notebooks/exp_032_analog-union-pool_v3.ipynb`** (Colab CPU High-RAM, path B) runs exp_014's propagation channel against the train ∪ COCONUT pool on the same honest split, with every held-out structure removed from the analog library as well as from the pool. The channel is source-blind, so its number needs no bias caveat; pre-registered bar +0.020 paired against mass-only ordering on the honest pool. Cell 09 also projects the per-molecule cost onto ~1,500 test spectra against the 9 h Kaggle budget, which is this channel's real risk. Fingerprints are built only for the union of the queries' windows, not the whole 704k pool.

- **Final-cell defect, found in a live run (J, 2026-10-20).** exp_032's v1 LOG & ARCHIVE cell sat for ~8 hours after the run finished. Two causes, both in the repo's standard final cell: `os.sync()` flushes every dirty buffer on the machine, so a Drive FUSE mount that has gone unresponsive blocks it in a kernel call Python cannot interrupt, and `_message.blocking_request('get_ipynb')`'s 30 s timeout only holds while the browser tab answers. Nothing was lost: cells 08 and 09 had already written the metrics, the verdict and the per-molecule rows. exp_031 and exp_032 are now **v2** — results print before anything is written, `results.md` lands on the VM first, and the Drive write and the notebook archive each run in a daemon thread joined with a timeout (`drive_timeout_s`, `archive_timeout_s`), with `os.fsync` on the one file written in place of `os.sync()`. No measurement cell changed, so a v1 run needs no re-run. **The same v1 pattern is still in every other notebook in `notebooks/`** and is worth the same repair the next time each is touched.

- **exp_032 v2 ran (2026-10-20): SUPPORTED — the analog channel is a real second Layer B channel.** On the honest train ∪ COCONUT pool (654,295 structures, the held-out fold removed from the pool *and* from the analog library) propagation scores honest MRR@25 **0.1028** against mass-only **0.0538** on the same slate: paired gain **+0.0490, CI [0.0360, 0.0622]**, n=900, against the +0.020 bar. Per class 0.1160 / 0.0879 / 0.1045 (C1/C2/C3). It is the only Layer B channel that is source-blind, so exp_027's path-B provenance hazard cannot apply to it. **Runtime is not the blocker:** 1.7 s a molecule → 0.17 h projected for ~1,500 test spectra against the 9 h budget, with the screening index prebuilt. **matchms offline is** — the channel needs `ModifiedCosineGreedy` with internet disabled and `casmi26-wheels` was never asked to carry it, so exp_011 is back on the critical path (idea_084). Reach, not ranking, is the ceiling: 0.280 coverage × 0.3671 MRR-given-reach, and exp_033 has since rejected the PubChem NP slice that would have raised it. Two corrections the run forced: the C1/C2/C3 labels are exp_004 novelty strata of **train** structures, which COCONUT holds, so **C3 0.1045 is scaffold-novel retrieval, not de novo reach** (the notebooks' old scope line claiming C3 is 0 by construction was wrong, fixed at v3 in both exp_031 and exp_032); and the honest-CV query mix is dominated by `pluskal_ms2` and `gnps` at coverage 0.176 / 0.370 while `enveda-np-examples` contributes 5 molecules, so 0.1028 is a floor for the test's chemistry (idea_082), the same way exp_030's 0.19 undershot the 0.237 LB. [results](executed_experiments/exp_032/results.md). Next: exp_031 v3 on the same split, with the per-channel disagreement measured in the same run (idea_083), before any second lead goes into exp_028.

- **exp_031 v3 ran (2026-10-21): REJECTED, and in the opposite direction — source bias is retired.** On the same honest pool and the same 900 queries as exp_032, the paired delta (path-A minus path-B weights) on the 252 COCONUT-only-reachable molecules is **-0.0850, CI [-0.1185, -0.0524]** against a +0.020 bar: the path-B ranker places COCONUT-only answers *higher* than the path-A ranker, by most on C2 (-0.1348). Honest MRR@25 arm A 0.0877 vs arm B **0.1115** at coverage 0.280. The mechanism the hypothesis named is real and harmless — arm B scores external candidates **-0.508 sd** below train ones in the same window (CI [-0.564, -0.452], n=760 windows) while arm A is flat at +0.007 [-0.053, +0.068], and the arm carrying that discount is the arm that wins, because most external candidates in a window *are* wrong. **No source-balanced exp_027 rerun**, and the class-2 wall is coverage or capacity. The discount is now an idea instead (idea_085: hand the ranker the source flag explicitly). Head-to-head on the identical 900 queries and 252 reachable molecules: ranker-b 0.1115 · propagation 0.1028 · ranker-a 0.0877 · mass-only 0.0538, under one shared coverage ceiling of 0.280. Review: `executed_experiments/exp_031/results.md`.
- **Gap I own (2026-10-21):** idea_083 said the channel-disagreement column would ride along in exp_031, and I did not build it into the notebook, so after the run nothing still says whether the two channels miss the *same* molecules — the number a second lead in exp_028 turns on. It needs no scoring: both runs saved per-molecule reciprocal ranks (`ckpts/exp_031/v3/2729b8480cf59a9e1e15/arm_report.parquet` and `ckpts/exp_032/v2/36a0e44334b7e1055116/propagation_report.parquet`). **Built (not run): `casmi.channel_mix` + `notebooks/exp_034_channel-disagreement.ipynb`** — a join, Colab CPU ~2 min, which prints each channel's unique hits and gates on the **oracle** (per molecule the better of the two reciprocal ranks) minus the better single channel against the +0.020 bar. The oracle is an upper bound, so below the bar fusion is settled without building a rule.
- **exp_028 v2 built (2026-10-21): the analog channel reaches a submission notebook for the first time.** `notebooks/exp_028_fused-submission_v2.ipynb` adds exp_032's propagation as a third channel behind Layer A and the ranker, with **one switch, `CONFIG['analog_mode']`** (`'off'` = v1 slot for slot, `'tail'` = the deployed mode, `'shared'` = analog joins the alternation). New cells 09 (analog library over the FULL train library — no fold is held out on the hidden test, so a class-1 molecule finds its own spectrum first) and 10 (propagate, budget-guarded: past `budget_target_h` the channel stops and the remaining molecules keep v1's list). matchms installs offline in cell 02 from `casmi26-matchms-wheels` under a constraints file that holds numpy/pandas/torch/rdkit at their already-imported versions. Two new helpers, `casmi.ranker_prod.fuse_channels` and `casmi.analog_pool.deployment_library`, both tested. The settled fusion order is untouched: Layer A's top 3 still lead.
- **exp_041 ran (2026-10-21): POOL — the query-side hypothesis is REJECTED, and the five-fold library spread is COCONUT's coverage, not spectrum quality.** 900 molecules, 1,448 (molecule, library) rows, 11 libraries, 1.6 min Colab CPU, no model. Across the 7 libraries above the size floor **pool coverage spans 4.61x** (`pluskal_ms2` 0.176 to `mona` 0.810) while **ranking-given-reach spans 1.32x** (`msdial` 0.667 to `spectraverse` 0.879) — on the log scale 1.528 against 0.276, a factor of 5.5 in favour of coverage. Once an answer is reachable every library ranks it about equally, and `pluskal_ms2` (0.805) ranks *better* than `mona` (0.706). Because the honest pool keeps a held-out structure only where COCONUT independently holds it, `reachable` reads directly as **COCONUT's coverage of each library's chemistry**: `enveda-np-examples` 5/5, `mona` 0.810, `msdial` 0.779, `riken` 0.760, `massbank` 0.675, `spectraverse` 0.375, `gnps` 0.370, `pluskal_ms2` 0.176, **`enveda-180` 0/15**. This is exp_037's 0.781 reach wall arriving from a second direction and naming its cause. **Consequences: idea_099 does not become a build** — the diagnostic built to confirm the query-side story refuted it; the lever is the candidate pool (**idea_098**), **idea_093 stays parked** (ranking-given-reach is already 0.67–0.88 and nearly uniform), and exp_035/exp_036 are unaffected but remain the small term. **For idea_082:** re-weighting the query mix toward the test's chemistry would *raise* measured coverage, because the NP-like libraries are the well-covered ones — every bar we hold is pessimistic on reach in the same direction as exp_030's 0.19 against a 0.237 board.
- **exp_041's novelty verdict says NOVELTY-REAL and should not be believed (2026-10-21).** The solid half: standardisation barely moves any gap (C1−C2 crude +0.0703 → standardised +0.0612, CI [+0.0032, +0.1156]), so **novelty is not confounded with library**, `confounded` is false, and the C3 router warning does not fire — the failure mode exp_041 was built to catch is absent. The unusable half, three reasons deep. (1) **There is no mechanism.** The word `novelty` appears nowhere in `pool_cv.py` or `analog_pool.py`: `restrict_pool` and `honest_frame` remove **every** held-out structure from the train side and keep it only where COCONUT holds it, identically whatever its exp_004 label. The label has no operational effect on the pool, the window or the scoring, so any difference between strata is a difference in three arbitrary subsets' chemistry — which also makes **exp_037's flat novelty cut close to a tautology rather than a result** (found by the CV-coverage thread's audit, confirmed in the code here). (2) It **fails the project's standing bar**: `novelty_verdict` gates on the point estimate, while exp_031/032/034/037 all require the whole interval, and the lower bound is +0.0032 against +0.020. That inconsistency is mine and the module must be brought in line before reuse. (3) The rows are (molecule, library) pairs, so the class means (0.347/0.277/0.339) are multiplicity-weighted and **not comparable** to exp_037's per-molecule 0.233/0.210/0.213. **Standing lesson: a novelty cut over a novelty-blind pool measures the strata's chemistry, not novelty.** Two experiments have now reported one.
- **exp_041 v2 built (2026-10-21, not run): three repairs to the feature cell, none touching the POOL verdict.** Only **4 of 8 features were testable** in v1. `timstof_share` (standardised −0.223, CI [−0.251, −0.195]) and `n_adducts` (+0.206, CI [+0.156, +0.254]) clear the bar; `median_precursor_mz` and `median_num_peaks` do not. **Both survivors are most likely pool-membership proxies** given the POOL verdict — `n_adducts` reads as "better-studied compound, more likely in COCONUT" at least as well as "more evidence", and `timstof_share` is *negative*, the opposite of what instrument match predicts. (a) **My bug:** cell 03 guarded the column list with `pq.ParquetFile(...).schema.names`, the *physical* parquet schema, which flattens a list column to its leaf (`ms2_mzs` appears as `element`), so every list column looked absent and `base_peak_share` and `mean_collision_energy` were never measured while the run printed "MISSING columns" for data that was present. `schema_arrow.names` is the correct accessor. (b) `n_spectra` counts what the ranker saw, capped at `spectra_eval`, so it is constant at its own median; `n_spectra_available` is the uncapped count and the one a spectrum-selection lever would act on. (`usable_adduct_share` is constant at 1.0, which is idea_080's zero finding restated, and stays that way.) (c) **New cell 08**: the identical associations against `reachable` instead of `hit`, which is what separates a database signal from a spectrum one, in seconds. Also unconfirmed in v1: no `exp_027/**/ranker_meta.json` on Drive, so `spectra_eval=8` could not be checked against the packaged ranker; it does not touch the POOL verdict, which reads only saved columns.
- **exp_041 built (2026-10-21, not run): the query is a variable and we have been treating it as a constant (idea_099).** `casmi.query_profile` + `notebooks/exp_041_query-profile.ipynb`. Colab CPU, ~10 min, no model, no scoring, nothing new attached. **The gap it closes:** exp_037 found a five-fold hit-rate spread across spectrum libraries (0.141 on `pluskal_ms2`, 467 of 900 queries, against 0.571 on `mona`) on one pool with one ranker, while the novelty cut was flat. Every lever queued acts on the pool (idea_077, idea_098) or the scorer (idea_085, idea_093); none acts on the query, and the reach wall is 78% of the budget. **Three questions, one method.** (1) *Pool or query?* A library's hit rate factors exactly as `hit = reachable x hit_given_reachable`, and exp_031 v3's report already carries `in_pool`, so the split is free: if `pluskal_ms2` answers are simply absent from train ∪ COCONUT the lever is the pool and no spectrum work helps. The two factors are compared on the **log** scale, because they multiply. (2) *Does novelty survive?* Direct standardisation puts all three classes on one common library mix. **This one is for the C3 track:** a router gate trained on novelty in CV can be reading "this spectrum came from a poor library", pass here, and fail on a hidden test drawn from a different mix — so a `confounded` verdict prints that warning by name. (3) *Which spectrum features move it?* Eight features (peak count, base-peak dominance, collision energy, adduct usability, spectra per molecule, precursor m/z, timsTOF share, adduct count) each reported **crude and library-standardised side by side**, because the gap between those two columns is the confounding made visible. Bars bootstrap by resampling **within** each library, so the mix cannot wobble in the interval the standardisation just removed it from. **Consequences, pre-registered:** QUERY means idea_099 becomes a build (spectrum selection, energy-aware merging) and idea_093 waits; POOL means the lever is the candidate pool and spectrum work is wasted; `NOVELTY-NOT-USABLE` with `confounded` true means the C3 router must not gate on novelty class. **ID note:** exp_038/039/040 are reserved by the class-3 plan below, so this took **exp_041** — the fourth ID collision in this project was avoided by checking `origin/main` and every open branch before the push, which is the only check that works.
- **exp_037 ran (2026-10-21): RANKING by the pre-registered rule, but reach is the binding term by seven to one — and the variable that moves the score is the spectrum library, not the novelty class.** 900 honest queries, three channels on the same molecules, 2.0 min on Colab CPU, no model run (`rank = 1/rr` off exp_031 v3 and exp_032 v2). For the headline channel `ranker-b` the identity reads **reach wall 0.7811 + re-rankable 0.1074 + held 0.1115 = 1**, hit rate 0.2189, mean rank of a hit 5.12. The re-ranking headroom's whole interval [0.0900, 0.1254] clears the +0.020 bar, so the verdict is RANKING and **exp_035 and exp_036 are aimed at a real pool** — but `binding: reach`, because 0.781 of the budget sits on molecules no re-ordering can reach. Read the two together: ranking work is worth doing and cannot be the plan. **Where the score actually lives:** rank 1 holds 64.8% of it and rank 2 another 20.4%, while the entire 11–25 tail carries **1.9%**. That is the exp_028 analog-tail result (−0.001 on the board) arriving independently, and it retires tail-filling as a class of idea for good. The other channels agree: ranker-a 0.7911 + 0.1212 + 0.0877 (mean rank 6.11), propagation 0.7967 + 0.1006 + 0.1028 (mean rank 4.92) — propagation ranks its hits best and reaches fewest. **The novelty cut is flat** — C1 0.1118/0.767, C2 0.1081/0.790, C3 0.1023/0.787 — so the exp_004 strata carry no information about where we win, and splitting future bars by them is wasted resolution. **The library cut is not flat, and it is the finding:** `pluskal_ms2` (467 of 900) hit rate 0.141 / MRR 0.065 against `mona` 0.571/0.298, `riken` 0.532/0.261, `massbank` 0.532/0.304, `msdial` 0.519/0.277, `gnps` 0.303/0.164, and `enveda-180` 0.000/0.000 on 15 molecules. A five-fold spread in reach across query sources, on one pool and one ranker, says the binding constraint is **query-side spectrum quality**, not structural novelty — which is a different lever from anything currently queued, and the one idea_082's mix switch was built to steer. Levels are floors on this mix; the split is the more robust reading because both terms move with coverage together. Artifacts under `exp_037/v1/47c19e3f850d033c04ea`.
- **exp_037 built (2026-10-21): the diagnostic that should be read before any other ranking experiment (idea_091).** `casmi.rank_profile` + `notebooks/exp_037_rank-histogram.ipynb`. Colab CPU, ~2 min, no model, no scoring, nothing new attached. **The gap it closes:** the project reports MRR and coverage, and neither separates "we rank badly" from "we rarely reach". An MRR of 0.11 is equally consistent with finding 11% of answers and always ranking them first, and with finding 40% and burying them around rank 4 — and those two worlds call for opposite work. **The decomposition is an identity, not an estimate.** Let `h` be the share of molecules with a hit anywhere in the 25; reorder every list perfectly and each hit moves to rank 1, so MRR becomes exactly `h`. Hence `1 = (1 − h) + (h − MRR) + MRR`: the wall no re-ranking can cross, the headroom perfect re-ranking would reach, and what we already hold — three numbers on one budget. **It is free because `rank = 1/rr` exactly** and exp_031 v3's `arm_report.parquet` and exp_032 v2's `propagation_report.parquet` already hold per-molecule reciprocal ranks on Drive. It profiles all three channels (ranker-b, ranker-a, propagation) on the same molecules, prints the share of *score* each rank band carries as well as the share of molecules, and cuts by novelty class and by spectrum library. **Consequence either way, pre-registered:** RANKING means exp_035 and exp_036 are aimed at a real target and idea_093 (train on the metric, over the deployment window) becomes the A100 worth spending; REACH means every queued ranking experiment is aimed at a term too small to pay for it, and the effort belongs in coverage and in C3 generation. Caveat: these are honest-CV numbers on the idea_082 query mix, so the *levels* are floors — the ranking-versus-reach *split* is the more robust reading, because both terms move with coverage together.
- **idea_082 built (2026-10-21): the honest-CV query mix is now steerable, and switching it on is J's call.** `rp.selection_queries` takes an optional `libraries` map and, when CONFIG sets `library_floor` and `headline_libraries`, takes up to `library_floor` molecules from each headline library in every novelty class before filling the rest at random. `rp.library_mix` prints what the chosen set actually contains, and `pool_cv.library_mrr` reads any existing per-molecule report (exp_031's `arm_report.parquet`, exp_032's `propagation_report.parquet`) to give per-library MRR with a `small` flag and an optional chemistry-weighted combination — **so the test-chemistry number can be re-read from runs already on Drive without re-scoring anything**. Why it matters: exp_032 v2's 900 queries were 467 `pluskal_ms2` / 433 `gnps` against 5 `enveda-np-examples`, so every bar since has been set on chemistry the hidden test does not contain — the same pessimism that made exp_030 forecast 0.19 against a 0.237 LB. **Without `library_floor` the behaviour and the rng draw sequence are byte-identical, so exp_027/029/031/032 splits still reproduce**, and a test asserts exactly that. **The decision J owns:** setting `library_floor` in exp_029/031/032 changes which molecules are queried, so the new numbers are *not* comparable with exp_031 v3 or exp_032 v2 and those runs would need repeating to compare. Worth it before the next bar is set; not worth silently invalidating the head-to-head we already have. One line per notebook (plus passing `libraries=` in cell 05) when J decides to re-run. Caveat that does not go away: `enveda-np-examples` is ~250 compounds in total, so even with a floor a single fold's report half supports a thin bar — rotating the report fold is the way to accumulate it.
- **exp_028 v2/v3 ran on Kaggle (J, 2026-10-21): it works, and it is not worth a submission slot.** The run is faithful — offline guard passed, `analog_mode='tail'`, `analog_slots=5`, rdkit 2026.03.3 from wheels, matchms 0.33.1 installed offline from `casmi26-matchms-wheels` (that Dataset is now proven on the submission path), 400 rows all with 25 slots. Cell 09 built the analog library over the full train library in 3.1 min (274,194 representatives, 273,664 with a formula mass, screen index nnz 25.0M, 311 keyless spectra dropped); cell 10 propagated all 400 molecules in 13.0 min at **1.94 s/molecule** against the 1.7 s exp_032 projected, never hitting the budget guard; total **35.8 min → 0.74 h projected** on ~1,500 test spectra against a 9 h limit. So runtime was never the risk it was treated as. **It scored 0.236 against v1's 0.237 (J, sub 2026-10-21) — a real, small loss, and the channel is now retired from the tail.** The forecast was "at most ~0.002, expected ~+0.0005"; the magnitude held (|-0.001| < 0.002) and the *sign* is the new information. `fuse_channels` in `'tail'` mode fills slots 21–25 from the analog list, so the submission differs from the 0.237 one at those five slots for essentially all 400 molecules and nowhere else; exp_034's only-analog rate is 9/900 = 1.0%, and a molecule rescued at rank 21 is worth 1/21. The board does resolve the tail, though: 1/21 - 1/22 is 0.0022 for one molecule, so -0.001 over ~400 molecules is **roughly 4 to 13 molecules that had a correct answer in v1's slots 21-25 and lost it**, net of the ones propagation rescued. Rounding puts the true delta in [-0.0015, -0.0005]. So the analog list is not merely redundant in those slots, it is **worse than the ordering `fuse` already put there** — exactly what exp_034 implied (propagation loses to the ranker in every class, worst on C2) and the opposite of redundant. One submission is one observation and the sign alone is not firm, but the interval excludes a gain, which is all the decision needed. **Decision: `analog_mode='off'` for every future exp_028 submission.** The channel has now been measured on the leaderboard and does not earn slots 21-25, let alone lead slots; matchms offline comes off the critical path for good, though `casmi26-matchms-wheels` is proven and stays. Keep the notebook and the switch — reinstating the channel is one config line if a later finding earns it. **Two free readings from the run.** (1) `routed_ranker: 0` — the τ=0.7 gate sent **400/400** molecules down the Layer A lead, so the gate is not discriminating on the test at all; it is a constant, not a router (idea_090's premise, now confirmed on real test data, not CV). (2) Cell 10 printed **`0 molecules with no usable adduct`** over all 400 test molecules — see idea_080 below. The executed notebook carries the hand-edited one-line assertion fix rather than v3's `ANALOG_MODES` import; behaviour is identical, and `notebooks/exp_028_fused-submission_v3.ipynb` on main has the import form plus the test that executes cell 01, so nothing needs re-running.
- **idea_080 built, and the run above sizes it at zero for deployment (2026-10-21).** `rank_molecule_ids` medians the *finite* query masses of the rows it is handed and returns an empty list when there are none, so a molecule whose first `spectra_eval` spectra all carry an adduct with no shift loses its window and all 25 slots even when a later spectrum could supply the mass. `casmi.ranker_prod.eval_spectra` now centralises that choice for all three call sites (`ranker_prod.evaluate`, `pool_cv.rank_holdout`, `source_bias.source_score_gap`); the default is the plain head, byte-identical to every run before today, and `cfg['adduct_first']` opts in. `query_mass_reach` reports `head_none` / `adduct_first_none` / `rescued`. **The honest sizing: exp_028's cell 10 says 0 of 400 test molecules lack a usable adduct in their first 4 spectra, so on the hidden test this change buys nothing.** It is kept because it is free and default-off, and because the CV libraries (`pluskal_ms2`, `gnps`, msdial) carry messier adduct strings than the test does, so `query_mass_reach` may still find a loss there — but **nobody should expect an LB gain from it**, and it does not belong on the critical path.
- **exp_036 built (2026-10-21, not run): calibrate the ranker's provenance discount before paying to retrain it (idea_085).** `casmi.source_prior` + `notebooks/exp_036_source-prior.ipynb`. exp_031 v3 measured the discount the path-B ranker already applies — external candidates **−0.508 sd** below train ones in the same window (CI [−0.564, −0.452], n=760), path A flat, and the arm carrying the discount is the arm that wins. idea_085 proposes handing the model the flag as a trained feature, which costs an A100. The question underneath it — *is the learned discount the right size?* — costs nothing: the scores are already computed, and a prior is one addition before the sort. `lam` is in units of the window's own score spread, so it reads on exp_031's scale and `lam ≈ +0.5` roughly cancels what the model learned. One forward pass per molecule, the whole grid swept in numpy. **The part that makes it more than a tuning sweep, and the reason it is worth running before anything else on this track:** a positive `lam` helps molecules whose answer is external-only and hurts molecules whose answer is in the train pool, so the net is entirely a function of the mix of those two populations — and **the honest CV's mix is not the board's.** Class 2 is external *by definition*, so the competition's 16/45 split is the mix that pays. The curve is kept per population all the way through, recombined under both mixes side by side, and the gate reads a **stratified mix-weighted paired bootstrap** at the board's split. Picking `lam` off the CV's own mix would be idea_082's mistake in a new costume. Caveats carried in the notebook: the 16/45 split is competitor-reported and unverified, `answer_source` is a proxy for the competition's classes rather than the classes, and SUPPORTED buys a leaderboard probe first — the retrain only becomes worth its A100 if the probe holds. `rank_molecule_ids` gained `order_from_scores`, so a caller that adjusts scores builds its list exactly the way the ranker's own is built, filler and tie-break included; default path unchanged.
- **exp_035 built (2026-10-21, not run): does a tighter Layer B window rank better? (idea_077)** `casmi.window_sweep` + `notebooks/exp_035_window-sweep.ipynb`. exp_024 measured one half of the trade — C2 recall 0.975 at 5 ppm against 0.982 at 10, median slate 30 against 49, a 39% cut — and the other half was an extrapolation off exp_016's −0.069 MRR per doubling of the slate, worth roughly +0.05 C2 MRR. A product of two numbers measured in two different harnesses is not a measurement, and no ranker has ever run at 5 ppm. This is exp_031's harness with `candidate_ppm` swept over 10/5/3 on the same honest pool, the same 900 queries and the same path-B weights: Colab inference only, no training, no new pool. **It reports both halves and gates on only one** — the paired MRR delta against the +0.020 bar, with `in_window_rate` (the share of *reachable* answers still inside the window) printed beside it and `rescued_by_filler` counting the ones `rank_molecule_ids`'s nearest-mass padding caught anyway, since an answer outside the window is not automatically lost. `rank_molecule_ids` gained an optional `embedding` argument so the forward pass is computed once per molecule and shared across arms; the default path is unchanged. **Two caveats carried in the notebook, not buried:** the weights were trained at 10 ppm, so a tighter arm is scored off its training distribution and a gain there is a lower bound on what retraining could give; and the hidden test's mass errors may be wider than train's, so SUPPORTED buys a leaderboard probe (one CONFIG line in exp_028), not a default change.
- **exp_034 v2 ran (2026-10-21): the per-library split gives no case for more analog slots, and the headline library proves nothing.** `enveda-np-examples` shows only-analog 0 of 5 — but at the overall 1.8% unique rate P(0 in 5) = 0.91, so **five molecules cannot establish anything either way**, and the run's summary line ('0.000 vs 0.018 over every library — the headline library is the one whose chemistry the test shares') reads as a finding when it is small-n noise. Do not cite it as evidence propagation fails on test chemistry. **The real signal in the table is that the unique-analog rate tracks coverage, not NP-ness:** msdial 0.052 (coverage 0.78) · mona 0.048 (0.81) · riken 0.039 (0.76) · massbank 0.026 (0.68) against gnps 0.0115 (0.37) and pluskal_ms2 0.0064 (0.18). Propagation's unique hits land where the pool already reaches the answer, so the channel buys **ranking on reachable molecules, not reach** — the same constraint exp_032 (coverage 0.280) and exp_033 (NP slice rejected) named. **Consequence for exp_028: keep `analog_slots` where it is and do not raise it.** One correction to how that was first written here: "the channel earns slots when reach improves" reads the CV's 0.280 coverage as the test's, and it is not. Class 2 is *by definition* in PubChem/COCONUT, and COCONUT holds 0.983 of `enveda-np-examples` chemistry, so **reach on the hidden test is probably high and ranking is what binds there** — the 0.280 is the `pluskal_ms2`/`gnps` mix (idea_082). That cuts both ways for this channel: its unique rate *rises* with coverage (0.039–0.052 at coverage 0.76–0.81), so on test-like chemistry it is likely worth more than the 1% headline, not less. It still does not earn lead slots — it loses to the ranker in every class and ~5% of C2 at a tail rank is worth ~0.001 MRR — but the reason is that it is dominated, not that reach is missing. The open reach question is class-2 molecules in PubChem but not COCONUT, which nothing has measured. The cheapest next submission is `analog_mode='off'`, which reproduces the 0.237 path exactly and needs no matchms Dataset, because a change confined to slots 21–25 is worth at most ~0.002 MRR and would spend a submission on an unmeasurable probe.
- **Defect, mine (2026-10-21): exp_028 v2 could not start.** J's first Kaggle run died in cell 01 on the notebook's own `assert CONFIG['analog_mode'] in ('off', 'shared', 'late')` with the shipped default `'tail'`. The mode was called `'late'` (with an `analog_late_from` index) in my first draft; renaming it to a reserved count updated the CONFIG value and `casmi.ranker_prod` but not the assertion's literal. `'tail'` was correct everywhere downstream, so one line was the whole bug. **Fixed at v3:** cell 01 imports `ANALOG_MODES` from `casmi.ranker_prod` rather than repeating the tuple — the same one-source rule already used for `adduct_shifts`. **Why nothing caught it:** the precheck only parses cells and no test executed one, so a CONFIG that fails its own assert reached a submission. `tests/test_fuse_channels.py` now execs cell 01 of every exp_028 notebook and runs the shipped mode through `fuse_channels`; reverting the fix makes it fail with J's exact traceback. Lesson: a literal repeated between a notebook and `src/casmi/` is a defect waiting for a rename, and a notebook assertion is only tested if something runs it.
- **Set from exp_034 (run 2026-10-21, INCONCLUSIVE): `analog_mode='tail'`, `analog_slots=5`.** The oracle ceiling on fusing the two Layer B channels is **+0.0241, CI [0.0169, 0.0320]** — straddling the +0.020 bar — and the complementarity under it is thin: ranker 197 hits, propagation 183, **both 174**, so only **9 of 900 molecules (1%)** are analog-only (3 per class), and propagation trails the ranker in every class (worst C2, 0.0879 vs 0.1019). Over half the ceiling is re-ordering molecules both channels already hit, which needs per-molecule knowledge of which one is right. Priced against the three order probes (a worse slot order cost 0.019–0.022 of leaderboard, versus ~0.0006 for nine unique molecules at a tail rank), the channel rides along and never leads. **`analog_slots` is the whole lever, and 0 is not a usable "ride along" setting:** v1 filled **400/400 molecules to all 25 slots**, so appending the analog list without reserving slots places nothing at all and spends ~11 min of Kaggle budget for no change to `submission.csv`. 5 reserves slots 21–25, misses in every run so far; 0 is kept as the exact-v1 escape hatch. Re-read the 1% when exp_034 v2 (PR #85) splits it per library: it was measured on a mix with five `enveda-np-examples` molecules while propagation scored 0.24–0.29 on the NP-ish libraries (idea_082). **Reconciles with the exp_034 review below**, which says "append the analog list last, filling only slots the other two leave empty": that is this setting at `analog_slots=0`, and because the other two always fill all 25 it places nothing, so the notebook spends the reserved count instead and J picks the number. On the same note, matchms is only off the critical path while `analog_slots=0` or `analog_mode='off'`; at 5 the submission needs `casmi26-matchms-wheels` attached.
- **Documentation defect, mine (2026-10-21):** exp_031's v3 changelog claimed the "C3 is 0 by construction" scope correction, but only the final cell's scope string was fixed; the header prose still carried the wrong line and the run printed it in its own report. Fixed at v4. Lesson: when a correction touches both the header and a generated string, grep the notebook for the old sentence instead of trusting the patch.

- **exp_034 v1 ran (2026-10-21): INCONCLUSIVE at the gate, decisive in practice — propagation gets NO lead slots in exp_028.** The join of exp_031 v3's and exp_032 v2's per-molecule reports (same 900 queries, identity checked molecule for molecule) gives hits of ranker 197 · analog 183 · **both 174 · only-ranker 23 · only-analog 9** · neither 694. Means: ranker 0.1115 · analog 0.1028 · mass-only 0.0538 · oracle 0.1356. Oracle minus ranker **+0.0241, CI [0.0169, 0.0320]** straddles the +0.020 bar, so the gate cannot call it — but at most 9 of the 21.7 RR points the oracle gains are molecules propagation alone finds, so **≥58% of the ceiling is per-molecule re-ordering no implementable rule can do**. Propagation adds 1.0% of the query set and loses to the ranker on every class, worst on C2 (0.0879 vs 0.1019). **Submission setting: keep τ 0.7 / lead_a 3 / lead_ranker 3 and append the analog list last**, filling only slots the other two leave empty after dedupe; interleaving spends slots worth 0.019–0.022 on the leaderboard (exp_028's own order runs) against ~0.0006 honest MRR of unique value. **matchms offline (exp_011 / idea_084) comes off the critical path again** — nothing on the leaderboard path needs it until the channel earns slots. Review: `executed_experiments/exp_034/results.md`.
- **One thing could reopen that decision (idea_086, built at exp_034 v2, not run):** the unique-hit rate is measured over a query mix of 467 `pluskal_ms2` and 433 `gnps` against 5 `enveda-np-examples`, and exp_032 showed propagation reaching 0.24–0.29 on the NP-ish libraries against 0.065 on pluskal_ms2. If the 9 unique molecules concentrate in the chemistry the test actually has, the channel is worth more than 1%. v2 adds a per-library table over the same `mix_report.parquet`: Colab CPU, ~2 min, no new computation.

## exp_035 and exp_036 ran — one window closes, one prior earns a probe — 2026-10-25

- **exp_035 ran (Colab GPU, 12.7 min, 900 queries): REJECTED, the Layer B window stays at ±10 ppm,
  and idea_077 closes.** Paired 5 vs 10 ppm **+0.00338 CI [−0.00006, 0.00692]** (C1 +0.00400 / C2
  +0.00272 / C3 +0.00340); 3 vs 10 ppm −0.00231 CI [−0.00960, 0.00416]; base (10 ppm)
  C1/C2/C3/all 0.1215/0.1033/0.1111/**0.1120**, reproducing exp_031 v3's 0.1115 on the same harness.
  Not one interval reaches the +0.020 bar, and 5 ppm's lower bound sits a hair below zero so it does
  not even make INCONCLUSIVE.
- **What makes it worth more than a closed idea: both halves of exp_024's trade came out where
  exp_024 put them, and the thing that failed is the conversion between them.** Median slate 43 → 24
  (−44%, against exp_024's −39%), in-window rate on reachable answers 0.877 → 0.853 with the
  nearest-mass filler rescuing 4. So exp_024's recall and slate numbers were right. **exp_016's
  −0.069 MRR-per-doubling slope was not**: it turned this 0.84-of-a-halving slate cut into a
  predicted ~+0.058, and the measurement is about **20× smaller**. That slope does not transfer from
  exp_016's answer-inserted synthetic slates to a real external pool — exactly what §11 warned in
  October — so this run retires the chain of reasoning, not just the one idea. The mechanism is
  plain: dropping 19 of 43 candidates buys nothing when the learned two-view ranker already scored
  them below the answer, which no mass-only slate-density model can represent.
- **exp_036 ran (Colab GPU, 12.8 min, same 900 queries): SUPPORTED at the gate — best `lam` +1.0,
  +0.03642 CI [0.02661, 0.04783] — and it buys the exp_028 path-B leaderboard probe ONLY, not the
  A100 retrain.** On the external-answer stratum lam +1.0 is **+0.06799 CI [0.04956, 0.08800]**
  (n=252), MRR-given-reach 0.39984 → 0.46783, +17% relative.
- **The direction is the real finding and it is unambiguous: the ranker's learned −0.508 sd discount
  on external candidates has the wrong SIGN for external-only answers, not merely the wrong size.**
  Every negative `lam` loses monotonically; the optimum is a *premium* of at least +1.0 sd, about
  twice what would merely cancel the discount.
- **But the +0.036 is not a board forecast, and three things have to travel with it.** (1) The
  train-answer stratum a positive `lam` **hurts** contributed **zero molecules, and structurally
  could not contribute any** — `pool_cv.restrict_pool` drops `HELD − EXTERNAL` and relabels
  `HELD ∩ EXTERNAL` as `external`, and the queries come from `HELD`, so a query's answer is always
  external-or-absent. `sp.reweight` dropped it as documented (`dropped: ["train"]`), which also
  renormalised external's weight 0.45 → 0.536, a 19% inflation of the only stratum that gains.
  (2) Absent rows score 0 at every `lam`, so the headline is arithmetically `0.06799 × 0.535714 =
  0.036425` — one stratum, not a mix; the stratified mix-weighted bootstrap carries no information
  about the trade it was built to price. (3) Holding train at its stated 0.16, the board estimate is
  `0.0306 + 0.16·d_train`: it clears the bar only if `d_train > −0.066` and stays positive only if
  `d_train > −0.191`. Neither is measured, and **the gain's mechanism is the loss's mechanism** — a
  window is ~⅔ external rows, so the premium wins by demoting the ~⅓ train-sourced decoys, the same
  operation that would bury a train-sourced answer. `lam` +1.0 is also the grid edge (steps
  +0.0256 / +0.0205 / +0.0161 / +0.0057), so the optimum is unbracketed, and the 16/45/39 split is
  competitor-reported and unverified.
- **This leaves a real gap next to exp_031 v3, worth stating plainly.** exp_031 found the arm
  *carrying* the −0.508 discount beats flat path A by +0.085 on this same pool; exp_036 says push
  past zero to a +1.0 premium. Not a contradiction — exp_031 compared two differently-trained
  rankers, a whole-model property — but **both were measured on a population with no train-sourced
  answers, so neither prices the discount's actual job**, which is protecting exactly those
  molecules. That is the gap, and it is why the retrain stays unfunded.
- **Recording defect in exp_035 (reporting only, the gate is unaffected).** Cell 08's per-library
  split came back empty for all three arms: the call site pre-split `libraries` into lists and
  `pc.library_mrr` splits again, so the explode dropped the whole frame. **The idea_082 per-library
  floor check did not run**, so exp_035's headline cannot be read as a floor for
  `enveda-np-examples` chemistry the way its header promised. One-line fix (pass `ROWS` unchanged);
  not worth a `_v2` run on its own given REJECTED.
- **Next, in order.** (1) Probe `lam = 1.0` on the leaderboard from exp_028 path B — ~~one CONFIG
  line~~ (corrected 10-25: exp_028 v3 never called the prior, so the probe needed exp_028 v4, which wires `apply_prior` into in-window scoring), read against 0.237, and it is the right instrument for a sharper reason than cost: **the
  hidden test contains the train-answer stratum this harness forbids**, so the probe measures the
  one term the CV cannot. (2) Only if the probe holds does the idea_085 retrain earn an A100.
  (3) If the cost side is wanted from CV before spending a submission slot, it needs a different
  pool construction — hold out a query's *spectra* while leaving its *structure* on the train side
  of the pool — which is a new experiment, not an exp_036 `_v2`. (4) The window needs nothing: no
  probe, no retrain, nothing to package. Reach is still the binding term (exp_029 v2: coverage
  0.269 × MRR-given-reach 0.4156), which is what exp_042 is queued to price.

## The coverage census is built, and the repo is reconciled — 2026-10-25

- **exp_042 is built and waiting on a run: `notebooks/exp_042_coverage-census.ipynb` (idea_101, Colab CPU, ~10 min, no model, no spectra, nothing new attached).** It measures the term exp_029 and exp_041 both named as binding, on all labelled structures instead of 900, using `casmi.coverage_census` (built 2026-10-22 in PR #107 and parked until exp_029 made reach the ceiling). The identity it rests on: under the exp_029/031/032 construction the deployment pool is train minus the held-out fold plus the external source as it is, and holding a fold out removes exactly those structures' own keys, so `reachable(key) ⇔ key ∈ COCONUT` — a set membership, independent of which fold was held out, so no ranker, no spectra and no mass window are involved.
- **It is gated on agreement, not on its own plausibility.** Cell 07 recomputes coverage over exp_031 v3's own 900 keys and exp_029 v2's own 9,383 and compares each with the `in_pool` column that run saved; a disagreement beyond **0.02** prints **INVALID-SETUP** and nothing else in the notebook is citable. The second pre-registered call is the mix decision (`decide_mix`): **CAP-SUFFICIENT** if lifting the query cap to the full report half would put ≥100 `enveda-np-examples` molecules in the query set, else **ROTATION-REQUIRED** — rotating the report fold, which costs a ranker per fold and is a different decision. Also reported: coverage per library and per exp_004 novelty stratum with Wilson intervals, the population-vs-queried share distortion the equal-per-class cap imposes, and what exp_029's interval would become at full population (a 1/√n projection, labelled as one).
- **Scope, stated before the run:** coverage of TRAIN structures by COCONUT is a **proxy** for hidden-test reach, not a measurement of it — the competition's class 3 is absent from COCONUT and PubChem by definition (host 742274), so no train-derived census can see it. The novelty rows are exp_004 strata of train structures, so a C3 row is scaffold-novel retrieval (idea_102). Per-library rows overlap by construction, because a structure in several libraries is counted under each.
- **Repo reconciliation done the same day (bookkeeping only, no results changed).**
  1. **Stamp debt from PR #107.** Adding `coverage_census.py` moved the package hash to `12dabedf7f71` without re-stamping anything, which left `tests/test_experiment_design_repairs.py::test_new_notebooks_config_and_syntax_are_consistent` failing on main. exp_017 v3, exp_020 v2 and exp_021 v3 are re-stamped (rules §1.3b.5: re-stamping alone does not bump `_vN`). The older notebooks are still on earlier hashes, which §1.3b.3 allows — they are re-stamped when next run or revised, and the precheck flags a stale cell 00 before any run.
  2. **Three runs were in `experiments/experiments.csv` but missing from the root `results.md` index** (rules §3.2): **exp_016 v2** (the pool-density ladder, 10-13), **exp_037 v1** and **exp_041 v1** (both 10-21). Rows added from their own write-ups; the index now carries every executed run.
- **Tests:** 348 pass, 4 skip. The 13 that fail in a cloud container fail only for a missing `torch` (and `tests/test_exp014_015.py` cannot even be collected without it); nothing in them is a repo defect.
- **The run queue, unchanged in order:** **exp_042** (CPU, ~10 min — it prices the reach term that decides everything else) → **exp_035** window sweep and **exp_036** source prior (both act on the 0.4156 ranking-given-reach term, and can run in parallel with each other) → **exp_031 v4** / **exp_032 v3** only when their corrected scope lines are wanted on the record, since neither changes a number. The four recorded defects (exp_029's stale C3 scope line, exp_041's un-bumped `revision`, exp_038's dead placeholder cell 00, `router_verdict`'s lift-blind note) stay unfixed by decision: each needs a `_vN` bump, and J deferred them.

## Reach is the measured ceiling — exp_029 and exp_041 v2 ran — 2026-10-24
- **exp_029 v2 ran (Colab GPU, 99.3 min, tier Best, 9,383 queries): REJECTED, and PROJECT_STATE §3 is answered.** Honest C2 MRR@25 **0.1117 CI [0.1059, 0.1172]** against the pre-registered 0.20 bar — the upper bound is below it, so the gate is decided, not straddled. It factors as **coverage 0.269** CI [0.2598, 0.2777] x **MRR-given-reach 0.4156**. Against the inflated pool exp_027 shipped, the same ranker on the same queries scores 0.5986, so **the blind spot is +0.4869**: exp_015's 0.7387 and exp_027's 0.526 are ranking-given-reach and must never be quoted as C2 again. Per class the honest numbers are flat (C1 0.1099 / C2 0.1135 / C3 0.1233), which is idea_102 restated. It reproduces exp_031 v3's honest arm B (0.1115 on 900 queries) at 0.1117 on 9,383, so that number was no small-sample artefact. [results](executed_experiments/exp_029/results.md).
- **It is NOT grounds for dropping COCONUT retrieval, and the board is why.** exp_028 path B paid +0.088 for it (0.149 -> 0.237). The query mix here is ~99% `pluskal_ms2` (4,669, coverage 0.171) + `gnps` (4,607, coverage 0.349), the two libraries COCONUT covers worst, while `enveda-np-examples` is **1.000 covered at honest MRR 0.384** (27 structures, diagnostic only). The headline is a floor on chemistry the hidden test does not contain — the pessimism exp_041 recorded, in the same direction as exp_030's 0.19 forecast against a 0.237 board.
- **What it settles is where the ceiling is: reach, at 0.269, with ranking given reach a healthy 0.4156.** Both cheap runs still queued (exp_035's window sweep, exp_036's source prior) act on the 0.4156 — exp_041's smaller 1.32x term. The two instruments that act on reach are a better pool (exp_033 killed the NP-*depositor* slice at +0.0022; the NP-*likeness* filter of idea_073 is still unmeasured) and generation (exp_038 just capped the router). That is the squeeze the next decision has to answer.
- **exp_041 v2 ran (Colab CPU, 1.8 min): POOL unchanged, and the spectrum-side track CLOSES rather than merely failing a bar.** The new cell 08 control measures each feature against reachability as well as the hit: every feature that moves the hit moves reach at least as much (`share_via_reach` 1.77 `base_peak_share`, 1.24 `n_spectra_available`, 1.23 `timstof_share`, 1.03 `n_adducts`), so **0 of 9 features move the hit beyond what reach explains** — "every measured feature is a database signal, not a spectrum one". idea_099 is closed on evidence, not suspicion. [results](executed_experiments/exp_041/results.md).
- **And it explains exp_038 mechanically.** A router built on these features predicts pool membership; pool membership tracks library; exp_038's precision tracked the held-out library's base rate at Spearman 0.955. Two runs, one mechanism, no contradiction between them.
- **exp_041 v2's novelty verdict printed NOVELTY-REAL and the label oversells it.** The only surviving gap is **C1 - C2 +0.0612 CI [0.0032, 0.1156]**; C1 - C3 is +0.0094 CI [-0.0449, 0.0631] and C2 - C3 is -0.0528 CI [-0.1074, 0.0041], both straddling zero, so **C3 separates from nothing**. `confounded` is false, as in v1. `novelty_verdict` requires only that the interval exclude zero and the point estimate clear the bar, which is weaker than the whole-interval rule used everywhere else — v1's review already asked for that to be brought in line.
- **Three recording defects, all still unfixed in the repo.** (a) exp_029's final cell writes a scope line claiming "C3 is absent from COCONUT by definition, so a C3 row is 0 by construction" while the run measured C3 **0.1233** — the stale line exp_031 v4 and exp_032 v3 corrected elsewhere, and it is now in the run's Drive `results.md`. (b) exp_041's `CONFIG['revision']` was never bumped past `v1`, so the v2 run archived itself as `..._v1__20261024-0301.ipynb` under `ckpts/exp_041/v1/`; the executed copy here is stored under its real version, and the stamp `177b0e50e90b` proves which code ran. (c) Still no `exp_027/**/ranker_meta.json` on Drive, so `spectra_eval=8` is unconfirmed for a third consecutive run.
- **exp_034 v2 ran (Colab CPU, 1.3 min): INCONCLUSIVE at the gate as in v1, and idea_086's reopening condition FAILS.** The ceiling is identical (oracle minus the ranker **+0.02408 CI [0.01689, 0.03202]** against the +0.020 bar, n=900), and the new per-library table settles the one question that could have reopened the lead-slot decision: the 9 unique-analog molecules are **not** in the test's chemistry. `enveda-np-examples` has only-analog **0, rate 0.000**, against 0.018 over every library, and the highest unique rates are `msdial` 0.0519, `mona` 0.0476, `riken` 0.0390 — mid-coverage libraries. Per class the oracle gain is smallest exactly on C2 (+0.0180 against C1 +0.0299, C3 +0.0243), and the better channel is a **tie for 757 of 900** molecules. **So v1's setting is closed, not provisional:** no lead slots for analog propagation, `analog_mode='tail'`, `analog_slots=5` — and with idea_100 (the tail is worth −0.001 on the board) that channel is worth about nothing where it sits. No fusion rule is worth writing. Read with exp_029 the same day it is the same finding twice: the channels agree on 174 of their 206 union hits, so disagreement is not the lever and reach is. idea_086 closed, exp_011 stays off the critical path. [results](executed_experiments/exp_034/results.md).
- **Next:** measure the binding term properly (**idea_101**, promoted: full-population coverage census per library over all 274,186 labelled molecules, no model and no ranking) before spending a GPU on the 0.4156 term.

## Class-3 track — exp_038 ran, and the handover does not pay on it — 2026-10-24
- **exp_038 ran (2026-10-24, Colab CPU, 2.4 min): INCONCLUSIVE by the pre-registered gate, and the binding term is LIFT, not precision.** Held out `pluskal_ms2` + `gnps`: precision **0.882 CI [0.831, 0.920]** at recall 0.30, which clears the 0.70 bar and beats the permutation null (p95 0.818) — but those libraries' own base rate is **0.773**, so the lift is **1.14x** against the 1.8 bar. PASS needs all four checks, KILL is reserved for an interval wholly under 0.70, so the rule returns INCONCLUSIVE. [results](executed_experiments/exp_038/results.md).
- **The LOLO table is the real result: the router reads library identity, not the molecule.** Across the 11 leave-one-library-out rows, precision tracks the held-out library's own base rate at **Spearman 0.955**. `net` at g3=0.2 is positive only where pool failure is already the majority (`enveda-180` +0.060, `pluskal_ms2` +0.048, `spectraverse` +0.023, `gnps` +0.018, `drug_plus` +0.008) and negative on the six low-base-rate libraries. Handover pays only above `0.389/(g3+0.389)` = **0.660** at g3=0.2, and that threshold is cleared by exactly the libraries where flagging everything does nearly as well.
- **On the one NP-like library it is harmful: `enveda-np-examples` precision 0.028, net −0.086** — on 2 positives in 156, so the number is weak, but it is the only NP-like reading we have and it points the wrong way. The caveat the notebook header carried before the run stands unclosed: our pool-failure positives are drug-like (`enveda-180`, capped at 399 of 182,939) and there is **no NP-like pool-failing set to validate on**.
- **Consequence: no lead slots to a generator on this router.** The class-3 track stays capped at the 1.9% tail (exp_037, idea_100) until a router shows **within-library** lift. Registered as **idea_103**: measure a pool-failure router by lift and per-library net, never by cross-library precision, which is mostly the base rate.
- **Two defects this run exposed, neither affecting the numbers.** (a) `router.router_verdict`'s INCONCLUSIVE note says the interval "straddles the 0.7 bar" when the failing check is lift — the else branch never names lift, so the printed reason is wrong here. (b) The notebook carried a second, dead `# [cell 00] PLACEHOLDER` cell below the stamped one that raised `RuntimeError('cell 00 not stamped')`; J deleted it to run. The precheck passes because it finds the stamped cell above it and never looks for a second one. Both are unfixed in the repo and need the `_v2` bump when touched.
- **Also unconfirmed, same as exp_041:** no `exp_027/**/ranker_meta.json` on Drive, so `spectra_eval=8` could not be checked against the packaged ranker (cell 05 warning).

## Class-3 track, blocked on a label decision after exp_041 — 2026-10-22
- **exp_041 (#101) retired the hazard this track worried about and replaced it with a harder one.** `confounded` is **false**, so a novelty-keyed router is not secretly re-reading query quality — that specific failure mode is gone. But the C1−C2 gap is unusable: **the word `novelty` does not appear in `pool_cv.py` or `analog_pool.py` at all.** `restrict_pool` and `honest_frame` strip every held-out structure identically whatever its exp_004 label, so the label has no operational effect and exp_037's flat cut was "close to a tautology rather than a result". exp_041 is explicit: *"Do not size a router on it."*
- **Correction to my own #100: the fix it shipped does not survive that audit.** #100 relabelled stage 1 onto the honest-pool construction, but the honest pool makes a structure unreachable by *uniform deletion*, applied regardless of label — novelty-blind in exactly the same way. It swapped one novelty-blind label for another. **Stage 1 as written cannot be validated**, and by the plan's own §2 arithmetic a track without lead slots caps at the 1.9% tail.
- **DECIDED 2026-10-22: J chose option 1, and stage 1 is built as `exp_038`.** The router is trained on **pool failure** (answer absent from the full train + COCONUT pool, no PubChem), with `enveda-180` supplying the pool-absent chemistry at scale on the test's instrument. It is **not** a novelty router — exp_041 killed that. `src/casmi/router.py` + `notebooks/exp_038_pool-failure-router.ipynb` (Colab CPU, ~15 min, no model): `pool_failure_labels` refuses any holdout-restricted pool (so absence is always natural, never deletion-made, closing exp_041's failure mode at the label), `deployable_features` drops any feature constant on the instrument-matched libraries (so `timstof_share` and other CV-only signals cannot reach the fit), and the **primary arm is a library holdout** so the gate number is cross-library transfer, not random CV. Gate: PASS only if the precision interval's whole lower bound clears 0.70 at recall ≥ 0.30 with lift ≥ 1.8, beating a within-library permutation null; KILL if the interval is entirely under 0.70. Honest limit kept in the open: our positives are drug-like and `enveda-np-examples` is 0.983 covered, so there is no held NP-like pool-failure set — a PASS is transfer among the libraries we have, and NP-like survival is an LB question. **Awaiting J to run the notebook.** Original options, for the record:
- **The label problem, and it was J's call (plan §5b).** Three candidates, none adequate: exp_004 strata (novelty-blind), honest-pool holdout (novelty-blind), and **`enveda-180` (0/15 reachable, exp_041) — genuinely unreachable by nature rather than by our deletion, so the only real candidate, but drug-like against an NP-like hidden class 3**, which is idea_082's domain shift in a new place. **The reframe that resolves it: the router does not need to predict the competition's class 3, it needs to predict whether OUR pool (train ∪ COCONUT, no PubChem) will fail on this molecule** — pool failure, not official class, is what a lead-slot decision turns on. `enveda-180` exhibits pool failure naturally, at scale (COCONUT holds 50 of 182,939, so ~182,889 are pool-absent) and **on the test's own instrument**, which no deletion-based harness can; the 0/15 in exp_041 is its query sample, not the population. Options in my order: **(1) recommended — use `enveda-180` as the pool-failure label** with per-library validation and the chemistry caveat recorded (drug-like training, NP-like deployment, nameable and testable); (2) build a harness where the exp_004 label does something, whose ceiling is honest to state — deleting structures we hold can only simulate absence, so it buys a cleaner number on a less relevant quantity; (3) drop the lead-slot handover, accept the 1.9% tail cap, and move the effort to the C2 pool work exp_041's POOL verdict favours.
- **What moved the track's way.** exp_041's verdict is **POOL**: coverage spans **4.61×** across libraries against ranking-given-reach **1.32×**, which names the cause of exp_037's 0.781 reach wall as reach rather than ranking — and for class 3, generation is the only reach instrument there is. exp_041 also records that **every reach bar in this project is pessimistic**, because the NP-like libraries are the well-covered ones while our query mixes are dominated by the poorly covered ones, so stage 2's `g3 ≥ 0.20` is measured against a harness that understates test reach.
- **Stage 0 ran (2026-10-22): `exp_020_v2` is INCONCLUSIVE but clears its KILL screen — edit-based enumeration is NOT dead.** First fresh (non-cached) run of the repaired notebook: Best, 3,000 molecules (1,000/class, fold 3), 202.6 min CPU High-RAM, stamp `177b0e50e90b`. One-edit **proposal recall** C2 **0.061** CI [0.0478, 0.0776], C3 **0.052** [0.0399, 0.0676], C2+C3 **0.0565** [0.0472, 0.0675] — point estimates above the 5% gate and well above the 0.05 KILL line, but the 95% Wilson intervals straddle 5%, so the pre-registered verdict is INCONCLUSIVE. **The v1 early-stop repair is confirmed:** ~2,100–2,290 raw edits/query mass-filtered to ~5–7 survivors (vs v1's 264 candidates / 0 compatible). **Reach is the wall, not the 256 cap:** mean ~5–7 proposals/query, `answer_mass_in_window` ≈ 0.99, but only ~5–6% reachable by one graph edit — raising the cap cannot help; depth or a learned generator can. By exp_037's slot economics a ~6% channel is only worth banking in **lead** slots, which the exp_038 router gates. Drive auto-archive threw a cosmetic NoneType (results intact under `ckpts/exp_020/v2/cd66cb35…`); executed copy archived in `executed_experiments/exp_020/`. [results](executed_experiments/exp_020/results.md). The free LB probe in stage 1 (per-molecule lead order, no generation) remains unaffected.

## Class-3 track, revised after exp_037 — 2026-10-21
- **exp_037 (merged in #99) changed what stage 1 is measured against, and strengthened the case for the track.** Plan updated: [docs/C3_GENERATION_PLAN_2026-10-21.md](docs/C3_GENERATION_PLAN_2026-10-21.md) §2 and the new §5b.
- **The slot assumption is now a measurement.** rank 1 carries 64.8% of the score, ranks 1–2 carry 85.2%, the whole 11–25 tail carries 1.9% (hit rate 0.2189, mean rank of a hit 5.12). With `sub-1021-1`'s −0.001 that is two independent measurements, and tail-filling is retired project-wide (idea_100). **Consequence for this track: a generated candidate that does not land in the top 3 buys nothing**, so stage 2's gate is top-3 reach, not 25-slot coverage. The plan's flat-vs-perfect ordering columns are superseded.
- **exp_037 argues FOR generation, not against it.** Verdict `binding: reach`, wall **0.7811** of the RR budget against 0.1074 that re-ranking can reach. For class 2 that is an argument about pools; for class 3, generation is the only reach instrument that exists, because no database holds the answer by definition.
- **But it invalidated the label stage 1 was going to use, and that is a redesign.** The novelty cut is flat (C1/C2/C3 `from_reach` 0.767 / 0.790 / 0.787) while the library cut spans five-fold (`pluskal_ms2` 0.141 vs `mona` 0.571). Read literally that kills the router and so the track. **It does not, for the reason exp_031/exp_032 already established: the exp_004 strata are strata of TRAIN structures, so a "C3" row is scaffold-novel retrieval and the CV contains no genuinely absent molecule.** The flat cut therefore does not show true class 3 is undetectable — it shows the exp_004 label is not the thing the router must detect. **Stage 1 now takes its labels from the honest-pool construction** (removed from train *and* COCONUT, `pool_cv.assert_honest`), the same construction stage 2 uses, and **waits on exp_041** (idea_099), whose question 2 prints a `confounded` verdict by name. Gate unchanged at π ≥ 0.70 / recall ≥ 0.30, with `confounded` added as a kill.

## Class-3 track opened — 2026-10-21 (J: build both tracks in parallel, be bolder)
- **Scouting report and costed plan: [docs/C3_GENERATION_PLAN_2026-10-21.md](docs/C3_GENERATION_PLAN_2026-10-21.md).** Nothing run; the deliverable is a plan with pre-registered gates. The C2 ranking track (idea_082 → idea_080 → idea_077 → idea_085) stays with the analog-channel thread.
- **The finding that drives it is slot arithmetic, not a model.** With p 16/45/39, m1 0.9306 and LB 0.237 (⇒ implied m2 0.196), a generated block appended to the TAIL is capped by the slot: slots 11–25 give m3 = 0.059 per unit recall under flat ordering, so **40% generation recall in the tail is worth +0.009 LB and perfect recall there cannot reach m3 0.10.** The +0.039 J is aiming at needs generated candidates in **lead** slots, so **a class-3 router is a prerequisite, not a refinement** (PR #88's idea_090, which the metric-scouting thread reached independently). Handover pays when π·g3 > (1−π)·0.389, where 0.389 is the average retrieval RR of a non-class-3 molecule: at g3 0.30 that needs π > 0.564, at g3 0.20 π > 0.660. Two pre-registered gates for the whole track: **router π ≥ 0.70 at recall ≥ 0.30** (base rate 0.39) and **generator g3 ≥ 0.20** (MRR@3 on genuinely-absent structures).
- **exp_020's 8/100 is a floor on a defect, not a measurement of one-step reach.** The audit reproduced it: at `max_raw=256` the enumerator returned 264 atom-edit candidates and **zero** mass-compatible proposals where complete enumeration returned 314 and **28**, because early stopping fires before the bond-edit loop and before mass filtering. `exp_020_analog-graph-edits_v2.ipynb` carries the repair and has never been run, so it is the cheapest evidence on the track. **exp_019 failed at the decoder, not the conditioning** — oracle proposal recall 0.02 with *ground-truth* fingerprints — which is why a learned generator is not the first move.
- **Order recommended: stage 0 `exp_020_v2` as written (CPU, ~30 min) → stage 1 **exp_038** router (CPU ~1 h + one LB slot, consuming exp_037's rank histogram and idea_092's agreement signal) → stage 2 **exp_039** virtual pool scored by `casmi26-ranker-b` unchanged (idea_098) → stage 4 exp_028 v4 deployment.** Stage 3 (**exp_040**, competition-only forward model as a search objective, idea_095) runs only if stage 2 misses on scoring rather than reach. **Third ID collision, also mine: the plan first named these stages exp_035/036/037 and all three were taken** (exp_035 = idea_077 window sweep, PR #92; exp_036 = idea_085 source prior, PR #93; exp_037 = idea_091 rank histogram, merged). An ID is free only when `origin/main` *and* the open PRs both say so, checked immediately before the push — ledger IDs and experiment IDs alike. Stages 0–2 land inside three weeks of the 8 to 14 December.
- **Five ideas registered, as 094–098 after the collisions below:** idea_098 (reuse the trained ranker — class 3 is a reach problem, not a new modelling problem), idea_094 (peak→substructure then formula-constrained reassembly), idea_095 (forward model as a *search objective*, not idea_072's reranker), idea_096 (transductive seeds — test molecules are biosynthetic relatives of each other, uses the test input only), idea_097 (dedupe enumerators on the metric key: stereo is stripped before matching, so a 6-stereocentre skeleton is one key, not 64 — the one structural fact favouring generation, and a live hypothesis about exp_019's failure).
- **CONFIRMED ON THE HIDDEN TEST (2026-10-21), after this plan was written:** `sub-1021-1` changed **only slots 21–25** and moved the LB 0.237 → 0.236, so the whole tail is worth about **±0.002** and the sign was negative. The board resolves one molecule moving rank 21→22 at 0.0022, so this is a measurement. The slot table predicted slots 21–25 at m3 ≤ 0.044 per unit recall; the leaderboard says the same directly. **The router-before-generator conclusion is no longer only arithmetic.**
- **Two free diagnostics from PR #94 now sit in front of stage 1:** idea_091 (rank histogram of our hits — replaces the plan's flat-vs-perfect ordering bounds with the measured distribution, no compute, the reciprocal ranks are already saved) and idea_092 (cross-spectrum agreement — the confidence signal the router is missing, since exp_028's gate routed 400/400 identically). Stage 1 consumes both rather than rediscovering them.
- **Second ID collision, mine: PR #94 took 091–093 while #89 was open, so `idea_093` landed on main twice.** Renumbered the class-3 row (virtual library + ranker) to **idea_098**; PR #94's listwise-ranker row keeps 093. Lesson for every thread: the ledger's next free ID must be re-read against `origin/main` immediately before the push, not at the start of the session.
- **ID collision with PR #88, resolved by merging rather than renaming.** The metric-scouting thread opened PR #88 minutes earlier and took 087–090. Its **idea_090 is the same router this track needs** — both threads reached it independently — so no duplicate row was created and the slot arithmetic above is recorded against theirs as the bar it must hit. Its **idea_087** (fingerprint the tautomer-canonical structure, not the stored SMILES) is a **prerequisite for stage 2**, not an independent cleanup: a generator has no reason to emit the tautomer the ranker learned. **One correction to that thread's reading:** "tail slots are nearly free, a far lower bar than exp_019/exp_020 were judged against" is right about the *cost* and wrong about the bar — cost ~0 and value ≤ 0.059 per unit recall hold at once, so a generator shipped into the tail is safe and nearly worthless.
- **Router has standalone value before any generator exists:** exp_028's three order probes spanned 0.019–0.022 LB on a *global* order, so a per-molecule lead-order choice is a one-slot probe that validates the router against the hidden test with no generation at all.
- **Assumptions on the record:** 16/45/39 is an unverified forum figure and every magnitude scales with p3 (the router-before-generator ordering does not); m2 0.196 is implied from the LB, not measured; the class-3 honest holdout (remove a structure from train *and* COCONUT) is the exp_029/031/032 construction and probably flatters reach, because ours is absent by deletion and a real class-3 molecule is absent because nobody has isolated it.

## GitHub review and proposed next steps — 2026-10-17
- Target remains **0.650 MRR@25**, recorded public LB **0.149**. Reviewed main `74788e3` and the subsequent PR 62 merge `0b33d98`. Full findings and follow-up: [GitHub review](docs/GITHUB_REVIEW_2026-10-17.md).
- PR 62 changes roadmap/ideas only. Outstanding source-review findings: exp_025 uses a continuous ±1-H mass allowance and selects its filter threshold on report data; exp_026 hides multiple peaks with indistinguishable mask tokens; exp_018/019 v2 do not consume exp_017 v3 artifacts. These are proposed fixes, not completed repairs or new results.
- Treat 16/45/39 as an unverified scenario. LB/C1-proxy division and component submissions do not identify hidden class shares without additional assumptions. Distinguish proposal recall from MRR; do not extrapolate exp_016's synthetic density slope into an external-pool score forecast. The review proposes revising idea_075 into component-ablation/transfer probes.
- Recommended order: exp_024; repair exp_025/026; connect the exp_017-v3 formula/decoder pipeline; run corrected graph-edit and decoder diagnostics; validate calibration-selected fusion and then an offline submission. Existing ideas cover this work; no new IDs reserved.
- Eligibility clauses still conflict across project files. The external-database hold and competitor-artifact prohibition remain unchanged. No training, new test-suite run, external asset adoption or submission was performed in this review.
- J authorized publication of this documentation review on a dedicated branch and PR. Existing local edits are preserved; no agent merge is authorized.

> Single source of truth. Update at the end of every working session. Upload to the Claude Project knowledge (or paste at session start) so the assistant is always current.

> Last updated: 2026-10-16 (exp_017 v3, exp_020 v2, exp_021 v3 setup repairs; competition reruns pending)

---

## Latest implementation — 2026-10-16
- Based on merged main `e877a39`, branch `codex/repair-experiment-design`. Working notebooks renamed to exp_017 v3, exp_020 v2 and exp_021 v3; executed uploads/Drive archives unchanged. The previous review and its corrections are carried into the result ledgers. No new competition run or LB result is claimed.
- **exp_020:** every supported local edit is enumerated before mass filtering and a globally ranked proposal cap; raw caps now fail explicitly. Run identity includes source code, full CONFIG and SHA256 input contents. Cached query identities and signature metadata are checked. Per-query diagnostics distinguish missing mass, retrieved analog count, raw edits by type, mass survival, pre-cap reachability and final recall. Repaired training-only padding produces exactly 25 unique predictions. Wilson intervals make borderline 9/200 versus 5% inconclusive for the new run; old measured gate failures remain recorded.
- **exp_017/021:** model initialization and primary batch/negative seeds match within seed pairs; auxiliary RNG is independent. Three training seeds, fixed epoch budgets, trained bit-only diagnostic (017), training-only bit-prevalence baseline, BCE/Brier and precision/recall@32 accompany ECE. Candidate masses derive from structures. Unknown adducts remain missing, with counts reported; more than 1% missing report masses prevents a decision-grade verdict. Source/config/input identity prevents stale features/checkpoints. Mid-epoch exp_017 resume now restores the exact minibatch cursor/RNG.
- **Prospective criteria:** exp_017 primary calibrated MLP must reduce report BCE and Brier by 2% relative to the training-only prevalence baseline while retaining C2 MRR within 0.020 of the matched rank control. Exp_021 must reduce C3 BCE and Brier by 2% relative to the matched repeated-eligible arm with the same C2 guardrail. Crossed paired seed/molecule 95% intervals drive supported/rejected/inconclusive; ECE and other arms are diagnostics, not post-hoc replacements. These are revised hypotheses, not retroactive passes for old runs.
- **Run settings/order:** all three are independent and use exp_004 v3 inputs. Default Best uses all training-role molecules; report defaults to seeded-random 1,000/class on fold 3, calibration fold 4, training folds 0/1/2. Set `report_per_class=None` before running to use the entire report fold. Better keeps the same full fidelity on slower hardware. Good is a 2k/30-per-class smoke test, always inconclusive, with 017 OOF disabled. Repeat a frozen configuration on other outer folds before broad conclusions; fold 3 is not claimed historically pristine. C1 labels are explicitly structure-holdout strata, not known-library spectrum holdouts.
- **Hardware:** exp_020 CPU High-RAM can run alongside one GPU notebook. Exp_017/021 recommend A100 + High-RAM; run sequentially on one GPU or independently on separate GPUs. Runtime estimates remain provisional; notebooks benchmark actual work and save durable progress.
- **Downstream compatibility:** v3 outputs use isolated identity directories. Existing exp_018/019 v2 still expect exp_017 v2; do not substitute new artifacts manually. New 017 OOF artifacts are retained for an explicitly updated downstream pipeline.
- Validation: **36 focused tests passed**, including real pinned-RDKit chemistry, CPU model train/evaluate/export stages, paired initialization, exact mid-epoch resume and cache invalidation/reuse. Metric self-test passed; all three notebook prechecks have zero errors/warnings and current stamps. Broader suite: **148 passed / 5 existing local-environment or test-isolation failures** (missing SciPy; two Windows path-separator assertions; stamp test writes a non-UTF-8 Windows script; stamp test leaves a toy casmi module that breaks the later training test, which passes in the focused suite). No full competition/GPU rerun was performed. No push, PR, merge, Kaggle upload or submission in this session.

## 1. Competition card (fixed facts)
- **Verified data schema:** see [docs/DATA.md](docs/DATA.md). This differs from the competition doc in a few important places — for example, train has no `spectrum_id`, and the train/test identity keys differ (`inchikey14` vs `molecule_id`).
- **Task:** Predict molecular structure from MS/MS spectra. Up to 25 ranked SMILES per `molecule_id`, semicolon-joined, best first.
- **Metric:** MRR@25. Match = same InChIKey14 after RDKit tautomer canonicalization (**RDKit pinned at 2026.03.3** — use the same version locally).
- **Key rule:** Predictions are per MOLECULE, not per spectrum (1–16 spectra each, median 3). Aggregate evidence.
- **Deadlines:** Entry/team merge Dec 7, 2026 · Final submission Dec 14, 2026 (11:59 PM UTC).
- **Submission environment:** Kaggle Notebooks, ≤9h runtime, **internet disabled** → all weights/DBs must be attached as Kaggle Datasets. File must be `submission.csv`.
- **Test set:** ~1,500 spectra / ~400 molecules, all Bruker timsTOF, natural-product-like, 157–1,159 Da (median 348), 10 adduct types.
- **Novelty classes (hidden per molecule):** 1 = in public spectral libraries → library matching · 2 = structure in PubChem/COCONUT, no public spectra → retrieval · 3 = **absent from BOTH PubChem and COCONUT** → de novo. The host confirmed the class-3 definition explicitly (David Healey, discussion 742274: "Class 3 is absent from both PubChem and COCONUT"), which we had recorded as "not in PubChem" alone. **Consequence: no candidate database can reach a class-3 molecule.** A database is a class-2 instrument; class 3 requires generation.
- **Class shares reported on the forum (competitor figure, unverified by us): 16 / 45 / 39.** If right, a retrieval-only solution cannot exceed 0.16 + 0.45 = **0.61** even with a perfect pool and perfect ranking (DancingLumberjack, discussion 742088).
- **Train:** ~2.5M spectra / ~275k structures, 12 source libraries. `enveda-np-examples` (250 compounds, 1,151 spectra) = golden dev set (same instrument + pipeline as test). `enveda-180` = instrument-matched but drug-like chemistry (domain shift!).
- **Collision energy:** use `collision_energy_ev` (aligned with test convention).

## 2. Strategy (agreed 2026-09-30)
Layered ensemble, fused per molecule, always fill 25 slots, dedupe by InChIKey14:
- **Layer A (Class 1):** precursor-mass filter (±ppm, per adduct) + spectral similarity (modified cosine / spectral entropy via matchms) against train spectra; score fusion across a molecule's spectra.
- **Layer B (Class 2):** formula inference from precursor m/z + adduct → candidates from COCONUT + mass-indexed PubChem slice (150–1,200 Da) → learned ranking (fingerprint prediction à la MIST, or contrastive spectrum–structure embedding; consider DreaMS init).
- **Layer C (Class 3):** de novo generator conditioned on spectrum + formula (DiffMS-style graph diffusion or SMILES decoder). Built last; fills tail slots.
- **Fusion:** confidence-gated — near-perfect library match ⇒ rank 1; else lead with Layer B; pad with Layer C + NP-likely DB hits. Tune slot allocation on validation.

## 3. Validation protocol
- Local 3-class simulation from train: C1-proxy = held-out spectra, structure still in train · C2-proxy = structure removed from spectra, kept in candidate DB · C3-proxy = structure removed from candidate DB.
- Report MRR@25 overall AND per class for every experiment.
- `enveda-np-examples` = domain-adaptation dev set (preprocessing, CE handling, thresholds).
- **STANDING HAZARD — our CV cannot measure candidate-pool coverage.** Every C2-proxy we build
  draws held-out structures from the pool the ranker then searches, so by construction the answer
  is always reachable and the CV can never see a coverage failure. A competitor states the same
  defect in their own harness: "our held-out structures are 99.6% COCONUT-covered by construction,
  so our CV literally cannot measure database coverage" (DancingLumberjack, discussion 742088).
  exp_015 (C2 0.7387) and exp_016 have this blind spot. **No C2 number from our CV is evidence
  about reach on the hidden test — only about ranking given reach.** Any future pool experiment
  must hold out structures the pool does NOT contain if it means to measure coverage.
  **ANSWERED 2026-10-24 by exp_029 v2** (`casmi.pool_cv`, `assert_honest` as a runtime check):
  the blind spot is **+0.4869**. Honest C2 is **0.1117** CI [0.1059, 0.1172] = coverage 0.269 x
  MRR-given-reach 0.4156, where the same ranker on the pool holding its own answers scores 0.5986.
  So exp_015's 0.7387, exp_016's and exp_027's 0.526 are ranking-given-reach, exactly as this
  hazard warned, and the honest figure is the one to quote. The hazard is closed as a *measurement*
  question; the construction rule stands for every future pool experiment, and a coverage number
  measured on a query mix is only as representative as that mix (exp_029's was ~99% the two
  libraries COCONUT covers worst).
- Metric code replicated locally with pinned RDKit: [x] **verified 2026-10-17** against the official scorer source (`kaggle.com/code/metric/casmi-mean-reciprocal-rank`, confirmed by Marie Killian in 742265 as identical to the live v13). The match rule in `src/casmi/metric.py` is identical to the host's — `MolFromSmiles` → `RemoveStereochemistry` → `TautomerEnumerator().Canonicalize` → `MolToInchiKey[:14]`, in that order — and the official docstring carries the same UMCVTKGFWFSNGJ/PUSIBJUZNMNGHT regression case our `_self_test` uses. Five divergences found, all local-CV-only or cosmetic; none affects any submission. Full diff: `docs/METRIC_V13_VERIFICATION.md`.

## 4. Roadmap / status
- [~] W1: EDA **done** (exp_001); local metric done (self-test passes); validation split, trivial baseline submitted, Kaggle offline dry-run still open
- [ ] W2–3: Layer A (matchms similarity + curation sweep + per-molecule fusion)
- [~] W3–4: Candidate infra (COCONUT + PubChem mass-indexed parquet; formula inference) — **path B, unparked 2026-10-18**: exp_005 v2 ran 2026-10-19, SUPPORTED (COCONUT pool 454,845 keys, np-examples coverage 0.983); PubChem not needed yet
- [ ] W4–6: Layer B learned ranker (A100 training)
- [ ] W7–8: Layer C de novo
- [ ] W9–10: Fusion tuning, runtime budget, final 2 submissions

## 5. Experiment log
> **Superseded, and left as it stands (noted 2026-10-25).** This table stopped being maintained after
> exp_016; every run from exp_017 on is recorded in `experiments/experiments.csv` (one row per run,
> rules §3.4), indexed in the root `results.md` (rules §3.2) and written up in
> `executed_experiments/<exp_id>/results.md`. Those three are authoritative — read them, not this
> table. It is kept because the rows below carry the only write-up some of the earliest runs have.

| ID | Date | Approach | CV (C1/C2/C3/all) | LB | Verdict / notes |
|----|------|----------|-------------------|----|-----------------|
| exp_000 | — | (template) | — | — | — |
| exp_010 | ran 2026-10-12 | Layer A tuning sweep v3 (coordinate descent over similarity / curation / fusion / adduct / ppm), 240 cross-instrument dev molecules | C1 0.8840 → **0.9202** / C2 n/a / C3 n/a / all n/a | — | **SUPPORTED** (49.3 min, Colab CPU High-RAM, tier=Best): lift **+0.0362** vs the +0.0200 bar. Winner `{similarity: entropy, top_n: 128, floor: 0.0, sqrt_transform: False, fusion: max, same_adduct: True, ppm_window: 20}`. **One knob carries it: entropy +0.0281**; the other three adoptions (+0.0028/+0.0014/+0.0039) are inside noise at 240 molecules (~0.002 MRR/molecule). `cosine_greedy` tied `modified_cosine` exactly at 0.8840, confirming idea_033. **retrieval@25 was 0.9792 for all 14 configs**, so every gain is reordering, not recall. **matchms not needed offline → exp_011 is OFF the critical path.** WARNING: the run installed matchms **0.21.1** (the v3 constraints file blocked matplotlib and pip backtracked), so the two matchms baselines are stale — fixed in v4 (pin + post-import assert); the matchms-free winner is unaffected. Also found: 33,631 library spectra (~1.3%) dropped for want of a cached canonical key. See executed_experiments/exp_010/results.md |
| exp_011 | built 2026-10-10 | matchms + full dep closure as an offline Kaggle Dataset | n/a (infra) | — | BUILT, not run. A live wheel build during authoring caught two real defects: pip's `--platform` needs manylinux_2_17 AND _2_28 (matplotlib ships 2_17, so a single tag fails the whole closure), and the probe's two spectra need the SAME precursor m/z or ModifiedCosine's shift scores a disjoint pair 1.0. Licensing is a computed gate over each wheel's METADATA, not an assumption; ~191 MB over 40 wheels after dropping RDKit (exp_007 supplies the pin, which still satisfies matchms' `rdkit>=2024.3.5`). |
| exp_012 | built 2026-10-10 | idea_039: recount the idea_037 positive-pair census on `instrument_type`, not library membership | not run | — | BUILT, not run. Runs the SAME census under both flags so the inflation in exp_008's 8,909 is measured. Asserts the two flags actually disagree before publishing a recount. Gates exp_013. |
| exp_013 | built 2026-10-10 | idea_015: contrastive spectrum-structure encoder (peak transformer + fingerprint MLP, symmetric InfoNCE) | not run | — | BUILT, not run; **gated on exp_012** (refuses to train below 5,000 honest cross-instrument keys). Bars fixed up front: held-out retrieval@25 >= 0.30 and MRR@25 >= 0.10 vs a 0.025 random baseline. Reports a verdict of INVALID, not SUPPORTED, if the held-out pool comes out too small to compare against those bars. |
| exp_001 | 2026-10-04 | Combined EDA (sanity, library heterogeneity, instrument gap) | n/a (EDA) | — | SUPPORTED: large per-library heterogeneity + instrument gap. Clean arrays; `ppm` field garbage in aggregator libs; CE missing 40–100% in several libs; same-compound cross-instrument cosine 0.127 (naive — re-measure w/ modified cosine, idea_021); candidates/±10ppm median 445; top-64 peaks=97.8% intensity; test 79% [M+H]+; test mass 246–439 Da. See executed_experiments/exp_001/results.md |

| exp_014 | ran 2026-10-12 | idea_041: train-only mass-shifted analog propagation, `score(c) = max_a sim(a)^3 × Tanimoto(c,a)` within ±200 Da (ideas 043/044) | C1 0.6942 (n=36) / **C2 0.5444** / C3 0.0000 / all 0.2893 | — | **SUPPORTED** (49.6 min, A100 80GB, tier=Best): C2 gain **+0.3018** over mass-only 0.2426 vs a +0.020 bar, C2 candidate recall **0.982** vs the 0.25 gate, on 495 C2 molecules. The mechanism is real — a C2 molecule with no spectrum of its own is reachable through a mass-shifted analog. **The absolute level is not transferable:** the train-only pool is 246,763 structures, ~4 per ±10 ppm window (the blind 0.2426 measures exactly that), where a PubChem/COCONUT pool puts thousands. **No LB prediction from this run.** C1 n=36 too small to quote; C3 0.0000 by construction (pool is C1∪C2 keys only), so `all` is dominated by 487 unreachable molecules. 2,505,977 spectra / 274,186 keys; same 33,631-spectra upstream loss as exp_010. matchms 0.33.1, stamp cc5610978193, key fp 2979db353f27. See executed_experiments/exp_014/results.md |
| exp_015 | ran 2026-10-13 | idea_042: two-view spectrum → fingerprint ranker (single + merged views, centred raw logit dot, same-window decoys), train-only pool | C1 0.7932 (n=44, seen structures) / **C2 0.7387** / C3 0.0000 / all 0.4018 | — | **SUPPORTED** (41.6 min, A100 80GB, tier=Best): C2 gain **+0.4797** over mass-only 0.2590 vs a +0.020 bar, recall 0.9865 vs the 0.25 gate, 296 C2 molecules vs the 30 minimum. **Beats exp_014 on the same pool and metric — 0.7387 vs 0.5444 at matched blind baselines (0.2590 vs 0.2426) — so the learned ranker is provisionally the Layer B channel over analog propagation.** Fold hygiene is right: selected on fold 0, reported on disjoint fold 1, and the report number sits below both views' selection bests (0.7741/0.8264). **Two caveats that bound it:** the absolute level is a sparse-pool property (blind 0.2590 ⇒ ~3.9 candidates per ±10 ppm window over 246,763 structures, so no LB number follows), and **the pre-registered 63 decoys did not happen** — `make_decoys` resamples with replacement when the window is smaller than `n_decoys`, so the typical slate was ~3 distinct negatives repeated ~21 times, which means this is NOT evidence of surviving a dense pool (idea_050). C1 0.7932 is a seen-structure number; C3 0.0000 by construction. Header runtime estimate was ~4x pessimistic (2–5 h est vs 41.6 min actual). See executed_experiments/exp_015/results.md |
| exp_016 | ran 2026-10-13 | idea_051: pool-density ladder — exp_014 analog propagation vs exp_015 learned ranker vs spectrum-blind mass, on ONE shared fold-1 query set and ONE shared slate per (mode,K), grown from the natural ±10 ppm window to 1,024 structures, no fallback filler for anyone | **SUPPORTED — the ranker is the Layer B channel.** C2 ranker−analog: +0.0967 at mass K=1024, +0.1271 at formula K=64 (largest usable rungs), tie band ±0.010, 292 C2 queries. 45.0 min on an A100. |

## 6. Decisions log
- **2026-10-25 (J): cell 00 carries only the modules a notebook imports (rules.md §1.3b.2a).**
  The whole-package copy had reached ~740 KB per notebook over 42 modules, most of them untouched
  by any given notebook. `python -m casmi.stamp --minimal` now resolves the notebook's own imports
  and their transitive closure and carries only those (~16 modules, ~260 KB on exp_046/047/048 when
  measured). Required on every NEW notebook; **older notebooks are not converted** and a re-stamp
  without the flag keeps a notebook in the mode it is already in. Cell 00 records its own mode and
  file list, so `staleness` judges a slim notebook against the modules IT carries — adding a module
  to `src/casmi/` no longer re-stamps the whole repo — and separately against its own imports, which
  is the one new failure mode: a cell that imports a module cell 00 never wrote is reported by name
  rather than dying with a `ModuleNotFoundError` on Kaggle. `src/casmi/README.md` is the generated
  inventory of what exists, since a notebook no longer carries the answer. J, on exp_046/047/048
  specifically: leave them on the whole-package stamp; the slim stamp starts with the next notebook.
- **2026-10-25 (J): be more aggressive, and stop treating reach as the single wall.** J, on seeing a
  0.237 prediction against a public board at 0.70: "Why are we doing things that are not helping us gain
  on the leaderboard. Wasting time on things like this will cost us the competition." The board arithmetic
  at the top of this file shows the ranking headroom (+0.124) and the reach headroom (+0.099) are the same
  size, so the 0.78 CV reach wall we had been quoting is a query-mix artifact and not a ceiling. Standing
  direction: **work both levers, price a lever before building it, and do not spend days on a pool whose
  published outcome is +0.001.** Registered as idea_113/114/115 and built as exp_046/047/048.
- **2026-10-25 (J): NO HASHING, DIGESTS, CHECKSUMS OR ENCRYPTION (rules.md §0.9, CLAUDE.md).**
  The exp_043/044/045 batch introduced `next72.make_run`/`asset_inputs`, which read every input
  file to build SHA-256 "content identity" records, named run folders by the resulting digest and
  printed a `hashing <label> <path>` line per input; `verify_training_split` re-hashed exp_027's
  `run_identity.json` to authenticate `source_stamp`, and exp_044 cell 03 asserted every upstream
  digest still matched. J had ruled this out before and ruled it out again on seeing the exp_043 and
  exp_045 run logs. Runs are now named `ckpts/<exp_id>/<revision>/<YYYYMMDD-HHMM>`, `run_identity.json`
  records input **paths**, and an upstream run is verified by path. Stripped from `src/casmi/next72.py`
  and exp_044 cell 03 in the same PR. **Not open to re-argument on reproducibility or run-identity
  grounds** — an agent that thinks a run needs a digest raises it and stops. Carve-outs, only three:
  `InChIKey14` (the metric is scored on it), Morgan fingerprints (model features), and the cell-00
  code version from `casmi.stamp` (§1.3b's staleness check). Already executed notebooks — exp_043 v2,
  exp_045 v1 and everything older — are left exactly as they are, including their existing
  digest-named run folders on Drive, so `ckpts/exp_043/v2/d88496e5cd6ac9efc6c5` stays readable and
  exp_044 still finds it by glob.
  **One known instance left in `src/casmi/`, deliberately, pending J's call:**
  `ranking_probe.spectrum_digest` SHA-256s a spectrum's sorted peak arrays as an exact-duplicate
  key — the C1 duplicate guard, so a copied spectrum cannot sit in both the query and the
  reference half. It is a dedup key, not a provenance record, and the raw sorted bytes would do
  the same job without hashing; the reason it was not changed here is that `split_spectra` orders
  the halves by that digest string, so swapping the key reshuffles which spectrum becomes the
  query and the completed exp_043 v2 run that exp_044 consumes would no longer reproduce. Change
  it the next time exp_043 is revised, not before.
- 2026-09-30: Layered ensemble architecture (A/B/C + fusion). Dedupe by InChIKey14; always 25 slots.
- 2026-09-30: Dev on Colab (A100 for training; T4/L4 for EDA/inference), checkpoints to Drive, submission assets versioned as Kaggle Datasets as soon as built.
- 2026-10-07 (J): **Competition data only for now.** exp_005 (candidate database, COCONUT + PubChem) is built but **ON HOLD** — external augmentation is deferred and revisited later only if competition-data-only layers fall short. The COCONUT licence call is therefore **deferred, not pending** (§7).
- 2026-10-08 (J): **Submission notebooks run ONLY on Kaggle** — no Colab branch, no Drive mount. Root cause of the exp_006 Kaggle crash: the Kaggle image ships the `google.colab` package, so the old "detect Colab by importing google.colab" logic fired on Kaggle and tried to mount Drive. Fixed in `src/casmi/paths.py` (detect Kaggle first, via `/kaggle/input` / `KAGGLE_KERNEL_RUN_TYPE`, before consulting `google.colab`) and in exp_006 (now `_v3`, Kaggle-only, loads `src/` from `casmi26-repo` via a path-candidate list). Rule codified in rules.md §0.4 / §1.3 and docs/ENV.md.
- 2026-10-09 (J): **One platform per notebook (rules.md §1.3a, runtime contract).** The 10-08 "detect Kaggle first via `/kaggle/input`" fix broke exp_009 on Colab, because Colab mounts Kaggle datasets at `/kaggle/input`. That made two flips, each fixing one platform and breaking the other. Now every notebook declares `CONFIG['runs_on']` and checks it with the only two platform-unique markers: `/var/colab/hostname` (Colab) and `KAGGLE_KERNEL_RUN_TYPE` (Kaggle). It also asserts `paths.ENV == runs_on`. `paths.py`, the template, both notebook skills and the precheck (pass 5, now enforcing this) all agree. exp_009 → `_v2`. Older notebooks get fixed when next revised. 
- 2026-10-10 (J): **Notebooks carry their own copy of the code (rules.md §1.3b).** Manual Drive syncs and `casmi26-repo` re-uploads kept going stale. Now `python -m casmi.stamp` writes `src/casmi/` into a generated cell 00 in each notebook, re-stamped in the same PR as any code change. The precheck fails a missing or stale cell 00. Drive `src/` and the `casmi26-repo` Dataset are retired. Kaggle needs only `casmi26-wheels` and the data. exp_002 → v3 and exp_009_v2 are stamped; older notebooks get stamped when next revised.
- 2026-10-11 (J): **No weights or trained artifacts from other competitors.** Public Kaggle notebooks, Datasets and repos for this competition are read only for ideas on improving our own models; anything adopted is reimplemented and trained by us (rules.md §0.7, §9.6).
- 2026-10-11 (J): **COCONUT stays on hold; build our own models on competition data first.** The competitor review (docs/competitor_review_2026-10-11.md) suggested unparking COCONUT (licence now verified CC0) for the C2 candidate pool; J declined. Focus is on building our own models as they stand; additional external training data can be added later if needed. The 2026-10-07 competition-data-first decision stands, so analog propagation (idea_041) and the fingerprint model (idea_042) start on the train-only pool.
- 2026-10-11 (J): **Competition data is exempt from the commercial-use/redistribution check (rules.md §5).** The organizers said the commercial-licence requirement covers the winning solution's *external* data, models and tools. Competition data is used under the competition rules, and models trained on it are fine. Everything external still passes §5 in full.

- 2026-10-11: exp_014 and exp_015 authored with competition-only candidates; no competitor artifacts and no external candidate database. Exp_014 prioritized, with exp_004 v3 metric-key cache a prerequisite. Outcomes await Colab execution; do not populate experiments.csv until review (rules.md §3.4).
- **2026-10-13 — the Author field is always `J`.** Never `Claude`, `OpenAI`, or `<model> (for J review)`, in a notebook header, a byline, or a results.md author line: the notebooks are J's work and an agent that writes one is a tool J used, not the author. Agent authorship stays in the commit trailer and the PR. Written into rules.md §1.1, CLAUDE.md, the `notebook-authoring` skill and `exp_template.ipynb`. Old notebooks are left alone at J's instruction; `exp_016` was corrected because it has not run yet.
- **2026-10-13 — Layer B is the learned ranker (exp_015's architecture), decided by exp_016.** It beats analog propagation on C2 at every slate size in both fill modes, by +0.0967 (mass K=1024) and +0.1271 (formula K=64) at the largest usable rungs against a pre-registered ±0.010 tie band, and degrades more slowly at matched range. Analog propagation is not dead: it overtakes the ranker on C1 from mass K=16 up, because an in-library structure gives it a near-identical reference spectrum — that is a fusion routing signal (idea_056), not a channel choice.

- 2026-10-13: **Layer A is done at `similarity='entropy'`, `curate_top_n=128`, `ppm_window=20`.** The
  window curve flattened between 20 and 30 (sub-1013-3/4 both 0.149 against ppm 20's 0.149) and the
  reordering proxy is 0.9306, so neither lever has room left. One probe remains before Layer A is closed
  outright — `train_ppm_quality` (idea_055, exp_002 v7) — and after it, submission slots belong to Layer B.
- 2026-10-13: **A runtime-plan tier that sets no knob is a defect, not documentation.** exp_002 v6 shipped
  `Better` and `Best` with identical effects and a submission slot was spent twice on the same file. Every
  notebook's tiers must differ in at least one CONFIG value, and cell 01 asserts the tier is one of the
  declared set.

- 2026-10-14: **Layer A is CLOSED at 0.149, which is its ceiling.** Three submissions at the same score
  (cap off, ppm 30, library filter lifted) plus the arithmetic — C1 proxy 0.9306 x 16.01% implied in-library
  share, and a perfect Layer A scoring only 0.1601 — mean no Layer A change can be worth a submission slot.
  Every remaining slot belongs to Layer B/C.
- 2026-10-14: **Recorded for J's decision, not decided:** the external candidate database (exp_005, COCONUT
  + PubChem) is now the only path past 0.149, because a Class-2 structure is by definition absent from
  `train.parquet` and the exp_015 ranker therefore has nothing to rank on the hidden test. The 2026-10-07 /
  2026-10-11 hold stands until J says otherwise; what has changed is that its cost is now measured.

- **2026-10-17: the licensing gate was ours, not the competition's.** rules.md §5 required commercial
  use and barred NC clauses. The hosts apply a different and looser test — redistribution of
  derivatives — and say outright that "Open datasets with noncommercial provisions are permitted"
  (Marie Killian, discussion 744556). §5 is rewritten. **PubChem and COCONUT are host-cleared by
  name** (741857, 743234, 745072), so the licensing objection under the exp_005 hold is gone. J's
  competition-data-first strategy decision of 2026-10-07 / 2026-10-11 is untouched and still stands;
  only its licensing rationale is retired.
- **2026-10-17: a new eligibility gate we did not have — reproducibility.** Every weight in a winning
  solution needs published training code plus accessible permitted training data; "citing or linking
  the weights alone is not sufficient" (Marie Killian, 742265). A third-party derivative with an
  unpublished recipe is not permitted even when its base is clean. Written into rules.md §5.5.
- **2026-10-17: the NIST rule is a gradient-path test.** "The relevant question is whether NIST-derived
  data was used to train the weights" (744556, quoting 748799). A bundle containing a NIST-derived file
  does not taint a model whose training split excluded it. This is what unblocks DreaMS.
- **2026-10-17: idea_010 unblocks for `ssl_model.ckpt` only**, cleared by name by the host (744556).
  `embedding_model.ckpt` stays out — undocumented fine-tuning data, and a competitor states some
  released DreaMS heads were fine-tuned on NIST20/MoNA (748799).
- **2026-10-17: the database can never be the whole answer.** Class 3 is absent from **both** PubChem
  and COCONUT (David Healey, 742274), not just PubChem as we had recorded. With the forum's reported
  16/45/39 class shares, retrieval-only tops out near 0.61 and ~39% of the board is reachable only by
  generation. Database and generator are complements, not alternatives.
- **2026-10-17: two independent teams report PubChem expansion is worth ~nothing.** One measured +0.002
  as a full candidate source and +0.001 restricted to tail slots, both inside resubmission noise, with
  their ranker falling to MRR 0.27 at ~6,000 candidates per query (DancingLumberjack, 742088) — the same
  density collapse exp_016 measured. Competitor claims, unverified by us, but they argue the external
  database may be a path that does not pay, which weakens the 2026-10-14 "only path past 0.149" framing.
- **2026-10-17: our CV has a structural blind spot** (recorded as a standing hazard in §3). Held-out
  C2 structures are drawn from the pool the ranker searches, so no CV number of ours is evidence about
  reach — only about ranking given reach.
- **2026-10-17: filling all 25 slots is confirmed safe.** A forum report that filler SMILES zero a
  submission (742088) is not supported by the official scorer: unparseable guesses merely consume a
  rank. The real hard failure is **more than 25 guesses**, which raises `ParticipantVisibleError`.
  `submission.validate` is already stricter than the scorer on both counts; no change needed.

- 2026-10-21 (J): **Notebooks authenticate to Kaggle with the KGAT token in `KAGGLE_API_TOKEN`, never `kaggle.json`.** exp_011's Dataset upload got 401 Unauthorized because cell 06 sent the KGAT token as a legacy `KAGGLE_KEY` (Basic auth). Rule is rules.md §1.3c, canonical cell in docs/ENV.md, and the precheck now flags `kaggle.json` / `KAGGLE_KEY` / `KAGGLE_USERNAME` as ERROR. exp_011 itself still carries the old cell 06 (a drop-in replacement was given in-session); it is fixed when next versioned.
- 2026-10-18 (J): **External-data hold lifted as a SECOND path; the competition-data-only path continues in parallel and stays asset-free.** Supersedes the 2026-10-07 and 2026-10-11 holds for path B only. J: "lets open it up but as a second path. Keep one path using just the competition data and lets push that to the extreme and then one path that uses other data like coconut". Enforced in code by `CONFIG['external_data']` + `external_pool.check_external_policy` (rules §0.8). COCONUT first (NP chemistry like the test set, ~0.7M structures, host-cleared 743234); PubChem only as an NP-filtered slice if exp_005 v2's coverage verdict is REJECTED.
- 2026-10-17 (J): **Target set — match the 0.495 leaderboard, then aim for 0.65 within two months.** Recorded with the arithmetic that constrains it, because the arithmetic decides where the work goes. `MRR = 0.16·m1 + 0.45·m2 + 0.39·m3`. **A retrieval-only solution cannot exceed 0.16 + 0.45 = 0.61**, whatever the pool and whatever the ranker, and the 0.495 leader is already at 81% of that ceiling — about 0.115 of total score remains in the entire retrieval game, for everyone. **0.65 is therefore unreachable by retrieval**: perfect C1 and C2 give 0.61 and still need m3 >= 0.103; realistically (m1 0.95, m2 0.90) it needs **m3 ~ 0.24** — an MRR, not a recall (corrected 2026-10-18): 24% of class-3 molecules at rank 1, or ~48% if the answers land at rank 2, against exp_020's 8 correct proposals per 100 C3 queries before any ranking. The earlier "one in four" reading understated it. Every figure in this entry is conditional on the 16/45/39 shares; given them, the 0.61 ceiling is a theorem. Exchange rate: +0.01 of total costs dm2 = 0.022 or dm3 = 0.026. Honest framing recorded alongside the target: **0.55-0.58 is the aggressive-but-achievable outcome; 0.65 is a stretch resting entirely on de novo generation working at a level nobody has publicly demonstrated.** The case for aiming there anyway is that every public approach is fighting over the last 0.115 of a game covering 61% of the board while 39% is untouched. Ideas 069-076 in ideas.md; full working in [`docs/PATH_TO_065.md`](docs/PATH_TO_065.md) (tracked; the `/mnt/project-files/roadmap/` copy is a convenience mirror, not authoritative).
- 2026-10-17: **The forum class shares are corroborated by our own leaderboard measurement.** 16/45/39 came from a competitor (742088) and §1 records it as unverified. exp_002 v7 scored 0.149 with a measured C1 proxy of 0.9306, so our implied class-1 share is 0.149/0.9306 = **0.1601** against the forum's 16 — an independent agreement to three decimals, which raises confidence in the 45/39 split. Not certainty, and weaker than it first read (corrected 2026-10-18): the 0.9306 proxy is from the exp_002 **v4** run because v7's executed outputs were never archived, and the division assumes hidden C1 molecules behave like our C1 proxy stratum. It is evidence under a stated assumption, not a measurement of the hidden split — and **no leaderboard submission can measure the split**, because a submission returns the sum of share x accuracy products and one equation cannot separate two unknowns. idea_075 is reframed accordingly as component-ablation probes, which measure our own channels against the hidden test set rather than the shares.
- 2026-10-18: **Review of the unrun exp_024/025/026 batch found four defects; all four are fixed before any run.** A1 `slate.explained_fraction` implemented the +-1 H allowance as a wider tolerance, accepting anything within ~+-1.018 Da of a sub-composition and leaving the filter nearly unselective; it now probes three discrete shifts (`explain_h_shifts`, replacing `explain_h_slack`). A2 `masked_peak` blanked all 17 feature columns at every masked position, and `ow.PeakEncoder` has no positional encoding, so every masked token in a spectrum was identical and the pretext's floor was the spectrum's own bin entropy; the mask now covers the m/z-derived columns only and the intensity head is gone. A3 `train_arms` transferred `meta`/`attn` at an init the pretext never trained, confounding the arms; transfer is now an allow-list of `inp.`/`body.`. B `decide_slate` selected the threshold on the report rows and reported on them — the exp_017 audit's defect — so `select_threshold` now chooses on calibration and the report fold pays for one frozen threshold. C `ev.configure` treated Better and Best identically, making three "Best =" header lines unexecutable; `best_overrides` is the additive, validated mechanism. `tests/test_review_fixes_1018.py` carries 17 regression tests, one of which **replaces a test that asserted the A1 bug** — it checked that a one-hydrogen slack accepted a peak 0.5 Da off and called that a pass. Lesson recorded: a test written to make a failing assertion pass can lock a defect in, and the fix belonged in the code, not the test.
- 2026-10-18: **exp_024 and exp_025 ran (Better, fold 3); both REJECTED, both as real results.** exp_024: C2 recall 0.982 at ±10 vs 0.985 at ±20 ppm (paired +0.003, CI [0, 0.007]); 95% of mass errors are under 3.6 ppm, so **Layer B stays at ±10 ppm** (±5 is idea_077). It ran with the adduct drop-in, which is the same logic as PR #65. exp_025: the subformula filter is non-selective (C2 recall tracks retained slate at every τ; frozen τ=0 retains 1.000), because a dense sub-composition table at ±0.01 Da explains decoy fragments too. Not a 20 ppm artifact, so do not re-run it at 10 ppm. Slate shrinking (idea_057) stays the goal; idea_078/079 added.
- 2026-10-18: **exp_027 path A ran (Better, A100, 52 min): SUPPORTED, `casmi26-ranker-a` exported.** Report-half C2 MRR@25 0.5328 vs mass-only 0.2213 (+0.311, n=300), C1 0.570, C3 0.527, all 0.544, on the 274,186-structure train pool. Ranking-given-reach only: held-out structures are in the pool, and on the hidden test the path-A pool holds no class-2 structure, so expect a small LB gain from exp_028 path A. Path B still needs exp_005 v2 first. idea_080 added.
- 2026-10-18: **rules.md §0.2 and CLAUDE.md reconciled with §5.** Both still demanded commercial use and a blanket NIST ban, contradicting the §5 rewrite of 2026-10-17 and the host rulings behind it. The reconciliation, now stated in all three places: the organizers require the **winning solution** to be licensable commercially, and a dataset carrying a noncommercial provision does not prohibit that so long as derivative weights may be redistributed — so **redistribution of derivatives is the operative test** and a noncommercial licence is not a disqualifier on its own. NIST is tested on the gradient path to the weights, with GNPS-NIST14-MATCHES grandfathered (745832). The SIRIUS/CSI:FingerID "known-bad" reason was changed from "commercial-use restrictions likely" (not the operative test) to its internet requirement plus unverified redistribution terms; the verdict is unchanged.
- 2026-10-18: **idea_075 reframed and two projections withdrawn.** A leaderboard submission returns the sum of share x accuracy products, so degenerate submissions cannot identify the hidden class shares — one equation, two unknowns, and each extra probe adds an unknown as fast as an equation. idea_075 is now **component-ablation probes** (Layer A alone, then + ranker, then full fusion), which measure our own channels against the hidden test set. Withdrawn as numbers while their mechanisms stand: idea_073's "+0.21 C2 / +0.09 total" (exp_016's slope was measured between K=4 and K=1024 on a synthetic pool, far from an 8x reduction of a 100M-structure one) and idea_071's "400x" (exp_019 v2 ran at tier Better, `max_train_keys` 30,000, so the numerator was never 274k). m3 ~ 0.24 is an MRR, not a recall, everywhere it appears.

## 7. Licensing register (REDISTRIBUTION OF DERIVATIVES required — NOT commercial use; NIST BANNED on the gradient path)
> Criterion corrected 2026-10-17 to match the hosts' own test; see rules.md §5 and
> `docs/COMPLIANCE_HOST_RULINGS.md`. A non-commercial licence is not a disqualifier. Every weight
> additionally needs published training code (rules.md §5.5).
| Asset | Type | License | Verified? | Link/notes |
|-------|------|---------|-----------|------------|
| PubChem | DB | Public domain; **host-cleared by name** | ✔ 2026-10-17 | David Healey, discussion 741857: "PubChem structures for retrieval are acceptable for prize-eligible solutions" and "submitting subsets of PubChem is fine for prize-eligible solutions". The asker specifically raised NCBI depositor-copyright and the fact that offline use *requires* redistributing a subset as a Kaggle Dataset; the host approved anyway. The NCBI caveat we previously logged is not the competition's test. |
| COCONUT | DB | CC BY 4.0 / CC0; **host-cleared by name** | ✔ 2026-10-17 | David Healey, discussion 743234: "Yes, COCONUT's own license is sufficient." Asked with the hard case on the table — that source collections keep their own rights and FooDB is CC BY-NC — so **no source-collection filtering is required**. Also 745072: "the large molecule libraries like PubChem and COCONUT that are generally treated as open source" are fine. J's exp_005 strategy hold is unaffected; only the licensing objection is removed. |
| matchms | Code | Apache-2.0 | ☐ | |
| ms-pred (ICEBERG / GLACIER code) | Code | MIT (GitHub, re-read 2026-10-17) | ✔ 2026-10-17 | **Eligible: Marie Killian cleared the official GLACIER and ICEBERG MassSpecGym checkpoints by name (744556), and David Healey earlier said "MassSpecGym is allowed, so is GLACIER" (744338).** Caveat verified at source 2026-10-17: the repo is MIT but the MassSpecGym checkpoints are **Dropbox links with no stated licence**, and the README does not say MIT covers the weights — so eligibility rests on the by-name clearance, not on a weights licence. NIST-trained weights are gated behind proof of a NIST licence and remain BANNED. Belt-and-braces route if ever needed: retrain with their MIT code on MassSpecGym ourselves. See idea_046. |
| RDKit | Code | BSD | ☐ | pin 2026.03.3 |
| PyTorch | Framework | BSD-3-Clause | ✔ | [source license](https://github.com/pytorch/pytorch/blob/main/LICENSE), verified 2026-10-14; all weights initialized and trained by us on competition data |
| MassSpecGym | Code/data | MIT (code); HF dataset card says `license: mit` (re-read 2026-11-03); **host-cleared by name** and its aggregate licence governs per §5.3 (settled in 742991 despite CC BY-NC MassBank records and HMDB imports) | ✔ 2026-11-03 **composition confirmed from the paper** | The open item "confirm NIST-free composition from the paper" is **closed**. arXiv:2410.23326 (https://arxiv.org/html/2410.23326v1, data collection section, read 2026-11-03) states the spectra were exhaustively collected from the largest publicly available spectral libraries — **MoNA, MassBank and GNPS**, downloaded from their official sites on 2024-05-27 — plus the authors' **in-house MSnLib**. NIST appears only in related work, as for-purchase and "not available for machine learning due to licensing restrictions"; mzCloud is described as not downloadable outside its web interface; no vendor library is a source. All four sources classify permitted. **A per-row check is impossible for this library and that was measured, not assumed:** its TSV and its auxiliary MGF both carry the same twelve fields and a sequential `MassSpecGymID`, so `provenance_check` returns UNKNOWN by construction. exp_055 therefore passes via `certify_from_documentation`, which accepts UNKNOWN only, refuses a FAIL outright, classifies every source the document names, and demands the whole record (sources, publication, read date, ruling, statement) into `provenance.json`. Note for any ingest: all four sources are **already ingest libraries in `train.parquet`** (`gnps`, `massbank`, `mona`, `pluskal_ms2`), so a high overlap and a low added-structures count should be the expectation. |
| DreaMS `ssl_model.ckpt` | Weights | Zenodo 10997887: CC BY 4.0; code MIT (verified 2026-10-16) | ✔ 2026-10-17 | **Cleared on all three gates.** Licence: CC BY 4.0 permits redistribution of derivatives. Gradient path: pretrained only on GeMS-A10 (unlabelled public MassIVE/GNPS); NIST20 appears only as a frozen-backbone linear probe under `torch.no_grad`, never in a gradient update. Reproducibility: training code is published (`pre_train.sh`, `train_argparse.py`). **Confirmed by name by Marie Killian (744556): "Yes, all of those are allowed."** Unblocks idea_010. |
| DreaMS `embedding_model.ckpt` | Weights | Zenodo 10997887: CC BY 4.0 | ☒ **DO NOT USE** | The fine-tuned head. Its fine-tuning data is stated nowhere — not the Zenodo record, the repo or the docs — and a competitor states some released DreaMS fine-tuned heads were trained on NIST20/MoNA (HIDEYO CHIBA, 748799), which is why they used the SSL checkpoint only. The host's by-name clearance covers `ssl_model.ckpt`, not this one. Fails §5.5 reproducibility regardless. |
| DiffMS checkpoints | Weights | ? | ☐ | check |
| MS2DeepScore weights | Weights | ? | ☐ | check |
| SIRIUS / CSI:FingerID | Software | ⚠ commercial restrictions likely | ☐ | ideas only unless verified; needs internet anyway |
| NIST | DB | ❌ BANNED | ✔ | do not touch, incl. derivatives |
| FRIGID (code + DLM decoder checkpoint) | Code/Weights | Apache-2.0 (repo LICENSE at commit 5adba44b; Zenodo 23543494 record) | ☐ working assumption J 2026-11-12 | Used by exp_103/104 only, in an isolated Python 3.10 environment. Decoder pretrained on up to 230M structures; `data/exclude_inchikeys.csv` (40,885 first blocks) defines the evaluation group only. NIST gradient path of decoder pretraining and a host ruling on the 10-21 release remain OPEN; host question drafted in docs/CLASS3_GENERATOR_RUNBOOK.md. Not cleared by this row. |
| MIST encoder checkpoints (`mist_msg_aug.ckpt`) | Weights | MIT (Zenodo 23303289; coleygroup/MIST) | ☐ working assumption J 2026-11-12 | MassSpecGym-trained variant only (MassSpecGym host-cleared by name, 742991). Provenance of the synthetic augmentation spectra unverified. exp_104 fine-tunes it on our train-role spectra. |
| FRIGID October molecular decoder only | Code/weights | Apache-2.0, [release](https://zenodo.org/records/23543494), [training code](https://github.com/coleygroup/FRIGID/tree/5adba44b643e444b5b28e54645ce8dde11df2437) | Reviewed 2026-12-04 for Exp_169/171/173 | [Paper B.2](https://arxiv.org/html/2604.16648v2#A2.SS2) documents pretraining on molecule-only [SAFE-GPT corpus](https://huggingface.co/datasets/datamol-io/safe-gpt), CC BY 4.0 in Datamol's DATA_LICENSE, with no NIST spectral-training stage reported. Host's by-name clearance in 744556 requires public recipe/data. Excludes the original release, old MIST encoder and ICEBERG. |
| MIST encoder `mist_msg_noaug.ckpt` | Weights | MIT, [Zenodo 23303289](https://zenodo.org/records/23303289) | Reviewed 2026-12-04 | [Public recipe](https://github.com/coleygroup/MIST), measured MassSpecGym only. No synthetic augmentation. Used by both public generators. |
| MS-GPT MassSpecGym 50M from-scratch decoder and tokenizer | Weights | [Public author release and training code](https://github.com/VIKI623/MS-GPT/tree/ec032f87dcaa54c6380176c2f959e11335440ae5) | Pending exact October 50M artifact license confirmation, 2026-12-04 | [Paper B.2](https://arxiv.org/html/2607.23607v2#A2.SS2) and public MassSpecGym 50M corpus document molecule-only pretraining. The July Apache-2.0 statement came before this released variant. Require confirmation and use only the matching 50M files. |
| NPAtlas structure download | DB | Recorded as CC BY 4.0, UNVERIFIED | ☐ | exp_111 count-only diagnostic (no training, nothing redistributed). Confirm licence and URL on npatlas.org before running. |
| Qwen/Qwen3-0.6B (official pretrained snapshot) | Weights | Apache-2.0 (model card + LICENSE, verified 2026-11-11 and live in exp_093) | ✔ J 2026-11-16 (working assumption) | Used by exp_094 (ranking) and exp_105 (generator). Redistribution of derivatives and weights permitted. Pretraining corpus undisclosed; the Qwen3 Technical Report (arXiv:2505.09388) names no NIST, mass-spectrometry or spectral-library data. J accepted it as a NIST-free general-purpose base under the v9 working-assumption posture, with the undisclosed-corpus and reproducibility (§5.5) risk retained. Not a host ruling; host question draft in docs/CLASS3_GENERATOR_RUNBOOK.md. Staged run `ckpts/exp_093/v1/20261117-0402`. |
| LOTUS frozen metadata (`260413_frozen_metadata.csv.gz`, Zenodo record 19360665) | DB | CC BY 4.0, confirmed in the [Zenodo record rights](https://zenodo.org/records/19360665#rights) | ✔ 2026-11-26 | exp_145–147 taxonomy prior only: structure → organism family/genus. Redistributed as a derived key → family/genus table in the private Dataset `casmi26-taxonomy-v1` with attribution (Rutz et al. 2022, eLife 11:e70780). No spectra, nothing on a gradient path, no NIST content. LOTUS is one of COCONUT's sources and COCONUT is host-cleared by name (743234); LOTUS itself is not named in a host ruling. `REGISTERED_ASSETS['lotus']` added 2026-11-24. |
| `nakhun/casmi26-extlib2` (GNPS2, MassBank, MSnLib reference spectra) | Spectral library | Public Kaggle Dataset; per-source licences not yet read | ☐ Used under J's 2026-12-05 approval of anything within the competition rules | Exp_175/176 only, read by the supplied Apex notebook's own Source C overlay, nothing trained on it. Rows whose provenance names NIST are skipped (host rule 750330); Source C is skipped when it has no provenance column. |

## 8. Infrastructure
- Repo: `<github url TBD>` — notebooks thin, logic in `src/`
- Drive root: `/content/drive/MyDrive/casmi26/` — `data/`, `ckpts/`, `logs/`, `candidates/`
- Kaggle API key in Colab secrets; competition data pulled per session or cached in Drive
- Kaggle Datasets published: (none yet)
- Verified runtime + third-party library quirks: `docs/ENV.md` (pins, what Colab's Python
  resolves, required import shims). Read it before importing a third-party API in a notebook.
  First entry 2026-10-07: matchms renamed `ModifiedCosine` to `ModifiedCosineGreedy` in 0.32.0
  and changed its zero-shift branch, which affects how exp_003's output table reads.
  2026-10-08: the Kaggle image also ships the `google.colab` package, so importing it is NOT a
  valid Colab check. Submission notebooks are Kaggle-only (no Colab/Drive).
  2026-10-09: `/kaggle/input` is not a valid Kaggle check either (Colab mounts Kaggle datasets
  there). Platform is decided only by `/var/colab/hostname` / `KAGGLE_KERNEL_RUN_TYPE`; see
  docs/ENV.md "Runtime contract" and rules.md §1.3a.

## 9. Open questions / next actions
1. ~~Run EDA notebook~~ **done (exp_001)** — see executed_experiments/exp_001/results.md.
2. Replicate metric locally; verify on sample_submission. (self-test passes; still need sample_submission.csv to check the full pipeline.)
3. Estimate what fraction of enveda-np-examples structures are recoverable by pure library matching (Layer A ceiling check) — fold idea_021 (modified-cosine gap re-measure) into this.
4. ~~Kaggle offline dry-run with dummy model~~ **done (exp_006 v6, SUPPORTED)**: offline path works; attach `casmi26-wheels` to every submission notebook (the `casmi26-repo` Dataset is retired since 2026-10-10: code travels in cell 00). See executed_experiments/exp_006/results.md.
5. Verify licenses in §7 table.
6. Run exp_002 (Layer A baseline) using exp_001 defaults: top-64–128 curation, positive-mode [M+H]+ first, ±10 ppm candidate window.
7. ~~Before idea_006 (candidate DB), confirm the test mass slice~~ **confirmed (exp_003 cell 08: 206–479 Da)**, but idea_006 / exp_005 is **ON HOLD** — competition-data-first (Decisions 2026-10-07). Revisit the candidate DB + COCONUT licence only if augmentation is needed.
8. **Visible test = copies of `enveda-180` train spectra (exp_009).** Use it only as a smoke test with known answers. Never calibrate, score or estimate anything on it; the hidden test can only be judged via the LB.
9. **First LB score: 0.127 (sub-1011-1, exp_002 Layer A only).** Implies only ~14–16% of hidden molecules are in the train library, so ~85% are C2/C3. Layer A tuning can add at most a few hundredths; the leaderboard gap (top 0.484) is in Layers B/C. Reprioritise toward candidate retrieval (idea_006 / exp_005, currently on hold).
9. **Four notebooks are built and waiting on a run (2026-10-10).** Order matters: exp_012 (CPU, minutes) gates exp_013 (A100), and exp_010's winning config decides whether exp_011's matchms Dataset is on the submission path at all. Suggested order: exp_012 → exp_010 → exp_011 (only if exp_010 picks a matchms scorer) → exp_013.
10. **No merges.** Claude sessions push branches and open or update PRs only; J merges. Recorded 2026-10-10 at J's instruction.
11. **Competitor notebook review (2026-10-11):** see docs/competitor_review_2026-10-11.md. Found and fixed a metric bug (idea_040: stereo must be stripped before tautomer canonicalization) — **rebuild exp_004's canonical-key cache before reusing it.** The 10-11 exp_004 re-run did not do this: cell 04 resumed the existing parquet and recomputed 0 structures. Needs exp_004 v3 (stamped cell 00, cache invalidated on metric change). New ideas idea_041–049. Two open questions for J: (a) ~~exempt competition data in §5?~~ **J, 2026-10-11: yes, rules.md §5 now says so** (see Decisions). (b) unpark COCONUT (now verified CC0) for the C2 candidate pool?
12. **exp_004 v3 (2026-10-11):** `notebooks/exp_004_cv-harness_v3.ipynb` rebuilds the canonical-key cache with the stereo fix. Stamped cell 00, and the cache now carries a key-function fingerprint (`canonical_keys.meta.json`) so it rebuilds itself whenever the metric's canonicalization or RDKit changes. **Ran 2026-10-12 (21.3 min, tier=Best): SUPPORTED.** All 275,810 keys rebuilt on the fixed metric (fingerprint `2979db353f27`), cell 07 5/5 PASS, and every number identical to the 10-07 pre-fix run — the stereo strip is a no-op on train `normalized_smiles`, so **exp_002/008/012 need no re-scoring**. **Next:** re-upload `canonical_keys.parquet` + `canonical_keys.meta.json` to the `casmi26-exp004-keys` Kaggle Dataset, then run exp_014.

- **Review fixes to exp_014/exp_015 (2026-10-12, PR pending):** both notebooks died on cell 00 (the generated line read `len(Object.keys(fs))`, JavaScript) and carried a hand-edited stamp; both re-stamped with `python -m casmi.stamp`. `analog.mass_array` fell back to the raw `precursor_mz` where `molecular_formula` is missing, one adduct shift (~1 Da) off the neutral mass it is compared against, so those structures fell outside their own ±10 ppm window; it now takes the adduct shifts, and `neutral_mass` returns NaN for an unknown adduct instead of assuming a zero shift. exp_014 tier set to Best to match configs/exp_014.yaml; exp_015 reports on 300 molecules per class (`report_queries_per_class`) rather than 80, since the ±0.020 bar sits inside the noise of 80. Both notebooks now pass the precheck; 87 tests pass.
- **REVIEWED 2026-10-13 — exp_014 and exp_010 both ran and are both SUPPORTED.** What changed in the plan:
  1. **exp_011 is OFF the critical path.** exp_010's winner is `entropy`, which is
     `casmi.layer_a.entropy_similarity` and needs no matchms, so the offline matchms wheels Dataset is
     not required for the next submission. Do not spend an A100 hour or a Dataset slot on it.
  2. **Next submission = `notebooks/exp_002_layerA_submission_v4.ipynb`, carrying exp_010's winning config**, one change only (idea_049):
     `{similarity: entropy, top_n: 128, floor: 0.0, sqrt_transform: False, fusion: max, same_adduct: True, ppm_window: 20}`.
     **BUILT 2026-10-13 (PR pending), not yet run.** `layer_a.LibraryIndex` was hard-wired to the
     binned cosine, so this needed a shared-code change, not a CONFIG edit: the index now takes
     `similarity` ('cosine' | 'entropy'), curation and a fragment tolerance, with the cosine path
     unchanged by default and its own curated-peak LRU for the entropy path. exp_002's CONFIG moved
     to the winner; `fusion: max` and `same_adduct: True` were already what sub-1011-1 ran, so only
     the scorer and the window changed. **Correction to an earlier note: exp_002 does NOT need the
     re-uploaded key Dataset.** Its cell 04 finds `canonical_keys.parquet` by glob and never checks
     the fingerprint sidecar, and exp_004 v3 proved the keys are numerically identical, so the
     attached version is already correct. The re-upload matters only for the notebooks that assert
     on `canonical_keys.meta.json` (exp_014/exp_015 do).
  1b. **Layer B now has a leading channel: the learned ranker (exp_015), not analog propagation
     (exp_014).** On the same train-only pool and the same metric, C2 0.7387 vs 0.5444 with matched
     blind baselines (0.2590 vs 0.2426) — +0.1943 for learning over propagation. Provisional, because
     the two ran on different molecule samples (296 vs 495) and neither has met a realistic candidate
     pool. **The measurement that actually decides it** is idea_051: re-score both on one shared query
     set and one shared pool, at the current size AND at a synthetically densified pool, since the
     degradation slope is what predicts the LB and it needs no external data (so it is not blocked by
     J's COCONUT hold). Before any pool-scaling claim, idea_050 must land: exp_015's decoy sampler
     resamples with replacement when a ±10 ppm window holds fewer than 63 structures, so it trained at
     ~3 distinct negatives, not 63 — the run says nothing about dense-pool robustness either way.
  2b. **Runtime risk on that submission, unmeasured.** In exp_010 entropy cost ~5.7x cosine greedy
     per pair (149 s vs 26 s over the same 240 molecules) and ppm 20 roughly doubles the candidate
     window, against a sub-1011-1 run of 13.3 min on 1,213 spectra. The arithmetic lands around
     2-3 h projected on the full ~1,500, inside the 9 h limit but with less margin than before, and
     nobody has measured it on Kaggle. exp_002 cell 06 now carries an **early budget probe**: it
     times the first 50 spectra, projects to the full hidden test, and raises with the cheapest
     levers (cand_cap, ppm back to 10, top_n 64, similarity='cosine') rather than letting the run
     be killed at the 9 h wall with no `submission.csv` written. The cell-10 extrapolation only
     spoke after the loop, which is no use when the loop is what overruns.
  3. **exp_015 is next on the A100** (two-view fingerprint ranker; selection fold 0, report fold 1 on
     300 molecules per class). exp_014 freed that GPU.
  4. **exp_014 predicts no LB number and must not be used to.** Its C2 0.5444 rides on a 246k train-only
     candidate pool with ~4 candidates per ±10 ppm window. The LB-relevant measurement is the same
     propagation against an external pool, which is idea_006 / COCONUT and still on J's hold.
  5. **New shared defect: the exp_004 key cache loses 33,631 train spectra (~1.3%).** exp_004 cell 03 does
     `drop_duplicates('inchikey14')` before canonicalizing, so only one `normalized_smiles` per raw key
     gets a canonical key and every other SMILES for that key drops out of the lookup. Visible in both
     exp_010 (`33,631 rows had no cached canonical key, dropped`) and exp_014 (274,186 of 275,810 keys).
     Not leakage, but free library thrown away — key the cache on `normalized_smiles` in the next
     exp_004 revision.
  5b. **Versioning debt, caught by J 2026-10-13 (rules §1.8).** A change beyond a typo bumps the
     notebook's `_vN`, and two notebooks were edited in place instead: exp_002 (the exp_010 config,
     a behaviour change) and exp_010 (the matchms pin, logged as a "v3.1" changelog entry, which is
     not a thing the rule allows). Both are now `_v4` with proper entries. **Still outstanding:**
     exp_014 and exp_015 were edited on 2026-10-12 (the `mass_array` adduct-shift fix, exp_014's
     tier, exp_015's report sample size) without a bump; exp_014 has since run under the
     unversioned name, so its executed copy is correct and renaming it now would falsify the
     record. exp_015 should become `_v2` the next time it is touched — not now, since a run of it
     may be in flight and renaming the file mid-run would leave the executed copy naming a file
     that no longer exists. Fixing `exp_010`'s cell 08 also removed a pre-existing bug: it wrote
     `_v2__` into the results header, which is why the 10-12 v3 run's own results.md says v2.
  6. **matchms pinning defect fixed (exp_010 v4).** The v3 constraints file pinned every already-imported
     package, so matchms 0.33.1 (which wants a newer matplotlib than Colab's startup import) silently
     backtracked to 0.21.1 and nothing caught it. `_PINS` now pins `matchms==0.33.1`, matplotlib and its
     stack float, and cell 02 asserts the imported version. Any other notebook that installs matchms on
     Colab should carry the same assert.
- **REVIEWED 2026-10-13 — exp_016 ran (A100, 45.0 min) and SUPPORTED the ranker. Layer B's channel is decided.**
  One shared fold-1 query set (292 C2, recall 0.9555 at ±10 ppm) and one shared slate per (mode, K); no method
  got fallback filler. C2 MRR@25, ranker / analog / blind — mass: K4 0.9278/0.8856/0.7440, K64
  0.6984/0.5761/0.2738, K1024 **0.3780/0.2813/0.2476**; formula: K4 0.9346/0.8921/0.7489, K64
  **0.7635/0.6365/0.2836**. The ranker wins at every rung in both modes (+0.0967 mass K1024, +0.1271 formula
  K64, tie band ±0.010) and its matched-range slope is gentler (−0.0574 vs −0.0774 per doubling mass, −0.0428
  vs −0.0639 formula). What changed in the plan:
  1. **Build Layer B on the ranker.** Stop weighing exp_014 as the primary channel.
  2. **But the slope says ranking alone cannot carry a dense pool (idea_057).** The ranker loses ~0.069 C2 per
     doubling in mass mode; a PubChem ±10 ppm window is 1–2 orders of magnitude past K=1024, which puts C2
     near 0.1 whatever the ranker is. Every halving of the slate is worth ~0.07 C2 — the same order as the
     ranker's entire advantage over analog. **Candidate-set reduction (formula inference from the spectrum,
     retrieval filters, adduct/RDBE constraints) is now the highest-leverage Layer B direction.**
  3. **Analog propagation becomes a routing input, not a dead end (idea_056):** it overtakes the ranker on C1
     from mass K=16 up (0.4346 vs 0.2229 at K=1024), because an in-library structure hands it a near-identical
     reference spectrum (median best analog similarity 0.946). C1 n=44, so this is a hypothesis for fusion.
  4. **CORRECTION, and it propagated through this file:** the ±10 ppm train-pool window holds **~43 structures
     for a C2 query (median)**, not the ~4 repeatedly cited. The "~4" was 1/0.2590 read off exp_015's blind
     baseline — a mean reciprocal rank, not a candidate count. So **idea_050 was overstated**: exp_015's
     63-draw decoy slate held ~35 distinct negatives, not ~3. The sampling-with-replacement defect is real,
     the severity was not.
  5. **The train pool cannot support a dense-isomer experiment:** max 423 isomers per formula, median 1, none
     with ≥1024. Formula-mode slates plateau at ~44, which is why formula's usable K is 64. Real density can
     only come from an external DB — **idea_006 is the only way to get the absolute level**, and this run does
     not substitute for it.
  6. Internal-validity notes for reading the table: `blind` plateaus at ~0.25 by construction (its top-25 is
     the 25 nearest-mass candidates, which stop changing once the slate contains them), and mass mode turned
     out *harder* than formula mode at every matched rung — the opposite of the bracketing the notebook header
     claimed, because formula fill runs out while mass fill keeps packing a narrow mass neighbourhood.
  7. Cost facts for future planning: 1.63 s/query of shared evidence (my estimate was ~10 s), 45 min total
     against a 1.5–3 h estimate, and exp_014's `screen.npz` was reused rather than rebuilt.
- **exp_002 v5 (uncapped) ran and was submitted 2026-10-13 — `sub-1013-2`, public LB **0.149**, the same score.**
  `tier='Better'` (`cand_cap=None`) reproduced the capped v4 run exactly: C1-proxy 0.9306 to four decimals,
  400/400 full slates, 20.5 min against 20.8 — and then the leaderboard returned the identical 0.149. So no
  ±20 ppm same-adduct window in the test set holds more than 3,000 library spectra, **`cand_cap` is a dead
  knob at ppm 20 on this library**, and the 0.149 carries no cap artefact. Two spin-offs: the public LB is
  deterministic for identical predictions, which **retires idea_049's noise-floor submission** (that floor
  is zero, so no slot need be spent on it); and the v5 cell-04 prefix glob found `canonical_keys (1).parquet`
  by itself, so unlike v4 this run needed no hand edit.
  **Next submission = `notebooks/exp_002_layerA_submission_v6.ipynb`: `ppm_window` 20 → 30 and nothing else
  (idea_054).** It is the only Layer A lever left with real upside, because reordering is near its ceiling
  (the proxy is 0.9306) while recall is not — the 10 → 20 step moved the LB +17.3% relative on a +3.7%
  proxy move. Three window points say whether the window is still binding, and that same answer decides
  Layer B's ±10 ppm candidate windows (idea_053), which is worth far more than the Layer A tenth it buys.
  After it, **idea_055**: `train_ppm_quality` still drops 119,514 library spectra whose own annotated error
  exceeds 20 ppm, so a wider match window is partly self-limiting until that is loosened — a separate
  change, a separate submission (idea_049: one change per submission).
  **Dropped at J's instruction (2026-10-13): the submission-fingerprint idea.** No hashing anywhere.
- **exp_002 v7 ran and scored 0.149 for the third time (2026-10-14, `sub-1014-1`). LAYER A IS CLOSED,
  and the number is a ceiling rather than a coincidence.**
  `train_ppm_quality=None` at `ppm_window=20` restored the 119,514 filtered library spectra and the
  leaderboard did not move. idea_055 is REJECTED and closed. The decisive fact is the arithmetic, not the
  probe: the C1 proxy is **0.9306**, the implied hidden in-library share is 0.149 / 0.9306 = **16.01%**,
  and **even a perfect Layer A (C1 = 1.000) at that share scores 0.1601**. All remaining Layer A upside is
  ~**+0.011** against a public LB top of 0.484. The three identical scores are that ceiling being reached
  three different ways — cap removed, window widened, library filter lifted. **No further Layer A
  submissions.** Config settled: `similarity='entropy'`, `curate_top_n=128`, `ppm_window=20`, and leave
  `train_ppm_quality` at 20, the verified value.
  **Review caveat:** the notebook J uploaded is byte-identical in source to the repo's v7 but carries no
  outputs and no execution counts, so no executed copy was archived (rules §3.3 unmet) and this run's own
  cell-level numbers are unverified. The verdict rests on the LB score and on arithmetic that needs neither.
- **The project's binding constraint is now the external candidate database, and it is parked (idea_058).**
  ~84% of the leaderboard is molecules whose structure is not in `train.parquet` at all. By the competition's
  own class definition (§1), a Class-2 molecule is one whose structure is in PubChem/COCONUT **with no public
  spectra** — so a train-only candidate pool cannot contain it. exp_015 and exp_016 settled which Layer B
  channel to use (the learned ranker, C2 0.7387, beating analog propagation at every rung) and those numbers
  stand as measured: they rank a pool that holds the answer by construction of the C2 *proxy*. But on the
  hidden test **the ranker has nothing to rank** — its candidates come from 246,763 train-only structures.
  The ranker is necessary and currently inert. Licensing is not the blocker (COCONUT CC0, verified
  2026-10-11; PubChem public domain); the blocker is the competition-data-first decision of 2026-10-07,
  reaffirmed 2026-10-11, both taken **before** Layer A's ceiling was known. **This is J's call and it gates
  every remaining point.** If unparked: exp_005 pool → idea_057 (shrink the slate before ranking) → re-run
  the exp_015 ranker against it.

- **exp_002 v6 ran TWICE and was submitted twice (2026-10-13) — `sub-1013-3` and `sub-1013-4`, both
  public LB 0.149. The Layer A ppm window is settled at 20; idea_054 is CLOSED.**
  At `ppm_window=30` the C1 proxy came back unchanged to four decimals (0.9306) and the leaderboard
  returned 0.149, the same as ppm 20. The widening was real, not a config that failed to apply: cell 06
  took 1065 s and 1201 s against 780 s at ppm 20, so more candidates were scored and none of them
  converted into a better answer. Against the +0.022 the ppm 10 → 20 step bought, **the window curve has
  flattened — do not probe 40.** Layer A reordering was already near its ceiling; now its retrieval is
  too, at this library.
  **A slot was wasted and it was my notebook's fault.** J ran the file at `tier='Better'` and at
  `tier='Best'` and submitted both. `tier` only ever set `cand_cap`, and both of those tiers set it to
  `None`, so the two runs were byte-identical configurations and produced the same submission — and the LB
  is deterministic for identical predictions (established by sub-1013-2), so the two identical scores say
  nothing whatsoever about ppm 30. **v7 collapses the tiers to `Good` (capped, exploratory) and `Full`
  (uncapped, the submission tier) and asserts it in cell 01**, so a tier that changes nothing cannot
  absorb a slot again. The lesson generalises: a runtime-plan tier that does not change a knob is a trap,
  not documentation.
  **Next submission = `notebooks/exp_002_layerA_submission_v7.ipynb`: `train_ppm_quality` 20 → None at
  `ppm_window=20`, and nothing else (idea_055).** cell 04 names the constraint — `lib 2,420,094 (dropped
  119,514 by |ppm|>20)` — so 4.7% of the library, the rows whose own precursor annotation is sloppiest,
  never reach the matcher. That is a data-quality filter rather than the match tolerance, and it removes
  exactly the population a wide window was meant to catch: a wider window cannot retrieve a spectrum that
  was never loaded. Three outcomes, all informative — the LB rises and Layer A recall was capped at load
  time all along; it does not move and Layer A is finished, so every remaining slot belongs to Layer B;
  or it falls, which means those annotations are wrong often enough to pollute a ±20 ppm window and the
  filter is load-bearing rather than merely cautious.
  Also confirmed, correcting an earlier note of mine: the keys Dataset needed no action for these runs.
  It holds only `canonical_keys (1).parquet`, the v6 prefix glob found it, and 275,810 of 276,005
  structures came from that cache with 1,693 canonicalized on the fly. The Drive-side rename to the exact
  name still matters for the Colab notebooks (exp_014/015/016 open the literal path), not for Kaggle.

- **exp_016 v1 CRASHED on its first run (2026-10-13), fixed as `exp_016_pool-density-ladder_v2.ipynb`.**
  Cell 07 raised `ValueError: mode='formula' needs formula_ids` on the first `formula` pass. My bug, in
  the notebook rather than the module: `slate_for` passed `formula_ids=None` whenever the query's
  formula was missing from the pool's isomer index, and `ladder.densify` rejects `None` as a forgotten
  argument. But a formula the pool knows no isomers for is a real property of the pool — every C3
  query is absent from the pool entirely, and a train row can carry a missing or differently spelled
  formula — so v2 passes an empty array for those queries and `formula` mode gives them a window-only
  slate, whose real size is recorded and whose rung the cell-08 usable-K gate drops from the decision.
  `src/casmi/ladder.py` is deliberately untouched: its `None` guard still catches a real caller error
  (there is now a test pinning that an EXPLICIT empty array is legal), and not changing the stamp means
  cell 06's shared evidence on Drive still resumes, so the re-run skips the expensive modified-cosine
  pass. Reminder from this: the mass pass runs first, so a `formula`-only defect survives any smoke test
  that stops after one mode.
- **SCORED 2026-10-13 — sub-1013-1: public LB 0.149 (exp_002 v4, Layer A with exp_010's winner), up from 0.127.**
  Reviewed SUPPORTED. C1-proxy CV 0.9306 (150 np-examples molecules), 20.8 min on Kaggle CPU of a 9 h budget,
  400/400 rows with all 25 slots, internet off. **The interesting part is the mismatch:** the LB rose +17.3%
  relative while the C1 proxy rose only +3.7% (0.8976 → 0.9306). Reordering cannot do that, so most of the lift
  is **retrieval** — the ppm 10 → 20 widening pulling in hidden molecules whose precursor error exceeds 10 ppm,
  which exp_010's dev set could not see (its retrieval@25 was 0.9792 for all 14 configs). Two consequences:
  **idea_052** (one submission with entropy at ppm 10 separates the scorer from the window — the two moved
  together, so neither is attributed) and **idea_053** (`exp_014`, `exp_015` and `exp_016` all hard-code
  `candidate_ppm=10`; if the hidden test needs 20 ppm, every Layer B channel is discarding true answers before
  any ranker sees them, and ranking cannot recover a candidate that was never retrieved). Implied hidden
  in-library share **16.0%**, consistent with the earlier 14–16%, so ~84% of the leaderboard remains Layer B/C.
  Also: entropy cost 0.61 s/spectrum against v3's cosine 0.66 s — the exp_010 "entropy is ~5.7x per pair" worry
  does not materialise here, and the cell-06 budget probe never fired. One process miss on my side: **no
  predicted LB was written before submitting** (rules §7), which is the one number that calibrates the proxy.
  `notebooks/exp_002_layerA_submission_v5.ipynb` is the follow-up (tier `Better`, so the 3,000-candidate cap
  comes off; cell 04 now finds the key cache by prefix, since the Dataset holds a duplicate
  `canonical_keys (1).parquet` that forced J to hand-edit the cell mid-run; cell 11's stale `_v3` name fixed).
- **BUILT 2026-10-13 (PR pending, not yet run) — `notebooks/exp_016_pool-density-ladder.ipynb` executes idea_051.**
  The head-to-head exp_014 (analog propagation, C2 0.5444) vs exp_015 (learned ranker, 0.7387) was run on
  different molecule samples and different blind baselines, so it is indicative, not controlled. exp_016
  scores both — plus a spectrum-blind mass baseline — on ONE fold-1 query set and ONE candidate slate per
  (mode, K), grown from the natural ±10 ppm window (~4 structures) to 1,024 in two modes: `mass` (nearest
  neutral mass, optimistic, decoys stay mass-separable) and `formula` (true isomers only, pessimistic).
  **The measured quantity is the slope, not the score** — no number from it is an LB prediction, since every
  candidate still comes from the train-only pool and C3 recall is 0 by construction.
  Pre-registered: ranker wins both modes at the largest usable K by more than ±0.010 ⇒ SUPPORTED (build the
  ranker); analog wins both ⇒ REJECTED; both inside the band ⇒ TIE, resolved to the ranker on inference cost;
  modes disagreeing ⇒ INCONCLUSIVE. Fairness: identical slate per rung, **no fallback filler for anyone**
  (exp_014 and exp_015 both padded to 25 in their own runs), identical tie-breaks, and the report fold is
  disjoint from exp_015's fold-0 checkpoint selection. Slates are never padded or sampled with replacement —
  that defect is exactly idea_050 — so rungs the pool cannot fill are reported at their real size and
  excluded from the decision. Costs one pass of exact modified cosine (~2.5 s/spectrum) and one pass of
  ranker forwards, reused by all 10 rungs, so it is ~2–4h on an L4/A100 **High-RAM** (two fingerprint
  representations of 246k structures). New shared code: `src/casmi/ladder.py` (+9 tests). Requires
  `ckpts/exp_015/{single,merged}_best.ckpt` on Drive and reuses `ckpts/exp_014/screen.npz` read-only.
- **NEW (2026-10-11):** Run exp_014 first after confirming the exp_004 v3 canonical cache; then run exp_015. Both must report C1/C2/C3/all and candidate recall. C3 is unreachable under the train-only pool by construction; log the limitation. Use executed results before adding experiments.csv entries.
- **NEW (2026-10-25): verify the 16/45/39 class shares.** They are the input to every headroom number
  in this file and they come from a competitor forum post, never from the host. A public board at 0.70
  is arithmetically incompatible with them under retrieval alone (the retrieval-only cap is 0.61), so
  either de-novo is carrying ~0.23 of a leading score or the shares are wrong. Until this is settled,
  quote the implied test reach as a **range** (0.26 at m3 = 0.10 to 0.47 at m3 = 0), never a point.
- **NEW (2026-10-25): run order for exp_046/047/048.** exp_047 first — CPU, minutes, and its oracle arm
  prices the whole formula lever before anything is trained. Then exp_046 on an A100 against the 0.4156
  ranking-given-reach bar. exp_048 **only after exp_046 reports**, since its decision is a property of
  the scorer under test; running it against today's ranker answers a question we are trying to replace.

## 10. Reading list
MassSpecGym (NeurIPS'24) · DreaMS (Nat Biotech'25) · MIST + MIST-CF (Goldman'23) · DiffMS (Bohde'25) · FlowMS'26 · MARLIN'26 · MS-BART'25 · MSAnchor (AAAI'26) · FRIGID'26 · ICEBERG/SCARF (forward simulation rerank) · spectral entropy (Li, Nat Methods'21) · survey: "De Novo Structure Prediction from Tandem MS" (2026) · Spec2Vec / MS2DeepScore

## 11. Latest research session — 2026-10-13 (America/New_York)
- Reviewed GitHub main at `11648183513694d2bec703a654f149202c1b5cb1`, including recent PRs 50–54, binding rules, ledgers, research notes and exp_015/016 sources. This research update is based on that same current main; earlier ledger entries remain historical evidence, subject to the interpretation corrections below.
- Confirmed recorded public LB **0.149** after entropy/20-ppm baseline; later cap/window/filter probes did not improve it. v7's executed outputs remain missing. Own exp_015 ranker recorded C2-proxy **0.7387**, and controlled exp_016 supports ranking over analog propagation (mass K1024: **0.3780 vs 0.2813**).
- Interpretation corrections: LB/C1-proxy division does not identify hidden class proportions or prove a 0.1601 ceiling. exp_016's answer-inserted synthetic slates and true-formula diagnostic are not a deployable coverage estimate; its density slope must not be extrapolated into an external-pool score. The previously quoted ~4 candidates was corrected remotely to median ~43.
- User intent reaffirmed: train our own weights; competitor notebooks only supply ideas. Latest remote database hold remains in force. No external data, weights, candidate tables or code adopted/downloaded.
- Recommendation: calibrated precise-peak multi-spectrum encoder → competition-only error-aware fingerprint-to-structure decoder → multi-hypothesis formula conditioning → own forward-spectrum reranker. First run oracle-versus-predicted-input diagnostics on a newly reserved report fold. Training-only masked pretraining and distinct hard negatives are conditional improvements.
- Added unexecuted ideas **059–065**, continuing the reviewed GitHub numbering. IDs were reconciled against current main before publication. No experiment ID reserved; no notebook changes included.
- Full evidence, primary research, license checks, proposed gates and estimated compute: [TRAINING_RESEARCH_2026-10-13.md](docs/TRAINING_RESEARCH_2026-10-13.md). **0.5 is a stretch target; no verified path to it is claimed.** No training, tests or submissions launched; documentation-only session.

### §7 supplement — external code sources inspected, not adopted (2026-10-13)
| Asset | Type | Source license read | Status / provenance |
|-------|------|---------------------|---------------------|
| MIST | Code | [MIT](https://raw.githubusercontent.com/samgoldman97/mist/main_v2/LICENSE.md) | Source license permits commercial use and redistribution with notices; no code/weights imported; dependency and asset-version audit required before use |
| MIST-CF | Code | [MIT](https://raw.githubusercontent.com/samgoldman97/mist-cf/main/LICENSE) | Source license checked only; published enumeration uses SIRIUS, which is not approved; pretrained data/weights not adopted |
| ms-pred | Code | [MIT](https://raw.githubusercontent.com/coleygroup/ms-pred/main/LICENSE) | Source license checked only; no checkpoints imported; NIST-trained variants excluded; proposed training uses competition folds only |
| DiffMS | Code | [MIT](https://raw.githubusercontent.com/coleygroup/DiffMS/master/LICENSE) | Source license checked only; external pretraining corpora/checkpoints not approved or downloaded |
| MolForge | Code/work | [CC BY-SA 4.0](https://github.com/knu-lcbc/MolForge/blob/main/LICENSE.md) | Not an NC license; share-alike compatibility/dependencies need review before code adoption; independent decoder proposed |
| FRIGID / CoRe-Gen | Method references | FRIGID README states Apache-2.0; CoRe-Gen artifact license unverified | Research only; no implementation approval, weights or data adopted |

Competition data remains eligible for our own training under the remote rules §5 exception. No new external training asset is marked eligible by this research review.


## 12. Own-weights experiment notebooks — 2026-10-14 (authored, not run)
- **exp_017** implements a molecule-level multi-spectrum fingerprint encoder, calibrated bit head, rank-only controls, precise-peak/metadata ablations, distinct mass-window negatives, and a fold-2 report with fold-4 calibration. It uses exp_004 v3 keys/folds; train folds are 0/1/3.
- **exp_018** implements bounded competition-only formula enumeration/scoring and retains up to five hypotheses. It reports enumeration retention and formula recall separately; it is not a structure metric by itself.
- **exp_019** implements a random-init fingerprint/formula-conditioned SMILES decoder, training-fold OOF bit-error corruption, separate oracle diagnostics and a deployable predicted-input arm, then compares against frozen Layer A. Run exp_017 → exp_018 → exp_019.
- Review fixes: fold conflicts are checked before deduplication; molecule precursor mass is aggregated over available adduct observations; fragment neutral losses account for precursor charge; formula priors are normalized before combining with length-normalized decoder scores; formula feature caches include source identity.
- All three remain **built, not executed**. No CV metrics, leaderboard result, or 0.500 forecast are claimed. Do not add experiments.csv rows until an executed notebook is reviewed. External candidate databases remain on hold; no competitor/NIST data, weights, or artifacts were used.
- PyTorch source code is licensed BSD-3-Clause ([license](https://github.com/pytorch/pytorch/blob/main/LICENSE), checked 2026-10-14); all experiment weights are newly initialized and trained on competition data. Full GPU tests remain pending the Colab runtime.

## 13. Parallel avenues and external-database license correction — 2026-10-14, validation revision 2026-10-15
- **Supersedes the broad claims in the earlier idea_058 and §6/§9 notes.** The full COCONUT and PubChem downloads are **not pre-approved**. [COCONUT's README](https://github.com/Steinbeck-Lab/coconut/blob/main/README.md) says licenses vary by source, and its [maintainer advises filtering restricted-source records](https://github.com/Steinbeck-Lab/coconut/issues/767). [PubChem's downloads guidance](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) notes contributor-specific reuse limits. Before using any slice, identify source/provenance for each record, verify commercial use and redistribution, exclude restricted records, and record the exact eligible slice in §7. exp_005 remains on J's hold. No external database or weights were adopted here.
- Built four independent, **unexecuted** notebooks: exp_020 mass-constrained analog graph edits (idea_067); exp_021 pool-excluded fingerprint supervision (idea_066); exp_022 bounded fragment explanation on fixed proxy slates (idea_045); exp_023 same-molecule spectral contrastive warmup (idea_068). Each uses competition data and exp_004 v3 folds/keys. Training arms start from our own random weights and use no public-notebook assets. The CPU notebooks can run alongside the GPU notebooks when Drive, RAM, and quota permit; exp_021 and exp_023 are independent of exp_017–019 and of each other.
- **Validation revisions (2026-10-15):** exp_021–023 are now `_v2`. They sample held-out report molecules randomly within novelty class using a recorded seed (the prior slice took the first sorted keys), support run-time choice of report/calibration folds with training folds derived from the remaining three folds, and isolate caches/results by fold pair, seed, and tier. Better reports up to 300/class; Best uses all available training-role keys/pairs for exp_021/023. Rotate report folds across separate runs before making broad claims; a single run still evaluates only one held-out fold. exp_022's candidate slate remains the same train-derived answer-present proxy for its two score arms, so it does not measure hidden-test candidate recall or absolute leaderboard performance.
- The notebooks print measured runtime estimates, save durable progress/checkpoints, report C1/C2/C3/all where structure ranking applies, and archive executed copies/results. They have not run; no metric or leaderboard improvement is claimed. Keep `experiments.csv` unchanged until reviewing executed copies. The next action is to run CPU exp_020/022 and GPU exp_021/023, beginning with their Better tier and scaling according to measured runtime and gates.
- The notebooks print measured runtime estimates, save durable progress/checkpoints, report C1/C2/C3/all where structure ranking applies, and archive executed copies/results. They have not run; no metric or leaderboard improvement is claimed. Keep `experiments.csv` unchanged until reviewing executed copies. The next action is to run CPU exp_020/022 and GPU exp_021/023, beginning with their Good or Better tier as stated in each header, and inspect measured gates before scaling.

## Latest local session — exp_017–019 repairs, 2026-10-14
- Reviewed completed Better/A100 runs: exp_017 provisional, exp_018 rejected (5/300 formula retention), exp_019 rejected (zero deployable candidates; no fusion gain). Detailed evidence: [review](docs/REVIEW_EXP017_019_2026-10-14.md). Original notebooks in Downloads and prior Drive artifacts remain unchanged.
- Built versioned v2 notebooks and reusable fixes for report-fold calibration, metadata ablation, independent candidate masses, complete bounded formula enumeration, realistic soft decoder inputs, validation-based checkpoints and formula-constrained beam search.
- Separate `ckpts/exp_NNN/v2` artifacts and shared code/data/split identity guards prevent stale v1 reuse. Execute exp_017 v2 → exp_018 v2 → exp_019 v2; start Better/A100. Decoder end-to-end evaluation is gated on calibration formula coverage and oracle generation.
- Validation: 33 focused tests passed; metric self-test passed; three static prechecks clean. Broader suite 135 passed / 5 environment or test-isolation failures, detailed in review. No competition rerun or new performance claim. Fold 2 is a previously inspected regression set.
- CPU-only PyTorch 2.14.1 installed solely into ignored local `.test_deps` for tests (existing PyTorch code eligibility; no pretrained weights). Notebook training remains Colab, RDKit 2026.03.3. No external datasets/models adopted.
- Original runtimes were 27.2 / 9.2 / 21.3 minutes on A100 80GB, much shorter than old header estimates. Revised work changes search and generation; new estimates remain provisional until benchmarks/reruns.
- Local changes only; no GitHub push, PR, merge, Kaggle upload or submission.

## PR publication — 2026-10-14
- At J's request, pushed `codex/repair-exp017-019` and opened [PR #58](https://github.com/jcrawf3494/casmi26/pull/58) against main. The PR contains the exp_017–019 v2 repairs and reviewed v1 results.
- Validation is unchanged: 33 focused passes, metric self-test and notebook prechecks passed; broader local-suite limitations are disclosed in the PR. Competition reruns remain pending. No merge or auto-merge was performed.

## PR publication — 2026-10-16
- At J's request, pushed `codex/repair-experiment-design` and opened [PR #60](https://github.com/jcrawf3494/casmi26/pull/60) against main for exp_017 v3, exp_020 v2 and exp_021 v3. Validation and remaining competition reruns are documented above and in the PR. No merge or auto-merge was performed.
