# CASMI 2026 — competition host rulings, compiled 2026-10-17

Source: Kaggle forum capture supplied by J (43 host comments extracted). Hosts are
**David Healey** (`davidhealeyenveda`) and **Marie Killian** (`mariekillian`), both tagged
Competition Host; **inversion** is Kaggle Staff. Everything below is quoted or closely
paraphrased from them. Competitor claims are marked as such and are not authority.

Thread IDs are Kaggle discussion IDs:
`https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>`

---

## 1. The headline: our own rule is stricter than the competition's

`rules.md` §5 currently requires an external asset's licence to **permit commercial use**
and bars NC clauses. The hosts do not apply that test.

> **Marie Killian (744556):** "Open datasets with noncommercial provisions are permitted.
> Datasets that are proprietary, paywalled, or have restrictive licensing terms that prohibit
> their use or the required redistribution of derived artifacts are not permitted."

> **David Healey (741857):** "The main question with model weights is whether the license for
> the data in question allows redistribution (even noncommercial redistribution) of derivatives
> like model weights. If so, then you should be fine to use it."

> **David Healey (748799):** on CC-BY-NC-SA-4.0 datasets and datasets with "other"/unspecified
> licences — "Those should be fine but feel free to ask about specific instances. For external
> data we're mostly worried about datasets with very restrictive redistribution licenses, like NIST."

**The operative test is redistribution of derivatives, not commercial use.** A non-commercial
licence that still permits redistributing derived weights passes. Our §5 has been excluding
assets the competition allows.

## 2. The new gate we do not have: reproducibility

This is an addition to our rules, not a relaxation.

> **Marie Killian (744556):** "A winning team must provide the training code actually used to
> produce the weights in the solution, using permitted training data (such as train.parquet).
> The team does not need to retrain the weights itself. ... If the training code needed to
> reproduce those weights is unavailable, the weights would not meet the reproducibility
> requirement for a prize-eligible solution."

> **David Healey (748357):** "any winning solution needs to be able to be reproducible. If
> there's no way to retrain the weights ... on allowed datasets, that would be a problem."

> **Marie Killian:** "Any third-party derivatives (including fine-tuned models) must have the
> original training code and access to the permitted training data to show how they were
> developed. So, no, a third-party derivative whose recipe is unpublished and whose artifact
> carries no training record would not be permitted."

So **every weight in a submitted solution needs published training code plus accessible
permitted training data.** This is why a third-party repackaged checkpoint fails even when its
base is clean.

Scope of enforcement:
- **David (748357):** "I believe the compliance check only applies to the selected submissions,
  but will clarify if otherwise."
- **Marie (744556):** "At this point in the competition, prior submissions that are not fully
  reproducible will not be eligible to win but will not disqualify your future submissions,
  provided those submissions are fully reproducible and eligible."
- **David (745841):** the end-of-competition compliance check "can remove teams from the
  leaderboard entirely, not just disqualify from prizes."

## 3. Named rulings — allowed

| Asset | Ruling | Host | Thread |
|---|---|---|---|
| `train.parquet` | "can be treated effectively as open-source and any model trained on it is fine, redistributed artifacts are fine" | David | 745841 |
| `enveda-np-examples` | "we neglected to assign a specific license to but should also be considered open source" | David | 742193 |
| Datasets NC only by inheriting from `train.parquet` | "fine to use" | David | 745072 |
| **PubChem** | "PubChem structures for retrieval are acceptable for prize-eligible solutions"; "submitting subsets of PubChem is fine" | David | 741857 |
| **COCONUT** | "the large molecule libraries like PubChem and COCONUT that are generally treated as open source" are fine | David | 745072 |
| MassSpecGym + models trained on it | "fair game" when "released with permissive licenses" | David | 742991 |
| **GLACIER / ICEBERG** (official MassSpecGym checkpoints) | "MassSpecGym is allowed, so is GLACIER"; "GLACIER/ICEBERG, DreaMS and ChEBI/LIPID MAPS are all fine" | David | 744338, 745841 |
| **DreaMS `ssl_model.ckpt`** (Zenodo 10997887) | confirmed allowed by name after a competitor set out the no-gradient argument | Marie | 744556 |
| **ChemBERTa** | "Yes, chemberta is open source" | David | 741912 |
| **FRIGID** official checkpoints | "allowed with a reference to the authors' public training code and data" | Marie | 744556 |
| **DiffMS / HMDB-pretrained decoders** | "HMDB is allowed ... so pretraining on HMDB does not cause a problem for eligibility" | Marie | 744556 |
| NPAtlas, HMDB | "acceptable" | Marie | 744556 |
| ChEBI / LIPID MAPS | "all fine" | David | 745841 |
| CFM-ID 4 | "fine"; spectra generated from COCONUT structures with CFM-ID "is fine; compliant with the external data policy" | David | 743774, 741876 |
| GNPS / MassBank / MoNA releases | "can generally be used as distributed" | Marie | 744556 |
| **GNPS-NIST14-MATCHES** | "allowed, because it has been in the GNPS open repository for many years ... Allowed for library matching and training" | David | 745832 |
| LGPL runtime dependency | "fine" | David | 741876 |
| Training on external cloud compute (e.g. Hugging Face) with competition data | "Yes, you can do that" | David | 742011 |

## 4. Named rulings — not allowed

- **NIST.** "any solution using or trained on NIST will be disqualified. It is not freely
  available and its license has restrictions on redistribution of itself or derivatives,
  including model weights." (David, 744470)
- **METLIN and instrument-vendor libraries** (Thermo, Bruker, SciEx). "Also to avoid." (David, 742193)
- **Newly created NIST-derived datasets.** "NIST would consider any newly created such datasets
  to be derivatives and in violation of their license." (David, 745832)
- **Third-party derivatives with no published recipe.** (Marie, 744556 — quoted in §2 above)
- **Annotations obtained by matching against NIST**, in general: "this would be a derivative of
  NIST ... it would give you annotated data that is only available because of access to NIST"
  — with the GNPS-NIST14-MATCHES exception carved out afterwards. (David, 745832)

## 5. The NIST test, stated precisely

> **Marie Killian (744556), Q2:** "As David stated in 748799, 'If the model weights aren't a
> derivative of NIST then they are not in violation of the NIST license so should be fine.'
> The relevant question is whether **NIST-derived data was used to train the weights**."

> **Q3:** "Only checkpoints whose training data excludes NIST-derived spectra are allowed
> (except for the previously approved exception for GNPS-NIST14-MATCHES)."

It is a **gradient-path** test. A redistribution bundle that merely *contains* a NIST-derived
file does not taint a model whose training split excluded it. Our `rules.md` §5.4 is written
the stricter way and should be restated.

## 6. Scoring and data facts worth having

- **Public leaderboard is scored on hidden data, not the dummy file.** David: "the public
  leaderboard score is calculated not on the contents of the test.parquet downloadable dummy
  file (which ... just contains a sample of Enveda-180 spectra and is there to demonstrate the
  size and scope and structure of the test data), but rather on the **public split of the Hidden
  test set** provided to your submission notebook." This confirms exp_009's reading that the
  visible file is a smoke test only.
- **Solutions are stereo-stripped before canonicalization.** (David, 744470-adjacent) Confirms
  the assumption behind exp_004's canonical-key work.
- **Candidate-derived formulas are permitted as model inputs**, provided no ground-truth formula
  or structure is used. (Marie) Relevant to idea_057 and idea_061.
- **No ID overlap.** Kaggle Staff (inversion): "There is no overlap in IDs between train and
  test, or between dummy test and rerun test. It's a relatively low-observation test set, so
  participants should be careful that they don't interpret noise with causation."
- **Possible m/z calibration offset.** A competitor reports positive-mode MS2 m/z values run
  ~0.5 mDa high and that subtracting ~0.5 mDa corrects it; matters for tight fragment-formula
  matching, not for wide precursor windows. David: "Tracking down which test spectra were
  processed with this version." **Unresolved — worth re-checking before any formula work.**

## 6b. Second capture (added 2026-10-17, threads 742274 / 742265 / 743234 / 742193)

**COCONUT, confirmed by name with the hard case on the table (743234).** The asker set out
exactly the sub-collection problem — COCONUT's own licence is CC BY 4.0 / CC0 but "the rights to
the original data remain with the source collections", with FooDB listed as CC BY-NC 4.0 — and
asked whether NC-sourced structures must be excluded.

> **David Healey:** "Yes, COCONUT's own license is sufficient."

So the aggregate licence governs; we do not have to filter COCONUT by source collection.

**Class 3 is absent from BOTH PubChem and COCONUT (742274).** Asked directly whether a Class-3
molecule could sit in COCONUT but not PubChem:

> **David Healey:** "Class 3 is absent from both PubChem and COCONUT."

PROJECT_STATE §1 currently records class 3 as "not in PubChem". The stronger statement matters
architecturally: **no candidate database can ever reach Class 3.** A database is a Class-2
instrument only; Class 3 requires generation. This is the cleanest confirmation we have that the
database and the generator are complements, not alternatives.

**The official metric implementation is published.**

> **David Healey (742274):** "The evaluation code is linked in the Overview section. It is here:
> https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank"

> **Marie Killian (742265):** "The live scorer is identical to the published
> casmi-mean-reciprocal-rank v13. It has not changed."

PROJECT_STATE §3 still carries "Metric code replicated locally with pinned RDKit: [ ] not yet
done". We have `src/casmi/metric.py` with a passing self-test, but it has never been diffed
against the official source. That box can be closed properly once someone pastes v13.

**Metric edge cases (742274).**

> "Empty entries are discarded before ranks are assigned. `A;;B` is read as two guesses, so B is
> at rank 2, not rank 3. A trailing `;` is not a guess and does not affect your score."

A competitor adds, unconfirmed by a host, that in v13 "an unparseable guess only consumes a rank
position". Taken together: empty entries are removed before ranking, non-empty unparseable ones
still consume a slot.

*Possible divergence in our code, found by reading, not yet run:* `metric.reciprocal_rank`
enumerates `predictions[:25]` positionally, so every element consumes a rank including an empty
string. If a prediction list ever contained an empty entry our local score would be pessimistic
relative to the host. `submission.build` routes through `dedupe_candidates`, which drops anything
unparseable, so **a real submission cannot contain one** and no past LB number is affected. It
would only bite a local CV run whose predictions were assembled some other way. RDKit is not
installed in the session where this was checked, so the behaviour of `Chem.MolFromSmiles("")` was
not confirmed.

**Hardware:** "The P100s have been sunsetted." (Marie, 742265) Relevant to submission-notebook
runtime planning.

**Reproducibility, restated (742265).**

> **Marie Killian:** "For pretrained model weights, citing or linking the weights alone is not
> sufficient. The original training code and access to the permitted training data needed to
> reproduce them must also be available."

> **David Healey:** "any open source models trained on train.parquet are fair game. train.parquet
> is compiled from open source libraries and we are essentially just redistributing them with some
> minor touching up and normalization."

## 6c. Full sweep (2026-10-17) — items missed on the first two passes

A deduplicated extraction of every host reply across both uploads yields **35 distinct host
comments**. The first two passes covered most but not all. Additions:

**Rule 2.4.b — our own trained weights are not "redistributing Competition Data" (748363).**
Asked whether (a) a model trained on MassSpecGym and public libraries and (b) a model trained on
`train.parquet` and released with the solution violate the no-redistribution rule:

> **David Healey:** "Yes those are all fine."

This matters for us specifically: shipping our own `train.parquet`-trained weights with an
open-source solution is explicitly clear.

**Packaging a PubChem subset as a Kaggle Dataset is the approved mechanism (741857).** The asker
spelled out that internet is disabled, so offline use *requires* redistributing a subset, and
raised NCBI's depositor-copyright caveat. David: "Yes, submitting subsets of PubChem is fine for
prize-eligible solutions." That is exactly the exp_005 delivery mechanism, pre-cleared.

**Why `train.parquet`'s NC label is not a problem (745841).** "The noncommercial provision on the
kaggle data license was intended to cover the test data." The training data is "already a
compilation of open source libraries."

**Compliance scope — the two hosts are not quite aligned.**
- David (748357): "I believe the compliance check only applies to the selected submissions, but
  will clarify if otherwise."
- Marie (744556): prior non-reproducible submissions "will not be eligible to win but will not
  disqualify your future submissions."
Treat the stricter reading as operative until someone resolves it.

**An unresolved scoring concern that touches us directly.** Fernando Faria (742265) reported that
a submission padded with filler SMILES scored 0.000 (thread 742088), while v13 as published should
let filler after a correct answer cost nothing.

> **Marie Killian:** "The live scorer is identical to the published casmi-mean-reciprocal-rank
> v13. It has not changed. **We are investigating the concerns raised in the thread you
> referenced.**"

**We always fill all 25 slots** (CLAUDE.md, `submission.validate`). If filler can zero a row this
is a live risk to our submission format. Unresolved by the hosts. Worth reading 742088 before the
next submission.

**An open question that could unsettle the GLACIER/ICEBERG clearance.** Chen Ken (744470, posted
~19 hours before the capture, **no host reply**): MassSpecGym's supplement describes using
NIST20/23 to *filter* public-library spectra, with NIST spectra not themselves disclosed or used
downstream. Does NIST-assisted filtering make weights trained on the retained public data
ineligible? Marie has already cleared the official MassSpecGym checkpoints, but this question is
narrower than anything she answered and is still open.

**Host disclaimer:** "guidance for solution eligibility not legal advice" (David, 741876).

### Competitor-reported technical findings (claims, not host statements)

**Positive-mode m/z is ~0.5 mDa high (743395).** The Enveda-180 processing code builds positive
calibrants with `SODIUM_MAYBE_MZ = 22.989769`, the neutral Na mass, where Na⁺ is 22.989221 — so
every positive cluster reference is 0.55 mDa too heavy. Negative mode uses HCOO⁻ = 44.998203,
which correctly includes the electron. The poster reports fragment masses read **0.49 mDa higher
in [M+H]⁺ than in [M−H]⁻ spectra**, roughly constant across m/z, and that subtracting ~0.5 mDa
from positive-mode MS2 m/z corrects it. Irrelevant above ~0.01 Da tolerance; material for tight
fragment-formula matching. **Test is 79% [M+H]⁺.** David is "tracking down which test spectra were
processed with this version" — still unanswered.

**The train/test peak-richness gap is mostly noise floor (741404).** A public EDA notebook reports
median 230 raw peaks in test against 27 in train, but **82% of test peaks sit below 1% relative
intensity**, and at a 1% floor the two land at **18 and 14**. If right, the apparent domain shift
is largely an artifact of where the noise floor was cut — relevant to our curation settings
(exp_010 settled on `curate_top_n=128`).

The same notebook reports a plain library search scoring **MRR@25 = 0.907** on natural products
that have reference spectra, consistent with our own C1 proxy of 0.9306, and concludes "the entire
score differential is in Classes 2 and 3." It counts **11 source libraries**; our docs say 12.

**VERIFIED AT SOURCE 2026-10-17 (this session, not a competitor claim).** Read directly from
`enveda/enveda-180` `data_processing/ms_prepper/calibration.py` at commit `2fb7a30`:
`SODIUM_MAYBE_MZ = 22.989769`, `SOME_POLYMER_UNIT_MZ = 67.987424`, `FORMATE_ION_MZ = 44.998203`.
The positive-mode line is
`[SOME_POLYMER_UNIT_MZ * num + SODIUM_MAYBE_MZ, 1, f"FormateCluster{num}", ""] for num in range(1, 18)`
— despite the "FormateCluster" label it uses the sodium constant, while the negative-mode line
uses `FORMATE_ION_MZ`. Na⁺ is 22.989221, so the positive calibrants are **0.548 mDa heavy**.
The competitor's report is correct at source-code level. What remains unknown is only whether the
hidden test spectra were processed with this version — the question David never answered.

**ms-pred checkpoint licence — RESOLVED 2026-10-17 (this session).** Read from the
`coleygroup/ms-pred` README: the repository is MIT, but the MassSpecGym-trained ICEBERG 2.1 and
GLACIER checkpoints are **Dropbox links with no stated licence or usage terms**, and the README
does not say the MIT label covers the weights. NIST-trained weights are gated behind proof of a
NIST licence and are not public. So our §7 register note was right and the competitor's claim
that "the README labels them open-source" overstates it. Eligibility is nonetheless settled,
because Marie cleared those specific checkpoints **by name**. If we ever want belt and braces,
the clean route is retraining with their MIT code on MassSpecGym ourselves.

**A top-5 competitor's view.** MarvinTMB (4th place, 744470): "You do not need NIST or any
additional data for a better score." One competitor's assertion, no evidence attached, but it is
the only datapoint we have from near the top of the board about whether external data is required.

## 7. What this changes for us

1. `rules.md` §5 should be restated around **redistribution of derivatives**, not commercial
   use, and §5.4 around the **gradient path** to the weights.
2. `rules.md` needs a **reproducibility clause**: training code plus accessible permitted data
   for every weight we ship.
3. PROJECT_STATE §7 should move **PubChem** and **COCONUT** off "not approved" — the hosts
   cleared both by name. This does not decide J's strategy hold on exp_005; it removes the
   licensing objection underneath it.
4. `idea_010` (DreaMS `ssl_model.ckpt`) is clear on all three gates: licence CC BY 4.0,
   gradient path NIST-free, training code published (`pre_train.sh` on GeMS-A10).
5. `idea_046` (GLACIER/ICEBERG) is clear on eligibility; confirm the ms-pred MassSpecGym
   checkpoints carry a permissive licence and published training code before use.
6. **ChemBERTa and DiffMS are both explicitly allowed**, which opens the pretrained-chemical-prior
   decoder route discussed in this thread on 2026-10-16.
7. `ideas.md` should drop the line saying COCONUT and PubChem are "not pre-approved."
8. PROJECT_STATE §1 should record **class 3 as absent from both PubChem and COCONUT**, and the
   architecture note should say plainly that a candidate database reaches Class 2 only.
9. PROJECT_STATE §3's "metric code replicated locally" box should be closed by diffing
   `src/casmi/metric.py` against the published v13, not by assertion.
10. Check `metric.reciprocal_rank` against the "empty entries are discarded before ranks are
    assigned" rule (see §6b). No submission is affected; local CV could be.
