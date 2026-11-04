# exp_059 — Evidence ranker v1: REJECTED at +0.02, but the deeper slate finds more answers

**Author:** J · **Run:** 2026-11-04, Colab T4 (cuda), 35.4 min against a 60–100 min estimate, tier Better ·
**Code:** casmi26-code v3, commit 40125d9bc460 · **Run folder:** `ckpts/exp_059/v1/20261104-0311`
**Eligibility:** competition data; registered COCONUT (CC0 / CC BY 4.0); own weights; LightGBM MIT; no NIST.

**Hypothesis:** LightGBM LambdaRank over ranker top 100 ∪ Layer A top 50 beats the champion's gate by ≥ +0.02 weighted MRR@25 on exp_057's report half.

**Reproduction passed exactly:** gate 0.1952 / 0.8871 / 0.1185 (cell 10).

| report half (cell 12) | model | gate | ranker alone | Layer A alone |
|---|---|---|---|---|
| in-library | 0.8880 | 0.8871 | 0.4050 | 0.8864 |
| not-in-library | 0.1264 | 0.1185 | **0.1305** | 0 |
| weighted 0.16 / 0.45 | **0.1990** | 0.1952 | 0.1235 | 0.1418 |

| NP arm, 48 fold-4 `enveda-np-examples` molecules | model | gate | ranker alone |
|---|---|---|---|
| in-library | 0.8750 | 0.8611 | 0.2549 |
| not-in-library | 0.4146 | 0.3900 | **0.4745** |
| weighted | 0.3266 | 0.3133 | 0.2543 |

Model vs gate: report **+0.0037 [0.0004, 0.0073]** (not-in-library +0.0080 [0.0008, 0.015]). NP +0.0133 [−0.0012, 0.0274], NP not-in-library +0.0246 [−0.0066, 0.0532]. Rank 1 changed on 28.8% (report) and 15.6% (NP).

**Reach (cell 09), champion → slate:** report not-in-library 0.220 → 0.241; **NP not-in-library 0.708 → 0.833**.

**Verdict: REJECTED** under the pre-registered rule. The gain is real (CI above 0) but 5x under the bar, and the NP arm's CI crosses 0. exp_060 (Kaggle) is not built from this model.

**Why, from the outputs:**
- **The ranker alone beats both the model and the gate on not-in-library rows** (0.1305 report; 0.4745 NP). The model still trusts Layer A's wrong library hits.
- **The training mix is the likely cause.** Only groups that contain their answer train a LambdaRank model. That is 95% of in-library groups and 21% of not-in-library groups (cell 09), so roughly 770 in-library vs 600 not-in-library groups trained it, against a 0.16 : 0.45 target.
- **Early stopping read ndcg@1, not @25.** LightGBM sorts `eval_at`, so the run stopped at 40 trees (cell 11).

**Next:** exp_059 v2 weights groups to the class shares and stops on ndcg@25 only. exp_060 (DreaMS) adds DreaMS features to these slates on the v2 settings.
