# Decisions and evidence from the November 7–8 review

Author: J

- User goal: reach public MRR@25 >=0.4 quickly, with at least one substantial transformer/Qwen attempt.
- User explicitly authorized reuse of eligible public notebooks and resources on November 8. This
  supersedes the old own-competitor-weights-only restriction for this workflow. It does not waive
  competition rules, asset rights, no-NIST requirements, or the no-agent-merge rule.
- Build all notebook stages, credit upstream authors inside notebooks and repository, and retain
  these conversation notes. No score or completed training is implied by authoring runnable notebooks.
- Our consistently recorded best: exp_061 0.247. PR144 reports exp_053 0.248, but scoreboard conflicts
  remain. Resolve actual submission records before treating either as the authoritative champion.
- Supplied public inference files share executable code. The 0.481 copy reports a scored submission;
  saved runs take the setup shortcut and do not demonstrate full hidden inference or timing.
- Public base integrates multiple retrieval/ranking engines, PubChem priors and forward evidence.
  Fine adjustments from approximately 0.465 to 0.48 do not explain our entire score gap.
- Hard formula filtering hurt: reachable MRR .4295 -> .3997. Prefer soft evidence to candidate deletion.
- Synthetic GLACIER data exists (9,991 usable spectra), but the tested mixing recipe did not improve
  the short-training control. Extra measured spectra had better pilot evidence. Large synthetic scaling deferred.
- Sanpier archive: 2,430,327 accepted spectra / 273,833 identities; compact 3-layer peak transformer;
  candidate embedding + auxiliary Morgan BCE; same-formula/nearby negatives; 16*500 training updates,
  followed by full-data refit. Diagnostic MRR .4844 on answer-inserted 256-way slates is not LB MRR.
- v80 launcher changes epoch limit to 80 (40k updates maximum); actual v80 completion/selection logs
  were not supplied. The original kit trains with float16 cached normalized peak coordinates;
  new code uses float32 coordinates and identical preprocessing during training and deployment.
- Public full-data models may have seen NP panel identities. Unknown exposure is diagnostic; no
  calibration or stacking claims without excluded-identity records.
- Chosen direction: reproduce public baseline, common candidate failure report, serious paired
  Qwen3-versus-compact-transformer run, test existing models as additional evidence, select/refit/package.
- Qwen means randomly initialized Qwen3 architecture here. Pretrained language knowledge is a separate,
  untested proposal requiring its own eligibility and value assessment.
- All large runs happen in notebooks; Colab outputs persist to Drive; Kaggle inference stays offline.
- Expected baseline score is an author-reported reference, never a guaranteed reproduction or our score.


## November11 continuation

J requested all notebooks for the post079 strategic pivot, under repo rules: maintain0.481 baseline, establish harder validation, rescore candidate unions, test earlier evidence and controlled training, compare candidate-aware compact with actual pretrained Qwen, then select/refit/package. The prior explicitly retained public baseline/v9 assumption continues; official pretrained Qwen is a separate provenance review and is not automatically cleared by that exception. See POST079_EXPERIMENT_RUNBOOK.md.
