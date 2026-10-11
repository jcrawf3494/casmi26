# scored_notebooks.md — Kaggle Submission Scoreboard
> One row per Kaggle submission, created AT SUBMIT TIME (LB columns blank until the score
> returns). The Label column is your human name for the run — what you'd call it out loud.
> Predicted LB is written BEFORE submitting (rules.md §7); the gap between predicted and
> actual is how we learn whether local CV can be trusted. Private LB stays empty until the
> competition-end reveal. 5 submissions/day — every row here should have earned its slot.

| Sub tag | Date | Label | exp_id | Executed notebook | Kaggle datasets (pinned) | CV C1/C2/C3/all | Predicted LB | Public LB | Private LB | Final pick? | Notes |
|---------|------|-------|--------|-------------------|--------------------------|-----------------|--------------|-----------|------------|-------------|-------|
| sub-0000-0 | — | (template row) | exp_000 | exp_000_slug__YYYYMMDD-HHMM.ipynb | casmi26-weights-v1; casmi26-candidates-v1 | –/–/–/– | 0.00 | | | | |
| sub-1011-1 | 10-11 | Layer A library match (binned cosine) | exp_002 | exp_002_layerA_submission_v3__20261011-0358.ipynb | casmi26-wheels; casmi26-exp004-keys (versions not recorded) | 0.898/0/0/– | 0.25 (0.10–0.40) | 0.127 | | | idea_002 probe: implies ~14–16% of hidden molecules are in-library |

## Calibration log (update after each score returns)
Track the CV↔LB relationship so final picks can be made on CV with confidence:
- sub-1011-1 (exp_002, library match only): predicted 0.25, got 0.127. The C1-proxy CV (0.898) is not the problem; the hidden test is only ~14–16% in-library, so ~85% of the score must come from C2/C3.
- (more after ~5 scored submissions) — note the average gap and direction
  (e.g., "LB runs ~0.03 below CV-all, stable" or "gap grows when C1 share is high").

## Final-two selection (decide in week 10, by CV robustness — NOT public LB)
- Candidate A: …
- Candidate B: …
- Rationale: …
