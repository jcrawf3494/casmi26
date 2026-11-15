# Selective first guesses: exp115

Author: J · 2026-11-14. Built, unexecuted on real evidence.

The full baseline scores0.481; preserving the entire core43 order scored0.376. This experiment asks whether a rule can keep useful earlier leaders while retaining the full final ranking elsewhere. Those two aggregate scores do not prove complementary errors or an achievable gain.

1. Merge this PR and wait for the automatic casmi26-code publication. No guessed integer code version: the Colab loader fetches the current release and checks for leader_gate.REVISION1.
2. Put the **completed exp088 v4** `baseline_audit_evidence (1).zip` at `MyDrive/casmi26/workflow/exp088_baseline_audit_evidence.zip`. This is the512-molecule archive, not the old128-molecule081 ZIP. CONFIG may instead name the exact existing ZIP or folder. No full unpack is needed.
3. Open `notebooks/exp_115_selective-leader-gate.ipynb` in Colab **CPU**, Run All. Approximate5–30min for512 molecules; unmeasured. GPU adds no benefit. No baseline rerun or training is required.
4. Read `metrics.json` and download the executed notebook. `selected_rule.json` is saved before report effects are evaluated. The source archive is previously inspected development evidence with unknown imported exposure, so even a passing rule stays `deployable=false`.

The comparisons keep the final tail order fixed: full final leader; always promote the earlier core43 leader; calibration-selected evidence rule. If an earlier leader is absent from the final25, promotion adds it and drops the last candidate; `early_in_final` records that coverage change. Original full core43 MRR is context. A truth-selected per-molecule oracle is a diagnostic ceiling for the leader-only operation and never participates in selection.

The feature function receives predictions/scores only. It computes source-top1 votes, public/v80 standardized score differences, paired simulator preferences and the fraction of spectra where both models favor the earlier leader. Spectral rules require finite scores for both candidates from both models on every recorded spectrum. Missing candidate evidence disables that rule. The cached library_max flag is molecule-level context; a library rule additionally requires main-top1 and both neural models favoring the earlier leader.

Choose from a fixed small family on128 calibration molecules, requiring at least5 interventions, positive MRR gain and no correct calibration leaders lost. Ties keep the full baseline. Evaluate the saved choice once on128 report molecules, with a paired scaffold bootstrap (2000draws), correct leaders gained/lost, changed counts, and MRR@25 C1/C2/C3/all including zero-count/null groups.256 train-role molecules are never used to choose a rule. Calibration/report scaffolds must be disjoint. Existing short lists are recorded and scored as captured; this diagnostic creates no submission.csv.

The report development gate requires delta>=0.005, lower95% bound>0 and zero correct leaders lost. The threshold is a declared pilot criterion, not a leaderboard forecast. A failure means keep the full baseline. A pass means obtain a **fresh** labeled cohort excluded by metric identity/scaffold from new fitting, candidates/reference controls as applicable, with paired core43/final scores under frozen assets and the selected rule fixed before evaluation. Imported exposure remains unknown unless separately audited. Only a supported fresh comparison should motivate an offline submission notebook. Do not select a new threshold after reading report outcomes.

Key files: `calibration_rules.parquet`, `leader_decisions.parquet`, `disagreement_outcomes.parquet`, `per_molecule.parquet`, `selected_predictions.csv`, `input_record.json`, `selected_rule.json`, `code_version.json`, `metrics.json`, `results.md`. No new asset eligibility assumption, model or competition submission is introduced.
