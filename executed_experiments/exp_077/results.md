# exp_077 — supported four-model rank fusion

Author: J · Reviewed 2026-11-10.

Sources: exp_077_evidence_selection.ipynb and supplied selection.json. Hypothesis: calibration-selected fusion improves separate report ranking. Colab CPU, codev16/8380b91043ee, RDKit2026.03.3. Notebook finishes BLEND_SUPPORTED and logging with no errors; execution counts/timing absent. Corrected source workflow/exp076_metric_reconciled_v1; no legacy/public/forward evidence.

Winner among23 declared grid entries: equal0.25 reciprocal-rank-fusion weights for compact42, compact1337, Qwen42, Qwen1337. Calibration MRR0.8128902047788813; best two-Qwen equal blend calibration0.7961705616298569. This supports retaining compact in the selected ensemble; no held-out ablation isolates its marginal contribution.

Report n1000: MRR0.8117708785207927, top1 .722, top3 .893, recall25 .963. All=explicit in-pool C2 proxy; C1/C3 n0/null. Against calibration-selected best single qwen1337 (report .7933079949859745): delta+.018462883534818182, paired2000-draw95% CI[+.005835794917553094,+.031047223540862146];126 improved,100 worsened,774 unchanged. Net23 more correct leaders, four fewer answers in top25. Failure counts722 first,241 ranks2–25,23 window misses,14 below25. Best report single qwen42 scored.7984672353646188; no paired CI against it is supplied.

Verdict SUPPORTED per fixed gate(delta>=.005, lower CI>0). These are known-pool development results, not a competition score or gain over0.481. The selected weights are frozen; no further report-driven tuning. Registered competition/COCONUT inputs and credits retained; no new assets. Corrected prediction identity validation completed in075; production score producers still require that handling.

Selection run: /content/drive/MyDrive/casmi26/ckpts/exp_077/v1/20261110-1702. All source_models point at corrected evidence. Next078 on Colab A100 High-RAM, selection_run=ckpts/exp_077/v1/20261110-1702. Refit all four using saved calibration-selected durations: compact42 23000,compact1337 30000,Qwen42 37000,Qwen1337 38000 steps. Refit includes former report identities, so its outputs cannot supply a new clean validation score. Before079, propagate metric identity consistency to fresh inference and verify runtime. No production refit or new submission performed in this review.
