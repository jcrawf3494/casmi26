# exp_106 v1 — exp_019 data-path audit

Author: J. Reviewed 2026-11-18.

**Hypothesis (idea_171):** a model-free audit of exp_019's data path finds whether its targets, tokenization or formula mask could have taught a decoder the wrong answers.

**Run:** `ckpts/exp_106/v1/20261118-0510`, Colab CPU, casmi code v30 / `6cd1304`, RDKit 2026.03.3. Cells 1–5 in order, no errors, 8.2 min (plan 10–40). Best tier, 20,000 distinct label SMILES. The notebook prints only `AUDITED`; numbers are from `metrics.json`, which J printed afterwards.

**Numbers (share of 20,000 labels):** RDKit parse failures 0; stereo in targets 0.0; randomized augmentation dropping stereo 0.0; unsupported characters 0.0; over max_len 0.045%; true-SMILES prefix rejected by the formula mask 0.0 (canonical 0.0); formula mismatch vs RDKit 0.0; formula parse failures 0.435%; targets not metric-canonical 6.2%; raw `inchikey14` differs from the metric key 1.6%; metric keys with several label strings 19.

**Verdict: data path CLEAN (no defect that could have taught wrong answers).** Tokenizer, stereo handling and the formula mask are sound, so exp_019's empty generation came from the model or decoding, not the data. The 1.6% raw-vs-metric key gap matches exp_004's 4,370 / 275,810 and is already handled by the canonical-key cache. Decision: a future decoder can reuse this data path, training on metric-canonical targets (6.2% of strings differ).

**Eligibility:** competition data only.

**Next:** none; the exp_019 audit is closed.
