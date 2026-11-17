# exp_098 v1 — legacy forward/inverse evidence on the new shortlist

Author: J. Reviewed 2026-11-17.

**Hypothesis:** our strongest earlier inverse and forward fragment models may supply complementary evidence on the exact new candidate shortlists.

**Run:** `ckpts/exp_098/v1/20261117-0525`, Colab G4 GPU, casmi code v29 / `72c3dff`, RDKit 2026.03.3, Best tier (identical saved 046/050 weights, 64-candidate shortlist from the 089 union run). Five cells executed in order (1–5), no errors, verdict `LEGACY_EVIDENCE_SCORED`. Spectrum preload 6:24 plus scoring of 512 molecules 11:20, against the header's 1–5 h A100 estimate. The executed notebook stays on Drive.

**Numbers:** none printed by design. The run writes the old models' scores as features with missing-value indicators; its completion pointer feeds exp_090.

**Verdict: not judged here.** Whether the evidence is complementary is decided by exp_090, which now has its default inputs. Old-model exposure stays diagnostic.

**Eligibility:** competition data, registered COCONUT, public-baseline candidates under J's v9 working assumption; J's own exp_046/050 weights. No pretrained or new external weights.

**Next:** run exp_090 on Colab CPU High-RAM with its default CONFIG.
