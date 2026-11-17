# exp_093 v1 — pretrained Qwen asset preparation

Author: J. Reviewed 2026-11-17.

**Hypothesis:** pinned official pretrained weights and offline wheels make the real pretrained experiment reproducible without submission downloads.

**Runs** (Colab CPU, casmi code v29 / `72c3dff`, Python 3.13.18, RDKit 2026.03.3):
1. `ckpts/exp_093/v1/20261117-0328`: defaults (`nist_gradient_verified=False`, empty evidence). Result `MODEL_PROVENANCE_PENDING`; card and licence fetched, no weights.
2. `ckpts/exp_093/v1/20261117-0402`: J cleared the gate on 2026-11-16 with four documented `provenance_evidence` entries (official card + Apache-2.0 LICENSE; Qwen3 Technical Report arXiv:2505.09388 names no NIST or spectral data; the host gradient-path test; J's greenlight with the residual undisclosed-corpus risk retained). Result `PRETRAINED_ASSETS_STAGED`: official Qwen/Qwen3-0.6B snapshot plus 60 offline wheels for Python 3.13.

The first staged attempts stopped on two wheel-checker bugs in shared code. setuptools vendors 12 extra `.dist-info/METADATA` files, and a `manylinux2010` NVIDIA wheel was rejected for a `manylinux2014` target that pip accepts. The successful run used a one-run session patch cell, which is why its execution counts run 1, 2, 3, 7, 8, 9. Both bugs are fixed in `src/casmi/sprint_assets.py` / `sprint_baseline.py` in the same PR as this review, so later runs (including 096's packaging) need no patch.

**Verdict: SUPPORTED.** Assets are staged offline, and 094 can now run.

**Eligibility:** Qwen3-0.6B, Apache-2.0 (redistribution of derivatives and weights allowed). Cleared by J on 2026-11-16 under the v9 working-assumption posture; not a host ruling. See PROJECT_STATE §7.

**Next:** exp_094, small tier first (seeds [42], 500 steps).
