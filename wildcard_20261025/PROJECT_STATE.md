# Wildcard Molecular Sudoku — local project state

2026-10-25 · Design target 0.7 MRR@25 in a week · All performance unmeasured.

One wildcard idea, local idea_107, with two platform phases:

- exp_046_wildcard-molecular-sudoku.ipynb: Colab A100 High-RAM training, calibration,
  held-out evaluation and own Dataset packaging.
- exp_047_wildcard-offline-inference.ipynb: frozen Kaggle inference, GPU recommended,
  Internet OFF, dry run by default.

Built independently from the next-72-hour route, using the own source package published in
PR #114 and now present on main at e44af66315d7b406727b3d004ed2eab9b554214b.
No wildcard file has been committed, pushed, uploaded, submitted or run on competition data.
The user requested the wildcard here in chat; the earlier publication authorization covered PR #114.

The bet combines continuous peak/CE/adduct encoding, candidate-conditioned molecular graph
scoring, bounded virtual chemistry from database relatives, and sparse input-only joint inference.
The notebook explicitly critiques family assumptions, exact-isomer discrimination, grammar reach,
score exploitation, proxy novelty and runtime. Candidate-recall ceilings and score scenarios are
not hidden-test forecasts. Generated structures can occupy lead slots.

Validation was limited to import/name/order checks, syntax/stamps and one tiny fresh-model
forward/backward plus graph/graft interface check. No additional test suite or full-data result.

## Asset register supplement

| Asset | Source / status | Eligibility |
|---|---|---|
| Competition train and exp_004 key/fold artifacts | Existing project inputs | Competition training-data exemption / captured host rulings |
| Existing path-B structure pool, packed fingerprints and metadata | Own exp_027 artifacts; no pretrained ranker weights loaded | Competition structures + registered COCONUT |
| COCONUT canonical pool | Existing exp_005 v2 artifact | CC0 / CC BY 4.0, host-cleared 743234 |
| Proposed wildcard weights and pool vectors | Not trained; own random-init architecture and published-in-notebook recipe | Derived only from eligible competition training pairs; NP identities excluded from supervision |
| Virtual grammar / message solver | Own new implementation | No third-party code, weights, candidate lists or external service |

No additional external asset was adopted. The source is carried inside each notebook's generated
cell 00; supporting sources are in src/casmi/wildcard_*.py for review. See README.md for inputs.
