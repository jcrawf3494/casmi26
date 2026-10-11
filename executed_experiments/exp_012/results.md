# results.md — exp_012 (positive-pair census recount on the instrument flag, idea_039)

- notebook: `exp_012_pair-census-recount__20261011-0412.ipynb` (source identical to `notebooks/exp_012_pair-census-recount.ipynb`)
- date/time: 2026-10-11 04:12:34 · elapsed: 1.6 min · Colab CPU · tier=`Best` · casmi stamp b83923d1579b
- eligibility: competition train.parquet only.

## Hypothesis
exp_008's 8,909 trainable C1 cross-instrument keys is inflated by the library-based timsTOF flag, but recounted on
`instrument_type == 'timsTOF'` it still clears the pre-registered bar of 5,000.

## Key numbers (as printed)
- cell 04: flags disagree on 90,356 rows, all library-only (qtof 25,941 · orbitrap 15,329 · NA 13,073 · iontrap 8,595 · …); 0 instrument-only
- cell 05 library flag reproduces exp_008 exactly: C1 cross keys 8,909
- cell 06: **instrument flag C1 cross keys 1,812** (bar 5,000) · inflation +7,097 keys (79.7%)
- instrument flag, C1: 321,727 cross pairs · 39,517 CE-matched (±5 eV) · 1,680 keys with a CE-matched pair
- all classes: C1 1,812 · C2 340 · C3 261 cross keys

## Verdict — REJECTED
The honest count is 1,812, about a third of the bar. Four in five of exp_008's "cross-instrument" keys were
same-instrument pairs, with an Orbitrap/QTOF spectrum that happened to sit in a timsTOF library on the "timsTOF"
side. exp_013 does not run as designed. Its cell 03 gate reads this file and asserts against 5,000, so it will stop
before training. The encoder needs a different positive definition before any GPU time is spent.

## Caveats (one line each)
- exp_009's 92,350 vs 90,356 here: exp_009 kept the 33,631 unkeyed rows and matched `contains('tims')`; the instrument counts differ by only 60 rows.
- 1.3% of rows have no instrument_type and count as not-timsTOF, which can only shrink the timsTOF side.
- The bar is pre-registered; lowering it now would be post-hoc.

## Next action
Redesign the encoder's positives before exp_013 (options: timsTOF-only multi-spectrum keys, augmentation per idea_026,
or structure-only contrastive training per idea_009 with no cross-instrument requirement).
