# exp_149 v1 results

Author J. Run 2026-11-26 at ckpts/exp_149/v1/20261126-0633 on Drive. Executed download exp_149_glycoside_cover.ipynb. Best, seed 42, Colab CPU with eight workers, 0.9 min versus 3-8 min estimated. Code dataset v39 at b33ec9d and RDKit 2026.03.3. Competition training data and the registered COCONUT union pool (CC BY 4.0 / CC0, host clearance verified 2026-10-17). No model weights.

The correct aglycone and sugar blocks could reduce attachment-site ambiguity. Cell 03 found 38/250 glycosides and recovered all 38 keys with true blocks, median three unique keys across sites. Database-backed covers qualified for 36/250; the true loss was visible for 24 of those. The common-loss flag fired on 24/38 identified glycosides and 59/212 other structures. The true aglycone formula shared a median of 105 pool structures. Paired MRR and hidden-set gain remain unmeasured.

**Verdict COVER_NARROW.** Keep the standalone arm parked. The 27.8% false-positive rate exceeds the 10% follow-up threshold. Revisit when a blinded sugar-loss and aglycone-selection rule meets that threshold. Drive artifacts include exp149_glycosides.parquet and exp149_metrics.json.
