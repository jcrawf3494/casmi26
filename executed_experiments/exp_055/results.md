# exp_055 — MassSpecGym adds 78 structures against a bar of 5,000

**Author:** J · **Run:** 2026-11-03, Colab CPU, 15.8 min, tier Better ·
**Code:** 556a2c66404c · **Run folder:** `ckpts/exp_055/v1/20261103-2019`

**Printed verdict: REJECTED.** 78 added structures against a pre-registered bar of 5,000. The
pre-registered expectation held, and it held hard.

## The census

| quantity | value |
|---|---|
| rows as shipped (v1.5) | 231,104 |
| structures in the library (canonical key) | 28,895 |
| structures in `train.parquet` | 274,186 |
| **shared** | **28,817** |
| **added** | **78** |
| added share of the library | **0.27%** |

**99.73% of MassSpecGym's structures are already in `train.parquet`.** That is the whole result.
It is also exactly what was written down before the run: all four of its sources — MoNA,
MassBank, GNPS and the authors' MSnLib — are already ingest libraries in `train.parquet`
(`mona`, `massbank`, `gnps`, `pluskal_ms2`), so the overlap was structural, not incidental.

The supply on the 78 is thin on its own terms: **310 spectra, median 2 per structure, 34
singletons.** Even if the bar had been set at 78 this would not fund a scorer retrain.

## The leak guard did real work

`rows_removed 54,434 · structures_removed 5,830 · blocked_keys_supplied 55,029 · rows_kept 176,670`

5,830 of the library's own structures are identities we report on — the `enveda-np-examples`
report library plus the frozen held-out fold 4 — and they were dropped before anything was
written. Had they been kept, every honest CV number downstream would have been measuring
memorisation. This is the count the cell exists to print: a silent zero and a silent 5,830 look
identical in a parquet.

## The gate and the two schema fixes, confirmed over all 231,104 rows

- **Provenance: `PASS-BY-DOCUMENTATION`**, column `None`, four sources
  `['GNPS', 'MSnLib', 'MassBank', 'MoNA']`, none prohibited. The data still cannot certify itself
  — v1.5 carries no source column and `identifier` is a sequential `MassSpecGymID` — so the
  certification rests on arXiv:2410.23326 read 2026-11-03, archived in `provenance.json`.
- **Polarity read off the adduct: 231,104 resolved, 0 unresolved, all `positive`.** So the v1
  probe's observation did hold across v1.5, but this run *measured* it rather than assuming it.
  Had any adduct carried no charge sign it would have arrived as None and been reported, not
  defaulted — which matters because `layer_a` matches modes by exact string equality.
- **Peak parsing: 0 rows dropped, 0 unparseable SMILES, no column entirely empty.** The
  comma-separated `mzs`/`intensities` strings parsed on every row.

Cell 06 took 878s of the 15.8 min, nearly all of it canonical-keying 231,104 SMILES through the
metric.

## What this closes, and the one thing it does not

**Closed: MassSpecGym as a source of added training structures.** idea_120 is answered with a
count, not an argument, and it should not be revisited on structure-count grounds. The asset is
not disqualified — it is eligible, logged and now harmonised — it is simply redundant with data
we already hold.

**Not tested: extra spectra on structures we already have.** 176,670 trainable rows survived the
leak guard, and all of them are additional views of structures `train.parquet` already contains.
The bar was pre-registered on added *structures*, so REJECTED is the right answer to the question
asked; whether more spectra per known structure trains a better scorer is a separate question this
run does not touch. Flagged, not pursued.

## Scope

Counts only. REJECTED means the training hours are not worth spending on added structures; no
MRR claim either way, because only a training run measures a scorer. Added structures are counted
on the metric's canonical key, so two tautomers of one skeleton count once, as the leaderboard
counts them. Eligibility: competition data, registered COCONUT (CC0 / CC BY 4.0), MassSpecGym
host-cleared by name (742991) with its composition certified from the paper, own weights, no NIST.
