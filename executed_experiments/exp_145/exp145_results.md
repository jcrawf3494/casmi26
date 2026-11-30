# exp_145 v2 results

Author J. Executed download exp_145_taxonomy_prior_v2.ipynb. Run 2026-11-26 at ckpts/exp_145/v2/20261126-0633 on Drive. Best, seed 42, Colab CPU with eight workers for keying, code v39 at b33ec9d, RDKit 2026.03.3. Cells 00-04 completed in order in 34.5 minutes (estimate 12-25).

Organism taxonomy could distinguish the true molecule from same-formula decoys and improve the 0.481 order. Cell 03 parsed 151,885 LOTUS structures. Standard and metric keys agreed for 88.36%; 17,682 rows had a different metric key. Same-formula LOTUS-only family+genus AUC was 0.818 [0.783, 0.852] versus v1 0.819, with truth ranked first on 28.3% of molecules versus 10.1% at random.

**Verdict INFORMATIVE.** Selected Enveda settings (lambda 0.005) tied the frozen order at C2-proxy and overall MRR@25 0.7571 on 128 exposed, non-Enveda report molecules (delta 0.0000 and zero leaders changed). C1 and C3 were unmeasured. Consensus was weakly positive at +0.0013 [0, 0.0039] with zero leaders changed. The intended Enveda lambda 0.02 is a separate board setting without a measured lift in this run.

Competition training data, registered COCONUT (host clearance verified 2026-10-17), and the LOTUS metadata snapshot (CC BY 4.0 verified 2026-11-26). The taxonomy table contains no spectra or trained weights. [Zenodo record and licence](https://zenodo.org/records/19360665#rights)

The validated revision-2 package is in the Drive run's package directory, with workflow/class3/taxonomy.json written for exp_146. Kaggle accepted the version upload request for casmi26-taxonomy-v1; the run did not record a completed integer version. Exp_146 can read from Drive now. Pin the processed Kaggle version for exp_147 v2. Consensus taxonomy requires the recorded host ruling before deployment.
