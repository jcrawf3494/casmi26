# Existing ideas implemented in this local bundle

| Existing idea | Experiment | Status | Reason / next decision |
|---|---|---|---|
| idea_063 / idea_093: actual difficult candidate slates | exp_049 | executed, 2026-10-27; no large gain | Hard C2 .250746 vs random .247795 and frozen .262340; hard-random CI [-.010950,.016831] misses +.02 target. Median 35 negatives means at least half the slates share all negative identities; revisit subset contrast with measured overlap and corrected fusion, rather than more identical training. See results.md. |
| idea_062 / idea_095: forward spectrum evidence | exp_050 | built, unexecuted | Independent candidate-derived fragment evidence could improve isomer ranking and later guide generation. Train only on competition pairs, admit zero contribution. |
| idea_094 / idea_097: fragment assembly and metric alignment | exp_051 | built, unexecuted | Existing local-edit proposal recall is low. Price training-fragment support, operational reach and early ranking separately. Low bank support requires a broader grammar. |

No new remote idea IDs were reserved. These are local implementations, not scored results.
