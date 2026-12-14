# [cell 05a] PROBE — is provenance recoverable from this file or the repository at all?
# Read-only, seconds. Insert ABOVE cell 05 and run it. The gate did the right thing by stopping;
# this only establishes whether §5.4 CAN be checked from what we have, before anyone decides
# what to do about it. It writes nothing and changes no config.
import collections

ids = RAW['identifier'].astype(str)
print('sample identifiers:', ids.head(8).tolist())
print('distinct identifier lengths:', sorted(ids.str.len().unique())[:12])
prefixes = ids.str.extract(r'^([A-Za-z][A-Za-z_\-]*)')[0].fillna('(no alpha prefix)')
print('identifier prefixes:', dict(collections.Counter(prefixes).most_common(20)))

# Any other column that might name an origin, however indirectly.
for column in ('instrument_type', 'adduct', 'fold', 'simulation_challenge'):
    if column in RAW.columns:
        counts = RAW[column].astype(str).value_counts()
        print(f'{column}: {len(counts)} distinct ->', dict(counts.head(8)))

# And whether the repository ships provenance in a file we are not reading.
print('\nevery file in the repository:')
for name in AVAILABLE:
    print('   ', name)
print('\n[cell 05a done] paste all of this back; do not change cell 05 or the gate')
