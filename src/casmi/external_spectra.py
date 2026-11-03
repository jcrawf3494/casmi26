"""exp_055: ingest an external MS/MS library as TRAINING data, not as a candidate pool.

Every external-data result in this project so far is about the *candidate pool*, and they all
point the same way: exp_033 priced an NP-depositor PubChem slice at +0.0022, exp_035 closed the
mass window, and exp_048 v2 measured ranking given reach falling **-0.0493 per doubling** of the
window, so a denser pool projects below today. Pool-side expansion is closed.

Labelled spectra are a different axis and nothing in those results touches it. exp_047 v2 showed
the scorer loses to same-formula isomers rather than to wrong formulas, and dilution costs
*ranking*, so the binding term is the scorer -- and a scorer is trained on (spectrum, structure)
pairs. Adding pairs cannot dilute a window: a training spectrum never becomes a candidate.

This module ingests such a library under three hard conditions, in this order:

1. **Provenance before anything else.** rules.md §5.4 bans NIST and its derivatives, tested on
   the gradient path to the weights, plus METLIN and the vendor libraries. A dataset we train on
   is squarely on that path, so `provenance_check` reads the library's own source labels and the
   run stops unless every one is permitted. No provenance column means UNKNOWN, which also stops:
   data whose origin we cannot read is data we cannot certify.
2. **Our evaluation identities never become training rows.** `drop_blocked` removes every
   canonical key we report on and says how many it removed. A structure that is both in the new
   library and in our report set would otherwise turn every C1/C2 number into a memorisation
   score.
3. **Value measured as what it ADDS.** `overlap_census` counts structures and spectra the
   competition train table does not already hold. Most open libraries overlap `train.parquet`
   heavily -- `gnps`, `massbank`, `mona`, `riken` and `msdial` are already ingest libraries in it
   -- so the honest quantity is additional keys, never the download's row count.

`decide` is pre-registered on that third number and nothing else: the ingest is worth its hours
only if it adds enough structures to train on. It makes no claim about MRR, because an ingest
measures data, and only a training run measures a scorer.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

# rules.md §5.4. Matched case-insensitively as substrings, because source labels are free text
# ('NIST20', 'nist_hybrid', 'Thermo mzCloud') and a near-miss here is an ineligible solution.
PROHIBITED_SOURCES = ('nist', 'metlin', 'thermo', 'bruker', 'sciex', 'mzcloud', 'wiley')

# Grandfathered by the host for library matching AND training (rules.md §5.4, ruling 745832).
# Checked before `PROHIBITED_SOURCES`, so the substring 'nist' inside it does not trip the gate.
GRANDFATHERED = ('gnps-nist14-matches',)

# The columns our train table uses (docs/DATA.md). An ingest writes exactly these, so a training
# loop cannot tell an external row from a competition one by its schema.
TRAIN_COLUMNS = ('ingest_lib', 'normalized_smiles', 'molecular_formula', 'ionization_mode',
                 'instrument_type', 'adduct', 'precursor_mz', 'ms2_mzs',
                 'ms2_normalized_intensities', 'num_peaks', 'collision_energy_ev')


# ---- 1. provenance -----------------------------------------------------------------------------

def classify_source(label):
    """`permitted`, `grandfathered` or `prohibited` for one free-text source label."""
    text = str(label).strip().lower()
    if not text:
        return 'unknown'
    if any(ok in text for ok in GRANDFATHERED):
        return 'grandfathered'
    if any(bad in text for bad in PROHIBITED_SOURCES):
        return 'prohibited'
    return 'permitted'


def find_provenance_column(frame, candidates):
    """The first of `candidates` present in `frame`, or None.

    Returning None is a real answer and the caller must treat it as a stop, not a default.
    """
    for name in candidates:
        if name in frame.columns:
            return name
    return None


def provenance_check(frame, candidates):
    """rules.md §5.4 gate: PASS, FAIL or UNKNOWN, with the per-source counts that decide it.

    PASS only when every row carries a permitted or grandfathered source. FAIL names the
    prohibited labels and how many rows carry them. UNKNOWN means no provenance column was
    found, which stops the run just as FAIL does -- the §5.4 test is on the gradient path to our
    weights, and unreadable provenance cannot be certified.
    """
    column = find_provenance_column(frame, candidates)
    if column is None:
        return dict(verdict='UNKNOWN', column=None, counts={},
                    reason=f'no provenance column among {list(candidates)}; '
                           'rules.md §5.4 cannot be checked, so the ingest stops',
                    searched=list(candidates), columns_present=list(frame.columns))
    labels = frame[column].astype(str)
    kinds = labels.map(classify_source)
    counts = {k: int(v) for k, v in kinds.value_counts().items()}
    bad = sorted(set(labels[kinds == 'prohibited']))
    unknown = int((kinds == 'unknown').sum())
    by_source = {str(k): int(v) for k, v in labels.value_counts().items()}
    if bad:
        verdict, reason = 'FAIL', (f'{counts.get("prohibited", 0)} rows carry prohibited sources '
                                   f'{bad[:5]} (rules.md §5.4)')
    elif unknown:
        verdict, reason = 'UNKNOWN', f'{unknown} rows have an empty source label'
    else:
        verdict, reason = 'PASS', 'every row carries a permitted or grandfathered source'
    return dict(verdict=verdict, column=column, counts=counts, prohibited_labels=bad,
                by_source=by_source, reason=reason)


# Every field a documented certification must carry. The point of the list is that a
# certification is a RECORD, not an assertion: what the sources are, where that was read, when,
# and which host ruling cleared the library. A missing field is a missing record.
CERTIFICATION_FIELDS = ('sources', 'publication', 'read_on', 'ruling', 'statement')


def certify_from_documentation(report, certification):
    """Accept an UNKNOWN provenance verdict on a complete documented composition (rules.md §5.4).

    Some libraries ship no per-spectrum source at all. MassSpecGym is one: its TSV and its
    auxiliary MGF carry the same twelve fields and a sequential `MassSpecGymID`, so
    `provenance_check` can only ever return UNKNOWN on it, however the gate is written. For such a
    library the check PROJECT_STATE §7 actually asked for is the publication's own composition
    statement, and this is that check — not a bypass of the other one.

    Three properties make it a check rather than a switch:

    1. It rescues **UNKNOWN only**. A FAIL means a prohibited source is named in the data itself,
       and no document argues that away.
    2. Every source the document names still goes through `classify_source`, so a documented
       composition listing NIST fails exactly as a source column listing NIST would.
    3. It demands the whole record and refuses on any missing field, so the resulting
       `provenance.json` says what was certified, from where, when, and under which ruling.
    """
    if report['verdict'] == 'PASS':
        return report
    if report['verdict'] != 'UNKNOWN':
        raise ValueError(f"provenance gate {report['verdict']} cannot be certified from "
                         f"documentation: {report['reason']} (rules.md §5.4). A prohibited source "
                         'named in the data is not a documentation question.')
    missing = [field for field in CERTIFICATION_FIELDS if not certification.get(field)]
    if missing:
        raise ValueError(f'documented certification is incomplete, missing {missing}; '
                         f'all of {list(CERTIFICATION_FIELDS)} are required (rules.md §5.4)')
    named = [str(source) for source in certification['sources']]
    kinds = {source: classify_source(source) for source in named}
    bad = sorted(source for source, kind in kinds.items() if kind == 'prohibited')
    if bad:
        raise ValueError(f'the documented composition names prohibited sources {bad} '
                         '(rules.md §5.4 — do not train on this library)')
    unknown = sorted(source for source, kind in kinds.items() if kind == 'unknown')
    if unknown:
        raise ValueError(f'the documented composition names unreadable sources {unknown}; '
                         'name each source explicitly (rules.md §5.4)')
    return dict(report, verdict='PASS-BY-DOCUMENTATION', certified_sources=named,
                certified_kinds=kinds, certification=dict(certification),
                reason=f"no per-spectrum source column exists in this library, so composition is "
                       f"certified from {certification['publication']} (read "
                       f"{certification['read_on']}), host ruling {certification['ruling']}; "
                       f'every named source classified permitted or grandfathered',
                scope='Documentary certification. It attests the publication\'s composition '
                      'statement, not a per-row check of the delivered file, and it is only valid '
                      'while the file genuinely carries no source column.')


def assert_permitted(report, certification=None):
    """Refuse to continue unless provenance is certified, by the data or by documentation.

    With no `certification` this is the strict gate: anything but PASS raises. With one, an
    UNKNOWN verdict may be certified from the publication — see `certify_from_documentation`,
    which still refuses a FAIL, still classifies every named source, and still demands the whole
    record.
    """
    if report['verdict'] == 'PASS':
        return report
    if certification:
        return certify_from_documentation(report, certification)
    raise ValueError(f"provenance gate {report['verdict']}: {report['reason']} "
                     '(rules.md §5.4 — do not train on this library)')


# ---- 2. schema -------------------------------------------------------------------------------

def parse_peak_list(value):
    """A peak list as numbers, from whatever the library ships it as.

    A TSV cannot hold an array, so a library distributed as one ships its peaks as a delimited
    string -- MassSpecGym writes `91.0542,125.0233,...`. Passing that straight on would make
    `list()` yield single characters and read a spectrum as nonsense, so the string form is parsed
    here rather than guessed at by every caller. A token that is not a number is skipped; a row
    left with no peaks is dropped by the caller, which already reports that count.
    """
    if value is None:
        return []
    if isinstance(value, str):
        out = []
        for token in re.split(r'[,;\s]+', value.strip().strip('[]')):
            if not token:
                continue
            try:
                out.append(float(token))
            except ValueError:
                continue
        return out
    if np.isscalar(value):
        return [] if pd.isna(value) else [float(value)]
    return list(value)


def normalise_peaks(mzs, intensities):
    """Peaks sorted by m/z with intensities base-peak normalised to 1.0 (docs/DATA.md contract).

    Returns empty lists when the spectrum has no positive intensity, which the caller drops: a
    spectrum with nothing above zero carries no signal and would train on noise.
    """
    mzs = np.asarray(parse_peak_list(mzs), dtype=float)
    intensities = np.asarray(parse_peak_list(intensities), dtype=float)
    if len(mzs) == 0 or len(mzs) != len(intensities):
        return [], []
    keep = np.isfinite(mzs) & np.isfinite(intensities) & (intensities > 0)
    mzs, intensities = mzs[keep], intensities[keep]
    if not len(mzs) or intensities.max() <= 0:
        return [], []
    order = np.argsort(mzs, kind='stable')
    mzs, intensities = mzs[order], intensities[order] / intensities.max()
    return mzs.tolist(), intensities.tolist()


POLARITY = {'+': 'positive', '-': 'negative'}


def ionization_mode_from_adduct(adduct):
    """`'positive'`/`'negative'` read off the adduct's own charge sign, or None when it has none.

    This READS polarity, it does not infer it. In the `[M+H]+` notation the trailing sign *is* the
    charge sign of the ion, so a library that ships an adduct column but no polarity column has
    not omitted polarity -- it has spelled it in another column. Only the charge token after the
    closing bracket is consulted, so a label that carries no trailing sign (`[M+H]`, or a bare
    `M+H` whose internal `+` is an addition and not a charge) returns None rather than a guess.

    None matters downstream: `layer_a` selects library rows with `mode == query_mode`, exact string
    equality, so a wrong polarity silently removes a row from every match and a *defaulted* one
    silently adds it to the wrong half. A gap we can see beats either.
    """
    text = str(adduct if adduct is not None else '').strip()
    if not text:
        return None
    suffix = text.rsplit(']', 1)[1] if ']' in text else text[-1:]
    signs = {c for c in suffix if c in POLARITY}
    return POLARITY[signs.pop()] if len(signs) == 1 else None


def add_ionization_mode(frame, adduct_column, column='ionization_mode'):
    """`frame` with `column` filled from `adduct_column`, plus a report of what did not resolve.

    Returned as `(frame, report)` so the caller can print and archive the resolution before it
    trains on the result. `report['unresolved']` is the number the caller has to look at: it is
    the count of rows whose polarity is still unknown, not a count of rows that failed.
    """
    # Built as object dtype on purpose: `.map` would coerce a returned None to NaN, and the
    # caller checks for None when it decides whether a polarity is missing.
    derived = pd.Series([ionization_mode_from_adduct(a) for a in frame[adduct_column]],
                        index=frame.index, dtype=object)
    out = frame.copy()
    out[column] = derived
    by_mode = {}
    for value, count in derived.value_counts(dropna=False).items():
        label = 'unresolved' if value is None or pd.isna(value) else str(value)
        by_mode[label] = by_mode.get(label, 0) + int(count)
    unresolved = sorted({str(a) for a, m in zip(frame[adduct_column], derived) if m is None})
    return out, dict(derived_from=adduct_column, column=column,
                     resolved=int(derived.notna().sum()),
                     unresolved=int(derived.isna().sum()),
                     by_mode=by_mode,
                     distinct_unresolved_adducts=len(unresolved),
                     unresolved_adducts=unresolved[:20])


def harmonise(frame, mapping, library_name):
    """`frame` rewritten into `TRAIN_COLUMNS`, peaks normalised, unusable rows dropped.

    `mapping` maps each of our column names to the external frame's name for it; a name absent
    from `mapping` is filled with None rather than guessed at. `ingest_lib` is set to
    `library_name` for every row, so an external spectrum is always identifiable downstream and
    can be weighted or excluded per library (idea_027).
    """
    rows = []
    for _, src in frame.iterrows():
        mzs, ints = normalise_peaks(src[mapping['ms2_mzs']], src[mapping['ms2_normalized_intensities']])
        if not mzs:
            continue
        row = {col: (src[mapping[col]] if col in mapping and mapping[col] in frame.columns else None)
               for col in TRAIN_COLUMNS}
        row['ingest_lib'] = library_name
        row['ms2_mzs'], row['ms2_normalized_intensities'] = mzs, ints
        row['num_peaks'] = len(mzs)
        ce = row.get('collision_energy_ev')
        row['collision_energy_ev'] = ([] if ce is None or (np.isscalar(ce) and pd.isna(ce))
                                      else list(ce) if isinstance(ce, (list, tuple, np.ndarray))
                                      else [float(ce)])
        rows.append(row)
    return pd.DataFrame(rows, columns=list(TRAIN_COLUMNS))


# ---- 3. leak guard and value ------------------------------------------------------------------

def drop_blocked(frame, blocked_keys, key='canonical_key'):
    """Remove every row whose structure we report on, and say how many went.

    The count is the point: a silent zero and a silent thousand look identical in a parquet, and
    only one of them means the evaluation still measures generalisation.
    """
    blocked = set(blocked_keys)
    mask = frame[key].isin(blocked).to_numpy()
    kept = frame[~mask].reset_index(drop=True)
    return kept, dict(rows_removed=int(mask.sum()),
                      structures_removed=int(frame.loc[mask, key].nunique()),
                      blocked_keys_supplied=len(blocked),
                      rows_kept=int(len(kept)))


def overlap_census(new_keys, train_keys):
    """What the library ADDS over the competition train table, keyed on the metric's own key.

    `added_structures` is the quantity that matters. The download's row count is not: the open
    libraries overlap `train.parquet` heavily by construction, since several of them are already
    ingest libraries in it.
    """
    new, train = set(new_keys), set(train_keys)
    added = new - train
    return dict(library_structures=len(new), train_structures=len(train),
                shared_structures=len(new & train), added_structures=len(added),
                added_share=float(len(added) / len(new)) if new else None)


def spectra_per_structure(frame, added_keys, key='canonical_key'):
    """Spectrum counts for the structures the library adds, which is the trainable supply."""
    added = set(added_keys)
    part = frame[frame[key].isin(added)]
    counts = part.groupby(key, sort=True).size()
    return dict(added_structures=int(len(counts)), added_spectra=int(counts.sum()),
                median_spectra=float(counts.median()) if len(counts) else None,
                singletons=int((counts == 1).sum()) if len(counts) else 0)


def decide(census, supply, cfg):
    """Pre-registered: does the library add enough structures to be worth training on?

    The bar is a COUNT of added structures, fixed before any count was read, and the verdict says
    nothing about MRR. An ingest measures data; only a training run measures a scorer, so
    SUPPORTED here means "worth the training hours", never "this will raise the score".
    """
    bar = int(cfg['added_structures_bar'])
    added = int(census['added_structures'])
    verdict = ('INCONCLUSIVE' if cfg.get('tier') == 'Good' else
               'SUPPORTED' if added >= bar else 'REJECTED')
    return dict(verdict=verdict, added_structures=added, added_structures_bar=bar,
                added_spectra=supply['added_spectra'],
                added_share_of_library=census['added_share'],
                shared_with_train=census['shared_structures'],
                scope='Counts only. SUPPORTED means the training hours are worth spending, not '
                      'that the score will move; a training run is what measures that. Added '
                      'structures are counted on the metric canonical key, so two tautomers of '
                      'one skeleton count once, exactly as the leaderboard counts them.')
