# [cell 04b] DROP-IN — widen the adduct vocabulary, then rebuild the queries and the rows.
# Why: `ownweights.neutral_mass` carried only seven adduct labels, so `[M+CH2O2-H]-`,
# `[M+C2H4O2-H]-` and `[M-H2O+H]+` returned NaN and their molecules counted as having no usable
# mass — the 78/3000 that tripped `max_missing_mass_fraction`. This patches the shift table in the
# already-imported module and rebuilds only DATA['report'] / DATA['cal']; DATA['pool'] is derived
# from structures, not precursors, so the expensive pool loop is NOT re-run.
# Paste this as a new cell BETWEEN cell 04 and cell 05, run it, then continue from cell 05.
import re
import numpy as np
from rdkit import Chem
from casmi import ownweights as ow

_ELECTRON = 0.000548580
_ADDUCT_RX = re.compile(r'^\[(\d*)M((?:[+-](?:\d*)[A-Za-z0-9]+)*)\](\d*)([+-])$')
_TERM_RX = re.compile(r'([+-])(\d*)([A-Za-z0-9]+)')
_ATOM_RX = re.compile(r'([A-Z][a-z]?)(\d*)')
# the ten labels of the test vocabulary, exactly as exp_003's CONFIG['adduct_shifts'] lists them
_SHIFTS = {'[M+H]+': (1.007276, 1), '[M-H]-': (-1.007276, 1),
           '[M+Na]+': (22.989218, 1), '[M+K]+': (38.963158, 1),
           '[M+NH4]+': (18.033823, 1), '[M+Cl]-': (34.969402, 1),
           '[M+CH2O2-H]-': (44.998201, 1), '[M+C2H4O2-H]-': (59.013851, 1),
           '[M-H2O+H]+': (-17.003289, 1), '[M+2H]2+': (2.014552, 2)}


def _formula_mass(formula):
    if not formula or ''.join(a + n for a, n in _ATOM_RX.findall(formula)) != formula:
        return np.nan
    pt = Chem.GetPeriodicTable()
    total = 0.
    for atom, count in _ATOM_RX.findall(formula):
        try:
            total += pt.GetMostCommonIsotopeMass(pt.GetAtomicNumber(atom)) * int(count or 1)
        except (RuntimeError, ValueError):
            return np.nan
    return total


def _parse_adduct(adduct):
    """(shift, charge, n_mers) from the label itself, so a label outside the table still works."""
    match = _ADDUCT_RX.fullmatch(str(adduct).replace(' ', ''))
    if match is None:
        return None
    mers, terms, charge, sign = match.groups()
    z, n = int(charge or 1), int(mers or 1)
    if z < 1 or n < 1:
        return None
    shift = 0.
    for term_sign, count, formula in _TERM_RX.findall(terms):
        mass = _formula_mass(formula)
        if not np.isfinite(mass):
            return None
        shift += (1 if term_sign == '+' else -1) * int(count or 1) * mass
    shift -= z * _ELECTRON if sign == '+' else -z * _ELECTRON
    return float(shift), z, n


def _neutral_mass(mz, adduct):
    try:
        v = float(mz)
        if not np.isfinite(v) or v <= 0:
            return np.nan
        known = _SHIFTS.get(str(adduct))
        if known is not None:
            shift, z, n = known[0], known[1], 1
        else:
            parsed = _parse_adduct(adduct)
            if parsed is None:
                return np.nan
            shift, z, n = parsed
        mass = (v * z - shift) / n
        return float(mass) if np.isfinite(mass) and mass > 0 else np.nan
    except (ValueError, TypeError):
        return np.nan


# which labels the old table was dropping, and which (if any) survive the widening
_before = {str(a) for a in DATA['frame'].adduct.unique()
           if not np.isfinite(ow.neutral_mass(200.0, a))}
_after = {a for a in _before if not np.isfinite(_neutral_mass(200.0, a))}
print('adduct labels the 7-entry table dropped:', sorted(_before))
print('still unresolved after the patch:', sorted(_after) or 'none')

ow.neutral_mass = _neutral_mass        # group_neutral_mass reads this module attribute
assert np.isfinite(ow.group_neutral_mass(
    DATA['frame'].head(1).assign(precursor_mz=200.0, adduct='[M+CH2O2-H]-')))

# rebuild the held-out records only — the pool is structure-derived and untouched
_pool_keys = {p['key'] for p in DATA['pool']}
for _role, _group_key in (('report', 'report_groups'), ('cal', 'cal_groups')):
    _records = []
    for _key, _group in PROGRESS(DATA[_group_key]):
        _records.append(dict(key=_key, smiles=str(min(_group.normalized_smiles)),
                             novelty=str(_group.iloc[0].novelty),
                             adduct=str(_group.iloc[0].adduct),
                             formula=_group.iloc[0].molecular_formula,
                             mass=float(ow.group_neutral_mass(_group))))
    DATA[_role] = _records
    _missing = sum(1 for r in _records if not np.isfinite(r['mass']) or r['mass'] <= 0)
    print(f'{_role}: {len(_records)} molecules · {_missing} still without a usable mass '
          f'({_missing / max(len(_records), 1):.3%}; limit '
          f"{CONFIG['max_missing_mass_fraction']:.1%}) · "
          f"{sum(r['key'] in _pool_keys for r in _records)} with their structure in the pool")

ROWS = wr.query_rows(DATA, CONFIG)
print('[cell 04b done]', len(DATA['pool']), 'pool structures ·', len(ROWS), 'report queries ·',
      sum(r['in_pool'] for r in ROWS), 'with their structure in the pool')
