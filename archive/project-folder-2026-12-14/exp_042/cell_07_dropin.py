# [cell 07] AGREEMENT — can the census reproduce each scored run's own coverage on its own keys?
# Drop-in replacement: resolves a pattern that matches several runs deterministically, by the
# digest of the run the gate is meant to check, verified against that run's own query count.
_t0 = time.time()
import pyarrow.parquet as _pq

# Which run each leg is about. A glob under ckpts/ stops being unique the moment a notebook is
# run twice, and "newest" is not a property of the thing being checked — the gate checks the
# scored run whose numbers PROJECT_STATE quotes. exp_029 v2's scored run is
# 67c435bc09d37097815a (executed_experiments/exp_029/results.md line 5), 9,383 NP query
# molecules from fold 4's report half; exp_031 v3's is 2729b8480cf59a9e1e15 over 900.
CONFIG['agreement_expect'] = {
    'exp_031': {'run': '2729b8480cf59a9e1e15', 'n_rows': 900},
    'exp_029': {'run': '67c435bc09d37097815a', 'n_rows': 9383},
}


def _report_rows(path):
    # row count from the parquet footer: no frame is read to disambiguate
    return int(_pq.ParquetFile(path).metadata.num_rows)


def one_report(pattern, name=None):
    """The run under CKPTS that `pattern` names, disambiguated by CONFIG['agreement_expect'].

    Resolution order, all deterministic: the pinned digest if it is present, else the single run
    whose row count equals the expected query count. Anything else raises and names what to fix.
    """
    hits = sorted(CKPTS.glob(pattern))
    if not hits:
        raise FileNotFoundError(f'no file under {CKPTS} matches {pattern} — run that notebook '
                                'first, or point CONFIG at the run you mean')
    expect = (CONFIG.get('agreement_expect') or {}).get(name) or {}
    pinned, want = expect.get('run'), expect.get('n_rows')
    chosen, how = None, None
    if len(hits) == 1:
        chosen, how = hits[0], 'the only run matching the pattern'
    if chosen is None and pinned:
        _pin = [h for h in hits if h.parent.name == pinned]
        if _pin:
            chosen, how = _pin[0], f'pinned digest {pinned}'
    if chosen is None and want is not None:
        _by_rows = [h for h in hits if _report_rows(h) == int(want)]
        if len(_by_rows) == 1:
            chosen, how = _by_rows[0], f'the only run with {int(want):,} rows'
        elif len(_by_rows) > 1:
            raise ValueError(
                f'{len(_by_rows)} runs match {pattern} AND carry {int(want):,} rows '
                f"({', '.join(h.parent.name for h in _by_rows)}); set "
                f"CONFIG['agreement_expect']['{name}']['run'] to the digest you mean")
    if chosen is None:
        _seen = ', '.join(f'{h.parent.name} ({_report_rows(h):,} rows)' for h in hits)
        _wanted = f'digest {pinned}' if pinned else '(no digest pinned)'
        if want is not None:
            _wanted += f' or exactly {int(want):,} rows'
        raise ValueError(
            f'{len(hits)} runs match {pattern} and none of them is the run this gate checks. '
            f'Present: {_seen}. Expected {_wanted}. Set '
            f"CONFIG['agreement_expect']['{name}'] to the run you mean")
    if want is not None:
        got = _report_rows(chosen)
        if got != int(want):
            raise ValueError(
                f'{name}: resolved run {chosen.parent.name} ({how}) holds {got:,} query molecules, '
                f'but this gate is written against the {int(want):,}-molecule scored run. Either '
                f"point CONFIG['agreement_expect']['{name}'] at the right digest, or update its "
                'n_rows deliberately — a different query set is a different measurement, and '
                'silently checking it would make the agreement verdict meaningless')
    return chosen, how, expect


AGREEMENT, REPORTS = {}, {}
for _name, _pattern in CONFIG['agreement_runs'].items():
    _path, _how, _expect = one_report(_pattern, _name)
    _frame = pd.read_parquet(_path)
    assert 'in_pool' in _frame.columns, f'{_path.name} has no in_pool column to compare against'
    REPORTS[_name] = _frame
    _theirs = float(_frame.in_pool.astype(bool).mean())
    _ours = cc.coverage_at(REACH, _frame.canonical_key)
    _delta = None if _ours['coverage'] is None else float(_ours['coverage'] - _theirs)
    AGREEMENT[_name] = dict(run=_path.parent.name, resolved_by=_how,
                            expected=dict(_expect) or None,
                            n_run=int(len(_frame)), their_coverage=_theirs,
                            census_coverage=_ours['coverage'], n_matched=_ours['n'],
                            missing_keys=_ours['missing_keys'], delta=_delta,
                            agrees=bool(_delta is not None and abs(_delta) <= CONFIG['agreement_tol']))
    _a = AGREEMENT[_name]
    print(f"  {_name} ({_a['run']}, {_how}): their saved coverage {_theirs:.4f} over "
          f"{_a['n_run']:,} molecules · census {_a['census_coverage']:.4f} over the "
          f"{_a['n_matched']:,} it holds (delta {_delta:+.4f}, {_a['missing_keys']} keys not in "
          'the population) -> ' + ('AGREES' if _a['agrees'] else 'DISAGREES'))
AGREES = all(a['agrees'] for a in AGREEMENT.values())
VERDICT = 'CENSUS-VALID' if AGREES else 'INVALID-SETUP'
print(f"VERDICT (agreement): {VERDICT} — " + (
    'the full-population numbers measure the same quantity the scored runs measured, so they can '
    'be quoted in place of the samples'
    if AGREES else f"a run disagrees by more than {CONFIG['agreement_tol']}: the reachability "
    'identity does not hold as written and nothing else in this notebook is citable'))
ev.atomic_json(ev.json_safe(AGREEMENT), OUT / 'agreement.json')
print(f'[cell 07 done] {time.time()-_t0:.1f}s')
