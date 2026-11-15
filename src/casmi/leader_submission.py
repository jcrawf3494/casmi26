"""exp_116: apply the frozen exp_115 leader rule to the scored baseline (Author: J).

The submission this builds on is the reproduced full baseline plus the exp_101 edit overlay,
exactly as exp_113 v3 produced it (reported 0.481). The only change is a leader-only
intervention: where the rule FROZEN by exp_115 fires, the earlier core43 leader is promoted to
slot one of that molecule's final list; the surviving final candidates keep their relative
order. Every other molecule's list is published unchanged.

No rule is selected, tuned or scored here. The policy name arrives in CONFIG, is checked
against the rule family in `leader_gate`, and the decision inputs are the pipeline's own
exported candidate evidence. Missing evidence, an unusable earlier list, or an exhausted
runtime budget always leaves the baseline submission in place: the gate can lose the
intervention, never the submission.
"""
from pathlib import Path
import shutil
import time

import pandas as pd

from . import leader_gate, sprint_io as io
from .metric import dedupe_candidates, smiles_to_inchikey14

REVISION = 1
CORE_CELL = 43
GATE_EVIDENCE = ['neural_candidate_features.parquet', 'neural_public.parquet', 'neural_ours.parquet']
SPECTRUM_COLUMNS = ['molecule_id', 'model', 'spectrum_id', 'candidate_key', 'score']
FEATURE_COLUMNS = {'molecule_id', 'metric_key', 'library_max', 'main_rank', 'engine2_rank',
                   'pubchem_rank', 'ice', 'gl'}
SCORE_COLUMNS = {'molecule_id', 'metric_key', 'neural_score', 'neural_ok'}


def rule_family(cfg):
    """The frozen exp_115 family, read from the shared rule code rather than restated here."""
    empty = pd.DataFrame({name: pd.Series(dtype=kind) for name, kind in [
        ('molecule_id', 'object'), ('disagreement', 'bool'), ('pair_scored', 'bool'),
        ('public_margin', 'float64'), ('v80_margin', 'float64'), ('early_source_votes', 'int64'),
        ('early_main_top1', 'bool'), ('query_library_max', 'float64'),
        ('both_simulators_prefer_early', 'bool'), ('complete_spectrum_pairs', 'bool'),
        ('paired_spectra', 'int64'), ('spectrum_preference', 'float64')]})
    return sorted(leader_gate.masks(empty, cfg))


def frozen_rule(cfg):
    """Accept only a rule this code already contains; never a name invented for this run."""
    if leader_gate.REVISION != cfg['expected_gate_revision']:
        raise ValueError('Attached casmi26-code carries a different leader_gate revision')
    rule = cfg['selected_rule']
    family = rule_family(cfg)
    if rule not in family or rule == 'keep_final':
        raise ValueError(f'{rule} is not an acting rule of the frozen family {family}')
    record = cfg.get('selected_rule_json')
    policy = io.read_json(record) if record and Path(record).is_file() else None
    if policy is not None and policy.get('selected_rule') != rule:
        raise ValueError('CONFIG rule differs from the saved exp_115 selection')
    return rule, family, policy


def usable_lists(frame):
    """Metric-clean every list; a molecule with nothing left cannot be compared or promoted."""
    rows, dropped = [], []
    for r in frame.itertuples():
        values = dedupe_candidates([s for s in str(r.smiles).split(';') if s])
        if values:
            rows.append(dict(molecule_id=str(r.molecule_id), smiles=';'.join(values)))
        else:
            dropped.append(str(r.molecule_id))
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles']), dropped


def gate_inputs(roots):
    """Read the pipeline's own candidate exports; no new scoring and no labels.

    The candidate features are copied into the baseline run directory; the two scorer exports
    stay in the pipeline's working directory, so both locations are searched.
    """
    found = {}
    for name in GATE_EVIDENCE:
        for root in roots:
            if (Path(root)/name).is_file():
                found[name] = Path(root)/name
                break
    missing = [name for name in GATE_EVIDENCE if name not in found]
    if missing:
        raise FileNotFoundError(f'Baseline did not export gate evidence: {missing}')
    frames = [pd.read_parquet(found[name]) for name in GATE_EVIDENCE]
    for frame in frames:
        frame['molecule_id'] = frame.molecule_id.astype(str)
    neural, public, ours = frames
    if not FEATURE_COLUMNS <= set(neural):
        raise ValueError(f'Candidate features lack {sorted(FEATURE_COLUMNS-set(neural))}')
    for frame in (public, ours):
        if not SCORE_COLUMNS <= set(frame):
            raise ValueError(f'Scorer export lacks {sorted(SCORE_COLUMNS-set(frame))}')
    columns = ['molecule_id', 'metric_key']
    return [frame.dropna(subset=['metric_key']).drop_duplicates(columns) for frame in (neural, public, ours)]


def decide(early, final, evidence_roots, rule, cfg, out):
    """Pair earlier and final leaders, apply the frozen rule, and promote only where it fires.

    Per-spectrum evidence is deliberately absent: the spectral rules of the family therefore
    stay off, which is the family's own missing-evidence behaviour. Molecules without complete
    paired candidate evidence keep their final list.
    """
    out = Path(out)
    clean_final, final_dropped = usable_lists(final)
    clean_early, early_dropped = usable_lists(early)
    neural, public, ours = gate_inputs(evidence_roots)
    covered = set(clean_early.molecule_id) & set(clean_final.molecule_id)
    for frame in (neural, public, ours):
        covered &= set(frame.molecule_id)
    if not covered:
        raise ValueError('No molecule has both leaders and complete candidate evidence')
    keep = lambda frame: frame[frame.molecule_id.isin(covered)].reset_index(drop=True)
    spectra = pd.DataFrame({name: pd.Series(dtype='object' if name != 'score' else 'float64')
                            for name in SPECTRUM_COLUMNS})
    stats = leader_gate.features(keep(clean_early), keep(clean_final), keep(neural), keep(public),
                                 keep(ours), spectra)
    decisions = leader_gate.masks(stats, cfg)
    stats = stats.assign(**{f'rule_{name}': mask.to_numpy() for name, mask in decisions.items()})
    fired = set(stats.loc[decisions[rule].to_numpy(), 'molecule_id'])
    promoted = leader_gate.promote(keep(clean_early), keep(clean_final), fired)
    replacement = dict(zip(promoted.molecule_id, promoted.smiles))
    # Only a promoted row is rewritten. Every other row is republished as the baseline wrote
    # it, character for character, including a short or metric-duplicated hidden list.
    result = final.assign(smiles=[replacement[mid] if mid in fired else smiles for mid, smiles
                                  in zip(final.molecule_id.astype(str), final.smiles)])
    result = result[['molecule_id', 'smiles']]
    stats['excluded_from_gate'] = False
    outside = sorted(set(final.molecule_id.astype(str)) - covered)
    if outside:
        stats = pd.concat([stats, pd.DataFrame(dict(molecule_id=outside, excluded_from_gate=True))],
                          ignore_index=True)
    io.write_frame(out/'exp116_leader_decisions.parquet', stats)
    report = dict(rule=rule, molecules=len(final), compared=len(covered),
                  excluded_from_gate=len(outside), unusable_early_lists=len(early_dropped),
                  unusable_baseline_lists=len(final_dropped),
                  disagreements=int(stats.disagreement.fillna(False).sum()),
                  promoted=len(fired), promoted_molecules=sorted(fired),
                  earlier_leader_absent_from_final=int(stats.loc[
                      stats.molecule_id.isin(fired), 'early_in_final'].eq(False).sum()),
                  rule_counts={name: int(mask.sum()) for name, mask in decisions.items()},
                  per_spectrum_evidence=False, spectral_rules_inactive=True)
    io.write_json(out/'exp116_gate_report.json', report)
    return result, report


def verify(baseline, gated, report):
    """The published file must differ from the baseline in exactly the promoted rows."""
    pair = baseline.merge(gated, on='molecule_id', suffixes=('_base', '_gated'), validate='one_to_one')
    if len(pair) != len(baseline) or baseline.molecule_id.tolist() != gated.molecule_id.tolist():
        raise ValueError('Gated predictions changed the molecule order or coverage')
    changed, promoted, keys = set(), set(report['promoted_molecules']), []
    for row in pair.itertuples():
        base = str(row.smiles_base).split(';')
        new = str(row.smiles_gated).split(';')
        if base == new:
            continue
        new_keys = [smiles_to_inchikey14(s) for s in new]
        keys.append(new_keys)
        changed.add(row.molecule_id)
        if row.molecule_id not in promoted:
            raise ValueError(f'List changed without the rule firing: {row.molecule_id}')
        # Order is compared on the official keys, after the same metric dedupe promotion
        # applies: the earlier leader's own duplicate need not be the same SMILES text.
        tail = [k for k in (smiles_to_inchikey14(s) for s in dedupe_candidates(base))
                if k != new_keys[0]]
        if len(new_keys) > 25 or new_keys[1:] != tail[:len(new_keys)-1]:
            raise ValueError(f'Promotion disturbed the final tail order: {row.molecule_id}')
    unchanged_promotions = sorted(promoted - changed)
    # Only the rows the gate rewrote are held to this: an untouched row is the baseline's own
    # published list, audited as it was captured (exp_113 v3), and is never rewritten here.
    if any(not all(row) or len(set(row)) != len(row) or not 1 <= len(row) <= 25 for row in keys):
        raise ValueError('Gated lists are not 1-25 unique parseable candidates')
    return dict(changed_lists=len(changed), promotions_already_leading=len(unchanged_promotions),
                promoted_slots_min=int(min((len(row) for row in keys), default=0)))


def run(cfg, paths, out, package_folder=None):
    """Baseline-plus-edit inference, then the frozen leader gate, in one Kaggle run."""
    from . import edit_pilot
    from .submission import validate
    out = Path(out)
    started = time.monotonic()
    rule, family, policy = frozen_rule(cfg)
    budget = float(cfg['maximum_seconds'])
    gate_reserve = float(cfg['gate_reserve_seconds'])
    snapshot = out/'exp116_core43_predictions.csv'
    stage = out/'exp116_baseline_stage'
    # The baseline/edit stage keeps the exp_112/113 module's own output names inside this
    # directory; every file exp_116 itself writes carries the experiment prefix (rules.md §1c).
    base = edit_pilot.infer(dict(cfg, core43_snapshot=str(snapshot),
                                 maximum_seconds=max(budget-gate_reserve, 1.)), paths, stage,
                            package_folder=package_folder)
    submission = Path(paths.WORK)/'submission.csv'
    control = out/'exp116_baseline_submission.csv'
    shutil.copy2(submission, control)
    baseline_frame = pd.read_csv(control, dtype=str, keep_default_na=False)
    expected = set(baseline_frame.molecule_id)
    metrics = dict(verdict='LEADER_GATE_NOT_APPLIED', selected_rule=rule, rule_family=family,
                   gate_revision=leader_gate.REVISION, submission_revision=REVISION,
                   saved_policy=policy, core_cell=CORE_CELL, baseline=base,
                   baseline_submission=str(control), gate=None, gate_check=None,
                   gate_skipped_reason=None, molecules=len(baseline_frame),
                   predicted_lb=cfg['predicted_lb'],
                   prediction_basis='0.481 baseline-plus-edits control; the leader-only change is unmeasured',
                   validation='Hidden labels unavailable; no CV for this intervention.',
                   cv={name: None for name in ['C1', 'C2', 'C3', 'all']},
                   elapsed_seconds=time.monotonic()-started)
    try:
        remaining = budget-(time.monotonic()-started)
        if remaining < gate_reserve/2:
            raise TimeoutError(f'Only {remaining:.0f}s left of the {budget:.0f}s budget; '
                               'publishing the baseline submission unchanged')
        if not snapshot.is_file():
            raise FileNotFoundError(f'No core43 snapshot at {snapshot}')
        early = pd.read_csv(snapshot, dtype=str, keep_default_na=False)
        if list(early.columns) != ['molecule_id', 'smiles'] or not early.molecule_id.is_unique:
            raise ValueError('Core43 snapshot does not carry unique molecule predictions')
        gated, report = decide(early, baseline_frame, [Path(paths.WORK), stage/'baseline'], rule, cfg, out)
        check = verify(baseline_frame, gated, report)
        target = out/'exp116_gated_predictions.csv'
        gated.to_csv(target, index=False)
        # Coverage, uniqueness and wasted slots stay hard failures; a short or unparseable list
        # inherited from the supplied pipeline is audited rather than raised, as on the scored
        # exp_113 v3 path, and strict validation runs when the file is clean.
        audit = edit_pilot.submittable(pd.read_csv(target, dtype=str, keep_default_na=False), expected)
        if audit['unparseable'] == 0 and audit['min_slots'] == 25:
            validate(str(target), expected)
        check['submission_audit'] = audit
        pending = Path(paths.WORK)/'exp116_submission.pending.csv'
        shutil.copy2(target, pending)
        pending.replace(submission)
        metrics.update(verdict='LEADER_GATE_APPLIED', gate=report, gate_check=check)
        print('LEADER GATE APPLIED:', report['promoted'], 'of', report['disagreements'],
              'leader disagreements promoted by', rule, '|', check['changed_lists'],
              'published lists differ from the baseline', flush=True)
    except BaseException as error:
        if not submission.is_file():
            shutil.copy2(control, submission)
        metrics.update(gate_skipped_reason=f'{type(error).__name__}: {error}'[:400])
        print('LEADER GATE NOT APPLIED:', metrics['gate_skipped_reason'],
              '| the baseline submission is published unchanged.', flush=True)
    metrics['elapsed_seconds'] = time.monotonic()-started
    metrics['budget_exceeded'] = bool(metrics['elapsed_seconds'] > budget)
    io.write_json(out/'exp116_submission_manifest.json', metrics)
    return metrics


def finish(out, cfg, metrics, code):
    """Kaggle archive: named outputs only, no Drive and no competition submit from code."""
    out = Path(out)
    io.write_json(out/'exp116_metrics.json', metrics)
    io.write_json(out/'exp116_code_version.json', code)
    gate = metrics.get('gate') or {}
    (out/'exp116_results.md').write_text(
        f'# {cfg["exp_id"]}\n\nAuthor: J\n\nHypothesis: promoting the earlier core43 leader where the '
        f'frozen exp_115 rule fires improves the hidden MRR@25 of the reproduced 0.481 baseline.\n\n'
        f'Verdict: {metrics["verdict"]}\n\nRule: {metrics["selected_rule"]}; promoted '
        f'{gate.get("promoted", 0)} of {gate.get("disagreements", 0)} leader disagreements across '
        f'{metrics["molecules"]} molecules. Predicted LB {cfg["predicted_lb"]} is the baseline '
        'control, not a forecast for the intervention; actual LB pending. No hidden labels, so '
        'C1/C2/C3 and overall CV are unavailable for this run. The exp_115 selection cohort was '
        'already inspected and its imported-model exposure is unknown, so a score here is an '
        'empirical read, not a clean confirmation. See exp116_submission_manifest.json, '
        'exp116_gate_report.json and exp116_leader_decisions.parquet.\n', encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out/f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
