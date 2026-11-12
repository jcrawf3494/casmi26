"""exp_107: Gate 1 for the class 3 generators (Author: J).

Reads every finished proposer stage, evaluates each proposer and the union of deployable ones with
the same calibration-selected merge rule, and applies the pre-registered gate on the REPORT role:

  recall:  deployable exact-answer recall on the absent cohort beats the exp_101 edit baseline by
           at least ``min_recall_gain`` (absolute);
  admitted: calibration admits the proposer into the list (it did not choose to leave the baseline alone);
  ranking: paired report MRR@25 delta vs the judge baseline has a 95% CI lower bound >= 0;
  damage:  baseline rank-1 answers lost <= ``max_rank1_lost_fraction`` of baseline rank-1 answers;
  runtime: seconds per molecule <= ``max_seconds_per_molecule`` (the Kaggle 9 h budget).

A failed gate stops THAT implementation; it is not a verdict on class 3. Label-using ladder levels
(L1/L2) are reported as diagnostics and never gated. No leaderboard forecast is made.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from . import sprint_io as io
from .class3_bench import Bench, upstream, completed, finite
from .class3_eval import evaluate


def collect(cfg, paths):
    proposals, proposers, missing = [], {}, []
    for stage in cfg['stages']:
        try:
            folder = upstream(cfg, paths, stage)
        except FileNotFoundError:
            missing.append(stage); continue
        proposals.append(pd.read_parquet(folder / 'proposals.parquet'))
        for name, info in io.read_json(folder / 'proposers.json').items():
            proposers[name] = dict(info, stage=stage)
    if missing and not cfg['allow_missing_stages']:
        raise FileNotFoundError(f'stages not finished: {missing}. List only completed stages in CONFIG["stages"] to gate a smaller set.')
    return (pd.concat(proposals, ignore_index=True) if proposals else None), proposers, missing


def gate(cfg, paths, out):
    bench = Bench(upstream(cfg, paths, 'benchmark')); judge = upstream(cfg, paths, 'judge')
    baseline = pd.read_parquet(judge / 'baseline.parquet'); answers = bench.answers(); rep = answers[answers.role.eq('report')]
    proposals, proposers, missing = collect(cfg, paths)
    if proposals is None:
        raise ValueError('no proposer stage has finished')
    results = {}
    for name in sorted(proposers):
        info = proposers[name]
        results[name] = evaluate(baseline, proposals[proposals.proposer.eq(name)], answers, bench.hypotheses, cfg,
            dict(seconds_per_molecule=info['seconds'] / max(info['molecules'], 1)))
    deployable = [n for n, i in proposers.items() if i['deployable'] and not i['uses_labels']]
    union = proposals[proposals.proposer.isin(deployable)].assign(proposer='union_deployable')
    union = union.sort_values('judge_score', ascending=False).drop_duplicates(['molecule_id', 'candidate_key'])
    union['proposer_rank'] = union.groupby('molecule_id').judge_score.rank(ascending=False, method='first')
    results['union_deployable'] = evaluate(baseline, union, answers, bench.hypotheses, cfg,
        dict(seconds_per_molecule=sum(proposers[n]['seconds'] / max(proposers[n]['molecules'], 1) for n in deployable)))
    reference = cfg['reference_proposer'] in results
    verdicts = {}
    for name, r in results.items():
        info = proposers.get(name, dict(uses_labels=False, deployable=True))
        if info.get('uses_labels'):
            verdicts[name] = 'DIAGNOSTIC_ONLY'; continue
        if name == cfg['reference_proposer']:
            verdicts[name] = 'REFERENCE'; continue
        rec = report_absent_recall(proposals if name != 'union_deployable' else union, name, rep)
        failures = []
        if name != cfg['reference_proposer'] and reference and rec < report_absent_recall(proposals, cfg['reference_proposer'], rep) + cfg['min_recall_gain']:
            failures.append('recall')
        ci = r['paired_vs_baseline'].get('ci95')
        if r['selected']['delta'] is None:
            failures.append('not_admitted')          # calibration chose to leave the baseline alone
        elif ci is None or ci[0] < 0:
            failures.append('ranking')
        d = r['damage']
        if d['baseline_rank1'] and d['baseline_rank1_lost'] > cfg['max_rank1_lost_fraction'] * d['baseline_rank1']:
            failures.append('damage')
        if r['runtime'].get('seconds_per_molecule', 0) > cfg['max_seconds_per_molecule']:
            failures.append('runtime')
        verdicts[name] = 'PASS' if not failures else 'FAIL_' + '_'.join(failures)
    io.write_json(Path(out) / 'gate.json', finite(dict(results=results, verdicts=verdicts, missing_stages=missing)))
    table = pd.DataFrame([dict(proposer=n, verdict=verdicts[n], selected_delta=r['selected']['delta'], selected_lambda=r['selected']['lam'],
        report_delta=r['paired_vs_baseline'].get('delta'), ci95=r['paired_vs_baseline'].get('ci95'),
        rank1_lost=r['damage']['baseline_rank1_lost'], seconds_per_molecule=r['runtime'].get('seconds_per_molecule')) for n, r in results.items()])
    io.write_frame(Path(out) / 'gate_table.parquet', table.astype({'ci95': str}))
    print(table.to_string(index=False))
    passed = [n for n, v in verdicts.items() if v == 'PASS']
    return completed(out, 'gate1', paths, dict(verdict='GATE1_PASS' if passed else 'GATE1_NO_PASS', passed=passed,
        verdicts=verdicts, missing_stages=missing, note='A failed gate stops that implementation; it is not a verdict on class 3.'))


def report_absent_recall(proposals, name, rep):
    p = proposals[proposals.proposer.eq(name)]
    truth = rep[rep.cohort.eq('absent')].set_index('molecule_id').answer_key
    if not len(truth):
        return 0.
    hit = p[p.molecule_id.isin(truth.index) & p.candidate_key.eq(p.molecule_id.map(truth))].molecule_id.nunique()
    return hit / len(truth)
