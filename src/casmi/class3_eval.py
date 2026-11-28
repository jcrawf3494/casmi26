"""Shared proposal contract and the four gate measures for exp_100–107 (Author: J).

Every proposer writes ``proposals.parquet`` with PROPOSAL_COLUMNS plus ``judge_score`` (the
shared 076 judge, set-independent mean logit) and a ``proposers.json`` record. Evaluation:

1. exact-answer recall of the proposer list (any position, and at 1/10/25/100);
2. final MRR@25 after merging with the judge's baseline list. A proposal enters only on its own
   judge evidence minus a margin delta (and plus lambda x formula log prior). delta and lambda are
   chosen on the calibration role; "leave the baseline alone" is always one of the options;
3. damage: report molecules whose reciprocal rank fell, and baseline rank-1 answers lost;
4. runtime per molecule.

Formula hypotheses act as weights (lambda), never as a hard filter. No score forecast is made.
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io

PROPOSAL_COLUMNS = ['molecule_id', 'smiles', 'candidate_key', 'proposer', 'proposer_rank', 'proposer_score']
GROUPS = ['cohort', 'relative_group', 'frigid_group', 'ionization']
KINDS = {'retrieval', 'edit', 'derivative', 'generator'}


def canonical(frame):
    """Metric-canonical, stereo-free keys; invalid SMILES dropped; best rank kept per key."""
    rows = []
    for r in frame.itertuples(index=False):
        try:
            key, smi, mass, formula, _, _ = sd.chemistry(r.smiles)
        except (ValueError, TypeError):
            continue
        rows.append(dict(molecule_id=r.molecule_id, smiles=smi, candidate_key=key, proposer=r.proposer,
            proposer_rank=float(r.proposer_rank), proposer_score=float(r.proposer_score), mass=mass, formula=formula))
    out = pd.DataFrame(rows, columns=PROPOSAL_COLUMNS + ['mass', 'formula'])
    out = out.sort_values(['molecule_id', 'proposer', 'proposer_rank', 'candidate_key'], kind='stable')
    out = out.drop_duplicates(['molecule_id', 'proposer', 'candidate_key']).reset_index(drop=True)
    out['proposer_rank'] = out.groupby(['molecule_id', 'proposer'], sort=True).cumcount() + 1
    return out, dict(input_rows=len(frame), valid_unique_rows=len(out))


def write_stage(out, proposals, proposers, bench=None):
    """proposers: name -> dict(kind, deployable, uses_labels, seconds, molecules)."""
    for name, info in proposers.items():
        if info['kind'] not in KINDS:
            raise ValueError(f'unknown proposer kind {info["kind"]}')
        if bench is not None and info['kind'] == 'retrieval':
            leaked = proposals[proposals.proposer.eq(name) & proposals.candidate_key.isin(bench.blocked_keys)]
            # A database-drawn proposer may never return an absent-cohort structure: that is leakage.
            # Edits, derivatives and generators construct structures, so reaching the answer is the goal.
            if len(leaked):
                raise AssertionError(f'{name} drew {len(leaked)} blocked structures from a candidate source')
    missing = set(PROPOSAL_COLUMNS + ['judge_score']) - set(proposals.columns)
    if missing:
        raise ValueError(f'proposals lack {sorted(missing)}')
    io.write_frame(Path(out) / 'proposals.parquet', proposals)
    io.write_json(Path(out) / 'proposers.json', proposers)


def answer_ranks(table, answers, order='proposer_rank', ascending=True):
    truth = answers.set_index('molecule_id').answer_key
    t = table.sort_values(['molecule_id', order, 'candidate_key'], ascending=[True, ascending, True], kind='stable')
    t = t.assign(position=t.groupby('molecule_id', sort=True).cumcount() + 1)
    hit = t[t.candidate_key.eq(t.molecule_id.map(truth))]
    return hit.groupby('molecule_id').position.min()


def recall(proposals, answers, ks=(1, 10, 25, 100)):
    out = {}
    for name, g in proposals.groupby('proposer', sort=True):
        ranks = answer_ranks(g, answers)
        per = answers[['molecule_id', 'role', 'cohort']].assign(rank=answers.molecule_id.map(ranks))
        rec = {}
        for cohort, h in [('all', per)] + list(per.groupby('cohort', sort=True)):
            rec[cohort] = dict(n=len(h), any=float(h['rank'].notna().mean()) if len(h) else None,
                **{f'at{k}': float((h['rank'] <= k).mean()) if len(h) else None for k in ks},
                mean_list_length=float(np.nan_to_num(g[g.molecule_id.isin(h.molecule_id)].groupby('molecule_id').size().mean())))
        out[name] = rec
    return out


def merged(baseline, proposals, hypotheses, delta, lam, floor=-10.):
    """Union ranking. delta=None leaves the baseline alone. Proposal evidence is judge score."""
    base = baseline[['molecule_id', 'candidate_key', 'score']].assign(origin='baseline')
    if delta is None or proposals is None or not len(proposals):
        table = base
    else:
        prior = hypotheses.set_index(['molecule_id', 'formula']).log_prior
        p = proposals.sort_values('judge_score', ascending=False).drop_duplicates(['molecule_id', 'candidate_key'])
        lp = np.array([prior.get((m, f), floor) for m, f in zip(p.molecule_id, p.formula)], dtype=float)
        p = p.assign(score=p.judge_score - delta + lam * np.maximum(lp, floor), origin='proposal')
        p = p[~p.set_index(['molecule_id', 'candidate_key']).index.isin(base.set_index(['molecule_id', 'candidate_key']).index)]
        table = pd.concat([base, p[['molecule_id', 'candidate_key', 'score', 'origin']]], ignore_index=True)
    table = table.sort_values(['molecule_id', 'score', 'candidate_key'], ascending=[True, False, True], kind='stable')
    table['rank'] = table.groupby('molecule_id', sort=True).cumcount() + 1
    return table[table['rank'] <= 25]


def reciprocal(table, answers):
    truth = answers.set_index('molecule_id').answer_key
    hit = table[table.candidate_key.eq(table.molecule_id.map(truth))].groupby('molecule_id')['rank'].min()
    return answers.molecule_id.map(lambda m: 1 / hit[m] if m in hit.index else 0.).to_numpy(dtype=float)


def bootstrap(delta, seed=42, draws=2000):
    if not len(delta):
        return dict(delta=None, ci95=None, n=0)
    rng = np.random.default_rng(seed)
    samples = [float(rng.choice(delta, len(delta), replace=True).mean()) for _ in range(draws)]
    return dict(delta=float(delta.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
        improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()), n=len(delta))


def breakdown(rr, answers):
    frame = answers.assign(rr=rr); out = {'all': dict(n=len(frame), mrr25=float(frame.rr.mean()) if len(frame) else None)}
    for column in GROUPS + ['novelty_proxy']:
        if column in frame:
            out[column] = {str(k): dict(n=len(g), mrr25=float(g.rr.mean())) for k, g in frame.groupby(column, sort=True)}
    return out


def evaluate(baseline, proposals, answers, hypotheses, cfg, runtime=None):
    """Select delta/lambda on calibration, then report once on the report role."""
    cal = answers[answers.role.eq('calibration')]; rep = answers[answers.role.eq('report')]
    grid = [(None, 0.)] + [(d, l) for d in cfg['delta_grid'] for l in cfg['lambda_grid']]
    scores = []
    for d, l in grid:
        sub = proposals[proposals.molecule_id.isin(cal.molecule_id)] if proposals is not None else None
        rr = reciprocal(merged(baseline[baseline.molecule_id.isin(cal.molecule_id)], sub, hypotheses, d, l), cal)
        scores.append(dict(delta=d, lam=l, calibration_mrr25=float(rr.mean()) if len(rr) else 0.))
    # Conservative tie-break: baseline alone, then larger margin, then smaller formula weight.
    best = sorted(scores, key=lambda s: (-round(s['calibration_mrr25'], 9), s['delta'] is not None,
        -(s['delta'] if s['delta'] is not None else math.inf), s['lam']))[0]
    base_rr = reciprocal(merged(baseline[baseline.molecule_id.isin(rep.molecule_id)], None, hypotheses, None, 0.), rep)
    sub = proposals[proposals.molecule_id.isin(rep.molecule_id)] if proposals is not None else None
    new_rr = reciprocal(merged(baseline[baseline.molecule_id.isin(rep.molecule_id)], sub, hypotheses, best['delta'], best['lam']), rep)
    solved = base_rr == 1.
    return dict(selected=best, calibration_grid=scores,
        recall=recall(proposals, answers) if proposals is not None and len(proposals) else {},
        report_baseline=breakdown(base_rr, rep), report_merged=breakdown(new_rr, rep),
        paired_vs_baseline=bootstrap(new_rr - base_rr, cfg['seed'], cfg.get('bootstrap_draws', 2000)),
        damage=dict(molecules_worse=int((new_rr < base_rr).sum()), baseline_rank1=int(solved.sum()),
            baseline_rank1_lost=int((solved & (new_rr < 1.)).sum()), n=len(rep)),
        runtime=runtime or {})


def score_with_judge(judge, proposals, batch=512):
    """Attach judge_score per (molecule, candidate). Invalid rows were already dropped."""
    parts = []
    for mid, g in proposals.groupby('molecule_id', sort=True):
        values = np.concatenate([judge.score(mid, g.smiles.iloc[i:i + batch].tolist()) for i in range(0, len(g), batch)]) if len(g) else []
        parts.append(g.assign(judge_score=values))
    return pd.concat(parts, ignore_index=True) if parts else proposals.assign(judge_score=pd.Series(dtype=float))


def stage_report(cfg, paths, out, stage, proposals, proposers, extra=None, *, bench=None, judge=None):
    """Common tail for every proposer notebook: judge scores, leakage check, four measures."""
    from .class3_bench import Bench, upstream, completed
    from .class3_judge import Judge
    if bench is None:
        bench = Bench(upstream(cfg, paths, 'benchmark'))
    folder = upstream(cfg, paths, 'judge')
    if judge is None:
        judge = Judge(folder)
    proposals, stats = canonical(proposals)
    proposals = score_with_judge(judge, proposals)
    write_stage(out, proposals, proposers, bench)
    answers = bench.answers(); baseline = pd.read_parquet(folder / 'baseline.parquet')
    result = {}
    for name in sorted(proposers):
        runtime = dict(seconds_per_molecule=proposers[name]['seconds'] / max(proposers[name]['molecules'], 1))
        result[name] = evaluate(baseline, proposals[proposals.proposer.eq(name)], answers, bench.hypotheses, cfg, runtime)
        result[name]['labels_used'] = bool(proposers[name].get('uses_labels'))
    from .class3_bench import finite
    io.write_json(Path(out) / 'evaluation.json', finite(result))
    metrics = dict(verdict='MEASURED', proposals=stats, proposers=proposers,
        summary={n: dict(recall_any_absent=r['recall'].get(n, {}).get('absent', {}).get('any'),
            selected=r['selected'], paired=r['paired_vs_baseline'], damage=r['damage']) for n, r in result.items()}, **(extra or {}))
    return completed(out, stage, paths, metrics)
