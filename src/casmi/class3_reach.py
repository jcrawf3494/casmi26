"""exp_120: where class 3 answers are lost (Author: J).

A label-using DIAGNOSTIC on the exp_099 benchmark, never a proposer. For every absent-cohort
molecule (the class 3 proxy) it asks, in order:

1. was the answer proposed by any finished proposer stage, and where does the judge put it among
   the baseline candidates and the other proposals (``recovered_top25`` / ``generated_ranked_out``);
2. if not, would the judge rank the TRUE structure in the top 25 were it proposed
   (``judge_would_rank_out`` means even a perfect generator would not help without a better judge);
3. does the allowed pool hold a close relative at all (``no_close_relative_in_pool``), and did the
   judge's relatives contain it (``relative_not_retrieved``);
4. otherwise, how far is the answer from its best judge relative: maximum-common-substructure atom
   difference (``close_relative_small_change`` vs ``close_relative_large_change``).

Alongside: whether the true formula is among the formula hypotheses, and the formula difference
between the answer and its best judge relative (which transformations a proposer would need).
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io
from . import formula_model as fm

REVISION = 1
BUCKETS = ['recovered_top25', 'generated_ranked_out', 'judge_would_rank_out', 'no_close_relative_in_pool',
           'relative_not_retrieved', 'close_relative_small_change', 'close_relative_large_change']


def formula_delta(answer, relative):
    """'+C6H10O5' style difference answer - relative ('=' if identical)."""
    a, r = fm.parse_formula(answer), fm.parse_formula(relative)
    if a is None or r is None:
        return None
    d = a.astype(int) - r.astype(int)
    if not d.any():
        return '='
    gain = fm.to_formula(np.maximum(d, 0)) if (d > 0).any() else ''
    loss = fm.to_formula(np.maximum(-d, 0)) if (d < 0).any() else ''
    return (f'+{gain}' if gain else '') + (f'-{loss}' if loss else '')


def mcs_change(a_smiles, b_smiles, timeout):
    """Heavy atoms outside the maximum common substructure, summed over both molecules."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    a, b = Chem.MolFromSmiles(a_smiles), Chem.MolFromSmiles(b_smiles)
    if a is None or b is None:
        return None, False
    res = rdFMCS.FindMCS([a, b], timeout=int(timeout), ringMatchesRingOnly=True, completeRingsOnly=True,
                         atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareOrder)
    return int(a.GetNumHeavyAtoms() + b.GetNumHeavyAtoms() - 2 * res.numAtoms), bool(res.canceled)


def bucket(row, threshold, small):
    if row['generated'] and row['merged_position'] <= 25:
        return 'recovered_top25'
    if row['generated']:
        return 'generated_ranked_out'
    if row['judge_rank_if_proposed'] > 25:
        return 'judge_would_rank_out'
    if not row['pool_relative_similarity'] >= threshold:
        return 'no_close_relative_in_pool'
    if not row['judge_relative_similarity'] >= threshold:
        return 'relative_not_retrieved'
    return 'close_relative_small_change' if row['mcs_atom_change'] is not None and row['mcs_atom_change'] <= small else 'close_relative_large_change'


def stage_proposals(cfg, paths):
    from .class3_bench import upstream
    frames, used, missing = [], [], []
    for stage in cfg['stages']:
        try:
            folder = upstream(cfg, paths, stage)
            frame = pd.read_parquet(folder / 'proposals.parquet', columns=['molecule_id', 'candidate_key', 'proposer', 'judge_score'])
        except FileNotFoundError as error:
            missing.append(f'{stage}: {error}'[:160]); continue
        if cfg['deployable_only']:
            info = io.read_json(folder / 'proposers.json')
            frame = frame[frame.proposer.isin([n for n, i in info.items() if i.get('deployable') and not i.get('uses_labels')])]
        frames.append(frame); used.append(stage)
    if not frames:
        raise FileNotFoundError(f'No proposer stage found: {missing}')
    return pd.concat(frames, ignore_index=True), used, missing


def run(cfg, paths, out):
    from tqdm.auto import tqdm
    from .class3_bench import Bench, require_stages, BENCH_FILES, JUDGE_FILES, tanimoto, finite
    from .class3_judge import Judge
    started = time.monotonic(); out = Path(out); t = cfg['exp_id'].replace('_', '')
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',)})
    bench = Bench(runs['benchmark']); judge = Judge(runs['judge'])
    proposals, used, missing = stage_proposals(cfg, paths)
    print('Proposer stages used:', used, '| missing:', missing or 'none', flush=True)
    baseline = pd.read_parquet(runs['judge'] / 'baseline.parquet')
    answers = bench.answers(); absent = answers[answers.cohort.eq('absent')].reset_index(drop=True)
    hyp = bench.hypotheses
    rows = []
    for a in tqdm(absent.itertuples(index=False), total=len(absent), desc='Class 3 reach decomposition', miniters=5, maxinterval=20):
        mid, key = a.molecule_id, a.answer_key
        base = baseline[baseline.molecule_id.eq(mid)]
        truth_score = float(judge.score(mid, [a.smiles])[0])
        judge_rank = int(1 + (base.score.to_numpy() > truth_score).sum()) if np.isfinite(truth_score) else 10 ** 6
        mine = proposals[proposals.molecule_id.eq(mid)]
        hit = mine[mine.candidate_key.eq(key)]
        generated = bool(len(hit))
        if generated:
            s = float(hit.judge_score.max())
            others = mine[mine.candidate_key.ne(key) & ~mine.candidate_key.isin(base.candidate_key)].drop_duplicates('candidate_key')
            position = int(1 + (base.score.to_numpy() > s).sum() + (others.judge_score.to_numpy() > s).sum())
        else:
            position = None
        rel = judge.relatives(mid, limit=cfg['relatives'])
        packed = sd.chemistry(a.smiles)[-1]
        rel_fps = np.stack([sd.chemistry(r)[-1] for r in rel.smiles]) if len(rel) else np.zeros((0, 256), np.uint8)
        sims = tanimoto(packed, rel_fps) if len(rel) else np.zeros(0, np.float32)
        best = int(np.argmax(sims)) if len(sims) else None
        best_smiles = rel.smiles.iat[best] if best is not None else None
        change, canceled = mcs_change(a.smiles, best_smiles, cfg['mcs_timeout']) if best_smiles else (None, False)
        h = hyp[hyp.molecule_id.eq(mid)].sort_values('rank')
        formula_rank = next((int(r) for f, r in zip(h.formula, h['rank']) if f == a.formula), None)
        best_formula = sd.chemistry(best_smiles)[3] if best_smiles else None
        rows.append(dict(molecule_id=mid, role=a.role, ionization=a.ionization, relative_group=a.relative_group,
            generated=generated, generating_proposers=','.join(sorted(hit.proposer.unique())) if generated else '',
            merged_position=position if position is not None else 10 ** 6, judge_rank_if_proposed=judge_rank,
            pool_relative_similarity=float(a.relative_similarity), judge_relative_similarity=float(sims[best]) if best is not None else 0.,
            judge_relative_rank_of_best=int(rel.relative_rank.iat[best]) if best is not None else None,
            judge_relative_top1_similarity=float(sims[0]) if len(sims) else 0.,
            mcs_atom_change=change, mcs_timed_out=canceled, formula_rank=formula_rank,
            formula_delta=formula_delta(a.formula, best_formula) if best_formula else None))
    table = pd.DataFrame(rows)
    table['bucket'] = [bucket(r, cfg['relative_threshold'], cfg['small_change_atoms']) for r in table.to_dict('records')]
    table['formula_in_hypotheses'] = table.formula_rank.notna()
    io.write_frame(out / f'{t}_reach.parquet', table)
    summary = summarize(table, cfg)
    io.write_json(out / f'{t}_summary.json', finite(summary))
    print_summary(summary)
    metrics = dict(verdict='MEASURED', stages_used=used, stages_missing=missing, absent_molecules=len(table),
                   seconds=time.monotonic() - started, **summary)
    return metrics


def summarize(table, cfg):
    def shares(frame):
        n = len(frame)
        return dict(n=n, **{b: float((frame.bucket == b).mean()) if n else None for b in BUCKETS})
    out = dict(buckets=shares(table), by_role={r: shares(g) for r, g in table.groupby('role', sort=True)},
               by_relative_group={r: shares(g) for r, g in table.groupby('relative_group', sort=True)})
    out['formula_in_hypotheses'] = float(table.formula_in_hypotheses.mean()) if len(table) else None
    out['formula_top1'] = float((table.formula_rank == 1).mean()) if len(table) else None
    out['judge_top1_if_proposed'] = float((table.judge_rank_if_proposed == 1).mean()) if len(table) else None
    out['judge_top25_if_proposed'] = float((table.judge_rank_if_proposed <= 25).mean()) if len(table) else None
    close = table[table.judge_relative_similarity >= cfg['relative_threshold']]
    out['close_relative_mcs_change'] = {str(k): int(v) for k, v in close.mcs_atom_change.fillna(-1).astype(int).clip(upper=20).value_counts().sort_index().items()}
    missed = table[table.bucket.isin(['close_relative_small_change', 'close_relative_large_change'])]
    out['missed_close_relative_formula_deltas'] = dict(Counter(missed.formula_delta.dropna()).most_common(cfg['top_deltas']))
    # Ceiling read: what share a perfect proposer of each kind could add, given the judge.
    out['ceiling_small_change'] = float(((table.bucket == 'close_relative_small_change')).mean()) if len(table) else None
    return out


def print_summary(summary):
    rows = [dict(scope='all', **summary['buckets'])]
    rows += [dict(scope=f'role={k}', **v) for k, v in summary['by_role'].items()]
    rows += [dict(scope=f'relative={k}', **v) for k, v in summary['by_relative_group'].items()]
    frame = pd.DataFrame(rows)
    print('Where absent-cohort answers end up (shares of molecules; buckets are exclusive, in this order):', flush=True)
    print(frame.to_string(index=False, float_format=lambda x: f'{x:.3f}'), flush=True)
    print(f"Judge would rank the TRUE answer: top-1 {summary['judge_top1_if_proposed']:.3f}, top-25 {summary['judge_top25_if_proposed']:.3f} "
          f"| true formula in hypotheses {summary['formula_in_hypotheses']:.3f} (top-1 {summary['formula_top1']:.3f})", flush=True)
    print('MCS atom change to the best judge relative (close relatives only, 20 = 20+, -1 = no result):',
          summary['close_relative_mcs_change'], flush=True)
    print('Most common formula differences among missed close-relative answers:', summary['missed_close_relative_formula_deltas'], flush=True)
