"""exp_128/129: the exp_121 mined edits on the 0.481 baseline (Author: J).

exp_121 mined 174,664 substituent swaps from allowed pool structures and, applied to the judge's
top 20 relatives, reached 0.236 of absent-cohort answers (edit020: 0.100) with the best report
delta of any proposer (+0.033). This module carries that proposer to the leaderboard.

exp_128 (Colab) reads only files already on disk in the exp_101 and exp_121 runs:

1. a paired bootstrap of the per-molecule report difference, mined_edit minus edit020, each at
   its own calibration-selected margin;
2. the absent-cohort hits split into homologs of their pool seed (chain length, or a methyl,
   hydroxyl or methoxy in place of an H) and everything else, with a Murcko scaffold check;
3. a replay of the Kaggle insertion rule (``qwen_pilot.insert_proposals``, the exp_101 tail rule)
   on the judge's lists, with its margin chosen on calibration, leader protected and open.

It then publishes the library and the chosen rule as the private Dataset ``casmi26-mined-edits-v1``.

exp_129 (Kaggle) reproduces the baseline, then per test molecule: the exp_100 judge (from the
exp_112 package) encodes the spectra and picks 20 relatives, the mined library proposes (CPU
workers, deadline-guarded), the judge scores, and the tail rule inserts. Before submission.csv is
written it prints how many lists changed and how far ranks moved, next to the runtime and the
remaining budget, and it refuses to write a file when almost nothing changed.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
PROPOSER = 'mined_edit'
MANIFEST = 'exp128_mined_pilot.json'
LIBRARY = 'exp128_edit_library.parquet'
HARD_LIMIT_SECONDS = 9 * 3600
# The exp_121 settings the proposer needs at inference; copied into the package unchanged.
MINED_KEYS = ('seeds', 'ppm', 'max_sub_atoms', 'min_context_atoms', 'two_step_top', 'two_step_penalty',
              'two_step_seeds', 'max_products_per_seed', 'seed_rank_weight', 'limit')
HOMOLOG_STEPS = {'chain_length', 'methyl_for_h', 'alkyl_for_h', 'hydroxyl_for_h', 'methoxy_for_h', 'o_methylation'}


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


# --------------------------------------------------------------------------- homolog split

def substituent_kind(sub):
    """H, alkyl (acyclic saturated carbon, methyl included), OH, OMe or other."""
    from .mined_edits import H_SUB, _rdkit
    if sub == H_SUB:
        return 'H'
    Chem = _rdkit()
    mol = Chem.MolFromSmiles(str(sub))
    if mol is None:
        return 'other'
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 0]
    single = all(b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds())
    if heavy and single and all(a.GetAtomicNum() == 6 and not a.IsInRing() for a in heavy):
        return 'methyl' if len(heavy) == 1 else 'alkyl'
    text = Chem.MolToSmiles(mol)
    for kind, pattern in (('OH', 'O[*:1]'), ('OMe', 'CO[*:1]')):
        if text == Chem.MolToSmiles(Chem.MolFromSmiles(pattern)):
            return kind
    return 'other'


def step_kind(sub_a, sub_b):
    """One swap's class; anything not listed is 'other'."""
    a, b = substituent_kind(sub_a), substituent_kind(sub_b)
    pair = frozenset((a, b))
    if pair <= {'methyl', 'alkyl'}:
        return 'chain_length'
    table = {frozenset(('H', 'methyl')): 'methyl_for_h', frozenset(('H', 'alkyl')): 'alkyl_for_h',
             frozenset(('H', 'OH')): 'hydroxyl_for_h', frozenset(('H', 'OMe')): 'methoxy_for_h',
             frozenset(('OH', 'OMe')): 'o_methylation'}
    return table.get(pair, 'other')


def plan_steps(plan):
    """'env:a>b' or 'env:a>b | env:c>d' -> [(env, a, b), ...]. Atom symbols carry no colon."""
    steps = []
    for part in str(plan).split(' | '):
        env, rest = part.split(':', 1)
        a, b = rest.split('>', 1)
        steps.append((env, a, b))
    return steps


def classify(plan):
    kinds = [step_kind(a, b) for _, a, b in plan_steps(plan)]
    return dict(steps=len(kinds), step_kinds='+'.join(kinds), homolog=all(k in HOMOLOG_STEPS for k in kinds))


def generic_scaffold(smiles):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
    except Exception:
        return None


def _plan_chunk(args):
    """Re-run exp_121's proposer for hit molecules; return the plan that made the answer."""
    from .mined_edits import _SHARED, propose
    from . import sprint_data as sd
    items, cfg = args
    out = []
    for mid, mass, seeds, answer_key in items:
        found = None
        for p in propose(seeds, mass, _SHARED['library'], cfg):
            try:
                key = sd.chemistry(p['smiles'])[0]
            except (ValueError, TypeError):
                continue
            if key == answer_key:
                found = dict(p, seed=seeds[p['seed_rank']]); break
        out.append((mid, found))
    return out


def homolog_split(bench, judge, proposals, merged_ranks, library, cfg):
    """Absent-cohort answers the proposer reached, by how far they are from their seed."""
    from .mined_edits import _SHARED, _map
    answers = bench.answers()
    absent = answers[answers.cohort.eq('absent')].set_index('molecule_id')
    reached = proposals[proposals.molecule_id.isin(absent.index)]
    reached = reached[reached.candidate_key.eq(reached.molecule_id.map(absent.answer_key))]
    reached = reached.sort_values('proposer_rank').drop_duplicates('molecule_id')
    items = [(m, float(bench.mass[m]), judge.relatives(m, limit=cfg['seeds']).smiles.tolist(), absent.at[m, 'answer_key'])
             for m in reached.molecule_id]
    _SHARED['library'] = library
    jobs = [(items[k:k + 2], cfg) for k in range(0, len(items), 2)]
    found = dict(r for part in _map(_plan_chunk, jobs, cfg['workers'], 'Re-derive plans of reached answers') for r in part)
    rows = []
    for r in reached.itertuples(index=False):
        hit = found.get(r.molecule_id)
        row = dict(molecule_id=r.molecule_id, role=absent.at[r.molecule_id, 'role'],
                   novelty_proxy=absent.at[r.molecule_id, 'novelty_proxy'] if 'novelty_proxy' in absent else None,
                   proposer_rank=int(r.proposer_rank), merged_rank=merged_ranks.get(r.molecule_id),
                   answer=absent.at[r.molecule_id, 'smiles'] if 'smiles' in absent else r.smiles)
        if hit is None:
            row.update(plan=None, steps=None, step_kinds='not_reproduced', homolog=None, seed=None, same_scaffold=None)
        else:
            row.update(plan=hit['plan'], seed=hit['seed'], seed_rank=int(hit['seed_rank']), **classify(hit['plan']))
            a, s = generic_scaffold(row['answer']), generic_scaffold(hit['seed'])
            row['same_scaffold'] = bool(a is not None and a == s)
        rows.append(row)
    table = pd.DataFrame(rows, columns=['molecule_id', 'role', 'novelty_proxy', 'proposer_rank', 'merged_rank', 'answer', 'plan',
                                        'seed', 'seed_rank', 'steps', 'step_kinds', 'homolog', 'same_scaffold'])

    def summary(t):
        known = t[t.homolog.notna()]
        return dict(n=len(t), reproduced=len(known), homolog=int(known.homolog.astype(bool).sum()),
                    other=int((~known.homolog.astype(bool)).sum()),
                    same_generic_scaffold=int(known.same_scaffold.astype(bool).sum()),
                    step_kinds=known.step_kinds.value_counts().to_dict())
    groups = {'all_roles_any_rank': table, 'report_any_rank': table[table.role.eq('report')],
              'report_merged_top25': table[table.role.eq('report') & table.merged_rank.notna()],
              'report_merged_rank1': table[table.role.eq('report') & table.merged_rank.eq(1)]}
    return table, {k: summary(v) for k, v in groups.items()}


# --------------------------------------------------------------------------- tail-rule replay

def tail_merged(baseline, proposals, hypotheses, delta, lam, floor, protect_leader):
    """The Kaggle rule on the judge's lists: top 25 baseline, proposals inserted by insert_proposals."""
    from .qwen_pilot import insert_proposals
    prior = hypotheses.set_index(['molecule_id', 'formula']).log_prior
    props = proposals.assign(log_prior=[float(prior.get((m, f), floor)) for m, f in zip(proposals.molecule_id, proposals.formula)])
    groups = {m: g for m, g in props.groupby('molecule_id', sort=True)}
    parts = []
    for mid, g in baseline.groupby('molecule_id', sort=True):
        g = g.sort_values('rank').head(25)
        if delta is None or len(g) < 2 or mid not in groups:
            parts.append(g[['molecule_id', 'candidate_key', 'rank']].assign(origin='baseline'))
            continue
        ranked = insert_proposals(g, groups[mid], delta, lam, floor, protect_leader)
        parts.append(ranked[['molecule_id', 'candidate_key', 'rank', 'origin']])
    return pd.concat(parts, ignore_index=True)


def _changed(table, baseline):
    base = baseline.sort_values(['molecule_id', 'rank']).groupby('molecule_id').head(25)
    before = base.groupby('molecule_id').candidate_key.apply(list)
    after = table.sort_values(['molecule_id', 'rank']).groupby('molecule_id').candidate_key.apply(list)
    changed = [m for m in after.index if after[m] != before.get(m)]
    leaders = [m for m in after.index if after[m][:1] != before.get(m, [])[:1]]
    return len(changed), len(leaders), len(after)


def tail_replay(baseline, proposals, answers, hypotheses, cfg, protect_leader):
    """Choose delta/lambda for the tail rule on calibration, report once (same tie-break as exp_100)."""
    import math
    from .class3_eval import reciprocal, bootstrap, breakdown
    from tqdm.auto import tqdm
    floor = cfg['formula_floor']
    cal = answers[answers.role.eq('calibration')]; rep = answers[answers.role.eq('report')]
    grid = [(None, 0.)] + [(d, l) for d in cfg['delta_grid'] for l in cfg['lambda_grid']]
    cb = baseline[baseline.molecule_id.isin(cal.molecule_id)]; cp = proposals[proposals.molecule_id.isin(cal.molecule_id)]
    scores = []
    for d, l in tqdm(grid, desc=f'Tail rule grid (protect_leader={protect_leader})', miniters=5, maxinterval=20):
        rr = reciprocal(tail_merged(cb, cp, hypotheses, d, l, floor, protect_leader), cal)
        scores.append(dict(delta=d, lam=l, calibration_mrr25=float(rr.mean()) if len(rr) else 0.))
    best = sorted(scores, key=lambda s: (-round(s['calibration_mrr25'], 9), s['delta'] is not None,
                                         -(s['delta'] if s['delta'] is not None else math.inf), s['lam']))[0]
    rb = baseline[baseline.molecule_id.isin(rep.molecule_id)]; rp = proposals[proposals.molecule_id.isin(rep.molecule_id)]
    base_table = tail_merged(rb, rp, hypotheses, None, 0., floor, protect_leader)
    new_table = tail_merged(rb, rp, hypotheses, best['delta'], best['lam'], floor, protect_leader)
    a, b = reciprocal(base_table, rep), reciprocal(new_table, rep)
    changed, leaders, lists = _changed(new_table, rb)
    solved = a == 1.
    return dict(protect_leader=protect_leader, selected=best, calibration_grid=scores,
                report_baseline=breakdown(a, rep), report_new=breakdown(b, rep), paired=bootstrap(b - a, cfg['seed'], cfg['bootstrap_draws']),
                rank1_lost=int((solved & (b < 1.)).sum()), baseline_rank1=int(solved.sum()), worse=int((b < a).sum()),
                better=int((b > a).sum()), changed_lists=changed, changed_leaders=leaders, lists=lists,
                changed_fraction=changed / max(lists, 1)), b - a


# --------------------------------------------------------------------------- exp_128 (Colab)

def analyse(cfg, paths, out):
    """The three read-only analyses; returns (metrics, library, exp_121 config)."""
    from .class3_bench import Bench, require_stages, BENCH_FILES, JUDGE_FILES
    from .class3_judge import Judge
    from .class3_eval import merged, reciprocal, bootstrap, breakdown
    from .mined_edits import Library
    out = Path(out); t = tag(cfg)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',),
                                       'edits': ('proposals.parquet', 'evaluation.json'),
                                       'mined_edits': ('proposals.parquet', 'evaluation.json', 'config.json')})
    bench = Bench(runs['benchmark']); judge = Judge(runs['judge'])
    answers = bench.answers(); rep = answers[answers.role.eq('report')]; hyp = bench.hypotheses
    baseline = pd.read_parquet(runs['judge'] / 'baseline.parquet')
    mcfg = io.read_json(runs['mined_edits'] / 'config.json')
    lib_path = runs['mined_edits'] / f"{mcfg['exp_id'].replace('_', '')}_edit_library.parquet"
    lib = pd.read_parquet(lib_path)
    props = {}; selected = {}
    for name, stage in ((PROPOSER, 'mined_edits'), ('edit020', 'edits')):
        p = pd.read_parquet(runs[stage] / 'proposals.parquet')
        props[name] = p[p.proposer.eq(name)]
        selected[name] = io.read_json(runs[stage] / 'evaluation.json')[name]['selected']
    # 1. Paired bootstrap on report molecules, each proposer at its own calibrated margin.
    rb = baseline[baseline.molecule_id.isin(rep.molecule_id)]
    rr = {}; tables = {}
    for name, p in props.items():
        s = selected[name]
        tables[name] = merged(rb, p[p.molecule_id.isin(rep.molecule_id)], hyp, s['delta'], s['lam'])
        rr[name] = reciprocal(tables[name], rep)
    rr['baseline'] = reciprocal(merged(rb, None, hyp, None, 0.), rep)
    recorded = io.read_json(runs['mined_edits'] / 'evaluation.json')[PROPOSER]['paired_vs_baseline']['delta']
    if not np.isclose(float((rr[PROPOSER] - rr['baseline']).mean()), recorded, atol=1e-9):
        raise ValueError('Replay of exp_121 report delta differs; check the benchmark/judge/mined_edits paths')
    diff = rr[PROPOSER] - rr['edit020']
    per = rep[['molecule_id', 'cohort', 'novelty_proxy']].assign(baseline_rr=rr['baseline'], edit020_rr=rr['edit020'], mined_rr=rr[PROPOSER])
    io.write_frame(out / f'{t}_paired_per_molecule.parquet', per)
    paired = dict(mined_minus_edit020=bootstrap(diff, cfg['seed'], cfg['bootstrap_draws']),
                  by_cohort={c: bootstrap(diff[per.cohort.eq(c).to_numpy()], cfg['seed'], cfg['bootstrap_draws'])
                             for c in sorted(per.cohort.unique())},
                  selected=selected, mined_report=breakdown(rr[PROPOSER], rep), edit020_report=breakdown(rr['edit020'], rep))
    # 2. Homolog split of absent-cohort answers reached by the proposer.
    m = tables[PROPOSER]; truth = rep.set_index('molecule_id').answer_key
    hit = m[m.candidate_key.eq(m.molecule_id.map(truth))].groupby('molecule_id')['rank'].min()
    run_cfg = {k: mcfg[k] for k in MINED_KEYS}
    split_cfg = dict(run_cfg, workers=cfg['workers'])
    library = Library(lib, run_cfg['two_step_top'])
    table, split = homolog_split(bench, judge, props[PROPOSER], hit.to_dict(), library, split_cfg)
    io.write_frame(out / f'{t}_absent_hits.parquet', table)
    # 3. The Kaggle rule replayed on the judge's lists.
    canon = props[PROPOSER]
    replay = {}; per_rule = {}
    for protect in (True, False):
        replay[f'protect_leader_{protect}'], per_rule[protect] = tail_replay(baseline, canon, answers, hyp, cfg, protect)
    io.write_frame(out / f'{t}_tail_replay_per_molecule.parquet',
                   rep[['molecule_id', 'cohort', 'novelty_proxy']].assign(delta_protected=per_rule[True], delta_open=per_rule[False]))
    metrics = dict(verdict='ANALYSED', paired=paired, homolog_split=split, tail_replay=replay,
                   source_paths={k: str(v) for k, v in runs.items()}, library_file=str(lib_path), library_rows=len(lib))
    io.write_json(out / f'{t}_analysis.json', metrics)
    print_analysis(metrics)
    return metrics, lib, run_cfg


def print_analysis(m):
    p = m['paired']['mined_minus_edit020']
    print(f"1. Paired, report n={p['n']}: mined_edit minus edit020 = {p['delta']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]; "
          f"mined better on {p['improved']}, worse on {p['worsened']}", flush=True)
    for c, r in m['paired']['by_cohort'].items():
        print(f"   {c}: {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] n={r['n']}", flush=True)
    print('2. Absent-cohort answers reached, homolog of the seed vs other swap:', flush=True)
    print(pd.DataFrame(m['homolog_split']).T.to_string(), flush=True)
    print('3. Kaggle tail rule on the judge lists (report, margin chosen on calibration):', flush=True)
    rows = [dict(rule=k, delta=r['selected']['delta'], lam=r['selected']['lam'], report_delta=r['paired']['delta'],
                 ci95=r['paired']['ci95'], rank1_lost=r['rank1_lost'], changed_lists=r['changed_lists'],
                 changed_leaders=r['changed_leaders'], lists=r['lists']) for k, r in m['tail_replay'].items()]
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION:
        raise ValueError(f'Incomplete mined-edits package or another revision (need {REVISION})')
    if manifest.get('rdkit') != '2026.03.3' or manifest.get('proposer') != PROPOSER:
        raise ValueError('Unexpected RDKit or proposer')
    missing = [k for k in MINED_KEYS if k not in manifest.get('mined', {})]
    for rule in ('protect_leader_True', 'protect_leader_False'):
        if not {'delta', 'lam', 'formula_floor'} <= set(manifest.get('policy', {}).get(rule, {})):
            missing.append(rule)
    if missing:
        raise ValueError(f'Mined-edits manifest lacks {missing}')
    if not (folder / LIBRARY).is_file():
        raise FileNotFoundError(folder / LIBRARY)
    return manifest


def unpack(source, work):
    from .edit_pilot import unpack_pilot
    source = Path(source); found = list(source.rglob(MANIFEST))
    if len(found) == 1 and not any(source.rglob('*.zip')):
        return found[0].parent
    return unpack_pilot(source, work, manifest=MANIFEST, folder='exp129_mined_input')


def package(cfg, paths, out, code):
    """exp_128: analyses, then the library and chosen rule as a private Kaggle Dataset."""
    out = Path(out)
    metrics, lib, run_cfg = analyse(cfg, paths, out)
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    io.write_frame(folder / LIBRARY, lib)
    policy = {}
    for rule, r in metrics['tail_replay'].items():
        policy[rule] = dict(delta=r['selected']['delta'], lam=r['selected']['lam'], formula_floor=cfg['formula_floor'],
                            report_delta=r['paired']['delta'], report_ci95=r['paired']['ci95'], rank1_lost=r['rank1_lost'],
                            report_changed_fraction=r['changed_fraction'])
    io.write_json(folder / MANIFEST, dict(complete=True, revision=REVISION, rdkit='2026.03.3', proposer=PROPOSER,
        mined=run_cfg, policy=policy, library_rows=len(lib), code=code, source_paths=metrics['source_paths'],
        predicted_lb=cfg['predicted_lb'],
        validation='exp_099 development benchmark, judge lists; the 0.481 lists are not the judge lists.'))
    validate_package(folder)
    publication = dict(verdict='NOT_PUBLISHED')
    usable = [r for r in policy.values() if r['delta'] is not None]
    if not usable:
        print('Calibration chose "leave the baseline alone" for both rules: nothing worth packaging.', flush=True)
    elif cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp121 mined edits')
    io.write_json(out / f'{tag(cfg)}_publication.json', publication)
    metrics.update(package=str(folder), policy=policy, publication=publication)
    return metrics


# --------------------------------------------------------------------------- exp_129 (Kaggle)

_WORKER = {}


def _init_worker(lib, cfg):
    from .mined_edits import Library
    _WORKER['library'] = Library(lib, cfg['two_step_top']); _WORKER['cfg'] = cfg


def _propose_one(item):
    """Proposals for one molecule with metric keys and packed fingerprints, all on the CPU worker."""
    from . import sprint_data as sd
    from .mined_edits import propose
    mid, mass, seeds = item
    started = time.monotonic()
    try:
        rows, invalid = [], 0
        for p in propose(seeds, mass, _WORKER['library'], _WORKER['cfg']):
            try:
                key, smi, _, formula, _, fp = sd.chemistry(p['smiles'])
            except (ValueError, TypeError):
                invalid += 1; continue
            rows.append((smi, key, formula, fp, p['proposer_score']))
        return mid, rows, invalid, time.monotonic() - started, ''
    except Exception as error:
        return mid, None, 0, time.monotonic() - started, f'{type(error).__name__}: {error}'[:300]


def propose_all(items, lib, cfg, workers, deadline):
    """Spawned workers (CUDA is live in the parent); molecules not finished by the deadline get nothing."""
    import multiprocessing as mp
    from tqdm.auto import tqdm
    done, stopped = {}, False
    pool = mp.get_context('spawn').Pool(workers, initializer=_init_worker, initargs=(lib, cfg))
    try:
        for r in tqdm(pool.imap_unordered(_propose_one, items, chunksize=1), total=len(items),
                      desc='Mined-edit proposals (CPU workers)', miniters=5, maxinterval=20):
            done[r[0]] = r
            if time.monotonic() > deadline:
                stopped = True; break
    finally:
        pool.terminate(); pool.join()
    return done, stopped


def score_packed(models, z, packed, device):
    """edit_pilot.score_candidates from already packed fingerprints (no second RDKit pass)."""
    import torch
    if not len(packed):
        return np.zeros(0)
    fp = torch.as_tensor(np.unpackbits(np.stack(packed), axis=-1).astype(np.float32), device=device)
    with torch.inference_mode():
        return np.mean([(m.candidates(fp) @ torch.tensor(np.asarray(z[j]), dtype=torch.float32, device=device)).cpu().numpy() / c['temperature']
                        for j, (_, m, c) in enumerate(models)], axis=0)


def rank_moves(before, after):
    """Baseline candidates whose slot changed (pushed out counts) and their total slot shift."""
    pos = {k: i for i, k in enumerate(after)}
    moved = shift = out = 0
    for i, k in enumerate(before):
        j = pos.get(k)
        if j is None:
            out += 1; moved += 1; shift += len(after) - i
        elif j != i:
            moved += 1; shift += abs(j - i)
    return moved, shift, out


def apply_to_baseline(edit_folder, mined_folder, baseline, test, cfg, out, started, deadline):
    """Mined edits for every molecule; any failure keeps that molecule's baseline list."""
    from tqdm.auto import tqdm
    from .edit_pilot import LiveJudge, metric_clean, validate_package as validate_edits
    from .qwen_pilot import insert_proposals
    from .metric import smiles_to_inchikey14
    from .class3_bench import formula_hypotheses
    t0 = time.monotonic(); out = Path(out); t = tag(cfg)
    edit_policy = validate_edits(edit_folder)['policy']; manifest = validate_package(mined_folder)
    rule = dict(manifest['policy'][f"protect_leader_{bool(cfg['protect_leader'])}"])
    # exp_138 only: the margin ladder sets delta (and optionally lambda) per submission from CONFIG.
    # Absent these keys the packaged, calibration-chosen rule is used unchanged (exp_129).
    if cfg.get('delta_override') is not None:
        rule.update(delta=float(cfg['delta_override']), source='CONFIG delta_override')
        if cfg.get('lambda_override') is not None:
            rule['lam'] = float(cfg['lambda_override'])
    if rule['delta'] is None:
        raise RuntimeError('exp_128 calibration chose "leave the baseline alone" for this rule; nothing to submit')
    mcfg = manifest['mined']; floor = rule['formula_floor']
    judge = LiveJudge(Path(edit_folder), test, cfg['device'], cfg['pool_batch'])
    model = fcfg = None
    if rule['lam']:
        import torch
        from .formula_model import scorer_model, feature_width
        fcfg = io.read_json(Path(edit_folder) / 'formula_config.json')
        model = scorer_model(fcfg['formula_hidden'], feature_width()).to(cfg['device'])
        model.load_state_dict(torch.load(Path(edit_folder) / 'formula_scorer.pt', map_location=cfg['device'], weights_only=True)); model.eval()
    lib = pd.read_parquet(Path(mined_folder) / LIBRARY)
    load_seconds = time.monotonic() - t0
    base = baseline.drop_duplicates('molecule_id').set_index('molecule_id')
    # Phase 1 (GPU): query vector and the 20 relatives, exactly as exp_121 seeded from the judge.
    state = {}
    for mid in tqdm(sorted(base.index), desc='Judge: encode and relatives', miniters=5, maxinterval=20):
        original = [s for s in str(base.at[mid, 'smiles']).split(';') if s]
        control = metric_clean(original) or ['']
        s = dict(original=original, control=control, status='NO_ACCEPTED_SPECTRA', accepted_spectra=0, detail='')
        state[mid] = s
        if len(control) < 2:
            s['status'] = 'BASELINE_TOO_SHORT'; continue
        if mid not in judge.view.groups:
            continue
        try:
            rows = judge.view.groups[mid]; s['accepted_spectra'] = len(rows); s['rows'] = rows
            masses = pd.to_numeric(judge.view.spec.loc[rows, 'neutral_mass'], errors='coerce').dropna()
            mass = float(masses.median()) if len(masses) else np.nan
            if not np.isfinite(mass):
                s['status'] = 'NO_NEUTRAL_MASS'; continue
            s.update(mass=mass, z=judge.encode(mid))
            s['seeds'] = judge.relatives(s['z'], mass, dict(seeds=mcfg['seeds'], relative_band_da=edit_policy['relative_band_da']))
            s['status'] = 'SEEDED' if s['seeds'] else 'NO_RELATIVES'
        except Exception as error:
            s.update(status='JUDGE_ERROR', detail=f'{type(error).__name__}: {error}'[:300])
    judge_seconds = time.monotonic() - t0 - load_seconds
    # Phase 2 (CPU): the proposer, deadline-guarded. Reserve time to score and write.
    items = [(m, s['mass'], s['seeds']) for m, s in state.items() if s['status'] == 'SEEDED']
    propose_deadline = min(deadline, started + HARD_LIMIT_SECONDS) - float(cfg['reserve_seconds'])
    p0 = time.monotonic()
    done, stopped = propose_all(items, lib, mcfg, int(cfg['workers']), propose_deadline)
    propose_seconds = time.monotonic() - p0
    # Phase 3 (GPU): judge scores and the tail rule.
    results, records, generated = [], [], []
    for mid in tqdm(sorted(base.index), desc='Judge scores and insertion', miniters=5, maxinterval=20):
        s = state[mid]; control = s['control']; final = control
        record = dict(molecule_id=mid, status=s['status'], accepted_spectra=s['accepted_spectra'], seeds=len(s.get('seeds') or []),
                      proposals=0, invalid=0, inserted=0, propose_seconds=np.nan, top_proposal='', top_adjusted=np.nan,
                      baseline_best_score=np.nan, baseline_slots=len(s['original']), control_slots=len(control), detail=s['detail'])
        if s['status'] == 'SEEDED':
            r = done.get(mid)
            if r is None:
                record['status'] = 'BUDGET_STOPPED'
            elif r[1] is None:
                record.update(status='PROPOSER_ERROR', detail=r[4], propose_seconds=r[3])
            else:
                try:
                    _, rows, invalid, seconds, _ = r
                    record.update(invalid=invalid, propose_seconds=seconds)
                    p = pd.DataFrame([dict(molecule_id=mid, smiles=a, candidate_key=k, formula=f, proposer_score=sc) for a, k, f, _, sc in rows],
                                     columns=['molecule_id', 'smiles', 'candidate_key', 'formula', 'proposer_score'])
                    fps = [x[3] for x in rows]
                    p['judge_score'] = score_packed(judge.models, s['z'], fps, judge.device)
                    p = p.drop_duplicates('candidate_key')
                    if model is not None and len(p):
                        h = formula_hypotheses(model, judge.view, {mid: s['rows']}, {mid: s['mass']}, fcfg, cfg['device'])
                        prior = h.set_index('formula').log_prior
                        p['log_prior'] = [float(prior.get(f, floor)) for f in p.formula]
                    else:
                        p['log_prior'] = floor
                    b = pd.DataFrame(dict(molecule_id=mid, smiles=control, candidate_key=[smiles_to_inchikey14(x) for x in control],
                                          score=judge.score(s['z'], control)))
                    ranked = insert_proposals(b, p, rule['delta'], rule['lam'], floor, bool(cfg['protect_leader']))
                    final = ranked.smiles.tolist()
                    adjusted = p.judge_score - rule['delta'] + rule['lam'] * np.maximum(p.log_prior, floor)
                    best = int(np.argmax(adjusted.to_numpy())) if len(p) else None
                    record.update(status='COMPLETE', proposals=len(p), inserted=int(ranked.origin.ne('baseline').sum()),
                                  baseline_best_score=float(b.score.max()),
                                  top_proposal=p.smiles.iloc[best] if best is not None else '',
                                  top_adjusted=float(adjusted.iloc[best]) if best is not None else np.nan)
                    generated.append(p.assign(adjusted=adjusted, inserted=p.candidate_key.isin(set(ranked.loc[ranked.origin.ne('baseline'), 'candidate_key']))))
                except Exception as error:
                    final = control
                    record.update(status='INSERT_ERROR', proposals=0, inserted=0, detail=f'{type(error).__name__}: {error}'[:300])
        if cfg['protect_leader'] and final[0] != control[0]:
            raise AssertionError('Protected baseline leader changed')
        keys = [smiles_to_inchikey14(x) for x in final]
        parsed = [k for k in keys if k is not None]
        if len(final) > 25 or len(set(parsed)) != len(parsed):
            raise ValueError('Final list is not unique/within 25')
        moved, shift, pushed = rank_moves(control, final)
        record.update(list_changed=final != s['original'], leader_changed=final[0] != control[0], ranks_moved=moved,
                      rank_shift=shift, pushed_out=pushed, slots=len(final))
        records.append(record); results.append(dict(molecule_id=mid, smiles=';'.join(final)))
    execution = pd.DataFrame(records)
    io.write_frame(out / f'{t}_mined_execution.parquet', execution)
    if generated:
        io.write_frame(out / f'{t}_mined_proposals.parquet', pd.concat(generated, ignore_index=True))
    if len(execution) != len(base) or execution.molecule_id.duplicated().any():
        raise RuntimeError('Incomplete cohort')
    ok = execution.status.eq('COMPLETE')
    result = dict(molecules=len(base), proposed_molecules=int(ok.sum()), proposed_fraction=float(ok.mean()) if len(base) else 0.,
                  molecules_with_proposals=int(execution.proposals.gt(0).sum()), proposals=int(execution.proposals.sum()),
                  changed_lists=int(execution.list_changed.sum()), changed_leaders=int(execution.leader_changed.sum()),
                  molecules_with_insertions=int(execution.inserted.gt(0).sum()), inserted=int(execution.inserted.sum()),
                  ranks_moved=int(execution.ranks_moved.sum()), rank_shift=int(execution.rank_shift.sum()),
                  pushed_out=int(execution.pushed_out.sum()),
                  fallback_counts=execution[~ok].status.value_counts().to_dict(),
                  errors=execution[execution.detail.ne('')].detail.value_counts().head(10).to_dict(),
                  budget_stopped=int(execution.status.eq('BUDGET_STOPPED').sum()), propose_stopped_by_deadline=stopped,
                  seconds_per_proposed_molecule=float(execution.loc[ok, 'propose_seconds'].mean()) if ok.any() else None,
                  load_seconds=load_seconds, judge_seconds=judge_seconds, propose_seconds=propose_seconds,
                  score_seconds=time.monotonic() - t0 - load_seconds - judge_seconds - propose_seconds,
                  seconds=time.monotonic() - t0, workers=int(cfg['workers']), rule=rule, protect_leader=bool(cfg['protect_leader']))
    io.write_json(out / f'{t}_mined_participation.json', result)
    return pd.DataFrame(results), result


def print_report(report, baseline_seconds, started, cfg):
    """The lines J reads before the file exists: what changed, and the clock."""
    elapsed = time.monotonic() - started
    n = report['molecules']
    print('=' * 100, flush=True)
    print(f"MINED EDITS CHANGED {report['changed_lists']} OF {n} LISTS ({report['changed_lists'] / max(n, 1):.1%}); "
          f"{report['changed_leaders']} new leaders; {report['inserted']} proposals inserted into "
          f"{report['molecules_with_insertions']} lists; {report['ranks_moved']} baseline ranks moved "
          f"(total shift {report['rank_shift']} slots, {report['pushed_out']} pushed out of the 25).", flush=True)
    print(f"Proposer ran for {report['proposed_molecules']}/{n} molecules; fallbacks {report['fallback_counts']}", flush=True)
    print(f"If the changed-list count is near zero, this submission is not worth a slot and the integration needs fixing: "
          f"the run stops here, without writing submission.csv, below {cfg['min_changed_fraction']:.0%} changed lists "
          f"or {cfg['min_proposed_fraction']:.0%} molecules proposed.", flush=True)
    print(f"RUNTIME: baseline {baseline_seconds / 3600:.2f} h, judge load {report['load_seconds'] / 60:.1f} min, "
          f"encode+relatives {report['judge_seconds'] / 60:.1f} min, proposals {report['propose_seconds'] / 60:.1f} min on "
          f"{report['workers']} CPU workers ({report['seconds_per_proposed_molecule'] or 0:.1f} s/molecule per worker), "
          f"scoring {report['score_seconds'] / 60:.1f} min. Total {elapsed / 3600:.2f} h of the 9 h limit; "
          f"{(HARD_LIMIT_SECONDS - elapsed) / 3600:.2f} h remain (own deadline {cfg['maximum_seconds'] / 3600:.1f} h).", flush=True)
    print('=' * 100, flush=True)


def canary(report, cfg):
    """Refuse to write submission.csv when the run would score as the baseline under another name."""
    n = max(report['molecules'], 1)
    if report['proposed_fraction'] < float(cfg['min_proposed_fraction']):
        raise RuntimeError(f"NOT WORTH A SLOT: the proposer ran for only {report['proposed_molecules']} of {report['molecules']} "
                           f"molecules (minimum {cfg['min_proposed_fraction']:.0%}); fallbacks {report['fallback_counts']}, "
                           f"errors {report['errors']}. The integration needs fixing; no submission.csv was written.")
    if report['changed_lists'] / n < float(cfg['min_changed_fraction']):
        raise RuntimeError(f"NOT WORTH A SLOT: mined edits changed only {report['changed_lists']} of {report['molecules']} lists "
                           f"(minimum {cfg['min_changed_fraction']:.0%}). This would score as the 0.481 baseline, as exp_116 did "
                           "with 0 changed lists. The integration needs fixing; no submission.csv was written.")


def infer(cfg, paths, out, edit_folder, mined_folder):
    """Full baseline, then mined edits, in the visible run and in Kaggle's hidden rerun."""
    import gc
    import sys
    import torch
    from . import sprint_baseline as baseline, edit_pilot
    from .submission import validate
    out = Path(out); t = tag(cfg); input_root = Path(paths.WORK).parent / 'input'; started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('Select Kaggle GPU T4 x2')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted LB before submission')
    edit_pilot.validate_package(edit_folder); validate_package(mined_folder)
    python = f'{sys.version_info.major}.{sys.version_info.minor}'
    if io.read_json(Path(edit_folder) / 'offline_target.json')['target_python'] != python:
        raise RuntimeError(f'The edit pilot package targets another Kaggle Python than {python}')
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1:
        raise ValueError('Attach the completed exp072 baseline source package')
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists():
        submission.unlink()
    budget = float(cfg['maximum_seconds'])
    try:
        bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce', force_full_visible=bool(cfg.get('force_full_visible', True)))
        bresult = baseline.run(bc, out / f'{t}_baseline_stage', input_root, paths.WORK)
        if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
            raise RuntimeError('Baseline did not complete full inference')
        baseline_seconds = time.monotonic() - started
        print(f'Baseline finished in {baseline_seconds / 3600:.2f} h; {(HARD_LIMIT_SECONDS - baseline_seconds) / 3600:.2f} h of the 9 h remain.', flush=True)
        control = out / f'{t}_baseline_submission.csv'; shutil.move(submission, control)
        frame = pd.read_csv(control, dtype=str, keep_default_na=False)
        comp = baseline.resolve_competition(input_root)
        test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
        expected = set(test.molecule_id)
        baseline_audit = edit_pilot.submittable(frame, expected)
        gc.collect(); torch.cuda.empty_cache()
        final, report = apply_to_baseline(edit_folder, mined_folder, frame, test, cfg, out, started, started + budget)
        print_report(report, baseline_seconds, started, cfg)
        canary(report, cfg)
        pending = out / f'{t}_submission.pending.csv'; final.to_csv(pending, index=False)
        submission_audit = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if submission_audit['unparseable'] == 0 and submission_audit['min_slots'] == 25:
            validate(str(pending), expected)
        complete = report['proposed_molecules'] == report['molecules']
        result = dict(verdict='MINED_EDITS_FULL_INFERENCE' if complete else 'MINED_EDITS_PARTIAL_INFERENCE',
                      hidden_rerun=bresult['hidden_rerun'], baseline=bresult, mined=report, baseline_seconds=baseline_seconds,
                      baseline_audit=baseline_audit, submission_audit=submission_audit, budget_seconds=budget,
                      budget_exceeded=bool(time.monotonic() - started > budget), seconds=time.monotonic() - started,
                      predicted_lb=cfg['predicted_lb'], validation='exp_128 replay on the exp_099 benchmark only; hidden labels unavailable.')
        io.write_json(out / f'{t}_submission_manifest.json', result)
        shutil.copy2(pending, submission)
        return result
    except BaseException:
        if submission.exists():
            submission.unlink()
        raise


def finish(out, cfg, metrics, code):
    out = Path(out); t = tag(cfg)
    if cfg['runs_on'] == 'colab':
        io.finish(out, cfg, metrics, code, prefix=t)
        return
    io.write_json(out / f'{t}_metrics.json', metrics); io.write_json(out / f'{t}_code_version.json', code)
    m = metrics.get('mined') or {}
    (out / f'{t}_results.md').write_text(
        f'# {cfg["exp_id"]}\n\nAuthor: J\n\nHypothesis: exp_121 mined edits inserted into the reproduced 0.481 baseline raise '
        f'hidden MRR@25.\n\nVerdict: {metrics["verdict"]}\n\nProposer ran for {m.get("proposed_molecules")}/{m.get("molecules")} '
        f'molecules; {m.get("changed_lists")} lists and {m.get("changed_leaders")} leaders changed '
        f'(protect_leader={cfg["protect_leader"]}). Predicted LB {cfg["predicted_lb"]}; actual LB pending. No hidden labels, so '
        f'C1/C2/C3 and overall CV are unavailable here. See {t}_submission_manifest.json and {t}_mined_execution.parquet.\n',
        encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
