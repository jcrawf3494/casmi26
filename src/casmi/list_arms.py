"""exp_139 / exp_140: cheap list post-processing on the 0.481 lists (Author: J).

Three ideas that need no new model:

* **Metric-key hedging (idea_187).** The metric strips stereo, canonicalises the tautomer and takes
  InChIKey14. Canonicalisation depends on how the structure was written, so a correct candidate can
  score 0 when the host wrote the answer as another tautomer. exp_139 measures how often that
  happens on real labels: training molecules whose label SMILES and pool SMILES are the same
  standard InChIKey14 but different metric keys, plus pool SMILES whose metric key is not
  idempotent. The hedge adds, right after an unstable candidate in the first ``hedge_depth`` ranks,
  one SMILES per alternative metric key reachable by tautomer enumeration (leader unchanged).
* **Distinct answers (idea_184).** If the 400 hidden molecules are distinct structures, a key that
  leads two lists is wrong in at least one. The rule keeps it as leader where its judge margin over
  that list's runner-up is largest and swaps ranks 1 and 2 elsewhere. It uses the hidden spectra
  jointly (transductive), so exp_140 refuses to write that arm without the host's ruling recorded
  in CONFIG['host_ruling']; the collision count is printed either way.
* **Variant bagging.** The supplied pipeline has no training seeds (its models are fixed), so seed
  bagging does not apply. It does write several variant lists in one run (V1, V2, CUSTOM). The arm
  keeps the final list's leader and orders ranks 2-25 by reciprocal-rank fusion of the final list
  and the variant files, at no extra runtime.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
ARMS = {
    'hedge': 'Metric-key hedge on the first hedge_depth ranks; leader unchanged.',
    'distinct': 'Distinct-answers rule (transductive); needs CONFIG host_ruling.',
    'variant_bag': 'Leader kept; ranks 2-25 by RRF of the final list and the supplied variant files.',
}


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


# --------------------------------------------------------------------------- metric keys

def standard_key14(smiles):
    """Standard InChIKey first block, no tautomer step (the identity the training file uses)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def key_variants(smiles, max_tautomers=64, random_orders=8, seed=42):
    """Metric key of the SMILES, and one SMILES for each other metric key its renderings reach.

    Renderings: every enumerated tautomer (up to ``max_tautomers``) and ``random_orders`` random
    atom orders of the input and of each tautomer."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from .metric import smiles_to_inchikey14
    base = smiles_to_inchikey14(str(smiles))
    mol = Chem.MolFromSmiles(str(smiles))
    if base is None or mol is None:
        return base, {}
    Chem.RemoveStereochemistry(mol)
    enumerator = rdMolStandardize.TautomerEnumerator(); enumerator.SetMaxTautomers(int(max_tautomers))
    try:
        forms = list(enumerator.Enumerate(mol))
    except Exception:
        forms = []
    found = {}
    for form in [mol] + forms:
        texts = [Chem.MolToSmiles(form)]
        if random_orders:
            texts += list(Chem.MolToRandomSmilesVect(form, int(random_orders), randomSeed=int(seed)))
        for text in texts:
            key = smiles_to_inchikey14(text)
            if key is not None and key != base and key not in found:
                found[key] = text
    return base, found


def hedge_list(smiles, depth, per_candidate, cache=None):
    """Insert alternative-key SMILES right after each unstable candidate in the first ``depth`` ranks."""
    from .metric import smiles_to_inchikey14
    out, seen, added = [], set(), 0
    for i, s in enumerate(smiles):
        key = smiles_to_inchikey14(s)
        if key is None or key in seen:
            continue
        out.append(s); seen.add(key)
        if i < depth:
            if cache is not None and s in cache:
                alts = cache[s]
            else:
                alts = key_variants(s)[1]
                if cache is not None:
                    cache[s] = alts
            for k, text in list(alts.items())[:per_candidate]:
                if k not in seen:
                    out.append(text); seen.add(k); added += 1
    return out[:25], added


# --------------------------------------------------------------------------- distinct answers

def collisions(lists):
    """Metric keys that lead more than one list: key -> molecules."""
    from .metric import smiles_to_inchikey14
    leaders = {}
    for mid, smiles in lists.items():
        if smiles:
            leaders.setdefault(smiles_to_inchikey14(smiles[0]), []).append(mid)
    return {k: v for k, v in leaders.items() if k is not None and len(v) > 1}


def distinct_lists(lists, margin):
    """margin: molecule -> (judge score of leader - judge score of runner-up). Keep the shared leader
    where the margin is largest, swap ranks 1 and 2 everywhere else."""
    out = {m: list(s) for m, s in lists.items()}; swapped = []
    for key, mids in collisions(lists).items():
        keep = sorted(mids, key=lambda m: (-(margin.get(m, -np.inf) if np.isfinite(margin.get(m, -np.inf)) else -np.inf), m))[0]
        for m in mids:
            if m != keep and len(out[m]) > 1:
                out[m][0], out[m][1] = out[m][1], out[m][0]; swapped.append(m)
    return out, swapped


# --------------------------------------------------------------------------- variant bagging

def rrf_bag(final, variants, offset, final_weight):
    """Leader of the final list kept; the rest ordered by weighted 1/(offset + rank)."""
    from .metric import smiles_to_inchikey14
    if not final:
        return final
    scores, smiles_of = {}, {}
    for weight, lst in [(final_weight, final)] + [(1., v) for v in variants]:
        for rank, s in enumerate(lst[:25], start=1):
            k = smiles_to_inchikey14(s)
            if k is None:
                continue
            scores[k] = scores.get(k, 0.) + weight / (offset + rank); smiles_of.setdefault(k, s)
    lead = smiles_to_inchikey14(final[0])
    first = {smiles_to_inchikey14(s): i for i, s in enumerate(final)}
    rest = sorted((k for k in scores if k != lead), key=lambda k: (-scores[k], first.get(k, 99), k))
    return [final[0]] + [smiles_of[k] for k in rest][:24]


def variant_files(work):
    found = sorted(Path(work).rglob('variants/submission_*.csv'))
    return {p.stem.replace('submission_', ''): p for p in found}


def read_lists(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [s for s in str(t).split(';') if s] for m, t in zip(frame.molecule_id, frame.smiles)}


# --------------------------------------------------------------------------- exp_139 audit (Colab)

def _label_chunk(args):
    from .metric import smiles_to_inchikey14
    rows, = args
    out = []
    for label, pool_smiles in rows:
        a, b = smiles_to_inchikey14(label), smiles_to_inchikey14(pool_smiles)
        recovered = None
        if a is not None and b is not None and a != b:
            recovered = a in key_variants(pool_smiles)[1]
        out.append((a, b, recovered))
    return out


def label_mismatch(cfg, pool, train_path):
    """Training labels vs pool SMILES of the same standard InChIKey14: how often the metric keys differ."""
    from tqdm.auto import tqdm
    from concurrent.futures import ProcessPoolExecutor
    import pyarrow.parquet as pq
    labels = pq.read_table(train_path, columns=['normalized_smiles', 'inchikey14']).to_pandas().drop_duplicates('inchikey14')
    labels = labels.sample(n=min(cfg['label_sample'], len(labels)), random_state=cfg['seed']) if cfg['label_sample'] else labels
    frame = pool.frame[['smiles', 'key']].copy()
    print(f'Standard InChIKey14 for {len(frame):,} pool rows (needed to match labels to pool rows)', flush=True)
    std = []
    for s in tqdm(frame.smiles, desc='pool standard keys', miniters=1000, maxinterval=20):
        std.append(standard_key14(s))
    frame['std14'] = std
    by_std = frame.dropna(subset=['std14']).drop_duplicates('std14').set_index('std14').smiles
    joined = labels[labels.inchikey14.isin(by_std.index)]
    pairs = list(zip(joined.normalized_smiles, joined.inchikey14.map(by_std)))
    chunks = [(pairs[i:i + 500],) for i in range(0, len(pairs), 500)]
    results = []
    with ProcessPoolExecutor(cfg['workers']) as ex:
        for part in tqdm(ex.map(_label_chunk, chunks), total=len(chunks), desc='label vs pool metric keys', miniters=5, maxinterval=20):
            results += part
    n = len(results); bad = [r for r in results if r[0] is not None and r[1] is not None and r[0] != r[1]]
    idem = frame.sample(n=min(cfg['idempotence_sample'], len(frame)), random_state=cfg['seed'])
    from .metric import smiles_to_inchikey14
    not_idempotent = int(sum(smiles_to_inchikey14(s) != k for s, k in zip(idem.smiles, idem.key)))
    return dict(labels_sampled=len(labels), labels_in_pool=n, metric_key_mismatch=len(bad),
                mismatch_rate=len(bad) / max(n, 1), hedge_recovers=int(sum(bool(r[2]) for r in bad)),
                hedge_recovery_rate=(sum(bool(r[2]) for r in bad) / len(bad)) if bad else None,
                pool_idempotence_checked=len(idem), pool_not_idempotent=not_idempotent)


def benchmark_distinct(bench, judge_folder):
    """Distinct-answers rule on the judge's benchmark lists, scored with labels (report role)."""
    from .class3_eval import reciprocal, bootstrap, breakdown
    base = pd.read_parquet(Path(judge_folder) / 'baseline.parquet').sort_values(['molecule_id', 'rank'], kind='stable')
    base = base[base['rank'] <= 25]
    lists = {m: g.smiles.tolist() for m, g in base.groupby('molecule_id', sort=True)}
    margin = {m: float(g.score.iloc[0] - g.score.iloc[1]) if len(g) > 1 else np.inf for m, g in base.groupby('molecule_id', sort=True)}
    new, swapped = distinct_lists(lists, margin)
    keys = dict(zip(base.smiles, base.candidate_key))
    table = pd.DataFrame([dict(molecule_id=m, candidate_key=keys[s], rank=i + 1) for m, ss in new.items() for i, s in enumerate(ss)])
    answers = bench.answers(); rep = answers[answers.role.eq('report')]
    a, b = reciprocal(base, rep), reciprocal(table, rep)
    return dict(collisions={k: len(v) for k, v in collisions(lists).items()}, molecules_in_collisions=sum(len(v) for v in collisions(lists).values()),
                swapped=len(swapped), report=dict(baseline=breakdown(a, rep), new=breakdown(b, rep), paired=bootstrap(b - a)),
                caveat='Benchmark molecules are a sample of distinct training structures; collisions here are rarer than in a '
                       'coherent hidden NP set, so this checks the rule, not its size.')


def submission_audit(cfg, path):
    """Collisions and hedge candidates in a supplied submission CSV (any run's lists)."""
    lists = read_lists(path); cache = {}
    unstable_top = 0; added = 0
    for mid, smiles in lists.items():
        new, n = hedge_list(smiles, cfg['hedge_depth'], cfg['hedge_per_candidate'], cache)
        added += n; unstable_top += int(n > 0)
    col = collisions(lists)
    return dict(path=str(path), molecules=len(lists), lists_with_unstable_top=unstable_top, hedge_insertions=added,
                leader_collisions=len(col), molecules_in_collisions=sum(len(v) for v in col.values()))


def audit(cfg, paths, out):
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages
    started = time.monotonic(); out = Path(out)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES})
    bench = Bench(runs['benchmark'])
    train = Path(cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    labels = label_mismatch(cfg, bench.pool, train)
    print(f"Metric-key hedge: {labels['metric_key_mismatch']} of {labels['labels_in_pool']} training labels in the pool score 0 "
          f"against the pool's own SMILES ({labels['mismatch_rate']:.2%}); the hedge recovers {labels['hedge_recovers']}; "
          f"pool SMILES not idempotent under the metric: {labels['pool_not_idempotent']} of {labels['pool_idempotence_checked']}", flush=True)
    distinct = benchmark_distinct(bench, runs['judge'])
    p = distinct['report']['paired']
    print(f"Distinct answers on the benchmark judge lists: {distinct['molecules_in_collisions']} molecules share a leader, "
          f"{distinct['swapped']} swapped; report delta {p['delta']} {p['ci95']}", flush=True)
    supplied = [submission_audit(cfg, Path(paths.WORK) / f) for f in cfg['submission_files']]
    for s in supplied:
        print('Supplied lists:', s, flush=True)
    rate = labels['mismatch_rate']; recovery = labels['hedge_recovery_rate'] or 0.
    verdict = ('HEDGE_WORTH_A_READ' if rate * recovery * cfg['hidden_molecules'] >= cfg['hedge_min_molecules'] else 'HEDGE_TOO_SMALL')
    return dict(verdict=verdict, revision=REVISION, labels=labels, distinct=distinct, supplied=supplied,
                inputs={k: str(v) for k, v in runs.items()}, seconds=time.monotonic() - started,
                note='Expected hidden molecules rescued by the hedge ~= mismatch_rate x hedge_recovery_rate x 400 x '
                     'P(answer in the first hedge_depth ranks).')


# --------------------------------------------------------------------------- exp_140 (Kaggle)

def judge_margins(edit_folder, lists, test, cfg):
    """Leader minus runner-up judge score per molecule (exp_100 judge from the exp_112 package)."""
    from .edit_pilot import LiveJudge
    judge = LiveJudge(Path(edit_folder), test, cfg['device'], cfg['pool_batch']); out = {}
    for mid, smiles in lists.items():
        if mid in judge.view.groups and len(smiles) > 1:
            s = judge.score(judge.encode(mid), smiles[:2]); out[mid] = float(s[0] - s[1])
    return out


def infer(cfg, paths, out, edit_folder=None):
    """Reproduce the baseline, then write the arm's lists."""
    from . import sprint_baseline as baseline, edit_pilot
    from .submission import validate
    out = Path(out); t = tag(cfg); started = time.monotonic(); arm = cfg['arm']
    if arm not in ARMS:
        raise KeyError(f'arm must be one of {sorted(ARMS)}')
    if cfg.get('predicted_lb') is None:
        raise ValueError('Record predicted_lb for this arm before submitting')
    input_root = Path(paths.WORK).parent / 'input'
    comp = baseline.resolve_competition(input_root)
    test = pd.read_parquet(comp / 'test.parquet'); test.molecule_id = test.molecule_id.astype(str)
    expected = set(test.molecule_id)
    manifests = list(input_root.rglob('resolved_assets.json'))
    if len(manifests) != 1:
        raise ValueError('Attach the completed exp072 baseline source package')
    submission = Path(paths.WORK) / 'submission.csv'
    if submission.exists():
        submission.unlink()
    try:
        bc = dict(cfg, asset_manifest=str(manifests[0]), baseline_mode='reproduce', force_full_visible=bool(cfg.get('force_full_visible', True)))
        bresult = baseline.run(bc, out / f'{t}_baseline_stage', input_root, paths.WORK)
        if bresult['verdict'] not in ('READY_FOR_SCORING', 'FULL_VISIBLE_READY', 'VISIBLE_SMOKE_ONLY'):
            raise RuntimeError('Baseline did not complete full inference')
        control = out / f'{t}_baseline_submission.csv'; shutil.move(submission, control)
        lists = read_lists(control); detail = {}
        if arm == 'hedge':
            cache = {}; new = {}; added = 0
            for mid, smiles in lists.items():
                new[mid], n = hedge_list(smiles, cfg['hedge_depth'], cfg['hedge_per_candidate'], cache); added += n
            detail = dict(hedge_insertions=added, lists_changed=sum(new[m] != lists[m] for m in lists))
            if detail['lists_changed'] == 0:
                raise RuntimeError('NOT WORTH A SLOT: the hedge changed no list; no submission.csv was written')
        elif arm == 'distinct':
            col = collisions(lists)
            detail = dict(leader_collisions=len(col), molecules_in_collisions=sum(len(v) for v in col.values()))
            print('Distinct answers: hidden lists sharing a leader:', detail, flush=True)
            if not str(cfg.get('host_ruling') or '').strip():
                raise RuntimeError('The distinct-answers arm uses the hidden spectra jointly. Record the host ruling in '
                                   "CONFIG['host_ruling'] before writing it; no submission.csv was written.")
            if not col:
                raise RuntimeError('NOT WORTH A SLOT: no two hidden lists share a leader; no submission.csv was written')
            new, swapped = distinct_lists(lists, judge_margins(edit_folder, lists, test, cfg)); detail['swapped'] = len(swapped)
        else:
            files = variant_files(paths.WORK)
            used = {k: read_lists(p) for k, p in files.items() if k in cfg['variants']}
            detail = dict(variant_files={k: str(p) for k, p in files.items()}, used=sorted(used))
            if len(used) < cfg['min_variants']:
                raise RuntimeError(f"NOT WORTH A SLOT: found variant lists {sorted(files)}, need {cfg['min_variants']} of "
                                   f"{cfg['variants']}; no submission.csv was written")
            new = {m: rrf_bag(lists[m], [v.get(m, []) for v in used.values()], cfg['rrf_offset'], cfg['final_weight']) for m in lists}
            detail['lists_changed'] = sum(new[m] != lists[m] for m in lists)
            detail['leaders_changed'] = sum(new[m][:1] != lists[m][:1] for m in lists)
            if detail['leaders_changed']:
                raise AssertionError('variant bagging changed a leader')
        print(f'ARM {arm}: {ARMS[arm]} | {detail}', flush=True)
        pending = out / f'{t}_submission.pending.csv'
        pd.DataFrame([dict(molecule_id=m, smiles=';'.join(new[m])) for m in sorted(new)]).to_csv(pending, index=False)
        audit_record = edit_pilot.submittable(pd.read_csv(pending, dtype=str, keep_default_na=False), expected)
        if audit_record['unparseable'] == 0 and audit_record['min_slots'] == 25:
            validate(str(pending), expected)
        result = dict(verdict='LIST_ARM_WRITTEN', arm=arm, arm_read=ARMS[arm], detail=detail, hidden_rerun=bresult['hidden_rerun'],
                      baseline=bresult, submission_audit=audit_record, predicted_lb=cfg['predicted_lb'], seconds=time.monotonic() - started)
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
    (out / f'{t}_results.md').write_text(
        f"# {cfg['exp_id']}\n\nAuthor: J\n\nArm: {cfg['arm']} — {ARMS[cfg['arm']]}\n\nVerdict: {metrics['verdict']}\n\n"
        f"Detail: {metrics.get('detail')}\n\nPredicted LB {cfg['predicted_lb']}; actual LB pending.\n", encoding='utf-8')
    sources = list(out.parents[3].glob('__notebook__.ipynb'))
    if len(sources) == 1:
        shutil.copy2(sources[0], out / f'{cfg["exp_id"]}_executed.ipynb')
    print('Run archived:', out, '| submit submission.csv only after a successful Save Version.', flush=True)
