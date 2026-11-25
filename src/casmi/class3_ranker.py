"""exp_146: class 3 as a ranking problem, then a promotion rule (Author: J).

exp_136 found the router finds class 3 molecules (report AUC 0.80), but the judge-best mined
proposal is the answer on only 0.06-0.10 of flagged class 3 molecules, while some proposal is the
answer on about 0.24 of them. exp_137 then read 0.481 at slot 2 on 50 lists. About 16 of those 50
fall in the ~125-molecule public split, and none of their slot-2 proposals hit (one hit would have
shown as +0.004). At the benchmark's pi * g of about 0.075 that outcome has probability about 0.3, so
the read is weak evidence against the router and none against a better pick. The lever this module
tests is g: re-rank a molecule's fresh proposals with evidence the judge does not use, then promote
only where the expected gain beats the expected demotion loss.

**Proposal features** (top ``head`` fresh proposals by judge score per molecule; a fresh proposal
is one not already in the list):

* judge: ``judge_minus_top1`` (against the window's best database candidate), ``judge_z`` and
  ``log_judge_rank`` among the head, ``proposer_score`` (the mined library's own score).
* fragments: ``frag`` = intensity share explained by single and double bond-cut fragments
  (`duel.explained`, exp_143's settings), ``frag_z`` among the head.
* edit localization against its seed. The seed is reconstructed as the most similar of the
  molecule's judge relatives (exp_121's proposals do not keep it): ``seed_sim`` (Tanimoto),
  ``log_seed_rank``, ``frag_gain`` = frag(proposal) - frag(seed) (an edit that explains peaks the
  seed did not is an edit in the right place), ``judge_gain`` = judge(proposal) - judge(seed).
* taxonomy: ``tax_seed`` = exp_145's enveda taxonomy term of the seed (a derivative of a compound
  from the test's organisms).
* ``log_head``: how many fresh proposals the molecule has.

**Ranker and calibration.** Ridge logistic on proposal rows of calibration-role absent molecules
(label: proposal key == answer key), L2 chosen by molecule-grouped out-of-fold top-1 hit rate.
q = P(top proposal is the answer | class 3) is a Platt fit of the out-of-fold top scores.

**Promotion rule.** pi is exp_136's gate p shifted from the benchmark class 3 rate b to the hidden
rate r (logit shift log(r/(1-r)) - log(b/(1-b))). L1 and L2 are the expected demotion losses on a
non-class-3 molecule (`slot1_checks.demotion_losses`). Promote at slot 1 if
``pi q - (1 - pi) m L1 > 0``, at slot 2 if ``pi q / 2 - (1 - pi) m L2 > 0``, whichever is larger.
The safety multiplier m is chosen on calibration by simulated board gain at the hidden mix; the
report role is read once. Board gain per hidden molecule:
``r * mean_C3(hit * (1 or 1/2)) - (1 - r) * mean_nonC3(L1 or L2)``.

The ``judge`` feature set (judge features only) is the ablation: the ranker's value is the gap.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import sprint_io as io

REVISION = 1
MANIFEST = 'exp146_class3_ranker.json'
PROPOSER = 'mined_edit'
JUDGE_FEATURES = ['judge_minus_top1', 'judge_z', 'log_judge_rank', 'proposer_score']
FULL_FEATURES = JUDGE_FEATURES + ['frag', 'frag_z', 'seed_sim', 'log_seed_rank', 'frag_gain', 'judge_gain', 'tax_seed', 'log_head']
FEATURE_SETS = {'judge': JUDGE_FEATURES, 'full': FULL_FEATURES}


# --------------------------------------------------------------------------- features (offline and Kaggle)

def _featurize(item):
    """One molecule, in a CPU worker: fingerprints, seed match and fragment shares per proposal.

    item = (molecule_id, proposals, seeds, peaks, positive, frag_cfg); proposals are dicts with
    smiles, key, packed (or None), proposer_score, judge; seeds are (smiles, judge score) best first."""
    from . import sprint_data as sd
    from .class3_bench import tanimoto
    from .duel import explained
    mid, props, seeds, peaks, positive, frag_cfg = item
    try:
        seed_rows = []
        for smi, score in seeds:
            try:
                key, _, _, _, _, fp = sd.chemistry(smi)
            except (ValueError, TypeError):
                continue
            seed_rows.append((key, fp, float(score), smi))
        seed_fp = np.stack([s[1] for s in seed_rows]) if seed_rows else None
        seed_frag, rows = {}, []
        for p in props:
            fp = p.get('packed')
            if fp is None:
                try:
                    fp = sd.chemistry(p['smiles'])[-1]
                except (ValueError, TypeError):
                    continue
            row = dict(molecule_id=mid, smiles=p['smiles'], candidate_key=p['key'], judge=float(p['judge']),
                       proposer_score=float(p['proposer_score']), frag=explained(p['smiles'], peaks, positive, frag_cfg),
                       seed_sim=np.nan, seed_index=np.nan, seed_key=None, seed_judge=np.nan, seed_frag=np.nan)
            if seed_fp is not None:
                sim = tanimoto(np.asarray(fp, np.uint8), seed_fp); j = int(np.argmax(sim))
                if j not in seed_frag:
                    seed_frag[j] = explained(seed_rows[j][3], peaks, positive, frag_cfg)
                row.update(seed_sim=float(sim[j]), seed_index=j, seed_key=seed_rows[j][0], seed_judge=seed_rows[j][2], seed_frag=seed_frag[j])
            rows.append(row)
        return mid, rows, ''
    except Exception as error:
        return mid, None, f'{type(error).__name__}: {error}'[:300]


def featurize_all(items, workers, desc='Proposal features (CPU workers)', context='spawn', deadline=None):
    """Run ``_featurize`` over molecules; spawn context because CUDA may be live in the parent."""
    import multiprocessing as mp
    from tqdm.auto import tqdm
    done, stopped = {}, False
    if workers <= 1:
        for item in tqdm(items, desc=desc, miniters=5, maxinterval=20):
            r = _featurize(item); done[r[0]] = r
            if deadline is not None and time.monotonic() > deadline:
                stopped = True; break
        return done, stopped
    pool = mp.get_context(context).Pool(workers)
    try:
        for r in tqdm(pool.imap_unordered(_featurize, items, chunksize=1), total=len(items), desc=desc, miniters=5, maxinterval=20):
            done[r[0]] = r
            if deadline is not None and time.monotonic() > deadline:
                stopped = True; break
    finally:
        pool.terminate(); pool.join()
    return done, stopped


def feature_frame(rows, top1, tax_term=None):
    """Per-proposal FULL_FEATURES from worker rows; top1: molecule -> best database judge score."""
    f = pd.DataFrame(rows)
    if not len(f):
        return pd.DataFrame(columns=['molecule_id', 'smiles', 'candidate_key'] + FULL_FEATURES)
    f = f.sort_values(['molecule_id', 'judge', 'candidate_key'], ascending=[True, False, True], kind='stable').reset_index(drop=True)
    g = f.groupby('molecule_id', sort=True)
    f['judge_minus_top1'] = f.judge - f.molecule_id.map(top1).astype(float)
    std = g.judge.transform('std').fillna(0.).replace(0., 1.)
    f['judge_z'] = (f.judge - g.judge.transform('mean')) / std
    f['log_judge_rank'] = np.log1p(g.cumcount() + 1)
    fstd = g.frag.transform('std').fillna(0.).replace(0., 1.)
    f['frag_z'] = (f.frag - g.frag.transform('mean')) / fstd
    f['log_seed_rank'] = np.log1p(f.seed_index + 1)
    f['frag_gain'] = f.frag - f.seed_frag
    f['judge_gain'] = f.judge - f.seed_judge
    f['tax_seed'] = [tax_term(k) if (tax_term is not None and isinstance(k, str)) else np.nan for k in f.seed_key]
    f['log_head'] = np.log(g.judge.transform('size').astype(float))
    return f


def tax_term_function(profile, settings):
    """Seed key -> combined taxonomy term under exp_145's enveda profile (None without a package)."""
    from .taxonomy_prior import combine
    if profile is None:
        return None
    cache = {}

    def term(key):
        if key not in cache:
            tf, tg = profile.terms(key)
            cache[key] = float(combine([tf], [tg], settings['w_genus'], settings['signed'], settings['cap'])[0])
        return cache[key]
    return term


# --------------------------------------------------------------------------- ranker

def grouped_oof(frame, names, y, l2, folds, seed):
    """Out-of-fold scores with whole molecules held out together."""
    from . import nothing_fits as nf
    mols = np.array(sorted(frame.molecule_id.unique())); rng = np.random.default_rng(seed)
    fold_of = dict(zip(mols[rng.permutation(len(mols))], np.arange(len(mols)) % folds))
    fold = frame.molecule_id.map(fold_of).to_numpy(); oof = np.zeros(len(frame))
    for k in range(folds):
        train, test = fold != k, fold == k
        if not test.any() or y[train].sum() == 0:
            continue
        scaler = nf.Scaler(frame[train], names)
        oof[test] = nf.predict(nf.fit_logistic(scaler(frame[train]), y[train], l2), scaler(frame[test]))
    return oof


def tops(frame, score):
    """Best-scored proposal per molecule: molecule_id, smiles, candidate_key, score (ties by judge, key)."""
    t = frame.assign(score=np.asarray(score, float))
    t = t.sort_values(['molecule_id', 'score', 'judge', 'candidate_key'], ascending=[True, False, False, True], kind='stable')
    return t.groupby('molecule_id', sort=True).head(1).set_index('molecule_id')


def top1_hit(frame, score, answers):
    t = tops(frame, score)
    return pd.Series(t.candidate_key.to_numpy() == t.index.map(answers).to_numpy(), index=t.index)


def platt(score, hit):
    """1-D logistic of hit on logit(score); returns (a, b)."""
    from . import nothing_fits as nf
    s = np.clip(np.asarray(score, float), 1e-6, 1 - 1e-6); x = np.log(s / (1 - s))[:, None]
    w = nf.fit_logistic(x, np.asarray(hit, float), 1e-3)
    return float(w[0]), float(w[1])


def calibrate(score, ab):
    s = np.clip(np.asarray(score, float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.clip(ab[0] + ab[1] * np.log(s / (1 - s)), -30, 30)))


def fit_ranker(frame, names, y, cfg):
    """L2 by grouped OOF top-1 hit (ties: log loss, then larger L2); refit; Platt on OOF tops."""
    from . import nothing_fits as nf
    from .frigid_fast import scaler_record
    answers = frame[frame.y.eq(1)].drop_duplicates('molecule_id').set_index('molecule_id').candidate_key
    grid = []
    for l2 in cfg['l2_grid']:
        oof = grouped_oof(frame, names, y, l2, cfg['folds'], cfg['seed'])
        hit = top1_hit(frame, oof, answers)
        grid.append(dict(l2=float(l2), oof_top1=float(hit.mean()), oof_log_loss=nf.log_loss(y, oof), oof=oof))
    chosen = sorted(grid, key=lambda g: (-g['oof_top1'], round(g['oof_log_loss'], 9), -g['l2']))[0]
    scaler = nf.Scaler(frame, names); w = nf.fit_logistic(scaler(frame), y, chosen['l2'])
    top = tops(frame, chosen['oof']); hit = top.candidate_key.to_numpy() == top.index.map(answers).to_numpy()
    ab = platt(top.score.to_numpy(), hit)
    record = dict(scaler_record(scaler), weights=[float(v) for v in w], l2=chosen['l2'], calibrator=list(ab),
                  oof_top1=chosen['oof_top1'], grid=[{k: v for k, v in g.items() if k != 'oof'} for g in grid])
    return record, chosen['oof']


def apply_ranker(record, frame):
    from .frigid_fast import apply_gate
    return apply_gate(record, frame) if len(frame) else np.zeros(0)


# --------------------------------------------------------------------------- promotion rule

def shift_prior(p, base_rate, target_rate):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    d = np.log(target_rate / (1 - target_rate)) - np.log(base_rate / (1 - base_rate))
    return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + d)))


def decide(pi, q, losses, m):
    """Slot per molecule: 1, 2 or 0 (no promotion). NaN q (no proposal) never promotes."""
    pi = np.asarray(pi, float); q = np.asarray(q, float)
    s1 = pi * q - (1 - pi) * m * losses['L1']; s2 = pi * q / 2 - (1 - pi) * m * losses['L2']
    ok = np.isfinite(q) & np.isfinite(pi)
    return np.where(ok & (s1 > 0) & (s1 >= s2), 1, np.where(ok & (s2 > 0), 2, 0))


def board_gain(slot, c3, hit, losses, rate):
    """Expected change of hidden MRR per molecule at class 3 share ``rate``."""
    slot = np.asarray(slot); c3 = np.asarray(c3, bool); hit = np.asarray(hit, bool)
    gain = np.where(slot == 1, hit * 1., np.where(slot == 2, hit * .5, 0.))
    loss = np.where(slot == 1, losses['L1'], np.where(slot == 2, losses['L2'], 0.))
    g = float(gain[c3].mean()) if c3.any() else 0.; l = float(loss[~c3].mean()) if (~c3).any() else 0.
    return rate * g - (1 - rate) * l


def gain_ci(slot, c3, hit, losses, rate, seed, draws):
    rng = np.random.default_rng(seed); slot = np.asarray(slot); c3 = np.asarray(c3, bool); hit = np.asarray(hit, bool)
    a, b = np.flatnonzero(c3), np.flatnonzero(~c3); out = []
    for _ in range(draws):
        i = np.concatenate([rng.choice(a, len(a)), rng.choice(b, len(b))]) if len(a) and len(b) else np.arange(len(slot))
        out.append(board_gain(slot[i], c3[i], hit[i], losses, rate))
    return np.quantile(out, [.025, .975]).tolist()


def simulate(per, losses, cfg, base_rate):
    """Choose m on calibration_oof, read report once. ``per``: molecule rows with split, p, c3, q, hit."""
    rate = float(cfg['hidden_c3_rate']); per = per.copy()
    per['pi'] = shift_prior(per.p, base_rate, rate)
    cal, rep = per[per.split.eq('calibration_oof')], per[per.split.eq('report')]
    grid = []
    for m in cfg['safety_grid']:
        slot = decide(cal.pi, cal.q, losses, m)
        grid.append(dict(m=float(m), calibration_gain=board_gain(slot, cal.c3, cal.hit, losses, rate),
                         promoted=int((slot > 0).sum()), slot1=int((slot == 1).sum())))
    grid = pd.DataFrame(grid)
    best = grid.sort_values(['calibration_gain', 'm'], ascending=[False, False], kind='stable').iloc[0]
    m = float(best.m); slot = decide(rep.pi, rep.q, losses, m)
    c3, hit = rep.c3.to_numpy().astype(bool), rep.hit.to_numpy().astype(bool)
    n_hidden = int(cfg['hidden_molecules']); promoted = slot > 0
    result = dict(m=m, calibration_gain=float(best.calibration_gain),
                  report_gain=board_gain(slot, c3, hit, losses, rate),
                  report_gain_ci95=gain_ci(slot, c3, hit, losses, rate, cfg['seed'], cfg['bootstrap_draws']),
                  report_promoted_share=float(promoted.mean()), report_slot1_share=float((slot == 1).mean()),
                  expected_hidden_promotions=float(promoted.mean() * n_hidden),
                  report_precision=float(c3[promoted].mean()) if promoted.any() else None,
                  report_hit_on_promoted_c3=float(hit[promoted & c3].mean()) if (promoted & c3).any() else None)
    return result, grid


# --------------------------------------------------------------------------- exp_146 run

def benchmark_items(bench, judge_folder, proposals, head):
    """Per bench molecule: head fresh proposals, seeds, peaks; and the window's best database score."""
    from tqdm.auto import tqdm
    from .duel import peaks_from
    judge_folder = Path(judge_folder)
    base = pd.read_parquet(judge_folder / 'baseline.parquet').sort_values(['molecule_id', 'rank'], kind='stable')
    rel = pd.read_parquet(judge_folder / 'relatives.parquet').sort_values(['molecule_id', 'relative_rank'], kind='stable')
    base_by = {m: g for m, g in base.groupby('molecule_id', sort=True)}
    rel_by = {m: g for m, g in rel.groupby('molecule_id', sort=True)}
    prop_by = {m: g for m, g in proposals.groupby('molecule_id', sort=True)}
    items, top1 = [], {}
    for mid in tqdm(sorted(bench.queries.molecule_id), desc='Benchmark items', miniters=20, maxinterval=20):
        b = base_by.get(mid, base.iloc[:0]); top1[mid] = float(b.score.max()) if len(b) else np.nan
        p = prop_by.get(mid)
        if p is None:
            continue
        fresh = p[~p.candidate_key.isin(set(b.head(25).candidate_key))].drop_duplicates('candidate_key')
        fresh = fresh.sort_values(['judge_score', 'candidate_key'], ascending=[False, True], kind='stable').head(int(head))
        if not len(fresh):
            continue
        r = rel_by.get(mid, rel.iloc[:0]).head(20)
        peaks, positive = peaks_from(*bench.cache.spectra(np.asarray(bench.rows[mid], dtype=np.int64)))
        props = [dict(smiles=s, key=k, packed=None, proposer_score=ps, judge=js)
                 for s, k, ps, js in zip(fresh.smiles, fresh.candidate_key, fresh.proposer_score, fresh.judge_score)]
        items.append((mid, props, list(zip(r.smiles, r.score)), peaks, positive))
    return items, top1


def run(cfg, paths, out, code):
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages, finite, locate
    from .slot1_checks import demotion_losses
    from . import taxonomy_prior as tp
    started = time.monotonic(); out = Path(out)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet',),
                                       'mined_edits': ('proposals.parquet',)})
    router_run = locate(paths.WORK, cfg['router_run'])
    per_path = router_run / 'exp136_router_per_molecule.parquet'
    if not per_path.is_file():
        raise FileNotFoundError(f'exp_136 per-molecule router table not at {per_path}')
    profile, tax_settings = None, None
    if cfg['use_taxonomy']:
        pointer = locate(paths.WORK, tp.POINTER)
        package = Path(cfg['taxonomy_package']) if cfg.get('taxonomy_package') else (Path(io.read_json(pointer)['package']) if pointer.is_file() else None)
        if package is None:
            raise FileNotFoundError('Run exp_145 first (no taxonomy pointer), or set use_taxonomy False')
        manifest, _, profile = tp.load_package(locate(paths.WORK, package))
        tax_settings = dict(w_genus=1.0, signed=True, cap=float(cfg['tax_cap']))
        print(f'Taxonomy: exp_145 package {package}, enveda profile {profile.size} structures', flush=True)
    bench = Bench(runs['benchmark'])
    mined = pd.read_parquet(runs['mined_edits'] / 'proposals.parquet')
    mined = mined[mined.proposer.eq(PROPOSER)]
    if 'judge_score' not in mined:
        raise ValueError('exp_121 proposals lack judge scores')
    items, top1 = benchmark_items(bench, runs['judge'], mined, cfg['head'])
    items = [it + (cfg['fragments'],) for it in items]
    done, _ = featurize_all(items, int(cfg['workers']), context='fork')
    errors = {m: r[2] for m, r in done.items() if r[1] is None}
    rows = [x for r in done.values() if r[1] is not None for x in r[1]]
    feats = feature_frame(rows, top1, tax_term_function(profile, tax_settings) if profile is not None else None)
    answers = bench.answers().set_index('molecule_id')
    feats = feats.merge(answers[['role', 'cohort', 'novelty_proxy', 'answer_key']], left_on='molecule_id', right_index=True, how='left', validate='many_to_one')
    feats['y'] = feats.candidate_key.eq(feats.answer_key).astype(float)
    io.write_frame(out / 'exp146_proposal_features.parquet', feats.drop(columns=['answer_key']))
    print(f'Features: {len(feats):,} proposals over {feats.molecule_id.nunique()} molecules; worker errors {len(errors)}', flush=True)
    absent = feats.cohort.eq('absent')
    train = feats[absent & feats.role.eq('calibration')].reset_index(drop=True)
    report = feats[absent & feats.role.eq('report')].reset_index(drop=True)
    ans = answers.answer_key
    n_abs = {role: int((answers.cohort.eq('absent') & answers.role.eq(role)).sum()) for role in ('calibration', 'report')}
    reach = {role: dict(absent_molecules=n_abs[role], answer_in_head=int(feats[absent & feats.role.eq(role)].groupby('molecule_id').y.max().sum()))
             for role in ('calibration', 'report')}
    print('Answer among the head proposals (absent molecules):', reach, flush=True)
    models, rankers = {}, {}
    for name, names in FEATURE_SETS.items():
        record, oof = fit_ranker(train, names, train.y.to_numpy(), cfg)
        s_rep = apply_ranker(record, report)
        hit_rep = top1_hit(report, s_rep, ans); hit_judge = top1_hit(report, report.judge.to_numpy(), ans)
        d = (hit_rep.astype(float) - hit_judge.astype(float)).to_numpy(); rng = np.random.default_rng(cfg['seed'])
        boot = [float(rng.choice(d, len(d)).mean()) for _ in range(cfg['bootstrap_draws'])] if len(d) else [0.]
        models[name] = dict(l2=record['l2'], oof_top1_calibration=record['oof_top1'], report_top1=float(hit_rep.mean()) if len(hit_rep) else None,
                            report_top1_judge=float(hit_judge.mean()) if len(hit_judge) else None,
                            report_top1_per_absent=float(hit_rep.sum() / max(n_abs['report'], 1)),
                            report_top1_judge_per_absent=float(hit_judge.sum() / max(n_abs['report'], 1)),
                            report_delta_vs_judge=float(d.mean()) if len(d) else None, report_delta_ci95=np.quantile(boot, [.025, .975]).tolist(),
                            weights=dict(zip(['intercept'] + list(record['names']) + [f'{n}_missing' for n in record['flag']], record['weights'])))
        rankers[name] = (record, oof)
        print(f"RANKER {name}: report top-1 among molecules with proposals {models[name]['report_top1']} vs judge order "
              f"{models[name]['report_top1_judge']}, delta {models[name]['report_delta_vs_judge']} CI {np.round(models[name]['report_delta_ci95'], 4).tolist()}", flush=True)
    # Promotion simulation over every benchmark molecule with an exp_136 router p.
    per = pd.read_parquet(per_path)
    base_rate = float(per.loc[per.split.eq('calibration_oof'), 'c3'].mean())
    losses = demotion_losses(cfg['non_c3_rank_shares'])
    sims, grids = {}, []
    for name, (record, oof) in rankers.items():
        score = apply_ranker(record, feats)
        cal_abs = (absent & feats.role.eq('calibration')).to_numpy()
        score[cal_abs] = oof  # calibration absent rows keep their out-of-fold scores
        top = tops(feats, score)
        q = pd.Series(calibrate(top.score.to_numpy(), record['calibrator']), index=top.index)
        hit = pd.Series(top.candidate_key.to_numpy() == top.index.map(ans).to_numpy(), index=top.index)
        frame = per[['molecule_id', 'split', 'p', 'c3']].copy()
        frame['q'] = frame.molecule_id.map(q).astype(float); frame['hit'] = frame.molecule_id.map(hit).fillna(False).astype(bool)
        sims[name], grid = simulate(frame, losses, cfg, base_rate)
        grids.append(grid.assign(features=name))
        s = sims[name]
        print(f"PROMOTION {name}: m {s['m']}; report board gain {s['report_gain']:+.4f} CI {np.round(s['report_gain_ci95'], 4).tolist()}; "
              f"promoted {s['report_promoted_share']:.3f} of molecules (slot 1 {s['report_slot1_share']:.3f}), ~{s['expected_hidden_promotions']:.0f} hidden; "
              f"precision {s['report_precision']}, hit on promoted C3 {s['report_hit_on_promoted_c3']}", flush=True)
    io.write_frame(out / 'exp146_safety_grid.parquet', pd.concat(grids, ignore_index=True))
    full, judge = models['full'], models['judge']
    lift = (full['report_top1_per_absent'] / judge['report_top1_per_absent']) if judge['report_top1_per_absent'] else None
    public = int(cfg['public_molecules']); s = sims['full']
    implied = dict(g_lift_full_over_judge=lift, public_molecules=public,
                   expected_public_promotions=s['report_promoted_share'] * public,
                   expected_public_gain=s['report_gain'], one_public_slot1_hit=1. / public, one_public_slot2_hit=.5 / public)
    print(f"Public split (~{public} molecules): about {implied['expected_public_promotions']:.0f} promotions expected, expected change "
          f"{s['report_gain']:+.4f}; one slot-1 hit moves it {1. / public:+.4f}, one slot-2 hit {.5 / public:+.4f}. "
          f"The full ranker's top-1 on report is {lift} times the judge pick's.", flush=True)
    folder = out / 'package'; folder.mkdir(parents=True, exist_ok=True)
    record = rankers['full'][0]
    manifest = finite(dict(complete=True, revision=REVISION, rdkit='2026.03.3', features=FULL_FEATURES, ranker=record,
                           head=int(cfg['head']), fragments=cfg['fragments'], tax_settings=tax_settings, uses_taxonomy=bool(profile is not None),
                           base_rate=base_rate, hidden_c3_rate=cfg['hidden_c3_rate'], losses=losses, safety=sims['full']['m'],
                           simulation=sims, models=models, implied=implied, max_promotions=int(cfg['max_promotions']),
                           source_paths={k: str(v) for k, v in runs.items()} | dict(router=str(router_run)), code=code,
                           validation='exp_099 benchmark (deleted-answer class 3 proxy); exp_137 bounds the hidden product.'))
    io.write_json(folder / MANIFEST, manifest)
    validate_package(folder)
    publication = dict(verdict='NOT_PUBLISHED')
    if cfg['publish']:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); owner = api.get_config_value('username')
        publication = io.publish(folder, f'{owner}/{cfg["package_dataset"]}', 'CASMI26 exp146 class 3 ranker')
    io.write_json(out / 'exp146_publication.json', publication)
    ranker_ok = full['report_delta_ci95'][0] > 0
    pays = sims['full']['report_gain_ci95'][0] > 0
    verdict = ('RANKER_BEATS_JUDGE' if ranker_ok else 'RANKER_NOT_BETTER') + '; ' + ('PROMOTION_PAYS' if pays else 'PROMOTION_NOT_SHOWN')
    return finite(dict(verdict=verdict, revision=REVISION, reach=reach, models=models, simulation=sims, implied=implied,
                       base_rate=base_rate, losses=losses, worker_errors=len(errors), package=str(folder), publication=publication,
                       inputs={k: str(v) for k, v in runs.items()}, seconds=time.monotonic() - started,
                       caveat='Benchmark class 3 is a deleted-answer proxy; the report role was read by exp_101-136. '
                              'The hidden read is exp_147 arm class3.'))


def validate_package(folder):
    folder = Path(folder); manifest = io.read_json(folder / MANIFEST)
    if manifest.get('complete') is not True or manifest.get('revision') != REVISION:
        raise ValueError(f'Incomplete class 3 ranker package or another revision (need {REVISION})')
    if manifest.get('rdkit') != '2026.03.3' or manifest.get('features') != FULL_FEATURES:
        raise ValueError('Unexpected RDKit or ranker features')
    missing = [k for k in ('ranker', 'head', 'fragments', 'base_rate', 'hidden_c3_rate', 'losses', 'safety') if k not in manifest]
    if missing:
        raise ValueError(f'Class 3 ranker manifest lacks {missing}')
    return manifest


def unpack(source, work):
    hits = sorted(Path(source).rglob(MANIFEST))
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected one {MANIFEST} under {source}, found {len(hits)}')
    return hits[0].parent
