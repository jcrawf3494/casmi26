"""Class 3 generator benchmark for exp_099–107 (Author: J).

Held-out molecules come only from the 074 cache's calibration and report roles, so the four
076 development models (trained on the 074 train role) never saw them. Two cohorts:

- ``absent``: the structure is removed from every candidate source (pool rows, relatives, edit
  and derivative seeds, generator training structures). This is the class 3 proxy.
- ``present``: the structure stays in the pool, only its reference spectra are unused. This is
  the class 2-like control that measures damage to molecules retrieval already solves.

Every proposer reads the label-free ``queries.parquet`` (opaque molecule ids, spectrum rows,
neutral mass, formula hypotheses). Answers, relatives similarity and FRIGID pretraining groups live
in ``answers.parquet`` and are read only by evaluation. Keys are metric keys (stereo removed,
RDKit tautomer canonical InChIKey14), so tautomers and stereoisomers collapse to one excluded key.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io

STAGES = 'workflow/class3'
_POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def locate(base, value):
    p = Path(value)
    return p if p.is_absolute() else Path(base) / p


def upstream(cfg, paths, name):
    """Exact CONFIG override first, else the pointer the finished stage wrote."""
    value = cfg.get(name + '_run')
    if value:
        return locate(paths.WORK, value)
    record = locate(paths.WORK, STAGES) / (name + '.json')
    if not record.exists():
        raise FileNotFoundError(f'Run the {name} stage first, or set CONFIG["{name}_run"] to its completed run.')
    return Path(io.read_json(record)['run'])


BENCH_FILES = ('benchmark.json', 'queries.parquet', 'answers.parquet', 'pool_blocked.npy',
               'exclusions.parquet', 'formula_hypotheses.parquet')
JUDGE_FILES = ('judge.json', 'index.parquet', 'z.npy', 'fingerprints.npy', 'baseline.parquet')


def require_files(run, names, key):
    """A resolved upstream run really holds the files a stage reads."""
    run = Path(run)
    missing = [n for n in names if not (run / n).exists()]
    if missing:
        present = sorted(p.name for p in run.iterdir()) if run.is_dir() else []
        raise FileNotFoundError(f'{run} is missing {missing} (holds: {present}). '
                                f'Point CONFIG["{key}"] at a completed run.')
    return run


def require_stages(cfg, paths, stages):
    """Resolve every upstream run BEFORE the expensive work, not in the reporting tail.

    ``stages`` maps a stage name to the files that stage must already hold, so a missing
    pointer or an incomplete run fails in the first seconds of the notebook.
    """
    return {name: require_files(upstream(cfg, paths, name), files, name + '_run')
            for name, files in stages.items()}


def finite(value):
    """JSON records forbid NaN: an undefined statistic (empty group) is recorded as None."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def completed(out, name, paths, metrics):
    metrics = finite(metrics)
    io.write_json(Path(out) / 'complete.json', dict(stage=name, metrics=metrics))
    io.write_json(locate(paths.WORK, STAGES) / (name + '.json'), dict(run=str(Path(out).resolve())))
    return metrics


def popcount(words):
    """Row popcounts of a packed uint8 matrix (works on numpy with or without bitwise_count)."""
    words = np.ascontiguousarray(words)
    if hasattr(np, 'bitwise_count') and words.shape[-1] % 8 == 0:
        return np.bitwise_count(words.view(np.uint64)).sum(-1, dtype=np.int64)
    return _POP[words].sum(-1, dtype=np.int64)


def tanimoto(query, packed, packed_pop=None):
    """Tanimoto between one packed fingerprint and every row of a packed matrix."""
    query = np.ascontiguousarray(query, dtype=np.uint8)
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    inter = popcount(packed & query[None, :])
    total = (packed_pop if packed_pop is not None else popcount(packed)) + popcount(query[None, :])[0] - inter
    return np.where(total > 0, inter / np.maximum(total, 1), 0.).astype(np.float32)


def nearest_allowed(query, packed, packed_pop, allowed, block=262144):
    best, where = -1., -1
    for s in range(0, len(packed), block):
        sim = tanimoto(query, packed[s:s + block], packed_pop[s:s + block])
        sim[~allowed[s:s + block]] = -1
        j = int(np.argmax(sim)) if len(sim) else -1
        if j >= 0 and sim[j] > best:
            best, where = float(sim[j]), s + j
    return best, where


def cache_frame(cache, rows):
    """Peaks as stored in the 074 cache (top peaks, float32) with label-free metadata."""
    x, m = cache.spectra(np.asarray(rows, dtype=np.int64)); out = []
    for xi, mi in zip(x, m):
        keep = xi[:, 3] > 0; ai = int(round(float(mi[6]) * len(sd.ADDUCTS)))
        out.append(dict(ms2_mzs=xi[keep, 0].astype(float), ms2_normalized_intensities=(xi[keep, 1].astype(float) ** 2),
            precursor_mz=float(mi[0]) * 1000, adduct=sd.ADDUCTS[ai - 1] if ai else 'unknown',
            ionization_mode='negative' if mi[3] < 0 else 'positive',
            instrument='tims' if mi[4] else 'tof' if mi[5] else 'other',
            collision_energy=float(mi[1]) * 100 if mi[2] else None))
    return pd.DataFrame(out)


def assign(mol, cfg, rng):
    """Seeded sample per role and seeded cohort; nothing looks at difficulty or answers."""
    rows = []
    for role, n in cfg['molecules_per_role'].items():
        if role not in ('calibration', 'report'):
            raise ValueError('benchmark molecules must come from 074 calibration/report roles only')
        keys = mol.loc[mol.role.eq(role), 'key'].to_numpy().copy(); rng.shuffle(keys)
        keys = keys[:n]
        absent = rng.random(len(keys)) < cfg['absent_fraction']
        rows += [dict(key=k, role=role, cohort='absent' if a else 'present') for k, a in zip(keys, absent)]
    return pd.DataFrame(rows)


def raw_key_map(train_path):
    """Metric key -> raw train inchikey14 values (FRIGID's exclusions use raw first blocks)."""
    frame = pd.read_parquet(train_path, columns=['normalized_smiles', 'inchikey14']).drop_duplicates()
    found = {}
    for s, raw in zip(frame.normalized_smiles, frame.inchikey14):
        try:
            key = sd.chemistry(s)[0]
        except ValueError:
            continue
        found.setdefault(key, set()).add(str(raw)[:14])
    return found


def frigid_exclusions(source):
    table = pd.read_csv(source, dtype=str)
    column = 'inchi' if 'inchi' in table else table.columns[0]
    return set(table[column].dropna().str[:14])


def train_formula_scorer(cache, keys, cfg, device, out):
    """exp_018 v3 listwise scorer, retrained on 074 train-role molecules only (no held-out molecule)."""
    import torch
    from tqdm.auto import tqdm
    from . import formula_model as fm
    slates = []
    for key in tqdm(keys, desc='Formula training slates', miniters=10, maxinterval=20):
        rows = cache.groups[key]; mass = float(np.nanmedian(cache.spec.neutral_mass.to_numpy()[rows].astype(float)))
        counts = fm.parse_formula(str(cache.by_key.at[key, 'formula']))
        if counts is None or not np.isfinite(mass):
            continue
        cands, _ = fm.enumerate_formulas(mass, cfg['formula_ppm'], cfg['element_bounds'], cfg['max_nodes'], cfg['max_train_candidates'])
        truth = fm.to_formula(counts); index = next((i for i, c in enumerate(cands) if c[0] == truth), None)
        if index is None:
            continue
        slates.append((fm.candidate_features(cache_frame(cache, rows), cands, mass, cfg), index))
    if len(slates) < 20:
        raise ValueError('too few formula training slates')
    rng = np.random.default_rng(cfg['seed']); order = rng.permutation(len(slates))
    hold = set(order[:max(1, len(slates) // 10)].tolist())
    train = [s for i, s in enumerate(slates) if i not in hold]; valid = [s for i, s in enumerate(slates) if i in hold]
    model = fm.scorer_model(cfg['formula_hidden'], fm.feature_width()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['formula_lr'], weight_decay=cfg['formula_weight_decay'])
    best, best_state, log = float('inf'), None, []
    for epoch in tqdm(range(cfg['formula_epochs']), desc='Formula scorer epochs', miniters=1):
        model.train(); opt.zero_grad(set_to_none=True)
        for n, j in enumerate(np.random.default_rng(cfg['seed'] + epoch).permutation(len(train))):
            x, i = train[j]
            loss = fm.batch_formula_loss(model(torch.from_numpy(x).to(device)).squeeze(-1), i) / cfg['formula_batch']
            loss.backward()
            if (n + 1) % cfg['formula_batch'] == 0:
                opt.step(); opt.zero_grad(set_to_none=True)
        opt.step(); opt.zero_grad(set_to_none=True); model.eval()
        with torch.no_grad():
            ce = float(np.mean([fm.batch_formula_loss(model(torch.from_numpy(x).to(device)).squeeze(-1), i).item() for x, i in valid]))
        log.append(dict(epoch=epoch, validation_ce=ce))
        if ce < best:
            best, best_state = ce, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); torch.save(best_state, Path(out) / 'formula_scorer.pt')
    return model, dict(training_slates=len(train), validation_slates=len(valid), log=log, best_validation_ce=best)


def formula_hypotheses(model, cache, rows_by_id, masses, cfg, device):
    import torch
    from tqdm.auto import tqdm
    from . import formula_model as fm
    out = []
    for mid, rows in tqdm(rows_by_id.items(), desc='Formula hypotheses', miniters=10, maxinterval=20):
        cands, meta = fm.enumerate_formulas(masses[mid], cfg['formula_ppm'], cfg['element_bounds'], cfg['max_nodes'], cfg['formula_infer_candidates'])
        if not cands:
            continue
        x = fm.candidate_features(cache_frame(cache, rows), cands, masses[mid], cfg)
        with torch.no_grad():
            scores = model(torch.from_numpy(x).to(device)).squeeze(-1).cpu().numpy()
        for rank, h in enumerate(fm.pick_candidates(cands, scores, cfg['formula_top_k']), 1):
            out.append(dict(molecule_id=mid, rank=rank, formula=h['formula'], log_prior=h['score'],
                neutral_mass=h['neutral_mass'], enumeration_truncated=bool(meta['truncated'])))
    return pd.DataFrame(out, columns=['molecule_id', 'rank', 'formula', 'log_prior', 'neutral_mass', 'enumeration_truncated'])


def benchmark(cfg, paths, out):
    """Freeze cohorts, exclusions and groups BEFORE any proposer runs."""
    import torch
    started = time.monotonic(); out = Path(out)
    cache = sd.Cache(locate(paths.WORK, cfg['cache'])); pool = sd.Pool(locate(paths.WORK, cfg['pool']))
    train_path = locate(paths.WORK, cfg['train_path']) if cfg.get('train_path') else Path(paths.TRAIN_PARQUET)
    if not cache.info.get('full_input') and cfg['tier'] != 'Good':
        raise ValueError('Better/Best need the completed full-input 074 cache')
    rng = np.random.default_rng(cfg['seed'])
    picked = assign(cache.mol[cache.mol.key.isin(list(cache.groups))], cfg, rng)
    picked['molecule_id'] = [f'c3_{i:05d}' for i in range(len(picked))]
    neutral = cache.spec.neutral_mass.to_numpy().astype(float)
    picked['spectrum_rows'] = [cache.groups[k].tolist() for k in picked.key]
    picked['neutral_mass'] = [float(np.nanmedian(neutral[r])) if np.isfinite(neutral[r]).any() else np.nan for r in picked.spectrum_rows]
    picked = picked[np.isfinite(picked.neutral_mass)].reset_index(drop=True)
    modes = []
    for rows in picked.spectrum_rows:
        _, m = cache.spectra(rows); modes.append('positive' if (m[:, 3] > 0).any() else 'negative')
    picked['ionization'] = modes; picked['n_spectra'] = picked.spectrum_rows.map(len)
    # Exclusions: metric key (covers tautomers/stereoisomers) plus the raw train first blocks.
    raw = raw_key_map(train_path)
    picked['raw_inchikey14'] = [sorted(raw.get(k, {k})) for k in picked.key]
    in_pool = picked.key.map(lambda k: k in pool.at)
    blocked = np.zeros(len(pool.keys), dtype=bool)
    absent_rows = [pool.at[k] for k in picked.loc[picked.cohort.eq('absent'), 'key'] if k in pool.at]
    blocked[absent_rows] = True
    np.save(out / 'pool_blocked.npy', blocked)
    exclusions = picked[['key', 'cohort', 'raw_inchikey14']].assign(exclude_structure=picked.cohort.eq('absent'),
        exclude_reference_spectra=True, was_in_pool=in_pool)
    io.write_frame(out / 'exclusions.parquet', exclusions)
    # Groups (label-derived, evaluation only): close known relative and FRIGID pretraining exposure.
    packed = np.asarray(pool.packed); packed_pop = popcount(packed)
    relative_allowed = ~blocked.copy()
    for k in picked.key:
        if k in pool.at:
            relative_allowed[pool.at[k]] = False
    from tqdm.auto import tqdm
    sims, rel = [], []
    for k in tqdm(picked.key, desc='Nearest allowed relative (evaluation groups)', miniters=10, maxinterval=20):
        s, j = nearest_allowed(sd.chemistry(cache.by_key.at[k, 'smiles'])[-1], packed, packed_pop, relative_allowed)
        sims.append(s); rel.append(pool.keys[j] if j >= 0 else None)
    excluded = frigid_exclusions(cfg['frigid_exclusions_url'])
    answers = picked[['molecule_id', 'key', 'role', 'cohort', 'ionization']].rename(columns={'key': 'answer_key'})
    answers['smiles'] = picked.key.map(cache.by_key.smiles); answers['formula'] = picked.key.map(cache.by_key.formula)
    answers['relative_similarity'] = sims; answers['relative_key'] = rel
    answers['relative_group'] = np.where(np.asarray(sims) >= cfg['relative_threshold'], 'close_relative', 'no_close_relative')
    answers['frigid_group'] = [('frigid_excluded' if ({k} | set(r)) & excluded else 'frigid_unknown') for k, r in zip(picked.key, picked.raw_inchikey14)]
    answers['in_database'] = picked.cohort.eq('present') & in_pool
    answers['novelty_proxy'] = np.where(answers.in_database, 'C2', 'C3')
    io.write_frame(out / 'answers.parquet', answers)
    # Formula hypotheses from a scorer retrained on train-role molecules only.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_keys = cache.mol.loc[cache.mol.role.eq('train'), 'key'].to_numpy().copy(); rng.shuffle(train_keys)
    train_keys = [k for k in train_keys if k in cache.groups][:cfg['formula_train_molecules']]
    if set(train_keys) & set(picked.key):
        raise AssertionError('formula scorer would see a benchmark molecule')
    model, fit = train_formula_scorer(cache, train_keys, cfg, device, out); model.eval()
    hyp = formula_hypotheses(model, cache, dict(zip(picked.molecule_id, picked.spectrum_rows)),
        dict(zip(picked.molecule_id, picked.neutral_mass)), cfg, device)
    io.write_frame(out / 'formula_hypotheses.parquet', hyp)
    queries = picked[['molecule_id', 'role', 'cohort', 'neutral_mass', 'ionization', 'n_spectra', 'spectrum_rows']]
    io.write_frame(out / 'queries.parquet', queries)
    truth = answers.set_index('molecule_id').formula
    hit = hyp.assign(true=hyp.formula.eq(hyp.molecule_id.map(truth)))
    first = hit[hit.true].groupby('molecule_id')['rank'].min()
    formula_metrics = {f'top{k}': float((first <= k).sum() / max(len(queries), 1)) for k in (1, 3, cfg['formula_top_k'])}
    io.write_json(out / 'benchmark.json', dict(cache=str(cache.folder.resolve()), pool=str(pool.folder.resolve()),
        train_path=str(train_path), frigid_exclusions=cfg['frigid_exclusions_url'], molecules=len(queries)))
    counts = answers.groupby(['role', 'cohort', 'relative_group', 'frigid_group', 'ionization']).size().reset_index(name='n')
    metrics = dict(verdict='BENCHMARK_FROZEN', molecules=len(queries), groups=counts.to_dict('records'),
        absent_rows_blocked=int(blocked.sum()), absent_not_in_pool=int((~in_pool & picked.cohort.eq('absent')).sum()),
        formula_scorer=fit, formula_hypothesis_accuracy=formula_metrics, seconds=time.monotonic() - started)
    return completed(out, 'benchmark', paths, metrics)


class Bench:
    """Read-only view of a frozen benchmark. Proposers use queries, windows and hypotheses only."""

    def __init__(self, folder):
        self.folder = Path(folder); self.record = io.read_json(self.folder / 'benchmark.json')
        self.queries = pd.read_parquet(self.folder / 'queries.parquet')
        self.cache = sd.Cache(self.record['cache']); self.pool = sd.Pool(self.record['pool'])
        self.blocked = np.load(self.folder / 'pool_blocked.npy')
        if len(self.blocked) != len(self.pool.keys):
            raise ValueError('pool changed since the benchmark was frozen')
        ex = pd.read_parquet(self.folder / 'exclusions.parquet')
        self.blocked_keys = set(ex.loc[ex.exclude_structure, 'key'])
        self.benchmark_keys = set(ex.key)  # for asserting training sets, never as a feature
        self.hypotheses = pd.read_parquet(self.folder / 'formula_hypotheses.parquet')
        self.rows = dict(zip(self.queries.molecule_id, self.queries.spectrum_rows.map(list)))
        self.mass = dict(zip(self.queries.molecule_id, self.queries.neutral_mass))

    def answers(self):
        return pd.read_parquet(self.folder / 'answers.parquet')

    def spectra(self, molecule_id):
        return self.cache.spectra(self.rows[molecule_id])

    def frame(self, molecule_id):
        return cache_frame(self.cache, self.rows[molecule_id])

    def window(self, mass, ppm):
        ids = self.pool.window(mass, ppm)
        return ids[~self.blocked[ids]]

    def allowed_key(self, key):
        return key not in self.blocked_keys

    def formulas(self, molecule_id):
        h = self.hypotheses[self.hypotheses.molecule_id.eq(molecule_id)].sort_values('rank')
        return list(zip(h.formula, h.log_prior))

    def assert_disjoint(self, keys, what):
        overlap = set(keys) & self.benchmark_keys
        if overlap:
            raise AssertionError(f'{what} contains {len(overlap)} benchmark molecules')
        return dict(checked=len(set(keys)), overlap=0)
