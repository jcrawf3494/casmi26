"""Shared judge for exp_100–107: the four 076 development models (Author: J).

The 076 development models were trained on the 074 train role only, so they are identity-disjoint
from every benchmark molecule. The judge score of a structure is the set-independent mean logit
across models (no softmax over a list, so adding proposals never changes a baseline score). The
predicted fingerprint is the sigmoid of each model's auxiliary 2048-bit head, averaged over a
molecule's spectra and then over models. Relatives are the top-scoring allowed pool structures in
a wide neutral-mass band: absent-cohort structures are blocked, so they can never be a relative.

Production 078 weights are ineligible here (they were refit on all molecules).
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io
from .class3_bench import Bench, upstream, completed, locate


def development_run(cfg, paths):
    if cfg.get('pair_run'):
        return locate(paths.WORK, cfg['pair_run'])
    found = sorted(Path(paths.CKPTS).glob('exp_076/*/*/pair_results.json'))
    if len(found) != 1:
        raise ValueError(f'{len(found)} runs match exp_076/*/*/pair_results.json under {paths.CKPTS}: '
                         f'{[str(p.parent) for p in found]}. Set CONFIG["pair_run"] to the completed '
                         '076 development run; production 078 weights are ineligible.')
    return found[0].parent


def load_models(pair, names, device=None):
    from .sprint_train import load_model
    models = []
    for name in names:
        model, mcfg = load_model(Path(pair) / name, device=device); model.eval()
        models.append((name, model, mcfg))
    return models


def encode(models, cache, rows, device):
    """Per model: mean z over spectra; mean sigmoid(aux) over spectra."""
    import torch
    zs, fps = [], []
    with torch.inference_mode():
        for _, model, mcfg in models:
            z, a = [], []
            for i in range(0, len(rows), mcfg['spectrum_batch']):
                x, m = cache.spectra(rows[i:i + mcfg['spectrum_batch']])
                zi, ai = model.spectrum(torch.as_tensor(x, device=device), torch.as_tensor(m, device=device))
                z.append(zi); a.append(torch.sigmoid(ai))
            zs.append(torch.cat(z).mean(0).float().cpu().numpy()); fps.append(torch.cat(a).mean(0).float().cpu().numpy())
    return np.stack(zs), np.mean(fps, axis=0)


def pool_embeddings(models, pool, device, batch=16384):
    import torch
    from tqdm.auto import tqdm
    out = []
    with torch.inference_mode():
        for name, model, _ in models:
            parts = []
            for s in tqdm(range(0, len(pool.keys), batch), desc=f'{name} pool structure embeddings', miniters=5, maxinterval=20):
                fp = torch.as_tensor(pool.fps(np.arange(s, min(s + batch, len(pool.keys)))), device=device)
                parts.append(model.candidates(fp).half())
            out.append(torch.cat(parts))
    return out


def judge(cfg, paths, out):
    import torch
    from tqdm.auto import tqdm
    started = time.monotonic(); out = Path(out)
    bench = Bench(upstream(cfg, paths, 'benchmark')); pair = development_run(cfg, paths)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = load_models(pair, cfg['models'], device); scopes = {}
    for name, _, _ in models:
        scope = io.read_json(pair / name / 'training_scope.json')
        keys = scope.get('training_keys') or []
        if scope.get('production_refit'):
            raise ValueError(f'{name} is a production refit; use the 076 development run')
        scopes[name] = bench.assert_disjoint(keys, f'{name} training keys') if keys else dict(checked=0, overlap='unknown')
    # Adaptation molecules: 074 calibration/report molecules NOT in the benchmark. Their judge
    # predictions are out-of-sample (the models never trained on them) and train the decoders.
    mol = bench.cache.mol
    pool_set = mol[mol.role.isin(['calibration', 'report']) & ~mol.key.isin(list(bench.benchmark_keys)) & mol.key.isin(list(bench.cache.groups))]
    keys = pool_set.key.to_numpy().copy(); np.random.default_rng(cfg['seed']).shuffle(keys)
    keys = keys[:cfg['adaptation_molecules']]
    neutral = bench.cache.spec.neutral_mass.to_numpy().astype(float)
    adapt = pd.DataFrame(dict(molecule_id=[f'ad_{i:05d}' for i in range(len(keys))], key=keys))
    adapt['smiles'] = adapt.key.map(bench.cache.by_key.smiles); adapt['formula'] = adapt.key.map(bench.cache.by_key.formula)
    adapt['role'] = adapt.key.map(bench.cache.by_key.role)
    adapt['spectrum_rows'] = [bench.cache.groups[k].tolist() for k in adapt.key]
    adapt['neutral_mass'] = [float(np.nanmedian(neutral[r])) for r in adapt.spectrum_rows]
    adapt = adapt[np.isfinite(adapt.neutral_mass)].reset_index(drop=True)
    io.write_frame(out / 'adaptation.parquet', adapt)
    items = [(m, rows, mass, 'benchmark') for m, rows, mass in zip(bench.queries.molecule_id, bench.queries.spectrum_rows, bench.queries.neutral_mass)]
    items += [(m, rows, mass, 'adaptation') for m, rows, mass in zip(adapt.molecule_id, adapt.spectrum_rows, adapt.neutral_mass)]
    emb = pool_embeddings(models, bench.pool, device)
    temps = torch.tensor([mcfg['temperature'] for _, _, mcfg in models], device=device)
    mass = bench.pool.mass; keys_arr = np.asarray(bench.pool.keys); smiles_arr = bench.pool.frame.smiles.to_numpy()
    Z = np.zeros((len(items), len(models), emb[0].shape[1]), np.float32); FP = np.zeros((len(items), 2048), np.float16)
    base_rows, rel_rows = [], []
    for i, (mid, rows, m, kind) in enumerate(tqdm(items, desc='Judge: z, fingerprints, baseline, relatives', miniters=10, maxinterval=20)):
        z, fp = encode(models, bench.cache, np.asarray(rows), device); Z[i] = z; FP[i] = fp.astype(np.float16)
        zt = torch.as_tensor(z, device=device)

        def scores(ids):
            ids_t = torch.as_tensor(ids, device=device)
            values = torch.stack([(e[ids_t].float() @ zt[j]) / temps[j] for j, e in enumerate(emb)]).mean(0)
            return values.cpu().numpy()
        if kind == 'benchmark':
            ids = bench.window(m, cfg['candidate_ppm'])
            if len(ids):
                s = scores(ids); order = np.lexsort((keys_arr[ids], -s))[:cfg['baseline_keep']]
                base_rows.append(pd.DataFrame(dict(molecule_id=mid, candidate_key=keys_arr[ids[order]],
                    smiles=smiles_arr[ids[order]], score=s[order], rank=np.arange(1, len(order) + 1))))
        lo, hi = np.searchsorted(mass, m - cfg['relative_band_da']), np.searchsorted(mass, m + cfg['relative_band_da'])
        band = np.arange(lo, hi); band = band[~bench.blocked[lo:hi]]
        if len(band):
            s = scores(band); order = np.argsort(-s, kind='stable')[:cfg['relatives'] + 1]
            rel_rows.append(pd.DataFrame(dict(molecule_id=mid, relative_rank=np.arange(1, len(order) + 1),
                candidate_key=keys_arr[band[order]], smiles=smiles_arr[band[order]],
                score=s[order], mass=mass[band[order]])))
    np.save(out / 'z.npy', Z); np.save(out / 'fingerprints.npy', FP)
    io.write_frame(out / 'index.parquet', pd.DataFrame(dict(molecule_id=[x[0] for x in items], set=[x[3] for x in items], row=np.arange(len(items)))))
    baseline = pd.concat(base_rows, ignore_index=True); relatives = pd.concat(rel_rows, ignore_index=True)
    leaked = relatives[relatives.candidate_key.isin(bench.blocked_keys)]
    if len(leaked):
        raise AssertionError('a blocked structure was offered as a relative')
    io.write_frame(out / 'baseline.parquet', baseline); io.write_frame(out / 'relatives.parquet', relatives)
    io.write_json(out / 'judge.json', dict(pair=str(Path(pair).resolve()), models=cfg['models'], scopes=scopes,
        temperatures=[float(t) for t in temps.cpu()]))
    from .class3_eval import reciprocal, breakdown
    answers = bench.answers(); rr = reciprocal(baseline[baseline['rank'] <= 25], answers)
    truth = answers.set_index('molecule_id')
    fp_quality = []
    for mid, row in zip(bench.queries.molecule_id, range(len(bench.queries))):
        true = np.unpackbits(sd.chemistry(truth.at[mid, 'smiles'])[-1]).astype(bool); pred = FP[row].astype(float) > .5
        fp_quality.append(float((true & pred).sum() / max((true | pred).sum(), 1)))
    metrics = dict(verdict='JUDGE_READY', scopes=scopes, adaptation_molecules=len(adapt), benchmark_molecules=len(bench.queries),
        baseline=breakdown(rr, answers), predicted_fp_tanimoto_mean=float(np.mean(fp_quality)), seconds=time.monotonic() - started)
    return completed(out, 'judge', paths, metrics)


class Judge:
    """Score any SMILES for a benchmark or adaptation molecule with the stored z vectors."""

    def __init__(self, folder, device='cpu'):
        self.folder = Path(folder); rec = io.read_json(self.folder / 'judge.json')
        index = pd.read_parquet(self.folder / 'index.parquet'); self.row = dict(zip(index.molecule_id, index.row))
        self.z = np.load(self.folder / 'z.npy'); self.fp = np.load(self.folder / 'fingerprints.npy', mmap_mode='r')
        self.device = device; self.models = load_models(rec['pair'], rec['models'], device)

    def fingerprint(self, molecule_id):
        return np.asarray(self.fp[self.row[molecule_id]], dtype=np.float32)

    def relatives(self, molecule_id, exclude_key=None, limit=None):
        table = getattr(self, '_relatives', None)
        if table is None:
            self._relatives = table = pd.read_parquet(self.folder / 'relatives.parquet')
        g = table[table.molecule_id.eq(molecule_id)].sort_values('relative_rank')
        if exclude_key is not None:
            g = g[g.candidate_key.ne(exclude_key)]
        return g.head(limit) if limit else g

    def score(self, molecule_id, smiles):
        import torch
        z = self.z[self.row[molecule_id]]; packed, ok = [], []
        for s in smiles:
            try:
                packed.append(sd.chemistry(s)[-1]); ok.append(True)
            except (ValueError, TypeError):
                packed.append(np.zeros(256, np.uint8)); ok.append(False)
        if not packed:
            return np.zeros(0)
        fp = torch.as_tensor(np.unpackbits(np.stack(packed), axis=-1).astype(np.float32), device=self.device)
        with torch.inference_mode():
            values = np.mean([(model.candidates(fp) @ torch.as_tensor(z[j], device=self.device)).cpu().numpy() / mcfg['temperature']
                for j, (_, model, mcfg) in enumerate(self.models)], axis=0)
        return np.where(ok, values, np.nan)
