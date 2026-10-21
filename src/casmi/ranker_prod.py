"""Production fingerprint ranker and the fused Kaggle submission (shared by both paths, 2026-10-18).

exp_015/016 established the two-view spectrum->fingerprint ranker as the Layer B channel, but it
only ever ran inside CV notebooks: nothing packaged it, so the leaderboard has only seen Layer A.
This module is the train-once / infer-offline split:

- `exp_027` (Colab A100) trains the single-spectrum and merged-spectrum views on every train
  structure except a held-out selection set, against same-window decoys drawn from the pool, and
  exports a Kaggle Dataset folder: two state dicts, the pool, its packed fingerprints and a meta
  record carrying `external_data`.
- `exp_028` (Kaggle, offline) loads that folder, ranks each test molecule's window, fuses with
  Layer A and writes submission.csv.

Path A trains and ranks against the train-only pool; path B against train ∪ COCONUT (exp_005 v2).
Decoys come from the same pool the model will rank at inference, so path B also trains on the
denser slates it will face. Candidate masses come from STRUCTURES (`ownweights.structure_mass`),
never from a precursor, which is the exp_021 audit's correction.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from . import analog as an, fp_ranker as fr, ownweights as ow
from .metric import dedupe_candidates

# Neutral mass = mz * charge - shift. Covers every adduct seen in train and test. The exp_014/015/016
# CONFIGs carried '[M+Cl]-': (-34.969402, 1), which puts a chloride query ~70 Da from its own
# structure; the sign here is the correct one (as in ownweights.neutral_mass).
ADDUCT_SHIFTS = {'[M+H]+': (1.007276, 1), '[M-H]-': (-1.007276, 1), '[M+Na]+': (22.989218, 1),
                 '[M+K]+': (38.963158, 1), '[M+NH4]+': (18.033823, 1), '[M+Cl]-': (34.969402, 1),
                 '[M+CH2O2-H]-': (44.998201, 1), '[M+C2H4O2-H]-': (59.013851, 1),
                 '[M-H2O+H]+': (-17.003289, 1), '[M-H2O-H]-': (-19.017841, 1),
                 '[M-2H2O+H]+': (-35.013854, 1), '[M+2H]2+': (2.014552, 2)}


def query_mass(row, cfg):
    return an.neutral_mass(row.precursor_mz, row.adduct, cfg.get('adduct_shifts', ADDUCT_SHIFTS))

DATASET_FILES = ('single.pt', 'merged.pt', 'ranker_pool.parquet', 'ranker_pool_fps.npy',
                 'ranker_meta.json')

def eval_spectra(group, cfg):
    """The spectra one molecule is ranked from.

    Default (`adduct_first` unset): the first `spectra_eval` rows, exactly as every run before
    2026-10-21 took them, so existing bars stay comparable.

    With `cfg['adduct_first']` (idea_080): the first `spectra_eval` rows whose adduct yields a
    finite neutral mass. `rank_molecule_ids` takes the median of the usable masses and returns
    nothing at all when none of the chosen rows has one, so a molecule whose first four spectra
    all carry an adduct with no shift (exp_027 cell 03 lists 103 such strings) loses its whole
    window even when a fifth spectrum could have supplied it. Falls back to the plain head when
    no spectrum is usable, which keeps the return non-empty and the behaviour identical there.
    """
    n = cfg['spectra_eval']
    if not cfg.get('adduct_first'):
        return group.head(n)
    usable = group[[bool(np.isfinite(query_mass(r, cfg))) for _, r in group.iterrows()]]
    return usable.head(n) if len(usable) else group.head(n)


def query_mass_reach(groups, keys, cfg):
    """How many molecules get a mass window under each policy — the count idea_080 asks for.

    `head_none` is what we lose today; `rescued` is what `adduct_first` would buy. Both are
    measured on the same molecules, so the difference is the whole value of the switch and is
    worth printing beside any bar that `adduct_first` is meant to move.
    """
    keys = list(keys)
    head_none = first = rescued = 0
    plain, picked = dict(cfg, adduct_first=False), dict(cfg, adduct_first=True)

    def has_mass(frame):
        return any(np.isfinite(query_mass(r, cfg)) for _, r in frame.iterrows())

    for key in keys:
        group = groups[key]
        h, a = has_mass(eval_spectra(group, plain)), has_mass(eval_spectra(group, picked))
        head_none += (not h)
        first += (not a)
        rescued += (a and not h)
    return dict(molecules=len(keys), head_none=head_none,
                adduct_first_none=first, rescued=rescued)




def train_structures(frame, progress=lambda x: x):
    """One row per train metric key: representative SMILES and its structure mass."""
    first = frame.groupby('canonical_key', sort=True).normalized_smiles.min()
    rows = [(k, s, ow.structure_mass(s)) for k, s in progress(list(first.items()))]
    out = pd.DataFrame(rows, columns=['canonical_key', 'smiles', 'mass'])
    return out[np.isfinite(out.mass)].assign(source='train').reset_index(drop=True)


def ranking_pool(train_pool, external=None):
    """Train structures, plus an external pool when the run is path B, deduped by metric key.

    Train rows win a tie so a structure with spectra keeps its train representative.
    """
    parts = [train_pool[['canonical_key', 'smiles', 'mass', 'source']]]
    if external is not None:
        parts.append(external[['canonical_key', 'smiles', 'mass']].assign(source='external'))
    pool = pd.concat(parts, ignore_index=True).drop_duplicates('canonical_key', keep='first')
    pool = pool[np.isfinite(pool.mass)]
    return pool.sort_values(['mass', 'canonical_key'], kind='stable').reset_index(drop=True)


def packed_fingerprints(smiles, bits, radius, progress=lambda x: x):
    """Morgan bits packed 8 per byte, so a ~1M-structure pool is ~256 MB instead of ~8 GB.

    Unparseable structures get an all-zero row and are reported in `valid`.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    packed = np.zeros((len(smiles), bits // 8), dtype=np.uint8)
    valid = np.zeros(len(smiles), dtype=bool)
    for i, smi in enumerate(progress(list(smiles))):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            packed[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
            valid[i] = True
    return packed, valid


def unpack(packed, idx, bits):
    return np.unpackbits(packed[np.asarray(idx, dtype=np.int64)], axis=-1, count=bits).astype(np.float32)


class Pool:
    """Mass-sorted ranking pool with packed fingerprints and O(log N) windows."""

    def __init__(self, frame, packed, bits):
        if not frame['mass'].is_monotonic_increasing:
            raise ValueError('pool must be mass-sorted')
        self.frame = frame.reset_index(drop=True)
        self.packed, self.bits = packed, bits
        self.mass = self.frame['mass'].to_numpy(dtype=float)
        self.order = np.arange(len(self.mass))
        self.at = {k: i for i, k in enumerate(self.frame.canonical_key)}
        self.smiles = self.frame.smiles.tolist()
        self.keys = self.frame.canonical_key.tolist()

    def window(self, mass, ppm):
        return fr.mass_window_sorted(self.mass, self.order, mass, ppm)

    def fps(self, idx):
        return unpack(self.packed, idx, self.bits)

    def nearest(self, mass, n):
        """`n` pool rows nearest in mass: the filler when a window holds fewer than 25."""
        if not np.isfinite(mass):
            return np.empty(0, dtype=np.int64)
        pos = int(np.searchsorted(self.mass, mass))
        lo, hi = max(0, pos - n), min(len(self.mass), pos + n)
        span = np.arange(lo, hi)
        return span[np.argsort(np.abs(self.mass[span] - mass), kind='stable')][:n]


def molecule_groups(frame, keys):
    return {k: g for k, g in frame[frame.canonical_key.isin(keys)].groupby('canonical_key', sort=True)}


def sample_batch(groups, keys, pool, cfg, rng, view):
    """One training batch: inputs and the [true, decoys...] slate for each sampled molecule.

    Molecules whose true structure is outside its own window, or whose window holds no other
    structure, are skipped rather than trained on a degenerate slate (idea_050).
    """
    xs, slates = [], []
    for key in rng.choice(keys, size=cfg['batch_size'], replace=True):
        grp = groups[key]
        chosen = grp.iloc[int(rng.integers(len(grp)))]
        qm = query_mass(chosen, cfg)
        ids = pool.window(qm, cfg['candidate_ppm'])
        true = pool.at.get(key)
        if true is None or true not in set(ids.tolist()):
            continue
        slate = fr.make_decoys(true, ids, cfg['n_decoys'], rng)
        if slate is None:
            continue
        if view == 'merged':
            pick = rng.choice(len(grp), size=min(len(grp), cfg['merged_spectra']), replace=False)
            rows = [grp.iloc[int(i)] for i in pick]
        else:
            rows = [chosen]
        xs.append(fr.merge_view(rows, cfg, qm))
        slates.append(slate)
    if not slates:
        return None, None
    slates = np.stack(slates)
    fps = pool.fps(slates.reshape(-1)).reshape(slates.shape[0], slates.shape[1], -1)
    return np.stack(xs), fps


def embed(models, rows, mass, cfg, device='cpu'):
    """Two-view embedding of one molecule: mean of single-spectrum outputs, and the merged view."""
    import torch
    with torch.no_grad():
        single = np.mean([models['single'](torch.from_numpy(fr.merge_view([r], cfg, mass))[None]
                                           .to(device)).cpu().numpy()[0] for r in rows], axis=0)
        merged = models['merged'](torch.from_numpy(fr.merge_view(rows, cfg, mass))[None]
                                  .to(device)).cpu().numpy()[0]
    return single, merged


def rank_molecule_ids(models, rows, pool, cfg, device='cpu', n=25, embedding=None):
    """Pool row indices in ranked order (window by score, then nearest-mass filler) and the window size.

    `embedding` is the `(single, merged)` pair `embed` would produce. It depends on the spectra and
    the query mass but not on `candidate_ppm`, so a caller sweeping the window (exp_035) passes it
    in once instead of paying for the same forward pass per setting. Left out, it is computed here
    and the behaviour is exactly as before.
    """
    masses = [query_mass(r, cfg) for r in rows]
    masses = [m for m in masses if np.isfinite(m)]
    if not masses:
        return [], 0
    mass = float(np.median(masses))
    ids = pool.window(mass, cfg['candidate_ppm'])
    scores = None
    if len(ids):
        single, merged = embedding if embedding is not None else embed(models, rows, mass, cfg, device)
        scores = fr.two_view_scores(single, merged, pool.fps(ids))
    return order_from_scores(ids, scores, pool, mass, n), int(len(ids))


def order_from_scores(ids, scores, pool, mass, n=25):
    """Window rows by descending score (ties by metric key), then the nearest-mass filler.

    Split out of `rank_molecule_ids` so a caller that adjusts the scores before ordering — a
    source prior, a re-weighting — builds its list exactly the way the ranker's own is built,
    filler and tie-break included, instead of a near-copy that drifts away from it.
    """
    ordered = []
    if scores is not None and len(ids):
        ordered = [int(i) for i, _ in sorted(zip(list(ids), scores),
                                             key=lambda t: (-float(t[1]), pool.keys[int(t[0])]))]
    seen = set(ordered)
    ordered += [int(i) for i in pool.nearest(mass, 4 * n) if int(i) not in seen]
    return ordered


def rank_molecule(models, rows, pool, cfg, device='cpu', n=25, embedding=None):
    """Ranked SMILES (up to `n`, deduped by metric key) and the window size for one molecule."""
    ordered, window = rank_molecule_ids(models, rows, pool, cfg, device, n, embedding)
    return dedupe_candidates([pool.smiles[i] for i in ordered], max_n=n), window


def fuse(layer_a, layer_a_top, ranker, cfg, n=25):
    """Confidence-gated merge of Layer A and the ranker into one deduped 25-slot list.

    A confident library match (top Layer A similarity >= `fusion_tau`) leads with Layer A's top
    `fusion_lead_a` entries, then the ranker; otherwise the ranker leads with its top
    `fusion_lead_ranker`, then Layer A. Remaining slots alternate. This is the simplest routing
    exp_016 supports (idea_056/074); the threshold is a CONFIG value, not a tuned one.
    """
    return dedupe_candidates(fuse_order(layer_a, layer_a_top, ranker, cfg), max_n=n)


def fuse_order(layer_a, layer_a_top, ranker, cfg):
    """The merged order `fuse` dedupes: works on SMILES or on metric keys alike (exp_030)."""
    if layer_a_top is not None and layer_a_top >= cfg['fusion_tau']:
        head = list(layer_a[:cfg['fusion_lead_a']]); first, second = ranker, layer_a
    else:
        head = list(ranker[:cfg['fusion_lead_ranker']]); first, second = layer_a, ranker
    tail = []
    for a, b in zip(first, second):
        tail += [a, b]
    longer = first if len(first) > len(second) else second
    tail += list(longer[min(len(first), len(second)):])
    return head + tail


ANALOG_MODES = ('off', 'tail', 'shared')


def round_robin(lists):
    """One item from each list in turn, carrying on with the longer ones once a list runs out."""
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def fuse_channels(layer_a, layer_a_top, ranker, analog, cfg, n=25):
    """exp_028 v2: `fuse` plus the exp_032 analog channel, placed by `cfg['analog_mode']`.

    The gate and the lead are `fuse`'s, unchanged: Layer A's top 3 leading scored 0.237 against
    0.218 alternating and 0.215 ranker first, so the analog channel never leads.

    - 'off': exactly `fuse`, so the 0.237 submission is reproduced slot for slot.
    - 'tail' (the deployed mode): `fuse` keeps the first `n - cfg['analog_slots']` slots and the
      analog channel takes the last `analog_slots`, with `fuse`'s remainder filling anything left
      over. `analog_slots=0` is 'off'. Appending the analog list after `fuse` without reserving
      slots would place nothing at all — exp_028 v1 filled 400/400 molecules to 25 — so the
      reserved count is the whole lever, and raising it is one number.
    - 'shared': the analog list joins the alternation as a third list, after the list `fuse` puts
      first. Only worth it if the two Layer B channels are shown to miss different molecules.

    An empty analog list (no usable adduct, or the channel stopped on budget) gives `fuse`'s list.
    """
    mode = cfg.get('analog_mode', 'off')
    if mode not in ANALOG_MODES:
        raise ValueError(f'analog_mode must be one of {ANALOG_MODES}, got {mode!r}')
    base = fuse_order(layer_a, layer_a_top, ranker, cfg)
    if mode == 'off' or not analog:
        return dedupe_candidates(base, max_n=n)
    if mode == 'tail':
        slots = int(cfg['analog_slots'])
        if slots <= 0:
            return dedupe_candidates(base, max_n=n)
        kept = dedupe_candidates(base, max_n=max(n - slots, 0))
        return dedupe_candidates(kept + list(analog) + base, max_n=n)
    if layer_a_top is not None and layer_a_top >= cfg['fusion_tau']:
        head, lists = list(layer_a[:cfg['fusion_lead_a']]), [ranker, analog, layer_a]
    else:
        head, lists = list(ranker[:cfg['fusion_lead_ranker']]), [layer_a, analog, ranker]
    return dedupe_candidates(head + round_robin(lists), max_n=n)


def export_dataset(out, models_state, pool, packed, meta):
    """Write the Kaggle Dataset folder exp_028 reads. `meta` must carry `external_data`."""
    import torch
    if 'external_data' not in meta:
        raise ValueError('ranker meta must record external_data (rules §0.8)')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for view in ('single', 'merged'):
        fr.save_torch_atomic(models_state[view], out / f'{view}.pt')
    ow.save_frame_atomic(pool, out / 'ranker_pool.parquet')
    tmp = out / 'ranker_pool_fps.npy.tmp'
    with open(tmp, 'wb') as fh:
        np.save(fh, packed)
    os.replace(tmp, out / 'ranker_pool_fps.npy')
    tmp = out / 'ranker_meta.json.tmp'
    tmp.write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
    os.replace(tmp, out / 'ranker_meta.json')
    return out


def load_dataset(folder, device='cpu'):
    """Models, Pool and meta from an exported folder; refuses a folder missing any file."""
    import torch
    folder = Path(folder)
    missing = [f for f in DATASET_FILES if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f'{folder} is missing {missing}')
    meta = json.loads((folder / 'ranker_meta.json').read_text())
    cfg = meta['config']
    models = {}
    for view in ('single', 'merged'):
        model = fr.torch_model(cfg['n_bins'] * 2, cfg['fp_bits'], cfg['hidden'], cfg['dropout'])
        model.load_state_dict(torch.load(folder / f'{view}.pt', map_location=device))
        models[view] = model.to(device).float().eval()
    pool = Pool(pd.read_parquet(folder / 'ranker_pool.parquet'),
                np.load(folder / 'ranker_pool_fps.npy'), cfg['fp_bits'])
    return models, pool, meta


def selection_queries(groups, novelty, cfg, rng, libraries=None):
    """Held-out molecules used to pick the checkpoint: up to `select_per_class` per class.

    With `cfg['library_floor']` and `libraries` (idea_082), each class first takes up to
    `library_floor` molecules from every library named in `cfg['headline_libraries']`, and the
    remainder of the class budget is drawn at random from what is left, exactly as before.

    Why the floor exists: sampling uniformly within a class lets the mix follow train's library
    sizes, and train is not the test. exp_032 v2's 900 queries came out 467 `pluskal_ms2` and 433
    `gnps` against 5 `enveda-np-examples` — the only library matching the test's instrument and
    chemistry — so every bar set on that mix is set on chemistry the hidden test does not contain.
    That is the same pessimism that made exp_030 forecast 0.19 against a 0.237 leaderboard.

    Without `library_floor` the behaviour, and the rng draw sequence, are exactly what they were,
    so an existing split still reproduces bit for bit.
    """
    by_class = {}
    for key in sorted(groups):
        by_class.setdefault(novelty.get(key, 'C?'), []).append(key)
    floor = int(cfg.get('library_floor') or 0)
    headline = list(cfg.get('headline_libraries') or ())
    chosen = []
    for cls in sorted(by_class):
        keys = by_class[cls]
        budget = cfg['select_per_class']
        if floor and headline and libraries is not None:
            taken = []
            for lib in headline:                      # sorted by the caller's priority, not by name
                pool = [k for k in keys if lib in (libraries.get(k) or ()) and k not in set(taken)]
                if len(pool) > floor:
                    pool = sorted(rng.choice(pool, floor, replace=False).tolist())
                taken += pool
                if len(taken) >= budget:
                    break
            taken = taken[:budget]
            rest = [k for k in keys if k not in set(taken)]
            if len(rest) > budget - len(taken):
                rest = sorted(rng.choice(rest, budget - len(taken), replace=False).tolist())
            keys = sorted(set(taken) | set(rest))
        elif len(keys) > budget:
            keys = sorted(rng.choice(keys, budget, replace=False).tolist())
        chosen += [(k, cls) for k in keys]
    return chosen


def library_mix(queries, libraries):
    """How many chosen molecules each library contributed — print it beside any bar."""
    counts = {}
    for key, _ in queries:
        for lib in (libraries.get(key) or ('(none)',)):
            counts[lib] = counts.get(lib, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def evaluate(models, queries, groups, pool, cfg, device='cpu'):
    """MRR@25 per class and overall on held-out molecules whose structures are in the pool."""
    from .metric import mrr_at_25
    preds, answers, classes = {}, {}, {}
    for key, cls in queries:
        rows = [r for _, r in eval_spectra(groups[key], cfg).iterrows()]
        preds[key], _ = rank_molecule(models, rows, pool, cfg, device)
        answers[key] = str(min(groups[key].normalized_smiles))
        classes[key] = cls
    return mrr_at_25(preds, answers, classes)


def train_view(view, groups, keys, pool, cfg, out, select, select_groups, device, progress=lambda x: x):
    """Train one view with durable last/best checkpoints and exact resume.

    The best checkpoint is chosen on the selection molecules' `select_metric` class (C2 by
    default: structure in the pool, spectra never trained on). Returns (best state, log rows).
    """
    import time
    import torch
    import torch.nn.functional as F
    torch.manual_seed(cfg['seed'] + (0 if view == 'single' else 1))
    rng = np.random.default_rng(cfg['seed'] + (0 if view == 'single' else 1))
    model = fr.torch_model(cfg['n_bins'] * 2, cfg['fp_bits'], cfg['hidden'], cfg['dropout']).to(device).float()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    out = Path(out)
    last, best = out / f'{view}_last.ckpt', out / f'{view}_best.ckpt'
    start, peak, log = 0, -1.0, []
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['np_rng']; torch.set_rng_state(state['torch_rng'].cpu())
        start, peak, log = state['step'], state['peak'], state['log']
        print(f'  {view}: resumed at step {start}, best {cfg["select_metric"]} {peak:.4f}', flush=True)
    saved = time.time()
    for step in progress(range(start + 1, cfg['max_steps'] + 1)):
        model.train()
        x, fp = sample_batch(groups, keys, pool, cfg, rng, view)
        if x is None:
            continue
        z = model(torch.from_numpy(x).to(device))
        logits = fr.centred_dot(z, torch.from_numpy(fp).to(device))
        loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip']); opt.step()
        due = step % cfg['val_every'] == 0 or step == cfg['max_steps']
        if due:
            model.eval()
            # The view is scored alone here: both slots point at the same model.
            metrics = evaluate({'single': model, 'merged': model}, select, select_groups, pool, cfg, device)
            score = float(metrics.get(cfg['select_metric'], 0.0))
            log.append(dict(view=view, step=step, loss=float(loss.item()), **{k: float(v) for k, v in metrics.items()}))
            print(f'  {view} step {step}: loss {loss.item():.4f} · selection {metrics}', flush=True)
            if score > peak:
                peak = score
                fr.save_torch_atomic(dict(model=model.state_dict(), step=step, score=score), best)
        if due or time.time() - saved > cfg['checkpoint_minutes'] * 60:
            fr.save_torch_atomic(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                                      peak=peak, log=log, np_rng=rng.bit_generator.state,
                                      torch_rng=torch.get_rng_state()), last)
            saved = time.time()
    state = torch.load(best, map_location='cpu', weights_only=False)
    return state, log
