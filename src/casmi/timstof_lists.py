"""exp_178 v4: train the timsTOF isomer ranker on real candidate lists (Author: J).

v3 trained one spectrum against 31 random same-formula isomers and read 83% contested top-1 on
held-out train molecules against 16% on Enveda natural products; exp_190 saw the same collapse and
exp_196 replayed the frozen checkpoint on labelled natural-product lists for a flat +0.0051 whose
interval straddles zero. Four changes here, each against one measured failure:

1. **Negatives are a real ordered list, not random isomers.** Every training example is one
   retrieved, scored, ordered candidate list of `list_length` structures with the true structure as
   the positive, and the loss is a softmax over that list — the same decision the model faces at
   inference, where its competitors are the top 25 of an already-good list.
2. **The base's opinion is a feature.** Each candidate carries `base_rank`, `base_score`,
   `library_max`, `same_formula` (does it share the list leader's formula) and `mass_ppm`, so the
   model starts from the list it is asked to improve instead of re-deriving it.
3. **The epoch is picked on a natural-product validation split.** The connectivity holdout of v3
   stays, but validation molecules are restricted to structures that appear in the COCONUT pool the
   notebook already loads, so the checkpoint is chosen on natural-product chemistry.
   `enveda-np-examples` stays the report role and is read once, at the end.
4. **The gate is relative.** The model must beat the base ordering of the same lists on the same
   molecules, paired, with a bootstrap interval — never a comparison against random order, which is
   what let a 16% model look like it had learned something.

The candidate lists are built here, label-free, the way the base builds one: every indexed structure
within `retrieve_ppm` of the molecule's neutral mass (train structures plus the registered COCONUT
pool), scored by a binned library match against the timsTOF train spectra of *other* structures,
with a natural-product-pool prior and a mass-accuracy term, then ordered and cut to `list_length`.
A molecule's own spectra never score its own structure, so the truth gets no library credit it would
not have at inference. Lists whose truth is not retrieved are counted and dropped.

Spectrum and structure handling (parsing, canonical-tautomer keys, Morgan features, the adduct
table) is reused from `casmi.timstof_isomer`; nothing in this module changes v3, which exp_186,
exp_187 and exp_196 still read.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from . import timstof_isomer as ti

WEIGHTS_FILE = "exp178v4_isomer_ranker.pt"
RECEIPT_FILE = "exp178v4_training.json"
METRICS_FILE = "exp178v4_metrics.json"
LISTS_FILE = "exp178v4_lists.json"
RESULTS_FILE = "exp178v4_results.md"

# The five base-pipeline features that ride with every candidate, in this order.
FEATURES = ("base_rank", "base_score", "library_max", "same_formula", "mass_ppm")

# Monoisotopic masses, enough for every element COCONUT and the competition data use.
ELEMENT_MASS = {
    "H": 1.007825, "D": 2.014102, "B": 11.009305, "C": 12.0, "N": 14.003074, "O": 15.994915,
    "F": 18.998403, "Na": 22.989770, "Mg": 23.985042, "Al": 26.981538, "Si": 27.976927,
    "P": 30.973762, "S": 31.972071, "Cl": 34.968853, "K": 38.963707, "Ca": 39.962591,
    "Mn": 54.938050, "Fe": 55.934942, "Co": 58.933200, "Ni": 57.935348, "Cu": 62.929601,
    "Zn": 63.929147, "As": 74.921596, "Se": 79.916522, "Br": 78.918338, "Mo": 97.905408,
    "I": 126.904468, "Hg": 201.970626, "Pt": 194.964774,
}
_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_mass(formula):
    """Monoisotopic mass of a formula string, or None if it names an element we do not know.

    Charge markers are ignored (`C4H12N+` weighs the same as its neutral skeleton here, to within
    an electron mass), which is all the retrieval window needs.
    """
    if not isinstance(formula, str) or not formula:
        return None
    body = formula.split("+")[0].split("-")[0]
    total, covered = 0.0, 0
    for element, count in _FORMULA_TOKEN.findall(body):
        mass = ELEMENT_MASS.get(element)
        if mass is None:
            return None
        total += mass * (int(count) if count else 1)
        covered += len(element) + len(count)
    return total if covered == len(body) and total > 0 else None


# ---- the structure index: train structures, plus every pool structure near an observed mass -------

def pool_keys(pool_path):
    """The metric keys the registered COCONUT pool holds, read from its `canonical_key` column."""
    import pyarrow.parquet as pq

    if pool_path is None or not Path(pool_path).exists():
        return set()
    columns = pq.ParquetFile(pool_path).schema.names
    if "canonical_key" not in columns:
        return set()
    return {k for k in pq.read_table(pool_path, columns=["canonical_key"]).column(0).to_pylist() if k}


def extend_index(data, pool_path, cfg):
    """Add pool structures whose formula mass lands within `retrieve_ppm` of an observed molecule.

    `ti.collect` only indexes pool structures of an *observed formula*; a real list also holds
    same-mass, different-formula competitors, so the window is in ppm of the neutral mass.
    """
    import pyarrow.parquet as pq

    counts = {}
    mass_of_formula = {f: formula_mass(f) for f in data["by_formula"]}
    observed = sorted({mass_of_formula[data["formula_of"][key]]
                       for key in data["observations"]
                       if mass_of_formula.get(data["formula_of"].get(key)) is not None})
    data["pool_keys"] = pool_keys(pool_path)
    counts["pool_keys"] = len(data["pool_keys"])
    if pool_path is None or not Path(pool_path).exists() or not observed:
        data["mass_of_formula"] = mass_of_formula
        return counts
    observed = np.asarray(observed)
    pool = pq.read_table(pool_path, columns=["smiles", "formula"]).to_pandas().dropna()
    formulas = {}
    for formula in pool["formula"].unique():
        mass = formula_mass(formula)
        if mass is None:
            continue
        window = mass * cfg["retrieve_ppm"] * 1e-6
        left = np.searchsorted(observed, mass - window, side="left")
        right = np.searchsorted(observed, mass + window, side="right")
        if right > left:
            formulas[formula] = mass
    near = pool[pool["formula"].isin(formulas)]
    if cfg.get("pool_limit") and len(near) > cfg["pool_limit"]:
        near = near.sort_values("smiles", kind="stable").head(cfg["pool_limit"])
    parsed = ti.standardize_many(near["smiles"].tolist(), cfg.get("workers"), "Canonicalizing pool isomers")
    added = 0
    for entry in parsed.values():
        if entry is None:
            continue
        key, smiles, formula = entry
        if formula not in formulas and formula_mass(formula) is None:
            continue
        if key not in data["formula_of"]:
            added += 1
            data["by_formula"].setdefault(formula, []).append(key)
        data["formula_of"].setdefault(key, formula)
        data["smiles_of"].setdefault(key, smiles)
        mass_of_formula.setdefault(formula, formula_mass(formula))
        data["pool_keys"].add(key)
    data["mass_of_formula"] = mass_of_formula
    counts.update(pool_rows_near_an_observed_mass=len(near), pool_structures_added=added)
    return counts


def mass_index(data):
    """Keys of every indexed structure with a readable formula mass, sorted by mass."""
    masses, keys = [], []
    for key, formula in data["formula_of"].items():
        mass = data["mass_of_formula"].get(formula)
        if mass is not None and key in data["smiles_of"]:
            masses.append(mass)
            keys.append(key)
    masses = np.asarray(masses)
    order = np.argsort(masses, kind="stable")
    return np.asarray(keys, dtype=object)[order], masses[order]


# ---- the library score: a binned cosine against the timsTOF spectra of other structures -----------

class Library:
    """timsTOF train spectra as sparse unit vectors over peak-m/z and neutral-loss bins.

    The base pipeline's strongest signal is a library match, so the list this model is asked to
    improve is ordered by one. A spectrum becomes sqrt-intensity bins of its peak m/z values and of
    its neutral losses (precursor minus peak), concatenated and normalized, so an analogue whose
    fragments are shifted by one substituent still scores through the loss channel.
    """

    def __init__(self, data, cfg):
        self.bin_size = float(cfg["bin_size"])
        self.bins = int(math.ceil(cfg["max_mz"] / self.bin_size))
        bins, vals, rows = [], [], []
        self.rows_of, row = {}, 0
        for key in sorted(data["observations"]):
            start = row
            for record in data["observations"][key]:
                index, value = self.vector(record)
                bins.append(index)
                vals.append(value)
                rows.append(np.full(len(index), row, dtype=np.int32))
                row += 1
            self.rows_of[key] = (start, row)
        self.bin = np.concatenate(bins) if bins else np.zeros(0, dtype=np.int64)
        self.val = np.concatenate(vals) if vals else np.zeros(0, dtype=np.float32)
        self.row = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int32)
        self.row_start = np.searchsorted(self.row, np.arange(row + 1), side="left")
        self.spectra = row

    def vector(self, record):
        """(bin indices, unit-norm values) for one spectrum record."""
        mz, intensity, precursor = record[0], record[1], record[2]
        peak = np.clip((np.asarray(mz) / self.bin_size).astype(np.int64), 0, self.bins - 1)
        loss = np.clip(((precursor - np.asarray(mz)) / self.bin_size).astype(np.int64), 0, self.bins - 1)
        index = np.concatenate([peak, loss + self.bins])
        value = np.sqrt(np.concatenate([np.asarray(intensity), np.asarray(intensity)]).astype(np.float64))
        unique, inverse = np.unique(index, return_inverse=True)
        summed = np.zeros(len(unique))
        np.add.at(summed, inverse, value)
        norm = np.linalg.norm(summed)
        return unique, (summed / norm if norm else summed).astype(np.float32)

    def entries(self, key):
        """(bin, value, row) of every spectrum of `key`, or empty arrays."""
        span = self.rows_of.get(key)
        if span is None:
            return (np.zeros(0, dtype=np.int64),) * 3
        first, last = self.row_start[span[0]], self.row_start[span[1]]
        return self.bin[first:last], self.val[first:last], self.row[first:last]

    def best(self, query_key, candidates):
        """Best cosine between `query_key`'s own spectra and each candidate's library spectra.

        A candidate with no timsTOF spectra, and the query's own structure, score 0: at inference the
        answer's structure is not in the library, so the truth must not be handed a self-match.
        """
        out = np.zeros(len(candidates), dtype=np.float32)
        qbin, qval, qrow = self.entries(query_key)
        if not len(qbin):
            return out
        order = np.argsort(qbin, kind="stable")
        qbin, qval, qrow = qbin[order], qval[order], qrow[order]
        columns, inverse = np.unique(qbin, return_inverse=True)
        queries = np.unique(qrow)
        dense = np.zeros((len(queries), len(columns)), dtype=np.float32)
        dense[np.searchsorted(queries, qrow), inverse] = qval
        groups, bins, vals, rows = [], [], [], []
        for group, key in enumerate(candidates):
            if key == query_key or key not in self.rows_of:
                continue
            b, v, r = self.entries(key)
            if not len(b):
                continue
            bins.append(b)
            vals.append(v)
            rows.append(r)
            groups.append(np.full(len(b), group, dtype=np.int32))
        if not bins:
            return out
        bins, vals = np.concatenate(bins), np.concatenate(vals)
        rows, groups = np.concatenate(rows), np.concatenate(groups)
        hit = np.searchsorted(columns, bins)
        keep = (hit < len(columns)) & (columns[np.minimum(hit, len(columns) - 1)] == bins)
        if not keep.any():
            return out
        rows, groups = rows[keep], groups[keep]
        library_rows, row_at = np.unique(rows, return_inverse=True)
        other = np.zeros((len(library_rows), len(columns)), dtype=np.float32)
        other[row_at, hit[keep]] = vals[keep]
        similarity = (dense @ other.T).max(axis=0)
        group_of_row = np.zeros(len(library_rows), dtype=np.int32)
        group_of_row[row_at] = groups
        np.maximum.at(out, group_of_row, similarity.astype(np.float32))
        return out


# ---- the candidate lists: retrieved, scored and ordered without a label ---------------------------

def candidate_list(key, data, index, library, cfg, excluded=frozenset()):
    """One ordered list for one molecule: (candidate keys, feature matrix, truth index or None)."""
    keys_sorted, masses_sorted = index
    formula = data["formula_of"].get(key)
    mass = data["mass_of_formula"].get(formula)
    if mass is None:
        return None
    window = mass * cfg["retrieve_ppm"] * 1e-6
    left = np.searchsorted(masses_sorted, mass - window, side="left")
    right = np.searchsorted(masses_sorted, mass + window, side="right")
    found = [(k, masses_sorted[i]) for i, k in zip(range(left, right), keys_sorted[left:right])
             if k == key or k not in excluded]
    if len(found) > cfg["retrieve_limit"]:
        # Keep the truth, then same-formula competitors, then the closest masses: what a base list
        # holds. Ordering is by key inside each tier, so the cut never depends on dict order.
        tier = {k: (0 if k == key else 1 if data["formula_of"].get(k) == formula else 2)
                for k, _ in found}
        found = sorted(found, key=lambda item: (tier[item[0]], abs(item[1] - mass), item[0]))
        found = found[:cfg["retrieve_limit"]]
    candidates = [k for k, _ in found]
    if not candidates:
        return None
    candidate_mass = np.asarray([m for _, m in found])
    ppm = (candidate_mass - mass) / mass * 1e6
    in_pool = np.asarray([k in data.get("pool_keys", ()) for k in candidates], dtype=np.float32)
    lib = library.best(key, candidates)
    base = lib + cfg["pool_bonus"] * in_pool - cfg["ppm_penalty"] * np.abs(ppm) / cfg["retrieve_ppm"]
    order = sorted(range(len(candidates)), key=lambda i: (-base[i], candidates[i]))
    order = order[:cfg["list_length"]]
    listed = [candidates[i] for i in order]
    leader_formula = data["formula_of"].get(listed[0])
    features = np.zeros((len(listed), len(FEATURES)), dtype=np.float32)
    for row, i in enumerate(order):
        features[row] = (row / cfg["list_length"], base[i], lib[i],
                         float(data["formula_of"].get(candidates[i]) == leader_formula),
                         ppm[i] / cfg["retrieve_ppm"])
    truth = listed.index(key) if key in listed else None
    return listed, features, truth


def build_lists(data, cfg, roles=("train", "validation", "report")):
    """A candidate list per molecule of each role; drops the lists that did not retrieve the truth."""
    index = mass_index(data)
    library = Library(data, cfg)
    held = frozenset(data["roles"].get("validation", [])) | frozenset(data["roles"].get("report", []))
    counts = defaultdict(int)
    counts["library_spectra"] = library.spectra
    lists, by_role = {}, {}
    for role in roles:
        keys = data["roles"].get(role, [])
        kept = []
        excluded = held if cfg.get("exclude_held_candidates", True) else frozenset()
        for key in tqdm(keys, desc=f"Building {role} lists", miniters=20):
            built = candidate_list(key, data, index, library, cfg, excluded)
            if built is None:
                counts[f"{role}_no_candidates"] += 1
                continue
            listed, features, truth = built
            if truth is None:
                # No label to learn from and nothing to score: counted, never trained on.
                counts[f"{role}_truth_not_retrieved"] += 1
                continue
            lists[key] = {"candidates": listed, "features": features, "truth_index": truth,
                          "base_rank": truth + 1, "contested": len(listed) > 1}
            kept.append(key)
        by_role[role] = kept
        counts[f"{role}_lists"] = len(kept)
        counts[f"{role}_median_list"] = (float(np.median([len(lists[k]["candidates"]) for k in kept]))
                                         if kept else 0.0)
    return lists, by_role, dict(counts)


def natural_product_split(data, by_role, cfg):
    """Validation molecules whose structure is in the COCONUT pool, capped by `validation_molecules`.

    Change 3: the epoch is picked on natural-product chemistry, which is what the hidden set is, not
    on the train-like holdout that read 83% while the natural products read 16%.
    """
    pool = data.get("pool_keys") or set()
    natural = [key for key in by_role.get("validation", []) if key in pool]
    fallback = False
    if len(natural) < cfg.get("min_validation_molecules", 50):
        natural, fallback = list(by_role.get("validation", [])), True
    return natural[:cfg["validation_molecules"]], fallback


# ---- model: the v3 two-tower score plus a head over the base-pipeline features --------------------

def build_model(cfg):
    import torch
    from torch import nn

    class ListRanker(nn.Module):
        """v3's spectrum/structure dot product, plus a small head over the five list features."""

        def __init__(self):
            super().__init__()
            width = cfg["width"]
            self.inner = ti.build_model(cfg)
            self.features = nn.Sequential(nn.Linear(len(FEATURES), width), nn.GELU(),
                                          nn.Linear(width, 1))

        def forward(self, peaks, meta, fps, feats):
            return self.inner(peaks, meta, fps) + self.features(feats).squeeze(-1)

    return ListRanker()


def list_batch(keys, lists, data, fingerprints, cfg, rng, *, train):
    """Padded spectra, candidate fingerprints, list features, mask and truth index for a batch."""
    width = cfg["list_length"]
    records, items = [], []
    feats = np.zeros((len(keys), width, len(FEATURES)), dtype=np.float32)
    mask = np.zeros((len(keys), width), dtype=bool)
    target = np.zeros(len(keys), dtype=np.int64)
    for row, key in enumerate(keys):
        entry = lists[key]
        obs = data["observations"][key]
        records.append(obs[rng.integers(len(obs))] if train else obs[0])
        listed = entry["candidates"]
        mask[row, :len(listed)] = True
        feats[row, :len(listed)] = entry["features"]
        target[row] = entry["truth_index"]
        items.extend(fingerprints.sparse(c, data["smiles_of"][c]) for c in listed)
        items.extend([None] * (width - len(listed)))
    fps = fingerprints.dense(items).reshape(len(keys), width, -1)
    peaks, meta = ti.features(records, cfg)
    return peaks, meta, fps, feats, mask, target


def train_step(model, optimizer, batch, cfg, device):
    """One step of softmax cross-entropy over a real list; the list is the whole set of negatives."""
    import torch

    peaks, meta, fps, feats, mask, target = (torch.from_numpy(x).to(device) for x in batch)
    logits = model(peaks, meta, fps, feats).masked_fill(~mask, -1e4)
    loss = torch.nn.functional.cross_entropy(logits, target,
                                             label_smoothing=cfg.get("label_smoothing", 0.0))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


# ---- evaluation: the model's order against the base order, on the same lists ----------------------

def bootstrap(values, draws, seed):
    """(mean, 2.5th, 97.5th) of the mean of `values` under a paired bootstrap over molecules."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None, None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(model, keys, lists, data, fingerprints, cfg, device, seed):
    """Rank the truth in each molecule's own list, base order against model order (paired)."""
    import torch

    rows = []
    model.eval()
    with torch.no_grad():
        for key in tqdm(keys, desc="Scoring lists", miniters=20):
            entry = lists[key]
            listed = entry["candidates"]
            fps = torch.from_numpy(fingerprints.dense(
                [fingerprints.sparse(c, data["smiles_of"][c]) for c in listed])).to(device)
            feats = torch.from_numpy(entry["features"]).to(device)
            obs = data["observations"][key]
            peaks, meta = (torch.from_numpy(x).to(device) for x in ti.features(obs, cfg))
            logits = model(peaks, meta, fps[None].expand(len(obs), -1, -1),
                           feats[None].expand(len(obs), -1, -1))
            score = logits.log_softmax(-1).mean(0).cpu().numpy()
            truth = entry["truth_index"]
            model_rank = 1 + int((score > score[truth]).sum())
            rows.append({"key": key, "candidates": len(listed), "contested": bool(entry["contested"]),
                         "base_rank": int(entry["base_rank"]), "model_rank": model_rank})
    model.train()
    return summarize(rows, cfg), rows


def summarize(rows, cfg):
    """MRR@25 and top-1 for the base order and the model order, plus the paired delta."""
    if not rows:
        return {"molecules": 0}
    base = np.asarray([1 / r["base_rank"] for r in rows])
    model = np.asarray([1 / r["model_rank"] for r in rows])
    contested = [i for i, r in enumerate(rows) if r["contested"]]
    delta, low, high = bootstrap(model - base, cfg["bootstrap_draws"], cfg["seed"])
    out = {
        "molecules": len(rows),
        "contested": len(contested),
        "base_mrr": float(base.mean()),
        "model_mrr": float(model.mean()),
        "delta_mrr": delta,
        "delta_low": low,
        "delta_high": high,
        "base_top1": float(np.mean([r["base_rank"] == 1 for r in rows])),
        "model_top1": float(np.mean([r["model_rank"] == 1 for r in rows])),
        "moved_up": int(sum(r["model_rank"] < r["base_rank"] for r in rows)),
        "moved_down": int(sum(r["model_rank"] > r["base_rank"] for r in rows)),
        "median_candidates": float(np.median([r["candidates"] for r in rows])),
    }
    if contested:
        out["base_top1_contested"] = float(np.mean([rows[i]["base_rank"] == 1 for i in contested]))
        out["model_top1_contested"] = float(np.mean([rows[i]["model_rank"] == 1 for i in contested]))
    return out


def gate(metrics, cfg):
    """(passed, reason) for the v4 relative gate: beat the base ordering of the same lists.

    Change 4. Two conditions, both against the base pipeline's own order on the same molecules:
    contested top-1 above the base's by `gate_top1_margin`, and a paired MRR@25 delta whose
    bootstrap lower bound clears `gate_delta_low`. There is no comparison against random order.
    """
    report = (metrics or {}).get("report") or {}
    model_top1 = report.get("model_top1_contested", report.get("model_top1"))
    base_top1 = report.get("base_top1_contested", report.get("base_top1"))
    low, delta = report.get("delta_low"), report.get("delta_mrr")
    if model_top1 is None or base_top1 is None or low is None:
        return False, "no paired report-set metrics next to the weights"
    top1_ok = model_top1 - base_top1 >= cfg["gate_top1_margin"]
    delta_ok = low > cfg["gate_delta_low"]
    reason = (f"report contested top-1 {model_top1:.3f} vs base {base_top1:.3f} "
              f"(needs +{cfg['gate_top1_margin']}), paired MRR delta {delta:+.4f} "
              f"[{low:+.4f}] (lower bound needs > {cfg['gate_delta_low']})")
    return bool(top1_ok and delta_ok), reason


# ---- the run -------------------------------------------------------------------------------------

def prepare(cfg, train_path, pool_path=None):
    """Read the spectra, index the structures, build every list and pick the validation split."""
    data = ti.collect(train_path, cfg, None)
    counts = dict(data["counts"])
    counts.update(extend_index(data, pool_path, cfg))
    lists, by_role, list_counts = build_lists(data, cfg)
    counts.update(list_counts)
    validation, fallback = natural_product_split(data, by_role, cfg)
    counts["validation_natural_products"] = len(validation)
    counts["validation_fell_back_to_the_holdout"] = fallback
    return data, lists, by_role, validation, counts


def fit(cfg, prepared, out):
    """Fit on real lists, pick the epoch on the natural-product split, read the report role once.

    `prepared` is what `prepare` returned, so a notebook can print the list counts and stop before
    spending GPU time on a cohort that did not retrieve its answers.
    """
    import torch

    data, lists, by_role, validation, counts = prepared
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_keys = by_role.get("train", [])
    if len(train_keys) < 2:
        raise ValueError(f"only {len(train_keys)} training lists; check instrument_terms and retrieve_ppm")
    report = by_role.get("report", [])
    fingerprints = ti.Fingerprints(cfg["fp_bits"], cfg["fp_radius"])
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = max(1, cfg["epochs"] * math.ceil(len(train_keys) / cfg["batch"]))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg["lr"], total_steps=steps, pct_start=0.05)
    history, best = [], None
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(train_keys))
        losses = []
        for start in tqdm(range(0, len(order), cfg["batch"]), desc=f"Epoch {epoch + 1}", miniters=5):
            keys = [train_keys[i] for i in order[start:start + cfg["batch"]]]
            batch = list_batch(keys, lists, data, fingerprints, cfg, rng, train=True)
            losses.append(train_step(model, optimizer, batch, cfg, device))
            schedule.step()
        metrics, _ = evaluate(model, validation, lists, data, fingerprints, cfg, device, cfg["seed"])
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else None, **metrics})
        print(history[-1], flush=True)
        # Change 3: the epoch is the one that gains most over the base order on natural products.
        score = metrics.get("delta_mrr")
        if score is not None and (best is None or score > best["delta_mrr"]):
            best = {"epoch": epoch + 1, **metrics}
            torch.save({"state": model.state_dict(), "config": cfg}, out / WEIGHTS_FILE)
    if best is None:
        torch.save({"state": model.state_dict(), "config": cfg}, out / WEIGHTS_FILE)
    model.load_state_dict(torch.load(out / WEIGHTS_FILE, map_location=device)["state"])
    report_metrics, report_rows = evaluate(model, report, lists, data, fingerprints, cfg, device,
                                           cfg["seed"] + 1)
    passed, reason = gate({"report": report_metrics}, cfg)
    receipt = {"counts": counts, "history": history, "best_validation": best,
               "report": report_metrics, "gate_passed": passed, "gate": reason, "device": device}
    (out / RECEIPT_FILE).write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    (out / METRICS_FILE).write_text(json.dumps(
        {"report": report_metrics, "validation": best, "gate_passed": passed, "gate": reason,
         "revision": cfg.get("revision"), "report_molecules": report_rows}, indent=2,
        default=str), encoding="utf-8")
    (out / LISTS_FILE).write_text(json.dumps(
        {role: len(keys) for role, keys in by_role.items()}, indent=2), encoding="utf-8")
    return receipt


def train(cfg, train_path, out, pool_path=None):
    """prepare, then fit: the whole run in one call (what the tests and a rerun use)."""
    return fit(cfg, prepare(cfg, train_path, pool_path), out)


def load(path, device="cpu"):
    """The saved v4 model and its config."""
    import torch

    payload = torch.load(Path(path), map_location=device)
    model = build_model(payload["config"]).to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model, payload["config"]


def results_markdown(cfg, receipt):
    """The `exp178v4_results.md` body: the paired reads, the relative gate and what it decides."""
    report, best = receipt["report"], receipt.get("best_validation") or {}
    counts = receipt["counts"]
    lines = [
        "# exp_178 v4 results",
        "",
        "- **Author** J",
        f"- **Lists** train {counts.get('train_lists', 0)}, validation {counts.get('validation_lists', 0)} "
        f"({counts.get('validation_natural_products', 0)} natural products used to pick the epoch), "
        f"report {counts.get('report_lists', 0)}",
        f"- **Truth not retrieved** train {counts.get('train_truth_not_retrieved', 0)}, "
        f"report {counts.get('report_truth_not_retrieved', 0)} (those lists are dropped, not scored)",
    ]
    if report.get("molecules"):
        lines += [
            f"- **Report ({cfg['report_library']})** {report['molecules']} lists, median "
            f"{report['median_candidates']} candidates; base MRR@25 {report['base_mrr']:.4f} → model "
            f"{report['model_mrr']:.4f} (paired {report['delta_mrr']:+.4f} "
            f"[{report['delta_low']:+.4f}, {report['delta_high']:+.4f}])",
            f"- **Report top-1** base {report['base_top1']:.3f} → model {report['model_top1']:.3f}; "
            f"contested base {report.get('base_top1_contested', float('nan')):.3f} → model "
            f"{report.get('model_top1_contested', float('nan')):.3f}; "
            f"{report['moved_up']} answers moved up, {report['moved_down']} moved down",
        ]
    else:
        lines.append("- **Report** no report lists were built")
    if best:
        lines.append(f"- **Validation (epoch {best['epoch']})** base MRR {best['base_mrr']:.4f} → model "
                     f"{best['model_mrr']:.4f} (paired {best['delta_mrr']:+.4f})")
    lines += [
        "- C1/C2/C3: not applicable. Every molecule here is ranked inside its own retrieved list.",
        f"- **Gate** {'PASSED' if receipt['gate_passed'] else 'FAILED'} — {receipt['gate']}",
        f"- **Verdict** {'GO: offer this as a seventh voice in ranks 2-25 at weight 0.08-0.10, rank 1 locked' if receipt['gate_passed'] else 'STOP: the list ranker does not beat the base ordering it is given'}",
    ]
    return "\n".join(lines) + "\n"
