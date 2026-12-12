"""exp_178: a timsTOF-only isomer ranker (Author: J).

Most lost points on this board are molecules whose answer is already in the 25-slot list but not
at rank 1, and almost every list is dominated by structures of one molecular formula. This model
learns that one decision: given a molecule's timsTOF spectra, which of the same-formula structures
is it?

* Supervision: competition train spectra whose `instrument_type` names timsTOF (the test is all
  timsTOF). Other instruments never enter training. Every adduct in train and test is read.
* Structures: stereo removed and the tautomer canonicalized exactly as the metric does, so one
  metric key always has one fingerprint, at training and at test time. Charged structures stay.
* Negatives: other structures with exactly the same formula, from every train structure plus the
  registered COCONUT pool, so the model is graded only on what separates isomers.
* Report set: every molecule with a spectrum in `report_library` (enveda-np-examples, Enveda's own
  natural products). It is never trained on and never used to pick a checkpoint.
* Validation set: a fixed connectivity slice (`int(key[:5], 36) % holdout_modulus == 0`), used to
  pick the epoch.

The score is the dot product of a spectrum embedding (peaks, neutral losses, precursor mass,
energy, adduct) and a structure embedding (Morgan counts at radius 3). A molecule's candidates are
ranked by the mean log-probability over its spectra.
"""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm.auto import tqdm

RDLogger.DisableLog("rdApp.*")

WEIGHTS_FILE = "exp178_isomer_ranker.pt"
RECEIPT_FILE = "exp178_training.json"
METRICS_FILE = "exp178_metrics.json"
# Neutral mass = precursor m/z * charge - shift, for every adduct in train and test (same values as
# casmi.ranker_prod.ADDUCT_SHIFTS; a test checks they agree).
ADDUCT_SHIFTS = {"[M+H]+": (1.007276, 1), "[M-H]-": (-1.007276, 1), "[M+Na]+": (22.989218, 1),
                 "[M+K]+": (38.963158, 1), "[M+NH4]+": (18.033823, 1), "[M+Cl]-": (34.969402, 1),
                 "[M+CH2O2-H]-": (44.998201, 1), "[M+C2H4O2-H]-": (59.013851, 1),
                 "[M-H2O+H]+": (-17.003289, 1), "[M-H2O-H]-": (-19.017841, 1),
                 "[M-2H2O+H]+": (-35.013854, 1), "[M+2H]2+": (2.014552, 2)}
ADDUCTS = tuple(ADDUCT_SHIFTS)
PEAK_FEATURES = 4 * 16 + 1          # sinusoids of m/z and of the neutral loss, plus sqrt intensity
META_FEATURES = 2 + len(ADDUCTS)


# ---- structures ---------------------------------------------------------------------------------

_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


def standard_structure(raw):
    """(metric key, canonical SMILES, formula) for a single-component structure, else None.

    Stereo is removed before the tautomer is canonicalized, as the metric does, and the fingerprint
    is taken from that canonical SMILES, so every tautomer of a structure looks the same to the
    model. Charged structures (zwitterions, quaternary ammonium) are kept.
    """
    if not isinstance(raw, str) or "." in raw:
        return None
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        mol = _TAUTOMERS.Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None
    return (key, Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol)) if key else None


def standardize_many(smiles, workers=None, desc="Canonicalizing structures", serial_below=2000):
    """standard_structure over many SMILES in parallel (about 10 ms each); returns a dict."""
    unique = sorted({s for s in smiles if isinstance(s, str)})
    workers = workers or os.cpu_count() or 1
    if workers == 1 or len(unique) < serial_below:
        return {s: standard_structure(s) for s in tqdm(unique, desc=desc, miniters=1000)}
    import multiprocessing

    with multiprocessing.get_context("fork").Pool(workers) as pool:
        parsed = list(tqdm(pool.imap(standard_structure, unique, chunksize=256), total=len(unique),
                           desc=desc, miniters=1000))
    return dict(zip(unique, parsed))


class Fingerprints:
    """Morgan count fingerprints kept sparse (bit indices and clipped counts), densified per batch."""

    def __init__(self, bits, radius):
        self.bits = bits
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
        self.cache = {}

    def sparse(self, key, smiles):
        if key not in self.cache:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                self.cache[key] = None
            else:
                counts = self.generator.GetCountFingerprintAsNumPy(mol)
                index = np.flatnonzero(counts).astype(np.int32)
                self.cache[key] = (index, np.minimum(counts[index], 255).astype(np.uint8))
        return self.cache[key]

    def dense(self, items):
        out = np.zeros((len(items), self.bits), dtype=np.float32)
        for row, item in enumerate(items):
            if item is not None:
                out[row, item[0]] = np.log1p(item[1])
        return out


# ---- spectra ------------------------------------------------------------------------------------

def sinusoids(values, n_freq=16, shortest=0.01, longest=1000.0):
    wavelengths = np.geomspace(shortest, longest, n_freq)
    angle = 2 * np.pi * np.asarray(values, dtype=np.float64)[..., None] / wavelengths
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=-1).astype(np.float32)


def parse_spectrum(row, cfg):
    """Peaks below the precursor (strongest `peaks`, m/z order), or None; any adduct in ADDUCT_SHIFTS."""
    adduct = row.adduct
    if adduct not in ADDUCT_SHIFTS or row.precursor_mz is None:
        return None
    mz = np.asarray(row.ms2_mzs, dtype=float)
    weight = np.asarray(row.ms2_normalized_intensities, dtype=float)
    precursor = float(row.precursor_mz)
    if mz.ndim != 1 or mz.shape != weight.shape or not np.isfinite(precursor):
        return None
    keep = (np.isfinite(mz) & np.isfinite(weight) & (mz > 0)
            & (mz < precursor - cfg["precursor_gap"]) & (weight > 0))
    if not keep.any():
        return None
    mz, weight = mz[keep], weight[keep]
    strongest = np.argsort(-weight, kind="stable")[:cfg["peaks"]]
    order = strongest[np.argsort(mz[strongest], kind="stable")]
    energy = np.atleast_1d(np.asarray(row.collision_energy_ev, dtype=float))
    return dict(mz=mz[order], weight=weight[order], adduct=adduct, precursor=precursor,
                energy=float(np.mean(energy[np.isfinite(energy)])) if np.isfinite(energy).any() else 0.0)


def neutral_mass(precursor, adduct):
    shift, charge = ADDUCT_SHIFTS[adduct]
    return precursor * charge - shift


def observation(spec, cfg):
    """A compact spectrum record: strongest peaks, precursor, adduct and mean energy (featurized per batch)."""
    count = min(cfg["peaks"], len(spec["mz"]))
    index = np.argsort(-spec["weight"], kind="stable")[:count]
    intensity = spec["weight"][index] / spec["weight"][index].max()
    return (spec["mz"][index].astype(np.float32), intensity.astype(np.float32), float(spec["precursor"]),
            ADDUCTS.index(spec["adduct"]), spec["energy"])


def features(records, cfg):
    """Peak features (zero rows are padding) and metadata features for a list of spectrum records."""
    peaks = np.zeros((len(records), cfg["peaks"], PEAK_FEATURES), dtype=np.float32)
    meta = np.zeros((len(records), META_FEATURES), dtype=np.float32)
    for row, (mz, intensity, precursor, adduct, energy) in enumerate(records):
        n = len(mz)
        peaks[row, :n] = np.column_stack((sinusoids(mz), sinusoids(precursor - mz), np.sqrt(intensity)))
        meta[row, :2] = neutral_mass(precursor, ADDUCTS[adduct]) / 1000, energy / 100
        meta[row, 2 + adduct] = 1
    return peaks, meta


def is_timstof(instrument, terms):
    text = str(instrument).lower()
    return any(term in text for term in terms)


def role_of(key, report_keys, cfg):
    if key in report_keys:
        return "report"
    return "validation" if int(key[:5], 36) % cfg["holdout_modulus"] == 0 else "train"


def collect(train_path, cfg, pool_path=None):
    """One pass over train.parquet: the isomer index from every structure, observations from timsTOF."""
    import pyarrow.parquet as pq

    columns = ["ingest_lib", "normalized_smiles", "instrument_type", "adduct", "precursor_mz",
               "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    terms = tuple(term.lower() for term in cfg["instrument_terms"])
    workers = cfg.get("workers")
    raw = pq.read_table(train_path, columns=["normalized_smiles"]).column(0).to_pylist()
    structures = standardize_many(raw, workers, "Canonicalizing train structures")
    del raw
    by_formula, smiles_of = defaultdict(set), {}
    observations, report_keys = defaultdict(list), set()
    counts = defaultdict(int)
    batches = pq.ParquetFile(train_path).iter_batches(batch_size=cfg["read_batch"], columns=columns)
    for batch in tqdm(batches, desc="Reading train spectra", miniters=5):
        frame = batch.to_pandas()
        for row in frame.itertuples(index=False):
            parsed = structures.get(row.normalized_smiles)
            if parsed is None:
                counts["unparsed"] += 1
                continue
            key, smiles, formula = parsed
            by_formula[formula].add(key)
            smiles_of.setdefault(key, smiles)
            if row.ingest_lib == cfg["report_library"]:
                report_keys.add(key)
                counts["report_library_spectra"] += 1
                counts["report_library_timstof"] += int(is_timstof(row.instrument_type, terms))
            if not is_timstof(row.instrument_type, terms):
                continue
            # .get, not observations[key]: a defaultdict read would register a molecule whose
            # timsTOF spectra are all unusable, leaving it with zero observations downstream.
            if len(observations.get(key, ())) >= cfg["spectra_per_molecule"]:
                continue
            spec = parse_spectrum(row, cfg)
            if spec is None or len(spec["mz"]) < cfg["min_peaks"]:
                counts["unusable_spectrum"] += 1
                continue
            observations[key].append(observation(spec, cfg))
            counts["timstof_spectra"] += 1
    if pool_path is not None and Path(pool_path).exists():
        # Only formulas of observed molecules can ever supply a decoy; canonicalize just those.
        observed_formulas = {formula for formula, keys in by_formula.items() if keys & observations.keys()}
        pool = pq.read_table(pool_path, columns=["smiles", "formula"]).to_pandas().dropna()
        pool = pool[pool["formula"].isin(observed_formulas)]
        parsed_pool = standardize_many(pool["smiles"].tolist(), workers, "Canonicalizing pool isomers")
        for parsed in parsed_pool.values():
            if parsed is not None and parsed[2] in observed_formulas:
                by_formula[parsed[2]].add(parsed[0])
                smiles_of.setdefault(parsed[0], parsed[1])
        counts["pool_structures"] = len(parsed_pool)
    formula_of = {key: formula for formula, keys in by_formula.items() for key in keys}
    observations = {key: obs for key, obs in observations.items() if obs}
    roles = defaultdict(list)
    for key in sorted(observations):
        roles[role_of(key, report_keys, cfg)].append(key)
    counts.update({f"{role}_molecules": len(keys) for role, keys in roles.items()})
    counts["structures"] = len(smiles_of)
    return dict(observations=observations, roles=dict(roles), smiles_of=smiles_of,
                formula_of=formula_of, by_formula={f: sorted(k) for f, k in by_formula.items()},
                counts=dict(counts))


def isomers(key, data, limit, rng, exclude=frozenset()):
    pool = [other for other in data["by_formula"].get(data["formula_of"].get(key), [])
            if other != key and other not in exclude]
    if len(pool) > limit:
        pool = [pool[i] for i in sorted(rng.choice(len(pool), size=limit, replace=False))]
    return pool


def random_mrr(sizes):
    """Expected MRR of a random order over each candidate set, the floor every metric is read against."""
    return float(np.mean([sum(1 / r for r in range(1, n + 1)) / n for n in sizes])) if sizes else None


# ---- model --------------------------------------------------------------------------------------

def build_model(cfg):
    import torch
    from torch import nn

    class SpectrumTower(nn.Module):
        def __init__(self, width, layers, heads):
            super().__init__()
            self.peaks = nn.Sequential(nn.Linear(PEAK_FEATURES, width), nn.GELU(), nn.Linear(width, width))
            layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers)
            self.pool = nn.Linear(width, 1)
            self.out = nn.Sequential(nn.Linear(width + META_FEATURES, width), nn.GELU(), nn.Linear(width, width))

        def forward(self, peaks, meta):
            pad = peaks.abs().sum(-1) == 0
            pad[:, 0] = False                                   # keep one slot so an empty row is defined
            encoded = self.encoder(self.peaks(peaks), src_key_padding_mask=pad)
            weights = self.pool(encoded).squeeze(-1).masked_fill(pad, -1e4).softmax(-1)
            return self.out(torch.cat(((encoded * weights[..., None]).sum(1), meta), dim=-1))

    class IsomerRanker(nn.Module):
        def __init__(self):
            super().__init__()
            width = cfg["width"]
            self.spectrum = SpectrumTower(width, cfg["layers"], cfg["heads"])
            self.structure = nn.Sequential(nn.Linear(cfg["fp_bits"], 2 * width), nn.GELU(), nn.Dropout(0.1),
                                           nn.Linear(2 * width, width))
            self.scale = nn.Parameter(torch.tensor(math.log(10.0)))

        def forward(self, peaks, meta, fps):
            s = nn.functional.normalize(self.spectrum(peaks, meta), dim=-1)        # (B, W)
            m = nn.functional.normalize(self.structure(fps), dim=-1)               # (B, C, W)
            return self.scale.exp() * torch.einsum("bw,bcw->bc", s, m)

    return IsomerRanker()


def candidate_batch(keys, data, fingerprints, cfg, rng, *, train):
    """Spectra, candidate fingerprints and masks for a batch; candidate 0 is always the truth."""
    width = 1 + cfg["train_isomers"]
    records, items, mask = [], [], np.zeros((len(keys), width), dtype=bool)
    for row, key in enumerate(keys):
        obs = data["observations"][key]
        records.append(obs[rng.integers(len(obs))] if train else obs[0])
        # Held-out molecules never appear as training decoys, so their scores are not pushed down.
        cands = [key] + isomers(key, data, cfg["train_isomers"], rng, data.get("held", frozenset()))
        mask[row, :len(cands)] = True
        items.extend(fingerprints.sparse(c, data["smiles_of"][c]) for c in cands)
        items.extend([None] * (width - len(cands)))
    fps = fingerprints.dense(items).reshape(len(keys), width, -1)
    peaks, meta = features(records, cfg)
    return peaks, meta, fps, mask


def train_step(model, optimizer, batch, device):
    import torch

    peaks, meta, fps, mask = (torch.from_numpy(x).to(device) for x in batch)
    logits = model(peaks, meta, fps)
    # In-batch negatives: every other molecule's truth is also a wrong answer for this spectrum.
    truths = fps[:, 0]
    s = torch.nn.functional.normalize(model.spectrum(peaks, meta), dim=-1)
    t = torch.nn.functional.normalize(model.structure(truths), dim=-1)
    cross = model.scale.exp() * s @ t.T
    eye = torch.eye(len(peaks), dtype=torch.bool, device=device)
    full = torch.cat((logits.masked_fill(~mask, -1e4), cross.masked_fill(eye, -1e4)), dim=1)
    loss = torch.nn.functional.cross_entropy(full, torch.zeros(len(peaks), dtype=torch.long, device=device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def evaluate(model, keys, data, fingerprints, cfg, device, seed):
    """Rank the truth among all same-formula structures (capped), mean log-probability over spectra."""
    import torch

    rng = np.random.default_rng(seed)
    ranks, sizes, per_molecule = [], [], []
    model.eval()
    with torch.no_grad():
        for key in tqdm(keys, desc="Ranking held-out isomers", miniters=20):
            cands = [key] + isomers(key, data, cfg["eval_isomers"], rng)
            fps = torch.from_numpy(fingerprints.dense(
                [fingerprints.sparse(c, data["smiles_of"][c]) for c in cands])).to(device)
            obs = data["observations"][key]
            peaks, meta = (torch.from_numpy(x).to(device) for x in features(obs, cfg))
            logits = model(peaks, meta, fps[None].expand(len(obs), -1, -1))
            score = logits.log_softmax(-1).mean(0).cpu().numpy()
            rank = 1 + int((score > score[0]).sum())
            ranks.append(rank)
            sizes.append(len(cands))
            per_molecule.append({"key": key, "rank": rank, "candidates": len(cands)})
    model.train()
    ranks = np.asarray(ranks)
    contested = [r for r, n in zip(ranks, sizes) if n > 1]
    return {
        "molecules": len(ranks),
        "contested": len(contested),
        "top1": float(np.mean(ranks == 1)) if len(ranks) else None,
        "top1_contested": float(np.mean(np.asarray(contested) == 1)) if contested else None,
        "mrr": float(np.mean(1 / ranks)) if len(ranks) else None,
        "random_mrr": random_mrr(sizes),
        "median_candidates": float(np.median(sizes)) if sizes else None,
    }, per_molecule


def train(cfg, train_path, out, pool_path=None):
    """Fit on the train role, pick the epoch on validation, read the report set once at the end."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = collect(train_path, cfg, pool_path)
    train_keys = data["roles"].get("train", [])
    if len(train_keys) < cfg["batch"]:
        raise ValueError(f"Only {len(train_keys)} timsTOF training molecules; check instrument_terms")
    validation = data["roles"].get("validation", [])[:cfg["validation_molecules"]]
    report = data["roles"].get("report", [])
    data["held"] = frozenset(data["roles"].get("validation", [])) | frozenset(report)
    fingerprints = Fingerprints(cfg["fp_bits"], cfg["fp_radius"])
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * math.ceil(len(train_keys) / cfg["batch"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg["lr"], total_steps=steps, pct_start=0.05)
    history, best = [], None
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(train_keys))
        losses = []
        for start in tqdm(range(0, len(order), cfg["batch"]), desc=f"Epoch {epoch + 1}", miniters=20):
            keys = [train_keys[i] for i in order[start:start + cfg["batch"]]]
            if len(keys) < 2:
                continue
            losses.append(train_step(model, optimizer, candidate_batch(keys, data, fingerprints, cfg, rng, train=True), device))
            schedule.step()
        metrics, _ = evaluate(model, validation, data, fingerprints, cfg, device, cfg["seed"])
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **metrics})
        print(history[-1], flush=True)
        if best is None or metrics["mrr"] > best["mrr"]:
            best = {"epoch": epoch + 1, **metrics}
            torch.save({"state": model.state_dict(), "config": cfg}, out / WEIGHTS_FILE)
    model.load_state_dict(torch.load(out / WEIGHTS_FILE, map_location=device)["state"])
    report_metrics, report_rows = evaluate(model, report, data, fingerprints, cfg, device, cfg["seed"] + 1)
    receipt = {"counts": data["counts"], "history": history, "best_validation": best,
               "report": report_metrics, "device": device}
    (out / RECEIPT_FILE).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    (out / METRICS_FILE).write_text(json.dumps({"report": report_metrics, "validation": best,
                                                "report_molecules": report_rows}, indent=2), encoding="utf-8")
    return receipt


def load(path, device="cpu"):
    """The saved model and its config, for the Kaggle reranking step."""
    import torch

    payload = torch.load(Path(path), map_location=device)
    model = build_model(payload["config"]).to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model, payload["config"]


# ---- exp_186: deciding rank 1 inside a finished submission ---------------------------------------

RERANK_FILE = "{tag}_decisions.json"


def gate(metrics, rerank_cfg):
    """(passed, reason) for the pre-registered exp_178 GO rule, read from its report-set metrics."""
    report = (metrics or {}).get("report") or {}
    top1, mrr, floor = report.get("top1_contested"), report.get("mrr"), report.get("random_mrr")
    if top1 is None or mrr is None or floor is None:
        return False, "no report-set metrics next to the weights"
    lift = mrr - floor
    passed = top1 >= rerank_cfg["gate_top1"] and lift >= rerank_cfg["gate_lift"]
    return passed, f"report contested top-1 {top1:.3f} (needs {rerank_cfg['gate_top1']}), " \
                   f"MRR over random {lift:.3f} (needs {rerank_cfg['gate_lift']})"


def molecule_records(rows, cfg, limit):
    """Spectrum records for one test molecule, from its timsTOF rows with an adduct the model knows."""
    terms = tuple(term.lower() for term in cfg["instrument_terms"])
    records = []
    for row in rows:
        if not is_timstof(row.instrument_type, terms):
            continue
        spec = parse_spectrum(row, cfg)
        if spec is not None and len(spec["mz"]) >= cfg["min_peaks"]:
            records.append(observation(spec, cfg))
    return records[:limit]


def score_candidates(model, cfg, records, smiles, fingerprints, device="cpu"):
    """Mean log-probability over a molecule's spectra for each candidate, softmax over these candidates."""
    import torch

    fps = torch.from_numpy(fingerprints.dense([fingerprints.sparse(s, s) for s in smiles])).to(device)
    peaks, meta = (torch.from_numpy(x).to(device) for x in features(records, cfg))
    with torch.no_grad():
        logits = model(peaks, meta, fps[None].expand(len(records), -1, -1))
    return logits.log_softmax(-1).mean(0).cpu().numpy()


def decide(smiles, scores, slots, rerank_cfg):
    """New order of a list, given ranker scores for the leader's formula group at list positions `slots`.

    `slots[0]` is 0, the leader. In mode "rank1" the best challenger moves to rank 1 when it beats the
    leader by `margin` nats and every other entry shifts down one place, so the old leader sits at rank
    2. In mode "group" the group is reordered by score inside its own slots, the leader kept first unless
    a challenger clears the margin. Entries outside the group never move relative to each other.
    """
    best = max(range(len(slots)), key=lambda k: (scores[k], -k))
    wins = best != 0 and scores[best] - scores[0] >= rerank_cfg["margin"]
    if rerank_cfg["mode"] == "rank1":
        if not wins:
            return list(smiles), None
        moved = slots[best]
        return [smiles[moved]] + [s for i, s in enumerate(smiles) if i != moved], smiles[moved]
    if rerank_cfg["mode"] != "group":
        raise ValueError(f"unknown mode {rerank_cfg['mode']!r}")
    rest = sorted((k for k in range(len(slots)) if k != (best if wins else 0)), key=lambda k: (-scores[k], k))
    members = [best if wins else 0] + rest
    out = list(smiles)
    for slot, k in zip(slots, members):
        out[slot] = smiles[slots[k]]
    return out, smiles[slots[best]] if wins else None


def rerank_submission(submission, test, model, cfg, rerank_cfg, device="cpu", deadline=None):
    """Apply the ranker to every list of a submission frame; returns (new frame, report, decisions)."""
    import time

    column = "smiles" if "smiles" in submission.columns else "predicted_smiles"
    rows_by_molecule = defaultdict(list)
    for row in test.itertuples(index=False):
        rows_by_molecule[str(row.molecule_id)].append(row)
    fingerprints = Fingerprints(cfg["fp_bits"], cfg["fp_radius"])
    parsed_cache, out, decisions = {}, [], []
    counts = defaultdict(int)
    for raw, molecule in zip(submission[column], submission["molecule_id"].astype(str)):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("exp_186 reranking ran out of time")
        sep = ";" if ";" in raw else " "
        smiles = [s for s in raw.split(sep) if s]
        out.append(raw)
        head = smiles[:rerank_cfg["depth"]]
        for s in head:
            if s not in parsed_cache:
                parsed_cache[s] = standard_structure(s)
        parsed = [parsed_cache[s] for s in head]
        if not parsed or parsed[0] is None:
            counts["leader_unparsed"] += 1
            continue
        seen, slots = set(), []
        for i, p in enumerate(parsed):
            if p is not None and p[2] == parsed[0][2] and p[0] not in seen:
                seen.add(p[0])
                slots.append(i)
        if len(slots) < 2:
            counts["no_isomers"] += 1
            continue
        records = molecule_records(rows_by_molecule.get(molecule, []), cfg, rerank_cfg["max_spectra"])
        if not records:
            counts["no_timstof_spectra"] += 1
            continue
        scores = score_candidates(model, cfg, records, [parsed[i][1] for i in slots], fingerprints, device)
        new_head, winner = decide(head, scores, slots, rerank_cfg)
        counts["scored"] += 1
        if new_head != head:
            counts["reordered"] += 1
            out[-1] = sep.join(new_head + smiles[len(head):])
        if winner is not None:
            counts["rank1_changed"] += 1
        decisions.append({"molecule_id": molecule, "group": len(slots), "spectra": len(records),
                          "leader_score": round(float(scores[0]), 4),
                          "best_score": round(float(max(scores)), 4), "rank1_changed": winner is not None})
    frame = submission.copy()
    frame[column] = out
    report = {"lists": len(frame), "mode": rerank_cfg["mode"], "margin": rerank_cfg["margin"],
              "depth": rerank_cfg["depth"], **counts}
    return frame, report, decisions


def apply_submission(work, test_path, weights_path, rerank_cfg, deadline=None, tag="exp186"):
    """Rerank work/submission.csv in place. Writes only after every list is done and checked.

    `tag` names the run's own files (rules.md §1c): <tag>_submission_before.csv, <tag>_decisions.json.
    """
    import os

    import pandas as pd
    import torch

    work, weights_path = Path(work), Path(weights_path)
    metrics_path = weights_path.with_name(METRICS_FILE)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    passed, reason = gate(metrics, rerank_cfg)
    if not passed and not rerank_cfg.get("force"):
        return {"status": "gate_failed_base_list_kept", "gate": reason}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load(weights_path, device)
    target = work / "submission.csv"
    before = pd.read_csv(target, dtype=str, keep_default_na=False)
    test = pd.read_parquet(test_path)
    after, report, decisions = rerank_submission(before, test, model, cfg, rerank_cfg, device, deadline)
    column = "smiles" if "smiles" in before.columns else "predicted_smiles"
    assert after["molecule_id"].tolist() == before["molecule_id"].tolist(), "molecule order changed"
    for a, b in zip(before[column], after[column]):
        assert sorted(a.replace(";", " ").split()) == sorted(b.replace(";", " ").split()), "candidate set changed"
    (work / f"{tag}_submission_before.csv").write_bytes(target.read_bytes())
    temporary = work / f"{tag}_submission.tmp.csv"
    after.to_csv(temporary, index=False)
    assert pd.read_csv(temporary, dtype=str, keep_default_na=False).equals(after), "round trip"
    os.replace(temporary, target)
    (work / RERANK_FILE.format(tag=tag)).write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")
    return {"status": "applied", "gate": reason, "device": device, **report}
