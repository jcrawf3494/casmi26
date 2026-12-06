"""Offline inference for the V4B ranking engine and fold-safe PubChem search."""
import importlib.util
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


def make_spectra(group, chem):
    masses = chem.neutral_mass(group.precursor_mz, group.adduct)
    finite = masses[np.isfinite(masses) & (masses > 0)]
    if not len(finite):
        raise ValueError(f"Unrecognized adducts for {group.molecule_id.iloc[0]}: {list(group.adduct)}")
    spectra = []
    for row in group.itertuples(index=False):
        ce = np.atleast_1d(np.asarray(row.collision_energy_ev, dtype=float))
        ce = ce[np.isfinite(ce)]
        spectra.append(dict(mz=np.asarray(row.ms2_mzs, dtype=float),
                            it=np.asarray(row.ms2_normalized_intensities, dtype=float),
                            prec=float(row.precursor_mz), adduct=row.adduct,
                            mode=1 if row.ionization_mode == "positive" else -1,
                            ce=float(ce.mean()) if len(ce) else np.nan, ce_n=max(1, len(ce))))
    return float(np.median(finite)), spectra


class PubChemSearch:
    def __init__(self, directory, bits):
        spec = importlib.util.spec_from_file_location("casmi_public_index", directory / "fingerprint_index.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.index = module.FingerprintIndex(directory)
        tier = directory / "casmi26-pubchem-tier"
        self.mass, self.off, self.buf = [np.load(tier / f"pc_{f}.npy", mmap_mode="r")
                                         for f in ("mass", "off", "smiles")]
        self.lsid, self.lpmid = [np.load(directory / f"pc_{f}.npy", mmap_mode="r")
                                  for f in ("lsid", "lpmid")]
        self.bitorder = self.index.spec["views"]["public"]["bitorder"]
        self.nbits = len(bits)
        if (len(self.mass) != self.index.spec["rows"] or len(self.off) != len(self.mass) + 1
            or any(len(a) != len(self.mass) for a in (self.lsid, self.lpmid))):
            raise ValueError("PubChem rows are misaligned")

    def search(self, mass, logits, key_fn):
        from panel_retrieval import catalogue_order
        tol = mass * 10e-6
        lo = self.mass.searchsorted(mass - tol, side="left")
        hi = self.mass.searchsorted(mass + tol, side="right")
        scores = np.empty(hi-lo, dtype=np.float32)
        for start in range(lo, hi, 512):
            rows = np.arange(start, min(hi, start+512))
            packed, _, status = self.index.get(rows, view="public")
            bits = np.unpackbits(packed, axis=1, count=self.nbits, bitorder=self.bitorder)
            values = np.einsum("ij,j->i", bits, logits, dtype=np.float32)
            scores[rows-lo] = np.where(status == 0, values, -np.inf)
        docs = self.lsid[lo:hi].astype(float) + self.lpmid[lo:hi].astype(float)
        ranked, merit = catalogue_order(scores, docs)
        candidates, structures = [], {}
        for j, value in zip(ranked, merit):
            row = lo + j
            smi = self.buf[int(self.off[row]):int(self.off[row+1])].tobytes().decode("ascii")
            key = key_fn(smi)
            if key and key not in structures:
                structures[key] = smi
                candidates.append((key, value, docs[j]))
                if len(candidates) == 55:
                    break
        return candidates, structures


def molecular_logits(bank, spectra, v1engine, chem):
    # Public FPNet panel protocol averages acquisition and merged-polarity views equally.
    single, merged = v1engine.v6_items(spectra[:16])
    for item, mode in zip(merged, (m for m in (1,-1) if any(s["mode"] == m for s in spectra[:16]))):
        adducts = [s["adduct"] for s in spectra[:16] if s["mode"] == mode]
        item["adduct_ix"] = chem.adduct_index(max(adducts, key=adducts.count))
    return (0.75 * (bank.logits(single).mean(0) + bank.logits(merged).mean(0))).astype(np.float32)


def export_row(ranked, structures, pool, mass, key_fn):
    selected = {}
    for key in ranked:
        smi = structures[key]
        official = key_fn(smi)
        if official:
            selected.setdefault(official, smi)
        if len(selected) == 25:
            break
    if len(selected) < 25:
        # Fill only missing positions from the nearest actual pool structures.
        insertion = int(pool.mass.searchsorted(mass))
        left, right = insertion - 1, insertion
        while len(selected) < 25 and (left >= 0 or right < len(pool.mass)):
            if right == len(pool.mass) or (left >= 0 and mass-pool.mass[left] <= pool.mass[right]-mass):
                i = left
                left -= 1
            else:
                i = right
                right += 1
            smi = pool.smiles[i]
            key = key_fn(smi)
            if key:
                selected.setdefault(key, smi)
    if len(selected) != 25:
        raise ValueError("Insufficient valid structures for 25 unique slots")
    return ";".join(selected.values())


def run(comp, models, pool_dir, prior, fold_dir, output, cfg, metric_key):
    import lightgbm as lgb
    import torch
    from panel_retrieval import main_order, combine
    sys.path[:0] = [str(models / "code"), str(models / "code" / "fe_v4")]
    from casmi import chem, fpnet
    from casmi.build import build_spec_cache
    from casmi.engine import Engine, EngineCfg, FEATURES
    from casmi.library import Library
    from casmi.pool import Pool
    import v1engine

    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    test = pd.read_parquet(comp / "test.parquet")
    sample = pd.read_csv(comp / "sample_submission.csv", dtype=str)
    if list(sample.columns) != ["molecule_id","smiles"] or test.molecule_id.isna().any():
        raise ValueError("Competition input schema differs")
    test["molecule_id"] = test.molecule_id.astype(str)
    manifest = json.loads((models / "MANIFEST.json").read_text())
    pool = Pool(str(pool_dir))
    if not np.array_equal(pool.bits, np.load(fold_dir / "fp_bits.npy")):
        raise ValueError("Fold-safe checkpoint and pool fingerprint columns differ")
    pc = PubChemSearch(prior, pool.bits)
    pop = (np.load(prior / "pool_lsid.npy").astype(float)
           + np.load(prior / "pool_lpmid.npy").astype(float))
    if len(pop) != len(pool.mass):
        raise ValueError("Pool documentation rows differ")
    primary = fpnet.ModelBank([str(models / "fpnet_0.pt")], device=device)
    challenger = fpnet.ModelBank([str(fold_dir / "fpnet_fold0.pt")], device=device)
    if challenger.nbits != pool.nbits or primary.nbits != pool.nbits:
        raise ValueError("Model and index width differ")
    with (models / manifest["ranker"]["file"]).open("rb") as f:
        ranker = pickle.load(f)
    boosters = [lgb.Booster(model_str=b) for b in ranker["boosters"]]
    rows, promotions = [], 0
    with tempfile.TemporaryDirectory(prefix="exp189_", dir=output) as cache:
        # Library reads train_structs from its cache. Link the immutable source file.
        cache_path = Path(cache)
        target = cache_path / "train_structs.parquet"
        if os.name == "nt":
            shutil.copyfile(pool_dir / target.name, target)
        else:
            target.symlink_to(pool_dir / target.name)
        print("Building the reference spectrum index", flush=True)
        build_spec_cache(str(comp / "train.parquet"), str(cache_path))
        lib = Library(str(cache_path))
        engine = Engine(lib, pool, np.load(pool_dir / "train_fp_sel.npy", mmap_mode="r"),
                        EngineCfg(generate=True), primary)
        fe = v1engine.V1FE(engine, [str(models / m["file"]) for m in manifest["fe_models"]],
                           manifest["families"], device=device)
        groups = test.groupby("molecule_id", sort=False)
        print(f"Ranking {len(groups)} molecules on {device}", flush=True)
        with torch.inference_mode():
            for n, (mid, group) in enumerate(groups, 1):
                mass, spectra = make_spectra(group, chem)
                c, x, f, names, info = fe.run(spectra, mass)
                structures, base = {}, []
                if len(c.pid):
                    columns = list(FEATURES) + list(names)
                    positions = [columns.index(name) for name in ranker["features"]]
                    matrix = np.ascontiguousarray(np.concatenate((x, f), axis=1)[:,positions], dtype=np.float32)
                    scores = np.mean([b.predict(matrix, num_threads=2) for b in boosters], axis=0)
                    docs = np.where(c.pid >= 0, pop[np.maximum(c.pid, 0)], 0.)
                    base = main_order(c.key, scores, c.pid, docs)
                    structures.update(zip(c.key, c.smiles))
                lib_max = float(info.get("lib_max", 0.0))
                proposals = []
                if lib_max < .90 or len(base) < 25:
                    logits = molecular_logits(challenger, spectra, v1engine, chem)
                    proposals, extra = pc.search(mass, logits, metric_key)
                    for key, smi in extra.items():
                        structures.setdefault(key, smi)
                ranked = combine(base, proposals, lib_max, cfg["promotion_threshold"])
                promotions += int(bool(base and ranked and ranked[0] != base[0]))
                reserves = list(dict.fromkeys(ranked + base + [p[0] for p in proposals]))
                rows.append((mid, export_row(reserves, structures, pool, mass, metric_key)))
                if n == 1 or n % 10 == 0 or n == len(groups):
                    print(f"{n}/{len(groups)} molecules, {promotions} promotions, {time.monotonic()-start:.0f}s", flush=True)
    result = pd.DataFrame(rows, columns=["molecule_id","smiles"]).set_index("molecule_id")
    expected = list(test.molecule_id.drop_duplicates())
    if not result.index.is_unique or set(result.index) != set(expected):
        raise ValueError("Output must cover each current test molecule once")
    order = sample.molecule_id.tolist() if sample.molecule_id.is_unique and set(sample.molecule_id) == set(expected) else expected
    result = result.loc[order]
    pending = output / "exp189_submission.tmp"
    result.to_csv(pending)
    saved = pd.read_csv(pending, dtype=str)
    if list(saved.molecule_id) != order or list(saved.smiles) != list(result.smiles):
        raise ValueError("Submission CSV failed its read-back check")
    for cell in saved.smiles:
        keys = [metric_key(s) for s in cell.split(";")]
        if len(keys) != 25 or None in keys or len(set(keys)) != 25:
            raise ValueError("Invalid molecular candidate list")
    pending.replace(output / "submission.csv")
    return dict(molecules=len(result), rank_one_changes=promotions, device=device, seconds=round(time.monotonic()-start, 1))
