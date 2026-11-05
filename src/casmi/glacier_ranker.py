"""Offline GLACIER scoring for CASMI26 exp_065.

Uses the private, host-cleared MassSpecGym GLACIER checkpoint through the packed
Python 3.11 environment. No network calls or access to test labels.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def locate_package(input_root: Path, slug: str = "casmi26-glacier") -> tuple[Path, dict]:
    """Find the exact GLACIER package in the attached Kaggle inputs."""
    hits = sorted({p for p in Path(input_root).rglob("glacier_meta.json") if slug in p.parts})
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one attached {slug} metadata file, found {hits}")
    root = hits[0].parent
    meta = json.loads(hits[0].read_text())
    smoke = meta.get("smoke", {})
    if not (smoke.get("go") and smoke.get("missing_predictions") == 0
            and smoke.get("zero_predictions") == 0):
        raise ValueError("GLACIER package lacks a clean, passed exp_065a smoke test")
    for file in ("glacier_env.tar.gz.bank", "glacier_run.py"):
        if not (root / file).is_file():
            raise FileNotFoundError(root / file)
    runner = (root / "glacier_run.py").read_text()
    if "--sparse-out" not in runner or "_export_pred_h5" not in runner:
        raise ValueError("GLACIER runner predates the exp_065a recovery; republish the corrected package")
    return root, meta


def unpack_package(package_dir: Path, destination: Path, *, min_free_gb: float = 9.0):
    """Extract packed environment/checkpoint from Kaggle input, once per working dir."""
    destination = Path(destination)
    env = destination / "env"
    models = destination / "checkpoint"
    env.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    py = env / "bin" / "python"
    checkpoint = models / "best.ckpt"
    marker = destination / "unpacked.json"
    if marker.exists() and py.is_file() and checkpoint.is_file():
        return py, checkpoint, package_dir / "glacier_run.py"
    # A prior interrupted tar extraction may have created bin/python already.
    # Never reuse that partial tree: conda-pack is all-or-nothing at this stage.
    if env.exists():
        shutil.rmtree(env)
    env.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(destination).free / 1e9
    if not py.exists() and free_gb < min_free_gb:
        raise RuntimeError(f"only {free_gb:.1f} GB free; cannot safely expand GLACIER environment")
    t0 = time.monotonic()
    if not py.exists():
        print(f"  extracting GLACIER env; {free_gb:.1f} GB free", flush=True)
        subprocess.run(["tar", "-xzf", str(package_dir / "glacier_env.tar.gz.bank"),
                        "-C", str(env)], check=True)
        unpack = env / "bin" / "conda-unpack"
        if unpack.exists():
            subprocess.run([str(unpack)], check=True)
    if not checkpoint.exists():
        archives = sorted(package_dir.glob("checkpoint*.zip"))
        if archives:
            with zipfile.ZipFile(archives[0]) as zf:
                names = [n for n in zf.namelist() if Path(n).name == "best.ckpt"]
                if len(names) != 1:
                    raise ValueError(f"checkpoint zip should contain exactly one best.ckpt: {names}")
                with zf.open(names[0]) as src, checkpoint.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            src = list(package_dir.rglob("best.ckpt"))
            if len(src) != 1:
                raise FileNotFoundError("best.ckpt not found inside glacier Kaggle dataset")
            shutil.copyfile(src[0], checkpoint)
    if not py.is_file() or not checkpoint.is_file():
        raise RuntimeError("GLACIER environment or checkpoint extraction incomplete")
    probe = subprocess.run([str(py), "-c", "import torch, dgl; from ms_pred.glacier import joint_model; "
                            "assert torch.cuda.is_available(); "
                            "print(torch.__version__, dgl.__version__)"],
                           text=True, capture_output=True)
    if probe.returncode:
        raise RuntimeError("GLACIER import/GPU probe failed:\n" + probe.stderr[-3000:])
    marker.write_text(json.dumps({"env": str(env), "checkpoint": str(checkpoint),
                                  "elapsed_seconds": round(time.monotonic() - t0, 1)}))
    print(f"  GLACIER environment ready: {probe.stdout.strip()} · {time.monotonic()-t0:.0f}s", flush=True)
    return py, checkpoint, package_dir / "glacier_run.py"


def bin_observed(mzs, intensities, num_bins: int, upper_limit: float) -> np.ndarray:
    """Matches the additive fixed-bin cosine convention of exp_065a."""
    mz = np.asarray(mzs, dtype=float).ravel()
    it = np.asarray(intensities, dtype=float).ravel()
    if mz.size != it.size:
        raise ValueError("m/z and intensity arrays differ in length")
    out = np.zeros(num_bins, dtype=np.float32)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (mz < upper_limit) & (it > 0)
    inds = (mz[ok] / upper_limit * num_bins).astype(np.intp)
    np.add.at(out, inds, it[ok].astype(np.float32))
    norm = float(np.linalg.norm(out))
    if norm > 0:
        out /= norm
    return out


def prepare_labels(test: pd.DataFrame, baseline: dict, *, adduct: str, instrument: str,
                   collision_energies: list[float], num_bins: int, upper_limit: float,
                   spectra_limit: int, library_top: dict | None = None,
                   library_protect_at: float | None = None):
    """Create GLACIER labels for complete molecule slates; aggregate test spectra per molecule."""
    rows, by_name, observed, reason_counts = [], {}, {}, {}
    library_top = library_top or {}
    if not collision_energies or any(not np.isfinite(c) for c in collision_energies):
        raise ValueError("collision energies must be finite and nonempty")
    for n, (mol, grp) in enumerate(tqdm(test.groupby("molecule_id", sort=True),
                                         desc="prepare GLACIER labels", miniters=10)):
        def skip(reason):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        smiles = baseline.get(mol, [])
        if len(smiles) < 2:
            skip("insufficient_candidates")
            continue
        confidence = library_top.get(mol)
        if library_protect_at is not None and confidence is not None and confidence >= library_protect_at:
            skip("confident_library_hit")
            continue
        selected = grp.loc[grp["adduct"] == adduct].head(spectra_limit)
        if selected.empty:
            skip("no_supported_adduct")
            continue
        vectors = []
        for r in selected.itertuples(index=False):
            try:
                v = bin_observed(r.ms2_mzs, r.ms2_normalized_intensities, num_bins, upper_limit)
            except (TypeError, ValueError):
                continue
            if np.any(v):
                vectors.append(v)
        if not vectors:
            skip("empty_observed_spectrum")
            continue
        avg = np.mean(vectors, axis=0)
        avg /= max(float(np.linalg.norm(avg)), 1e-8)
        observed[mol] = avg
        for rank, smi in enumerate(smiles):
            spec = f"g{n:06d}_c{rank:02d}"
            by_name[spec] = (mol, rank)
            rows.append({"spec": spec, "smiles": smi, "ionization": adduct,
                         "instrument": instrument,
                         "collision_energies": str([str(c) for c in collision_energies])})
    return pd.DataFrame(rows, columns=["spec", "smiles", "ionization", "instrument",
                                      "collision_energies"]), by_name, observed, reason_counts


def grouped_label_chunks(labels: pd.DataFrame, chunk_molecules: int):
    """Keep all candidates from a molecule together in an inference chunk."""
    if chunk_molecules <= 0:
        raise ValueError("chunk_molecules must be positive")
    labels = labels.copy()
    labels["group"] = labels["spec"].str.rsplit("_c", n=1).str[0]
    groups = labels["group"].drop_duplicates().tolist()
    for i in range(0, len(groups), chunk_molecules):
        subset = labels[labels["group"].isin(groups[i:i + chunk_molecules])].drop(columns="group")
        yield i // chunk_molecules, subset


def run_chunk(py: Path, runner: Path, checkpoint: Path, table: pd.DataFrame,
              chunk_dir: Path, *, num_bins: int, upper_limit: float, batch_size: int,
              workers: int, heartbeat_seconds: int = 15, timeout_seconds: int = 7200):
    """GPU inference with persisted chunks and heartbeat/status log."""
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    tsv, npz, log = (chunk_dir / n for n in ("labels.tsv", "preds.npz", "runner.log"))
    expected = set(table["spec"])
    if npz.is_file():
        try:
            with np.load(npz, allow_pickle=False) as z:
                if set(map(str, z["names"])) == expected and z["spectra"].shape == (len(expected), num_bins):
                    print(f"  reuse completed {chunk_dir.name}: {len(expected)} candidates", flush=True)
                    return npz, 0.0
        except (OSError, ValueError, KeyError):
            pass
    npz.unlink(missing_ok=True)
    table.to_csv(tsv, sep="\t", index=False)
    cmd = [str(py), "-u", str(runner), "--labels", str(tsv), "--checkpoint", str(checkpoint),
           "--out", str(npz), "--num-bins", str(num_bins), "--upper-limit", str(int(upper_limit)),
           "--batch-size", str(batch_size), "--workers", str(workers), "--gpu"]
    started = time.monotonic()
    with log.open("w") as handle:
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1", "DGLBACKEND": "pytorch"})
        last = ""
        try:
            while proc.poll() is None:
                time.sleep(heartbeat_seconds)
                elapsed = time.monotonic() - started
                tail = log.read_text(errors="replace")[-1300:].replace("\r", "\n")
                latest = "\n".join(tail.splitlines()[-4:])
                if latest and latest != last:
                    print("    " + latest.replace("\n", "\n    "), flush=True)
                    last = latest
                print(f"    {chunk_dir.name} heartbeat {elapsed:.0f}s | PID {proc.pid}", flush=True)
                if elapsed > timeout_seconds:
                    raise TimeoutError(f"{chunk_dir.name} exceeded {timeout_seconds}s timeout")
        except (KeyboardInterrupt, TimeoutError):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=8)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(f"GLACIER failed in {chunk_dir}:\n" + log.read_text(errors="replace")[-5000:])
    if not npz.is_file():
        raise RuntimeError(f"GLACIER returned success but did not write {npz}")
    return npz, time.monotonic() - started


def score_chunk(npz: Path, table: pd.DataFrame, by_name: dict, observed: dict,
                num_bins: int) -> tuple[dict, int, int]:
    """Cosine similarity for a single chunk without retaining its dense spectrum matrix."""
    scores = {}
    missing = set(table["spec"])
    zero = 0
    with np.load(npz, allow_pickle=False) as z:
        names = [str(x) for x in z["names"]]
        spec = z["spectra"]
        if spec.shape != (len(names), num_bins) or len(names) != len(set(names)):
            raise ValueError(f"bad GLACIER prediction dimensions in {npz}")
        for name, vector in zip(names, spec):
            if name not in by_name:
                raise ValueError(f"unexpected GLACIER prediction name {name}")
            mol, rank = by_name[name]
            missing.discard(name)
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(norm) or norm <= 0:
                zero += 1
                continue
            scores[(mol, rank)] = float(np.dot(observed[mol], vector) / norm)
    return scores, len(missing), zero


def apply_glacier(baseline: dict, scores: dict, *, weight: float,
                  min_spread: float, min_complete: int = 2) -> tuple[dict, dict]:
    """Apply z(-baseline rank) + weight*z(GLACIER cosine), stable on ties.

    Missing predictions restore the whole molecule to the exp_061 baseline.
    """
    out, reasons = {}, {}
    changed = top1 = 0
    for mol, smiles in baseline.items():
        vals = [scores.get((mol, j)) for j in range(len(smiles))]
        if len(vals) < min_complete or any(v is None or not math.isfinite(v) for v in vals):
            out[mol] = list(smiles)
            reasons[mol] = "incomplete_or_unsupported"
            continue
        g = np.asarray(vals, dtype=float)
        if np.ptp(g) < min_spread:
            out[mol] = list(smiles)
            reasons[mol] = "uninformative_glacier"
            continue
        r = -np.arange(len(smiles), dtype=float)
        zrank = (r - r.mean()) / max(r.std(), 1e-8)
        zglacier = (g - g.mean()) / max(g.std(), 1e-8)
        fused = zrank + weight * zglacier
        order = sorted(range(len(smiles)), key=lambda j: (-fused[j], j))
        out[mol] = [smiles[j] for j in order]
        changed += out[mol] != list(smiles)
        top1 += out[mol][0] != smiles[0]
        reasons[mol] = "reranked"
    stats = {"changed_molecules": int(changed), "top1_changed": int(top1),
             "reranked_molecules": sum(v == "reranked" for v in reasons.values()),
             "unmodified_reasons": {reason: sum(x == reason for x in reasons.values())
                                    for reason in sorted(set(reasons.values())) if reason != "reranked"}}
    return out, stats
