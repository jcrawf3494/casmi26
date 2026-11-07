"""exp_070/071 multi-source measured/synthetic fingerprint experiments.

Four controlled arms on exp_004 disjoint molecules; no hidden test labels, no NIST, no
downloaded pretrained language-model weights. Synthetic spectra are exported by our
exp_069 GLACIER data-generation run, never generated using evaluation identities.
All saving is by ordinary file paths (no artifact digest or content checksum).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import fp_predictor as fp
from . import next72 as n72
from . import spectra_augment as sa


ARM_MIX = {
    "base": {"base": 1.0},
    "real_extra": {"base": 0.8, "massspecgym": 0.2},
    "synthetic": {"base": 0.7, "glacier": 0.3},
    "both": {"base": 0.6, "massspecgym": 0.2, "glacier": 0.2},
}


def resolve_run(root, selected=None):
    """Choose an explicitly named exp_069 run, or the newest COMPLETE run.

    An exp_069 Good run of 100 structures is enough for a smoke run, but a
    Better/Best comparison must request a 10k+ run to avoid pretending that
    100 synthetic structures constitute a meaningful augmentation.
    """
    root = Path(root)
    if selected:
        run = root / selected
        choices = [run]
    else:
        choices = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        choices.reverse()
    for run in choices:
        manifest = run / "metrics.json"
        if not manifest.is_file():
            continue
        meta = json.loads(manifest.read_text())
        parts = sorted((run / "synthetic_chunks").glob("chunk_*/synthetic.parquet"))
        if (meta.get("verdict") == "CORPUS_READY" and parts
                and int(meta.get("generated", 0)) == int(meta.get("requested", -1))):
            return run, meta, parts
    raise FileNotFoundError(f"No completed exp_069 corpus in {root} (selected={selected!r}); "
                            "run exp_069 Good first, then Better for full experiments.")


def read_synthetic(run, meta, parts, *, max_structures=None, max_empty_fraction=0.05):
    """Load synthetic training pairs with strict shape/domain validation."""
    need = {"canonical_key", "normalized_smiles", "ms2_mzs",
            "ms2_normalized_intensities", "precursor_mz", "adduct"}
    frames = []
    for part in parts:
        frame = pd.read_parquet(part)
        if need - set(frame):
            raise ValueError(f"{part} lacks {sorted(need - set(frame))}")
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    if len(all_rows) != int(meta["generated"]):
        raise ValueError("exp_069 manifest and chunk row counts disagree")
    if all_rows.canonical_key.isna().any() or all_rows.normalized_smiles.isna().any():
        raise ValueError("synthetic rows missing molecular identity")
    if all_rows.canonical_key.duplicated().any():
        raise ValueError("exp_069 corpus repeated canonical structure identities")
    nonempty = all_rows.ms2_mzs.map(lambda z: len(z) > 0)
    if 1 - float(nonempty.mean()) > max_empty_fraction:
        raise ValueError("GLACIER empty spectrum rate above the preset quality gate")
    all_rows = all_rows.loc[nonempty].copy()
    if max_structures is not None and len(all_rows) > int(max_structures):
        all_rows = (all_rows.sort_values("canonical_key", kind="stable")
                    .head(int(max_structures)).copy())
    all_rows["source_tag"] = "glacier"
    all_rows["synthetic"] = True
    return all_rows.reset_index(drop=True)


def build_sources(base, extra, synthetic, *, train_keys, blocked, sig_peaks=12,
                  extra_cap=8, progress=lambda it, **kw: it):
    """Deduplicate permitted real spectra; prevent ANY validation/test truth overlap."""
    train_keys = set(train_keys)
    blocked = set(blocked)
    if not train_keys.isdisjoint(blocked):
        raise ValueError("training identities overlap blocked evaluation identities")
    base = base.copy()
    base["source_tag"] = "base"
    base["synthetic"] = False
    real, audit = sa.clean_extra(extra, base, train_keys, blocked,
                                  sig_peaks=sig_peaks,
                                  max_extra_per_key=extra_cap, progress=progress)
    real["source_tag"] = "massspecgym"
    real["synthetic"] = False
    synth = synthetic.copy()
    if set(synth.canonical_key) & blocked:
        raise ValueError("GLACIER synthetic data contains heldout/calibration keys")
    # Overlap with allowed TRAIN identities is valid extra supervision. Only held-out
    # and calibration identities are forbidden: those were checked above.
    overlap_with_measured = int(len(set(synth.canonical_key) & set(base.canonical_key)))
    if synth.canonical_key.duplicated().any():
        raise ValueError("GLACIER synthetic data contains duplicate structure identities")
    eligible_base = base.loc[base.canonical_key.isin(train_keys)].copy()
    eligible_real = real.loc[real.canonical_key.isin(train_keys)].copy()
    sources = {"base": eligible_base.reset_index(drop=True),
               "massspecgym": eligible_real.reset_index(drop=True),
               "glacier": synth.reset_index(drop=True)}
    for name, frame in sources.items():
        if frame.empty:
            raise ValueError(f"source {name} is empty; cannot execute four-arm ablation")
    stats = dict(real_dedupe=audit, sources={
        k: dict(rows=int(len(v)), identities=int(v.canonical_key.nunique()))
        for k, v in sources.items()}, blocked_identities=len(blocked),
                 synthetic_overlap_with_measured=overlap_with_measured)
    return sources, stats


class SourceBatcher:
    """Cache group indices and key lists once; never rebuild groupby every GPU step."""

    def __init__(self, sources, fp_index, batch_size, cfg):
        self.sources = {}
        for name, frame in sources.items():
            groups = fp.index_groups(frame)
            keys = np.array(sorted(k for k in groups if k in fp_index), dtype=object)
            self.sources[name] = (frame, groups, keys)
        self.fp_index = fp_index
        self.batch_size = int(batch_size)
        self.cfg = cfg

    def sample(self, mixes, rng):
        names = sorted(mixes)
        weights = np.asarray([float(mixes[n]) for n in names], dtype=float)
        weights /= weights.sum()
        draws = rng.choice(names, size=self.batch_size, p=weights)
        rows, keys = [], []
        for name in draws:
            frame, groups, available = self.sources[name]
            if not len(available):
                raise ValueError(f"source {name} has no keys in fingerprint index")
            key = available[int(rng.integers(0, len(available)))]
            locations = groups[key]
            row_id = locations[int(rng.integers(0, len(locations)))]
            rows.append(frame.iloc[int(row_id)])
            keys.append(key)
        feats, ints, mask = fp.stack(rows, self.cfg)
        target = np.stack([self.fp_index[k] for k in keys]).astype("float32")
        return feats, ints, mask, target


def fit_arm(mix, sources, fp_index, calibration_frame, calibration_indices,
            cal_keys, pool, rcfg, cfg, out, device, progress=lambda it, **kw: it):
    """Same-step, same initial-seed model training with source-balanced sampling.

    Checkpoints selected ONLY on exp_004 fold-3 calibration identities.
    """
    import torch
    from . import fp_ranker as fr
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = fp.build_model(cfg, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                             weight_decay=cfg["weight_decay"])
    _, bce = fp.torch_modules()
    resume = out / "resume.pt"
    best_path = out / "predictor_best.pt"
    first, best = 0, -np.inf
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        first, best = int(state["step"]), float(state["best"])
    sampler = SourceBatcher(sources, fp_index, cfg['batch_size'], cfg)
    losses, tic = [], time.perf_counter()
    for step in progress(range(first, int(cfg["steps"])), desc="train measured+synthetic",
                         miniters=cfg["tqdm_miniters"]):
        f, it, m, y = sampler.sample(mix, rng)
        model.train()
        logits = model(torch.from_numpy(f).to(device),
                       torch.from_numpy(it).to(device),
                       torch.from_numpy(m).to(device))
        loss = bce(logits, torch.from_numpy(y).to(device))
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite fingerprint loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step + 1 == first + cfg["timing_steps"]:
            secs = (time.perf_counter() - tic) / cfg["timing_steps"]
            print(f"  {secs:.3f}s/step, projected {secs * cfg['steps'] / 3600:.2f} hours per arm",
                  flush=True)
        if (step + 1) % cfg["validate_every"] == 0 or step + 1 == cfg["steps"]:
            model.eval()
            val = fp.evaluate(model, calibration_frame, calibration_indices,
                              cal_keys, pool, rcfg, cfg, device)
            score = float(val.rr.mean())
            if score > best:
                best = score
                fr.save_torch_atomic({k: v.detach().cpu()
                                      for k, v in model.state_dict().items()}, best_path)
            fr.save_torch_atomic(dict(
                model=model.state_dict(), optimizer=opt.state_dict(),
                rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                cuda_rng=(torch.cuda.get_rng_state_all() if device == "cuda" else None),
                best=best, step=step + 1), resume)
            n72.atomic_json(dict(step=step + 1, calibration_mrr=score,
                                 best_calibration=best,
                                 mean_recent_loss=float(np.mean(losses[-cfg["validate_every"]:]))),
                            out / "progress.json")
            print(f"  step {step + 1} calibration MRR {score:.4f}, best {best:.4f}", flush=True)
    return dict(steps=cfg["steps"], best_calibration=best, mix=mix,
                training_sources={name: len(sources[name]) for name in mix})


def frame_for_fingerprint(base, sources):
    """One key → one structure; exp_046's fingerprint builder needs SMILES."""
    return pd.concat([base[["canonical_key", "normalized_smiles"]],
                      sources["glacier"][["canonical_key", "normalized_smiles"]]],
                     ignore_index=True).drop_duplicates("canonical_key")
