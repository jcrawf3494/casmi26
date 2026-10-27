"""Independent competition-only training ablations for exp_021 and exp_023."""
from __future__ import annotations

import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

from . import ownweights as ow
from . import training_runtime as tr


def _pool_arrays(pool, torch, device):
    fps = tr.fingerprint_table(pool, torch, device)
    masses = np.array([r["mass"] for r in pool], dtype=float)
    order = np.argsort(np.where(np.isfinite(masses), masses, np.inf), kind="stable")
    return fps, masses[order], order


def _eligible(records):
    return [r for r in records if r.get("pool_id") is not None]


def run_aux_epoch(model, optimizer, eligible, auxiliary, pool_fps, sorted_mass,
                  order, cfg, rng, device, progress=lambda x: x,
                  save_callback=None, limit_steps=None, auxiliary_rng=None):
    """Same ranking batches in both arms; only the auxiliary bit-label source differs."""
    import torch
    from .fp_ranker import mass_window_sorted

    if not eligible or not auxiliary:
        raise ValueError("Both eligible and auxiliary training sets must be nonempty")
    model.train()
    # Auxiliary population size must not change the primary batch/negative RNG.
    if auxiliary_rng is None:
        auxiliary_rng = np.random.default_rng(cfg['seed'] + 100003)
    order_rows = rng.permutation(len(eligible))
    losses = []
    distinct = []
    start = time.monotonic()
    steps = 0
    for off in progress(range(0, len(eligible), cfg["batch_size"])):
        main = [eligible[i] for i in order_rows[off:off + cfg["batch_size"]]]
        aux_ids = auxiliary_rng.choice(len(auxiliary), size=len(main), replace=len(auxiliary) < len(main))
        extra = [auxiliary[int(i)] for i in aux_ids]
        main_batch = tr.make_batch(main, torch, device)
        extra_batch = tr.make_batch(extra, torch, device)
        target_main = torch.from_numpy(np.stack([r["fp"] for r in main])).to(device)
        target_extra = torch.from_numpy(np.stack([r["fp"] for r in extra])).to(device)
        slates = []
        for r in main:
            window = mass_window_sorted(sorted_mass, order, r["mass"], cfg["candidate_ppm"])
            picked, n = ow.distinct_decoys(r["pool_id"], window, cfg["decoys"], rng)
            slates.append(picked)
            distinct.append(n)
        bit, rank = model(main_batch, "multi")
        extra_bit, _ = model(extra_batch, "multi")
        logits = ow.candidate_logits(rank, pool_fps,
                                     torch.from_numpy(np.stack(slates)).to(device))
        rank_loss = torch.nn.functional.cross_entropy(
            logits, torch.zeros(len(main), dtype=torch.long, device=device))
        bit_loss = torch.nn.functional.binary_cross_entropy_with_logits(bit, target_main)
        extra_loss = torch.nn.functional.binary_cross_entropy_with_logits(extra_bit, target_extra)
        loss = cfg["rank_weight"] * rank_loss + cfg["bit_weight"] * (
            bit_loss + cfg["extra_bit_weight"] * extra_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
        optimizer.step()
        losses.append(float(loss.item()))
        steps += 1
        if save_callback and time.monotonic() - start >= cfg["checkpoint_seconds"]:
            save_callback(steps, float(np.mean(losses)))
            start = time.monotonic()
        if limit_steps and steps >= limit_steps:
            break
    return {"loss": float(np.mean(losses)), "steps": steps,
            "distinct_negatives": float(np.mean(distinct))}


def fit_aux_arm(name, records, pool, calibration, cfg, out, device,
                progress=lambda x: x):
    """Two arms share seed/main batches and differ only in auxiliary label source."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eligible = _eligible(records)
    excluded = [r for r in records if r.get("pool_id") is None]
    auxiliary = eligible if name == "repeat_eligible" else excluded
    if not auxiliary:
        raise ValueError(f"{name} has no auxiliary examples")
    torch.manual_seed(cfg["seed"])
    model = ow.torch_models(cfg)[0]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                   weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])
    last = out / f"{name}_last.ckpt"
    best = out / f"{name}_best.ckpt"
    start_epoch = 0
    best_bce = float("inf")
    if last.exists():
        old = torch.load(last, map_location=device, weights_only=False)
        if old["config"] != cfg or old["name"] != name:
            raise ValueError("checkpoint config mismatch")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        ow.restore_rng(torch, rng, old["rng"])
        start_epoch = old["epoch"] + 1
        best_bce = old["best_bce"]
    fps, sorted_mass, order = _pool_arrays(pool, torch, device)
    log_path = out / f'{name}_epochs.csv'
    logs = pd.read_csv(log_path).to_dict('records') if log_path.exists() else []

    def save(epoch, detail):
        ow.atomic_torch(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             rng=ow.rng_state(torch, rng), epoch=epoch, name=name,
                             config=cfg, best_bce=best_bce, detail=detail), last)

    for epoch in range(start_epoch, cfg["epochs"]):
        result = run_aux_epoch(
            model, optimizer, eligible, auxiliary, fps, sorted_mass, order, cfg,
            rng, device, progress,
            auxiliary_rng=np.random.default_rng(cfg['seed'] + 100003 + epoch))
        logits, _ = tr.forward_model(model, calibration, cfg, device, "multi",
                                     cfg["eval_batch"])
        target = np.stack([r["fp"] for r in calibration])
        bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
            torch.from_numpy(logits), torch.from_numpy(target)).item())
        if cfg.get('selection_policy') == 'fixed_epochs' or bce < best_bce:
            best_bce = bce
            ow.atomic_torch(dict(model=model.state_dict(), config=cfg, epoch=epoch,
                                 name=name, selection_bce=bce), best)
        save(epoch, {"calib_bce": bce, **result})
        logs.append(dict(epoch=epoch + 1, arm=name, calib_bce=bce,
                         best_bce=best_bce, **result))
        pd.DataFrame(logs).to_csv(out / f"{name}_epochs.csv", index=False)
        getattr(os, 'sync', lambda: None)()
        print(f"  {name} epoch {epoch + 1}/{cfg['epochs']} "
              f"loss={result['loss']:.4f} calib_BCE={bce:.4f} "
              f"negatives={result['distinct_negatives']:.1f}")
    return best


def single_hist_view(row, cfg):
    """One spectrum, in the input shape expected by the ownweights histogram MLP."""
    hist = ow.histogram(row.ms2_mzs, row.ms2_normalized_intensities,
                        row.precursor_mz, cfg["n_bins"], cfg["bin_da"],
                        cfg["max_peaks"])
    return hist.astype(np.float32)


def pair_histograms(groups, cfg, progress=lambda x: x):
    """One deterministic differing-acquisition pair per train molecule."""
    pairs = []
    for key, group in progress(groups):
        if len(group) < 2:
            continue
        ranked = group.sort_values(["adduct", "precursor_mz"], kind="stable")
        a, b = ranked.iloc[0], ranked.iloc[-1]
        mass = ow.group_neutral_mass(group)
        if not np.isfinite(mass):
            continue
        pairs.append(dict(key=key, mass=float(mass),
                          a=single_hist_view(a, cfg), b=single_hist_view(b, cfg)))
    return pairs


def _hist_batch(rows, side, torch, device):
    hist = np.stack([r[side] for r in rows]).astype(np.float32)
    return {"hist": torch.from_numpy(hist[:, None, :]).to(device),
            "spec_mask": torch.ones((len(rows), 1), dtype=torch.bool, device=device)}


def contrastive_epoch(model, optimizer, pairs, cfg, rng, device,
                      progress=lambda x: x, save_callback=None, limit_steps=None):
    """Mass-neighbor batches prevent an easy precursor-mass shortcut."""
    import torch
    if len(pairs) < cfg["batch_size"]:
        raise ValueError("Not enough distinct molecule pairs for one batch")
    model.train()
    sorted_ids = np.argsort([p["mass"] for p in pairs], kind="stable")
    chunks = [sorted_ids[i:i + cfg["batch_size"]]
              for i in range(0, len(pairs), cfg["batch_size"])]
    chunks = [c for c in chunks if len(c) >= 2]
    losses = []
    start = time.monotonic()
    steps = 0
    for j in progress(rng.permutation(len(chunks))):
        rows = [pairs[int(i)] for i in chunks[int(j)]]
        a = _hist_batch(rows, "a", torch, device)
        b = _hist_batch(rows, "b", torch, device)
        _, za = model(a, "multi")
        _, zb = model(b, "multi")
        za = torch.nn.functional.normalize(za, dim=-1)
        zb = torch.nn.functional.normalize(zb, dim=-1)
        score = za @ zb.T / cfg["temperature"]
        truth = torch.arange(len(rows), device=device)
        loss = (torch.nn.functional.cross_entropy(score, truth) +
                torch.nn.functional.cross_entropy(score.T, truth)) / 2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
        optimizer.step()
        losses.append(float(loss.item()))
        steps += 1
        if save_callback and time.monotonic() - start >= cfg["checkpoint_seconds"]:
            save_callback(steps, float(np.mean(losses)))
            start = time.monotonic()
        if limit_steps and steps >= limit_steps:
            break
    return {"loss": float(np.mean(losses)), "steps": steps}


def warmup_pair_or_supervised(name, pairs, records, pool, cfg, out, device,
                              progress=lambda x: x):
    """Matched-step contrastive versus direct-supervised warmup; durable per epoch."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    model = ow.torch_models(cfg)[0]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                   weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])
    last = out / f"{name}_warmup_last.ckpt"
    start_epoch = 0
    if last.exists():
        old = torch.load(last, map_location=device, weights_only=False)
        if old["config"] != cfg or old["name"] != name:
            raise ValueError("warmup checkpoint config mismatch")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        ow.restore_rng(torch, rng, old["rng"])
        start_epoch = old["epoch"] + 1
    fps, sorted_mass, order = _pool_arrays(pool, torch, device)
    eligible = _eligible(records)
    matched_steps = min(cfg["warmup_steps"],
                        (len(eligible) + cfg["batch_size"] - 1) // cfg["batch_size"],
                        len(pairs) // cfg["batch_size"])
    if matched_steps < 1:
        raise ValueError("no full contrastive batch for matched-step warmup")
    for epoch in range(start_epoch, cfg["warmup_epochs"]):
        def save(epoch_index, detail):
            ow.atomic_torch(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 rng=ow.rng_state(torch, rng), epoch=epoch_index,
                                 name=name, config=cfg, detail=detail), last)
        if name == "contrastive":
            result = contrastive_epoch(model, optimizer, pairs, cfg, rng, device,
                                       progress, limit_steps=matched_steps)
        else:
            result = tr.run_epoch(model, optimizer, eligible, fps, sorted_mass, order,
                                  cfg, rng, device, "multi", progress,
                                  limit_steps=matched_steps)
        save(epoch, result)
        os.sync()
        print(f"  {name} warmup {epoch + 1}/{cfg['warmup_epochs']} "
              f"loss={result['loss']:.4f} steps={result['steps']}")
    return last


def finetune_warmup(name, warmup_path, records, pool, calibration, cfg, out,
                    device, progress=lambda x: x):
    """Same supervised finetuning after matched-step warmups."""
    import torch
    out = Path(out)
    model = ow.torch_models(cfg)[0]().to(device)
    warmup = torch.load(warmup_path, map_location=device, weights_only=False)
    model.load_state_dict(warmup["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                   weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"] + 19)
    last = out / f"{name}_finetune_last.ckpt"
    best = out / f"{name}_best.ckpt"
    start_epoch = 0
    best_bce = float("inf")
    if last.exists():
        old = torch.load(last, map_location=device, weights_only=False)
        if old["config"] != cfg or old["name"] != name:
            raise ValueError("finetune checkpoint config mismatch")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        ow.restore_rng(torch, rng, old["rng"])
        start_epoch = old["epoch"] + 1
        best_bce = old["best_bce"]
    fps, sorted_mass, order = _pool_arrays(pool, torch, device)
    eligible = _eligible(records)
    for epoch in range(start_epoch, cfg["finetune_epochs"]):
        def save(epoch_index, detail):
            ow.atomic_torch(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 rng=ow.rng_state(torch, rng), epoch=epoch_index,
                                 name=name, config=cfg, best_bce=best_bce,
                                 detail=detail), last)
        result = tr.run_epoch(model, optimizer, eligible, fps, sorted_mass, order,
                              cfg, rng, device, "multi", progress)
        logits, _ = tr.forward_model(model, calibration, cfg, device, "multi",
                                     cfg["eval_batch"])
        truth = np.stack([r["fp"] for r in calibration])
        bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
            torch.from_numpy(logits), torch.from_numpy(truth)).item())
        if bce < best_bce:
            best_bce = bce
            ow.atomic_torch(dict(model=model.state_dict(), name=name, config=cfg,
                                 epoch=epoch, selection_bce=bce), best)
        save(epoch, {"calib_bce": bce, **result})
        os.sync()
        print(f"  {name} finetune {epoch + 1}/{cfg['finetune_epochs']} "
              f"loss={result['loss']:.4f} calib_BCE={bce:.4f}")
    return best
