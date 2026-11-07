"""exp_071: newly initialized SMALL Qwen3 spectral classifier on permitted MS/MS pairs.

This trains the Qwen3 transformer ARCHITECTURE from random initialization; it does
not load a published Qwen tokenizer, checkpoint, pretraining set, or third-party weights.
Input tokens are deterministic quantized m/z, intensity, neutral-loss and adduct
features. Target labels are our own RDKit MACCS bits (167 including unused bit 0).
A multi-label objective is the direct scientific test for spectrum→substructure.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import combined_train as mix
from . import fp_predictor as fp
from . import next72 as n72
from .fusion_gate import reciprocal_rank


def vocabulary(cfg):
    width = float(cfg["mass_bin_da"])
    count = int(float(cfg["max_mz"]) / width) + 1
    special = 4  # PAD, BOS, SEP, EOS
    intensity = int(cfg["intensity_bins"])
    adducts = list(cfg["supported_adducts"])
    return dict(pad=0, bos=1, sep=2, eos=3,
                mass=4, mass_count=count, loss=4 + count,
                intensity=4 + 2 * count, intensity_count=intensity,
                adduct=4 + 2 * count + intensity,
                adducts=adducts,
                unknown=4 + 2 * count + intensity + len(adducts),
                size=5 + 2 * count + intensity + len(adducts))


def encode(row, cfg, vocab=None):
    """Fixed sequence; no tokenizer data, pretrained vocab or hidden answers."""
    vocab = vocab or vocabulary(cfg)
    mzs = np.asarray(row.ms2_mzs, dtype=float).ravel()
    ints = np.asarray(row.ms2_normalized_intensities, dtype=float).ravel()
    precursor = float(row.precursor_mz)
    if (not np.isfinite(precursor) or precursor <= 0
            or len(mzs) != len(ints) or not len(mzs)):
        return None
    valid = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0) & (ints > 0)
    mzs, ints = mzs[valid], ints[valid]
    if not len(mzs):
        return None
    selection = np.argsort(-ints, kind="stable")[:int(cfg["max_peaks"])]
    selection = selection[np.argsort(mzs[selection], kind="stable")]
    mzs, ints = mzs[selection], ints[selection]
    scale = max(float(ints.max()), 1e-12)
    ints = ints / scale
    def mass_id(val, channel):
        q = int(np.floor(np.clip(float(val), 0.0, cfg["max_mz"]) / cfg["mass_bin_da"] + 0.5))
        return vocab[channel] + min(q, vocab["mass_count"] - 1)
    adduct = str(row.adduct)
    adduct_id = (vocab["adduct"] + vocab["adducts"].index(adduct)
                 if adduct in vocab["adducts"] else vocab["unknown"])
    ids = [vocab["bos"], mass_id(precursor, "mass"), adduct_id, vocab["sep"]]
    for mz, intensity in zip(mzs, ints):
        level = min(int(float(intensity) * vocab["intensity_count"]),
                    vocab["intensity_count"] - 1)
        ids.extend([mass_id(mz, "mass"), vocab["intensity"] + level,
                    mass_id(max(precursor - mz, 0.0), "loss")])
    ids.append(vocab["eos"])
    limit = int(cfg["max_tokens"])
    if len(ids) > limit:
        raise ValueError("max_tokens too small for encoded MS/MS spectrum")
    attention = [1] * len(ids) + [0] * (limit - len(ids))
    ids.extend([vocab["pad"]] * (limit - len(ids)))
    return np.asarray(ids, dtype="int64"), np.asarray(attention, dtype="int64")


def maccs(smiles):
    """RDKit MACCS fingerprint; bit 0 stays at zero in the original 167-bit space."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import MACCSkeys
    molecule = Chem.MolFromSmiles(str(smiles)) if smiles is not None else None
    if molecule is None:
        return None
    vector = MACCSkeys.GenMACCSKeys(molecule)
    data = np.zeros((167,), dtype="float32")
    DataStructs.ConvertToNumpyArray(vector, data)
    return data


def maccs_index(frame, keys, progress=lambda x, **kw: x):
    keys = set(keys)
    chosen = (frame.loc[frame.canonical_key.isin(keys),
                        ["canonical_key", "normalized_smiles"]]
              .dropna().drop_duplicates("canonical_key").sort_values("canonical_key"))
    result = {}
    for item in progress(chosen.itertuples(index=False), total=len(chosen),
                         desc="Qwen MACCS targets"):
        label = maccs(item.normalized_smiles)
        if label is not None:
            result[item.canonical_key] = label
    return result


class SpectrumSampler:
    """Cache per-source groups and valid key lists before training on GPU."""

    def __init__(self, sources, labels, cfg):
        self.groups = {}
        self.labels = labels
        self.cfg = cfg
        for name, frame in sources.items():
            groups = fp.index_groups(frame)
            keys = np.asarray(sorted(set(groups) & set(labels)), dtype=object)
            self.groups[name] = (frame, groups, keys)

    def batch(self, mixing, rng):
        names = sorted(mixing)
        weights = np.asarray([mixing[name] for name in names], dtype=float)
        weights /= weights.sum()
        chosen = rng.choice(names, p=weights, size=int(self.cfg["batch_size"]))
        examples, labels = [], []
        for name in chosen:
            frame, groups, keys = self.groups[name]
            if not len(keys):
                raise ValueError(f"no eligible Qwen examples for source {name}")
            for _ in range(int(self.cfg["sampler_retries"])):
                key = keys[int(rng.integers(len(keys)))]
                loc = groups[key]
                row = frame.iloc[int(loc[int(rng.integers(len(loc)))])]
                val = encode(row, self.cfg)
                if val is not None:
                    examples.append(val)
                    labels.append(self.labels[key])
                    break
            else:
                raise ValueError(f"no valid spectrum in source {name} after retries")
        ids = np.stack([v[0] for v in examples])
        att = np.stack([v[1] for v in examples])
        return ids, att, np.stack(labels).astype("float32")


def new_model(cfg):
    """Random initialized Qwen3 backbone + 167-label head, no from_pretrained."""
    from transformers import Qwen3Config, Qwen3ForSequenceClassification
    v = vocabulary(cfg)
    assert cfg["maccs_bits"] == 167
    model_cfg = Qwen3Config(
        vocab_size=v["size"], hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"], num_hidden_layers=cfg["layers"],
        num_attention_heads=cfg["heads"], num_key_value_heads=cfg["kv_heads"],
        head_dim=cfg["head_dim"], max_position_embeddings=cfg["max_tokens"],
        pad_token_id=v["pad"], num_labels=167,
        problem_type="multi_label_classification", use_cache=False,
        attention_dropout=cfg["attention_dropout"])
    return Qwen3ForSequenceClassification(model_cfg)


def probabilities(model, frame, rows, cfg, device):
    """One molecule: average independent spectral views, never concatenate labels."""
    import torch
    seq = [encode(frame.iloc[int(i)], cfg) for i in rows]
    seq = [v for v in seq if v is not None]
    if not seq:
        return None
    ids = torch.from_numpy(np.stack([v[0] for v in seq])).to(device)
    mask = torch.from_numpy(np.stack([v[1] for v in seq])).to(device)
    model.eval()
    with torch.no_grad():
        output = model(input_ids=ids, attention_mask=mask)
        return torch.sigmoid(output.logits).mean(0).float().cpu().numpy()


def evaluate(model, base, indices, keys, pool, rcfg, cfg, device, *,
             progress=lambda x, **kw: x):
    """MRR@25 on the exact same frozen mass windows as the spectrum-fingerprint baseline."""
    cache = {}
    rows = []
    for key in progress(list(keys), desc="Qwen report MRR", miniters=cfg["tqdm_miniters"]):
        source_rows = indices.get(key, [])
        selections = source_rows[:int(rcfg["spectra_eval"])]
        mol_rows = [base.iloc[int(i)] for i in selections]
        query_mass = fp.rp_query_mass(mol_rows, rcfg) if mol_rows else np.nan
        if not np.isfinite(query_mass):
            rows.append(dict(canonical_key=key, rr=0.0, reachable=False, window=0))
            continue
        prediction = probabilities(model, base, selections, cfg, device)
        window = pool.window(query_mass, rcfg["candidate_ppm"])
        if prediction is None or not len(window):
            rows.append(dict(canonical_key=key, rr=0.0, reachable=bool(key in pool.at),
                             window=len(window)))
            continue
        scoring = []
        for index in window:
            cand = pool.keys[int(index)]
            if cand not in cache:
                cache[cand] = maccs(pool.frame.iloc[int(index)].smiles)
            feature = cache[cand]
            if feature is not None:
                # Independent log-likelihood for each present/absent substructure bit.
                pp = np.clip(prediction, 1e-5, 1 - 1e-5)
                ll = float(feature @ np.log(pp) + (1-feature) @ np.log1p(-pp))
            else:
                ll = -np.inf
            scoring.append(ll)
        order = np.argsort(-np.asarray(scoring), kind="stable")
        found = [pool.keys[int(window[i])] for i in order[:int(cfg["n_slots"])]]
        rows.append(dict(canonical_key=key, rr=reciprocal_rank(found, key),
                         window=len(window), reachable=bool(key in pool.at)))
    return pd.DataFrame(rows)


def fit(sources, labels, base, base_groups, cal_keys, pool, rcfg,
        cfg, out, device, progress=lambda x, **kw: x):
    """Train Qwen3 backbone from scratch on real/MassSpecGym/GLACIER paired spectra."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = new_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    sampler = SpectrumSampler(sources, labels, cfg)
    first, best = 0, -np.inf
    ckpt = out / "qwen_resume.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        first, best = int(state["step"]), float(state["best"])
    tic, losses = time.perf_counter(), []
    for step in progress(range(first, int(cfg["steps"])), desc="train own Qwen3 spectrum model",
                         miniters=cfg["tqdm_miniters"]):
        ids, att, targets = sampler.batch(cfg["qwen_mix"], rng)
        input_ids = torch.from_numpy(ids).to(device)
        attention = torch.from_numpy(att).to(device)
        y = torch.from_numpy(targets).to(device)
        model.train()
        output = model(input_ids=input_ids, attention_mask=attention, labels=y)
        loss = output.loss
        if not torch.isfinite(loss):
            raise RuntimeError("Qwen nonfinite multi-label loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step + 1 == first + cfg["timing_steps"]:
            per = (time.perf_counter() - tic) / cfg["timing_steps"]
            print(f"  Qwen3 {per:.3f}s/step; projected {cfg['steps']*per/3600:.2f}h",
                  flush=True)
        if (step + 1) % int(cfg["validate_every"]) == 0 or step + 1 == cfg["steps"]:
            model.eval()
            validation = evaluate(model, base, base_groups, cal_keys, pool, rcfg,
                                  cfg, device)
            score = float(validation.rr.mean())
            if score > best:
                best = score
                torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                           out / "qwen_best.pt")
                model.config.save_pretrained(out / "qwen_config")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            rng=rng.bit_generator.state, step=step + 1, best=best,
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else None),
                       ckpt)
            n72.atomic_json(dict(step=step + 1, calibration_mrr=score,
                                 best=best, last_loss=float(np.mean(losses[-cfg["validate_every"]:]))),
                            out / "progress.json")
            print(f"  step {step+1}: Qwen3 calibration MRR {score:.4f}; best {best:.4f}",
                  flush=True)
    return dict(architecture="Qwen3ForSequenceClassification", initialized="random_only",
                parameters=sum(p.numel() for p in model.parameters()),
                steps=cfg["steps"], best_calibration=best, mix=cfg["qwen_mix"],
                vocab=vocabulary(cfg))


def resolve_070(root, selected=None):
    """Find an exp_070 finished four-arm output, pin its complete run directory."""
    root = Path(root)
    choices = [root / selected] if selected else sorted(
        (p for p in root.iterdir() if p.is_dir()), reverse=True) if root.is_dir() else []
    for run in choices:
        required = ["metrics.json", "report_base.parquet", "report_both.parquet",
                    "real_extra_clean.parquet", "synthetic_selected.parquet",
                    "split_manifest.json"]
        if all((run / name).is_file() for name in required):
            import json
            metrics = json.loads((run / "metrics.json").read_text())
            if metrics.get("status") == "FOUR_ARMS_EVALUATED":
                return run, metrics
    raise FileNotFoundError(f"No completed exp_070 combined-data evaluation in {root}; "
                            "exp_071 must wait for a reviewed exp_070 run.")


def get_candidate_ranker():
    """Lazy-load the exp_071 v3 source-safe Qwen3 candidate-ranking trainer."""
    from . import qwen_rank
    return qwen_rank
