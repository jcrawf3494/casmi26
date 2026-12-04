"""An own-weights spectrum-to-SMILES model conditioned on measured neutral mass."""
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from . import apex_fragments as fragments
from .metric import smiles_to_inchikey14


TOKENS = ("<pad>", "<bos>", "<eos>") + tuple("#%()+-./0123456789=@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]\\abcdefghijklmnopqrstuvwxyz")
TOKEN_ID = {token: i for i, token in enumerate(TOKENS)}
PAD, BOS, EOS = range(3)
ADDUCTS = tuple(fragments.PRECURSOR_OFFSETS)
WEIGHTS_FILE = "exp168_mass_lm.pt"
RECEIPT_FILE = "exp168_training.json"


def observation(spec, cfg):
    peak_count = min(cfg["peaks"], len(spec.mz))
    index = np.argsort(-spec.weight, kind="stable")[:peak_count]
    mz = spec.mz[index]
    intensity = spec.weight[index] / spec.weight[index].max()
    peaks = np.zeros((cfg["peaks"], 5), dtype=np.float32)
    peaks[:peak_count] = np.column_stack((
        mz / 1000, (spec.precursor - mz) / 1000, np.sqrt(intensity),
        np.sin(2 * np.pi * mz), np.cos(2 * np.pi * mz),
    ))
    mass = spec.precursor - fragments.PRECURSOR_OFFSETS[spec.adduct]
    meta = np.zeros(2 + len(ADDUCTS), dtype=np.float32)
    meta[:2] = mass / 1000, np.mean(spec.energy) / 100 if spec.energy else 0
    meta[2 + ADDUCTS.index(spec.adduct)] = 1
    return peaks, meta


class MassLM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.peaks = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.attention = nn.Linear(width, 1)
        self.context = nn.Sequential(nn.Linear(width + 2 + len(ADDUCTS), width), nn.LayerNorm(width), nn.Tanh())
        self.tokens = nn.Embedding(len(TOKENS), width, padding_idx=PAD)
        self.decoder = nn.GRU(2 * width, width, num_layers=2, dropout=0.1, batch_first=True)
        self.out = nn.Linear(width, len(TOKENS))

    def encode(self, peaks, meta):
        encoded = self.peaks(peaks)
        weights = self.attention(encoded).masked_fill(peaks[..., 2:3] == 0, -1e4).softmax(1)
        return self.context(torch.cat(((encoded * weights).sum(1), meta), dim=1))

    def decode(self, tokens, context, state=None):
        repeated = context[:, None].expand(-1, tokens.shape[1], -1)
        values, state = self.decoder(torch.cat((self.tokens(tokens), repeated), dim=2), state)
        return self.out(values), state

    def forward(self, peaks, meta, tokens):
        return self.decode(tokens, self.encode(peaks, meta))[0]


def training_arrays(path, cfg):
    import pyarrow.parquet as pq

    columns = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "collision_energy_ev",
               "ms2_mzs", "ms2_normalized_intensities"]
    rng = np.random.default_rng(cfg["seed"])
    train, validation, structures, seen = [], [], {}, set()
    spec_cfg = {"precursor_gap": cfg["precursor_gap"], "max_peaks": cfg["peaks"]}
    batches = pq.ParquetFile(path).iter_batches(batch_size=cfg["read_batch"], columns=columns)
    for batch in tqdm(batches, desc="Preparing labelled spectra", miniters=5):
        frame = batch.to_pandas()
        for i in rng.permutation(len(frame)):
            row = frame.iloc[i]
            if row.adduct not in ADDUCTS or not isinstance(row.normalized_smiles, str):
                continue
            raw = row.normalized_smiles
            if raw not in structures:
                molecule = Chem.MolFromSmiles(raw) if "." not in raw and len(raw) <= cfg["max_tokens"] else None
                if molecule is None:
                    structures[raw] = None
                else:
                    Chem.RemoveStereochemistry(molecule)
                    smiles = Chem.MolToSmiles(molecule)
                    key = smiles_to_inchikey14(smiles)
                    structures[raw] = (key, smiles) if key else None
            if structures[raw] is None:
                continue
            key, smiles = structures[raw]
            # Freeze the partition by molecular connectivity, including tautomers.
            holdout = int(key[:5], 36) % cfg["holdout_modulus"] == 0
            rows, limit = (validation, cfg["validation_molecules"]) if holdout else (train, cfg["train_molecules"])
            if len(rows) >= limit or key in seen:
                continue
            if len(smiles) + 2 > cfg["max_tokens"] or any(c not in TOKEN_ID for c in smiles):
                continue
            spec = fragments.spectrum(row, spec_cfg)
            if spec is None:
                continue
            peaks, meta = observation(spec, cfg)
            token_ids = np.zeros(cfg["max_tokens"], dtype=np.uint8)
            sequence = [BOS, *(TOKEN_ID[c] for c in smiles), EOS]
            token_ids[:len(sequence)] = sequence
            rows.append((peaks, meta, token_ids))
            seen.add(key)
        if len(train) >= cfg["train_molecules"] and len(validation) >= cfg["validation_molecules"]:
            break
    if len(train) < cfg["batch"] or len(validation) < 2:
        raise ValueError(f"Only {len(train)} training and {len(validation)} validation molecules")
    return tuple(tuple(torch.from_numpy(np.stack(values)) for values in zip(*rows))
                 for rows in (train, validation))


def epoch(model, arrays, batch_size, device, optimizer=None, *, seed):
    is_train = optimizer is not None
    model.train(is_train)
    n = len(arrays[0])
    batches = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).split(batch_size)
    total_loss, total_tokens = torch.zeros(2, device=device)
    with torch.set_grad_enabled(is_train):
        for indices in tqdm(batches, desc="Training" if is_train else "Validation", miniters=5):
            peaks, meta, seq = (values[indices].to(device) for values in arrays)
            seq = seq.long()
            last = int((seq != PAD).sum(1).max().item())
            prediction = model(peaks, meta, seq[:, :last - 1])
            expected = seq[:, 1:last]
            tokens = (expected != PAD).sum()
            loss = F.cross_entropy(prediction.flatten(0, 1), expected.flatten(), ignore_index=PAD, reduction="sum")
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                (loss / tokens).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.detach()
            total_tokens += tokens
    return float(total_loss / total_tokens)


def train(cfg, train_path, package):
    """Fit from random initialization and export one versioned checkpoint."""
    package = Path(package)
    package.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a GPU runtime for this training notebook")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda")
    training, validation = training_arrays(train_path, cfg)
    model = MassLM(cfg["width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    history, best = [], math.inf
    final = package / WEIGHTS_FILE
    for i in range(cfg["epochs"]):
        training_loss = epoch(model, training, cfg["batch"], device, optimizer, seed=cfg["seed"] + i)
        validation_loss = epoch(model, validation, cfg["batch"], device, seed=cfg["seed"])
        if not math.isfinite(validation_loss):
            raise RuntimeError("Validation loss is non-finite")
        history.append({"epoch": i + 1, "train_loss": training_loss, "validation_loss": validation_loss})
        print(history[-1], flush=True)
        if validation_loss < best:
            best = validation_loss
            staged = final.with_suffix(".tmp")
            torch.save({"config": cfg, "state": model.state_dict(), "tokens": list(TOKENS)}, staged)
            staged.replace(final)
    report = {"train_molecules": len(training[0]), "validation_molecules": len(validation[0]),
              "best_validation_loss": best, "history": history, "train_path": str(train_path)}
    (package / RECEIPT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load(package, device):
    state = torch.load(Path(package) / WEIGHTS_FILE, weights_only=True, map_location="cpu")
    if state["tokens"] != list(TOKENS):
        raise ValueError("Checkpoint SMILES vocabulary differs from runtime")
    model = MassLM(state["config"]["width"])
    model.load_state_dict(state["state"], strict=True)
    return model.to(device).eval(), state["config"]


@torch.inference_mode()
def sample(model, model_cfg, spectra, count, device, temperature, top_k):
    views = np.arange(count) % len(spectra)
    peaks, meta = zip(*(observation(spec, model_cfg) for spec in spectra))
    context = model.encode(torch.as_tensor(np.stack(peaks)[views], device=device),
                           torch.as_tensor(np.stack(meta)[views], device=device))
    token = torch.full((count, 1), BOS, device=device)
    finished = torch.zeros(count, dtype=torch.bool, device=device)
    state, tokens = None, []
    for _ in range(model_cfg["max_tokens"] - 1):
        logits, state = model.decode(token, context, state)
        logits = logits[:, -1].float() / temperature
        logits[:, [PAD, BOS]] = -torch.inf
        values, choices = logits.topk(top_k)
        sampled = choices.gather(1, torch.multinomial(values.softmax(1), 1))
        token = torch.where(finished[:, None], EOS, sampled)
        tokens.append(token[:, 0])
        finished |= token[:, 0].eq(EOS)
        if finished.all():
            break
    result = []
    for row in torch.stack(tokens, dim=1).cpu().tolist():
        if EOS in row and row[0] != EOS:
            result.append("".join(TOKENS[i] for i in row[:row.index(EOS)]))
    return result
