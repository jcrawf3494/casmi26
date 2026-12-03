"""Train a fragment-pair ranker offline and challenge Apex across the mass catalogue."""
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from tqdm.auto import tqdm

from . import apex_board as board, apex_fragments as frag
from .metric import smiles_to_inchikey14


class Catalogue:
    def __init__(self, path):
        frame = pd.read_parquet(path, columns=["key", "smiles", "mass", "formula"])
        frame = frame.dropna().loc[lambda rows: np.isfinite(rows.mass) & (rows.mass > 0)]
        self.frame = frame.drop_duplicates("key").sort_values(["mass", "key"]).reset_index(drop=True)
        self.axis = self.frame.mass.to_numpy()
        self.smiles = self.frame.smiles.to_numpy()
        self.keys = self.frame.key.to_numpy()
        self.formulas = self.frame.formula.to_numpy()

    def window(self, center, ppm):
        lo = np.searchsorted(self.axis, center * (1 - ppm * 1e-6))
        hi = np.searchsorted(self.axis, center * (1 + ppm * 1e-6), side="right")
        return np.arange(lo, hi)


@lru_cache(maxsize=5000)
def chemistry(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcExactMolWt(mol), rdMolDescriptors.CalcMolFormula(mol)


def neutral(spec, cfg):
    return spec.precursor - frag.PRECURSOR_OFFSETS[spec.adduct] - cfg["offsets_da"].get(spec.adduct, 0.0)


@lru_cache(maxsize=2500)
def channels(smiles, adduct, cut_pairs, allow_h):
    single, double = [], []
    for mass, _, cuts in frag.fragments(smiles, cut_pairs):
        (single if cuts == 1 else double).append(mass)
    options = {"h_shifts": 0}
    direct = frag.ion_masses(single, adduct, options)
    double = frag.ion_masses(double, adduct, options)
    hydrogen = np.concatenate((direct - frag.HYDROGEN, direct + frag.HYDROGEN))
    return direct, double, np.sort(hydrogen) if allow_h else np.empty(0)


def features(smiles, spec, cfg):
    """Describe observed hits and their excess over candidate-specific accidental matches."""
    predicted = channels(smiles, spec.adduct, cfg["max_cut_pairs"], cfg["allow_h"])
    direct, double, hydrogen = [frag.near(spec.mz, channel, cfg) for channel in predicted]
    double &= ~direct
    hydrogen &= ~(direct | double)
    any_hit = direct | double | hydrogen
    weights = np.sqrt(spec.weight)
    weights /= weights.sum()
    controls = [np.logical_or.reduce([frag.near(spec.mz + offset, channel, cfg) for channel in predicted])
                for offset in cfg["background_offsets_da"]]
    chance = np.mean([weights @ match for match in controls])
    large = spec.mz >= cfg["large_fragment_fraction"] * spec.precursor
    same = np.concatenate(predicted)
    expected = np.unique(same[(same > 0) & (same < spec.precursor - cfg["precursor_gap"])])
    prediction_precision = frag.near(expected, spec.mz, cfg).mean() if len(expected) else 0.0
    mass_error = abs(chemistry(smiles)[0] - neutral(spec, cfg)) / neutral(spec, cfg) * 1e6
    return np.array([weights @ direct, weights @ double, weights @ hydrogen, weights @ any_hit - chance,
                     weights @ (any_hit & large), float(any_hit.mean()),
                     float(spec.weight @ any_hit), float(prediction_precision),
                     float(weights @ any_hit) * bool(spec.energy and np.mean(spec.energy) >= cfg["high_energy_ev"]),
                     min(mass_error, cfg["window_ppm"] * 2) / cfg["window_ppm"]])


def reference_examples(path, cfg, deadline):
    """Sample labeled spectra across adducts and the recorded collision-energy ranges."""
    import pyarrow.parquet as pq

    columns = ["normalized_smiles", "inchikey14", "ingest_lib", *board.SPECTRUM_COLUMNS]
    rng = np.random.default_rng(cfg["seed"])
    batches = pq.ParquetFile(path).iter_batches(batch_size=cfg["train_batch"], columns=columns)
    examples = {}
    for batch in tqdm(batches, desc="Sampling competition training spectra", miniters=5):
        board.check_deadline(deadline)
        fields = {name: batch.column(name) for name in columns}
        source = np.asarray(fields["ingest_lib"].to_pylist(), dtype=object)
        selected = (source == "enveda-np-examples") | (
            (source == "enveda-180") & (rng.random(len(source)) < cfg["standard_sampling_rate"]))
        for index in np.flatnonzero(selected):
            i = int(index)
            key = fields["inchikey14"][i].as_py()
            adduct = fields["adduct"][i].as_py()
            smiles = fields["normalized_smiles"][i].as_py()
            if not key or not smiles:
                continue
            row = SimpleNamespace(**{name: fields[name][i].as_py() for name in board.SPECTRUM_COLUMNS})
            spec = frag.spectrum(row, cfg)
            if spec is None:
                continue
            energy_group = int(np.mean(spec.energy) >= cfg["high_energy_ev"]) if spec.energy else -1
            if (key, adduct, energy_group) not in examples and Chem.MolFromSmiles(smiles) is not None:
                examples[key, adduct, energy_group] = smiles, spec
    results = sorted(examples.items())
    sample = rng.permutation(len(results))[:cfg["max_reference_examples"]]
    return [results[index] for index in sample]


def fast_support(smiles, spec, cfg):
    predicted = channels(smiles, spec.adduct, 0, False)[0]
    return float(spec.weight @ frag.near(spec.mz, predicted, cfg))


def logistic_weights(pairs, penalty, iterations):
    """Fit regularized logistic regression on true-minus-decoy feature differences."""
    scale = np.sqrt(np.mean(pairs ** 2, axis=0))
    scale[scale < 1e-8] = 1.0
    X = pairs / scale
    n, width = X.shape
    ridge = penalty * np.eye(width)
    weights = np.zeros(width)

    def loss(w):
        return np.logaddexp(0, -(X @ w)).mean() + 0.5 * penalty * (w @ w)

    for _ in range(iterations):
        wrong = np.exp(-np.logaddexp(0, X @ weights))
        gradient = -X.T @ wrong / n + penalty * weights
        hessian = (X.T * (wrong * (1 - wrong))) @ X / n + ridge
        step = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(step)) < 1e-6:
            break
        current = loss(weights)
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = weights - fraction * step
            if loss(candidate) < current:
                weights = candidate
                break
        else:
            break
    return weights / scale


def fit_ranker(examples, catalogue, cfg, deadline):
    """Fit paired differences against same-formula and close-mass distractors."""
    rng = np.random.default_rng(cfg["seed"])
    pairs = []
    for _, (true, spec) in tqdm(examples, desc="Building labeled isomer comparisons", miniters=5):
        board.check_deadline(deadline)
        mass, formula = chemistry(true)
        key = smiles_to_inchikey14(true)
        matches = catalogue.window(mass, cfg["window_ppm"])
        matches = matches[catalogue.keys[matches] != key]
        same = matches[catalogue.formulas[matches] == formula]
        others = matches[catalogue.formulas[matches] != formula]
        hard = sorted(rng.permutation(same)[:cfg["same_formula_screen"]],
                      key=lambda index: (-fast_support(catalogue.smiles[index], spec, cfg), index))
        decoys = [*hard[:cfg["same_formula_decoys"]],
                  *rng.permutation(others)[:cfg["other_formula_decoys"]]]
        if not decoys:
            continue
        true_features = features(true, spec, cfg)
        pairs.extend(true_features - features(catalogue.smiles[index], spec, cfg) for index in decoys)
    if len(pairs) < cfg["minimum_training_pairs"]:
        raise ValueError(f"Only {len(pairs)} labeled comparisons could train the catalogue ranker")
    positive = np.stack(pairs)
    return logistic_weights(positive, cfg["training_penalty"], cfg["training_iterations"]), len(pairs)


def acquisition_views(spectra):
    views = defaultdict(list)
    for spec in spectra:
        views[spec.adduct, spec.energy].append(spec)
    return list(views.values())


def shortlist(ranking, views, catalogue, cfg, *, excluded=(), tie_counts=None, deadline=None):
    """Sweep the calibrated mass window with single cuts, then retain the strongest contenders."""
    spec = [spectra[0] for spectra in views]
    center = np.median([neutral(item, cfg) for item in spec])
    match = catalogue.window(center, cfg["window_ppm"])
    previous_keys = {smiles_to_inchikey14(smiles) for smiles in ranking} | set(excluded)
    distances = abs(catalogue.axis[match] - center)
    if tie_counts is not None:
        match = match[~np.isin(catalogue.keys[match], list(previous_keys))]
        distances = np.round(abs(catalogue.axis[match] - center), cfg["mass_tie_decimals"])
    order = np.argsort(distances, kind="stable")
    limit = cfg["max_mass_candidates"]
    if tie_counts is not None and len(order) > limit:
        boundary = distances[order[limit - 1]]
        tied_limit = int(np.searchsorted(distances[order], boundary, side="right"))
        tie_counts["windows_over_mass_cap"] += 1
        tie_counts["windows_with_cut_mass_tie"] += int(tied_limit > limit)
        tie_counts["candidates_recovered_from_mass_ties"] += tied_limit - limit
        limit = tied_limit
    match = match[order[:limit]]
    others = []
    for index in match:
        if deadline is not None:
            board.check_deadline(deadline)
        if catalogue.keys[index] in previous_keys:
            continue
        smiles = catalogue.smiles[index]
        raw = [fast_support(smiles, view, cfg) for view in spec]
        others.append((float(np.mean(raw)), smiles))
    others.sort(key=lambda row: (-row[0], row[1]))
    return [*ranking, *(s for _, s in others[:cfg["forward_shortlist"]])], len(match)
