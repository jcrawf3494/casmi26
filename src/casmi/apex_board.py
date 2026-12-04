"""Independent, offline overlays for the supplied Apex notebook."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rdkit.Chem import rdMolDescriptors
from tqdm.auto import tqdm

from . import apex_fragments as frag, mined_edits
from .metric import MAX_GUESSES, smiles_to_inchikey14
from .submission import validate


SPECTRUM_COLUMNS = ["adduct", "precursor_mz", "ms2_mzs",
                    "ms2_normalized_intensities", "collision_energy_ev"]
EDIT_ADDUCTS = ("[M+H]+", "[M-H]-")
EDIT_LIBRARY = "exp128_edit_library.parquet"


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Apex overlay reached its time budget before it finished")


def read_candidates(path, expected):
    table = pd.read_csv(path, dtype={"molecule_id": str, "smiles": str}, keep_default_na=False)
    if (list(table.columns) != ["molecule_id", "smiles"] or not table.molecule_id.is_unique
            or set(table.molecule_id) != expected):
        raise ValueError("Apex must supply one row with molecule_id and smiles for every test molecule")
    ranks = {}
    for mid, value in table.itertuples(index=False, name=None):
        values = value.split(";")
        keys = [smiles_to_inchikey14(candidate) for candidate in values]
        if len(keys) != MAX_GUESSES or None in keys or len(set(keys)) != MAX_GUESSES:
            raise ValueError(f"Apex control has an invalid top 25 for {mid}. Check that the full pipeline ran.")
        ranks[mid] = values
    return ranks


def test_spectra(path, cfg):
    test = pd.read_parquet(path, columns=["molecule_id", *SPECTRUM_COLUMNS])
    test.molecule_id = test.molecule_id.astype(str)
    return {mid: [spec for row in group.itertuples(index=False)
                  if (spec := frag.spectrum(row, cfg)) is not None]
            for mid, group in test.groupby("molecule_id", sort=True)}


def fragment_offers(ranks, spectra, cfg, deadline):
    offers = {}
    for mid, candidates in tqdm(ranks.items(), desc="Testing the top five", miniters=5):
        check_deadline(deadline)
        evidence = [(margin, rank, challenger)
                    for rank, challenger in enumerate(candidates[1:cfg["top_k"]], start=2)
                    if (margin := frag.duel(candidates[0], challenger, spectra[mid], cfg)) is not None]
        if evidence:
            margin, rank, challenger = min(evidence, key=lambda item: (-item[0], item[1]))
            offers[mid] = (challenger, margin, {"old_rank": rank})
    return offers


def read_edits(path, cfg):
    table = pd.read_parquet(path, columns=["env", "sub_a", "sub_b", "delta", "support"]).dropna()
    table = table[np.isfinite(table.delta) & np.isfinite(table.support)
                  & (table.support > 0) & (table.delta.abs() >= cfg["minimum_edit_da"])]
    if table.empty:
        raise ValueError(f"No usable edits in {path}")
    delta_support = table.groupby(table.delta.round(cfg["delta_decimals"])).support.sum()
    deltas = delta_support.sort_values(ascending=False, kind="stable").head(cfg["delta_limit"]).index.to_numpy()
    return mined_edits.Library(table, two_step_top=0), deltas


def parent_requests(spectra, deltas):
    """Build a sorted precursor range index for each supported charge carrier."""
    deltas = np.asarray(deltas, dtype=float)
    requests = defaultdict(list)
    for mid, measured in spectra.items():
        for spec in measured:
            if spec.adduct not in EDIT_ADDUCTS:
                continue
            expected = spec.precursor - deltas
            requests[spec.adduct].extend((float(mass), mid, spec, delta == 0)
                                         for mass, delta in zip(expected, deltas) if mass > 0)
    indices = {}
    for adduct, entries in requests.items():
        entries.sort(key=lambda entry: entry[0])
        indices[adduct] = np.array([entry[0] for entry in entries]), entries
    return indices


def measured_match(query, reference, delta, cfg):
    stable = frag.near(query.mz, reference.mz, cfg)
    shifted = frag.near(query.mz, reference.mz + delta, cfg)
    if ((stable & ~shifted).sum() < cfg["min_stable_peaks"]
            or (shifted & ~stable).sum() < cfg["min_shifted_peaks"]):
        return 0.0
    backward = (frag.near(reference.mz, query.mz, cfg)
                | frag.near(reference.mz + delta, query.mz, cfg))
    return float((query.weight[stable | shifted].sum() + reference.weight[backward].sum()) / 2)


def exact_match(query, reference, cfg):
    forward = frag.near(query.mz, reference.mz, cfg)
    backward = frag.near(reference.mz, query.mz, cfg)
    if min(forward.sum(), backward.sum()) < cfg["min_anchor_peaks"]:
        return 0.0
    return min(float(query.weight[forward].sum()), float(reference.weight[backward].sum()))


def scan_references(path, requests, cfg, deadline, *, leader_keys=None, exact_hits=None):
    """Collect measurable parent routes and check exact references against the actual leader."""
    import pyarrow.parquet as pq

    columns = [*SPECTRUM_COLUMNS, "normalized_smiles"]
    parents = defaultdict(dict)
    anchors = set()
    train = pq.ParquetFile(path)
    batches = train.iter_batches(batch_size=cfg["train_batch"], columns=columns)
    for batch in tqdm(batches, desc="Searching measured training parents", miniters=5):
        check_deadline(deadline)
        fields = {name: batch.column(name) for name in columns}
        masses = fields["precursor_mz"].to_numpy(zero_copy_only=False)
        adducts = np.asarray(fields["adduct"].to_pylist(), dtype=object)
        for adduct, (centers, entries) in requests.items():
            indices = np.flatnonzero((adducts == adduct) & np.isfinite(masses))
            mz = masses[indices]
            pad = cfg["parent_da"] + cfg["parent_ppm"] * mz * 1e-6
            left = np.searchsorted(centers, mz - pad, side="left")
            right = np.searchsorted(centers, mz + pad, side="right")
            matched = left < right
            for index, lo, hi in zip(indices[matched], left[matched], right[matched]):
                row = SimpleNamespace(**{name: field[int(index)].as_py() for name, field in fields.items()})
                reference = frag.spectrum(row, cfg)
                if reference is None or not row.normalized_smiles:
                    continue
                for _, mid, query, exact in entries[lo:hi]:
                    if query.energy and reference.energy:
                        energy_diff = min(abs(q - r) for q in query.energy for r in reference.energy)
                        if energy_diff > cfg["energy_tolerance"]:
                            continue
                    if exact:
                        if exact_hits is None and (not leader_keys or mid in anchors):
                            continue
                        match = exact_match(query, reference, cfg)
                        minimum = cfg["reference_view_min"] if exact_hits is not None else cfg["anchor_match"]
                        if match < minimum:
                            continue
                        key = smiles_to_inchikey14(row.normalized_smiles)
                        if key is None:
                            continue
                        if leader_keys and key == leader_keys[mid] and match >= cfg["anchor_match"]:
                            anchors.add(mid)
                        if exact_hits is not None:
                            views = exact_hits.setdefault(mid, {}).setdefault(key, {})
                            view = query.adduct, query.energy
                            if view not in views or match > views[view][0]:
                                views[view] = match, row.normalized_smiles, query
                        continue
                    score = measured_match(query, reference, query.precursor - reference.precursor, cfg)
                    if score < cfg["parent_min_match"]:
                        continue
                    shortlist = parents[mid]
                    parent = row.normalized_smiles
                    if parent not in shortlist or score > shortlist[parent][0]:
                        shortlist[parent] = (score, query, reference)
                    if len(shortlist) > cfg["parent_limit"]:
                        worst = min(shortlist, key=lambda key: (shortlist[key][0], key))
                        del shortlist[worst]
    return parents, anchors


def route_localization(parent, product, parent_mass, query, reference, cfg):
    mol = mined_edits.prepare(product)
    delta = rdMolDescriptors.CalcExactMolWt(mol) - parent_mass
    shifted, stable = frag.fragment_pairs(parent, product, delta, cfg)
    if not shifted or not stable:
        return 0.0
    return frag.localization(query, reference, shifted, stable, cfg)


def localized_product(incumbent, parents, library, cfg, deadline):
    """Compare all evaluated sites and the current rank 2 before offering one product."""
    proposals = defaultdict(list)
    for parent, (match, query, reference) in sorted(parents.items(), key=lambda row: (-row[1][0], row[0])):
        check_deadline(deadline)
        target = query.precursor - frag.PRECURSOR_OFFSETS[query.adduct] - cfg["offsets_da"][query.adduct]
        products = mined_edits.products(parent, target, library, cfg, two_step=False)
        parent_mol = mined_edits.prepare(parent)
        if parent_mol is None:
            continue
        parent_mass = rdMolDescriptors.CalcExactMolWt(parent_mol)
        for product, (weight, _) in sorted(products.items(), key=lambda row: (-row[1][0], row[0])):
            key = smiles_to_inchikey14(product)
            if key is not None:
                proposals[key].append((match, weight, parent, product, parent_mass, query, reference))
    best_route = {key: max((match, weight) for match, weight, *_ in routes)
                  for key, routes in proposals.items()}
    keys = sorted(proposals, key=lambda key: (-best_route[key][0], -best_route[key][1], key))
    scores = []
    for key in keys[:cfg["localization_limit"]]:
        routes = sorted(proposals[key], key=lambda row: (-row[0], -row[1], row[2], row[3]))
        for match, _, parent, product, parent_mass, query, reference in routes[:cfg["route_limit"]]:
            check_deadline(deadline)
            localized = route_localization(parent, product, parent_mass, query, reference, cfg)
            if localized < cfg["min_localization"]:
                continue
            # Avoid replacing a rank-2 candidate with better support in the query itself.
            gain = float(query.weight @ (frag.support(product, query, cfg)
                                         - frag.support(incumbent, query, cfg)))
            if gain >= cfg["min_rank2_fragment_gain"]:
                scores.append((localized * match, key, product, parent))
    if not scores:
        return None
    scores.sort(key=lambda row: (-row[0], row[1], row[2], row[3]))
    best, key, product, parent = scores[0]
    runner_up = next((value for value, other, *_ in scores if other != key), 0.0)
    if best - runner_up < cfg["min_site_margin"]:
        return None
    return product, best, {"parent": parent, "site_margin": best - runner_up}


def edited_offers(ranks, spectra, train, library_path, cfg, deadline):
    library, deltas = read_edits(library_path, cfg)
    requests = parent_requests(spectra, deltas)
    print(f"Using {len(deltas)} edit masses and {sum(len(v[0]) for v in requests.values())} parent windows")
    parents, _ = scan_references(train, requests, cfg, deadline) if requests else ({}, set())
    offers = {}
    for mid, options in tqdm(sorted(parents.items()), desc="Localizing candidate edits", miniters=5):
        offer = localized_product(ranks[mid][1], options, library, cfg, deadline)
        if offer and smiles_to_inchikey14(offer[0]) not in {smiles_to_inchikey14(s) for s in ranks[mid]}:
            offers[mid] = offer
    return offers


def update_ranks(ranks, offers, arm, limit):
    changed = {mid: list(values) for mid, values in ranks.items()}
    decisions = []
    for mid, (candidate, score, detail) in sorted(offers.items(), key=lambda row: (-row[1][1], row[0]))[:limit]:
        values = changed[mid]
        if arm == "fragment_duel":
            values.remove(candidate)
            values.insert(0, candidate)
        elif arm in {"joint_families", "targeted_rank_one", "family_catalogue"}:
            key = smiles_to_inchikey14(candidate)
            values[:] = [candidate, *(s for s in values if smiles_to_inchikey14(s) != key)][:MAX_GUESSES]
        else:
            values.insert(1, candidate)
            values.pop()
        decisions.append({"molecule_id": mid, "candidate": candidate, "score": score, **detail})
    return changed, decisions


def run(cfg, work, competition, *, deadline, library=None, catalogue=None, measured_locks=None):
    """Validate and atomically replace the plan only after the selected overlay completes."""
    started = time.monotonic()
    output = work / "submission.csv"
    tag = cfg["exp_id"].replace("_", "")
    spectra = test_spectra(competition / "test.parquet", cfg)
    ranks = read_candidates(output, set(spectra))
    arm = cfg["arm"]
    diagnostics = {}
    if arm == "fragment_duel":
        offers = fragment_offers(ranks, spectra, cfg, deadline)
    elif arm == "reverse_edits":
        offers = edited_offers(ranks, spectra, competition / "train.parquet", library, cfg, deadline)
    elif arm == "joint_families":
        from . import apex_families

        offers, diagnostics = apex_families.family_offers(ranks, spectra, competition / "train.parquet",
                                                         library, cfg, deadline)
    elif arm in {"targeted_rank_one", "family_catalogue"}:
        from . import apex_targeted

        family_decisions = []
        if arm == "family_catalogue":
            from . import apex_families

            family_cfg = cfg["family_config"]
            family_spectra = test_spectra(competition / "test.parquet", family_cfg)
            family_offers, family_report = apex_families.family_offers(
                ranks, family_spectra, competition / "train.parquet", library, family_cfg, deadline)
            ranks, family_decisions = update_ranks(
                ranks, family_offers, "joint_families", family_cfg["max_changes"])
            del family_spectra
        lock_options = {"locks": measured_locks} if measured_locks is not None else {}
        offers, diagnostics = apex_targeted.targeted_offers(
            ranks, spectra, competition / "train.parquet", catalogue, library, cfg, deadline, **lock_options)
        if arm == "family_catalogue":
            diagnostics["family_stage"] = {**family_report, "changed": len(family_decisions)}
            (work / f"{tag}_family_decisions.json").write_text(
                json.dumps(family_decisions, indent=2), encoding="utf-8")
    else:
        raise ValueError(f"Unknown Apex experiment arm {arm!r}")
    updated, decisions = update_ranks(ranks, offers, arm, cfg["max_changes"])
    if measured_locks is not None:
        measured_locks.update(d["molecule_id"] for d in decisions if d.get("source") == "measured_reference")
    report = {"experiment": cfg["exp_id"], "arm": arm, "molecules": len(ranks),
              "eligible": len(offers), "changed": len(decisions),
              "leaders_changed": len(decisions) if arm != "reverse_edits" else 0,
              "novel_leaders": sum("old_rank" in decision and decision["old_rank"] is None
                                   for decision in decisions) if arm != "reverse_edits" else 0,
              "elapsed_seconds": round(time.monotonic() - started, 1), **diagnostics}
    if arm in {"targeted_rank_one", "family_catalogue"}:
        report["rank2_to_rank1"] = sum(decision["old_rank"] == 2 for decision in decisions)
        report["deeper_to_rank1"] = sum((decision["old_rank"] or 0) > 2 for decision in decisions)
        report["promotions_by_source"] = dict(Counter(decision["source"] for decision in decisions))
    (work / f"{tag}_decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    (work / f"{tag}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)
    staged = work / f"{tag}_submission.tmp"
    pd.DataFrame([(mid, ";".join(smis)) for mid, smis in updated.items()],
                 columns=["molecule_id", "smiles"]).to_csv(staged, index=False)
    validate(staged, set(spectra))
    staged.replace(output)
    return report
