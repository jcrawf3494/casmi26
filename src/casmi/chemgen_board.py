"""Route unresolved Apex molecules to candidate generators and verify their proposals."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import apex_board as board, apex_catalogue as catalogue, apex_families as families
from . import apex_fragments as fragments, chemgen_assets as assets, formula_model, frigid_bridge
from .metric import smiles_to_inchikey14
from .submission import validate


def attached_packages(cfg, attached):
    from .mass_conditioned_lm import RECEIPT_FILE, WEIGHTS_FILE

    models = cfg["generators"]
    info, packages = {}, {}
    if "mass_lm" in models:
        package = assets.find_one(attached(assets.OWN_SLUG), WEIGHTS_FILE).parent
        packages["mass_lm"] = package
        info["mass_lm"] = json.loads((package / RECEIPT_FILE).read_text(encoding="utf-8"))
    if any(model != "mass_lm" for model in models):
        bundle = assets.find_one(attached(assets.PRETRAINED_SLUG), assets.BUNDLE_NAME)
        packages["published"] = bundle
        info["published"] = assets.review_bundle(bundle, models)
    return packages, info


def neutral_center(spectra, cfg):
    views = catalogue.acquisition_views(spectra)
    return float(np.median([np.median([catalogue.neutral(s, cfg) for s in group]) for group in views]))


def hypothesize(spectra, center, cfg):
    settings = cfg["formulas"]
    candidates, _ = formula_model.enumerate_formulas(
        center, settings["formula_ppm"], settings["element_bounds"],
        settings["max_nodes"], settings["formula_infer_candidates"],
    )
    if not candidates:
        return []
    observed = pd.DataFrame([{"ms2_mzs": s.mz, "ms2_normalized_intensities": s.weight,
                              "precursor_mz": s.precursor, "adduct": s.adduct} for s in spectra])
    matrix = formula_model.candidate_features(observed, candidates, center, settings)
    # Prioritize excess explained fragment/loss intensity, with a small measured mass penalty.
    mass_column = len(formula_model.ELEMENTS)
    explanation_start = mass_column + 5
    explained_top = formula_model.EXPLANATION_FEATURES.index("explained_top_frac")
    intensity_lift = formula_model.EXPLANATION_FEATURES.index("explained_intensity_lift")
    score = (matrix[:, explanation_start + explained_top] + matrix[:, explanation_start + intensity_lift]
             - settings["mass_weight"] * matrix[:, mass_column])
    return [row["formula"] for row in formula_model.pick_candidates(candidates, score, settings["formula_top_k"])]


def representative_views(spectra, cfg):
    views = catalogue.acquisition_views(spectra)
    return [max(group, key=lambda spec: len(spec.mz)) for group in views][:cfg["views_per_molecule"]]


def routed_queries(ranks, spectra, locks, cfg, deadline):
    """Select molecules whose strongest current candidate has weak fragment coverage."""
    scored = []
    for mid, ranking in tqdm(ranks.items(), desc="Routing weak Apex lists", miniters=5):
        board.check_deadline(deadline)
        observed = spectra[mid]
        if mid in locks or len(catalogue.acquisition_views(observed)) < cfg["min_query_views"]:
            continue
        supports = [families.individual_support(s, observed, cfg) for s in ranking[:cfg["routing_depth"]]]
        if max(supports) <= cfg["max_current_support"]:
            scored.append((max(supports), mid))
    return [mid for _, mid in sorted(scored)[:cfg["max_queries"]]]


def external_jobs(ids, spectra, cfg, deadline):
    result = []
    for mid in tqdm(ids, desc="Building precursor formula hypotheses", miniters=5):
        board.check_deadline(deadline)
        views = [s for s in representative_views(spectra[mid], cfg) if s.adduct in frigid_bridge.ION]
        if not views:
            continue
        center = neutral_center(spectra[mid], cfg)
        if center <= 0:
            continue
        views = [s for s in views if abs(catalogue.neutral(s, cfg) - center) / center * 1e6 <= cfg["candidate_ppm"]]
        if not views:
            continue
        measurements = [{"mz": s.mz.tolist(), "inten": (s.weight / s.weight.max()).tolist(),
                         "ion": frigid_bridge.ION[s.adduct], "instrument": "Q-ToF (LCMS)"} for s in views]
        for formula in hypothesize(views, center, cfg):
            result.append({"molecule_id": mid, "formula": formula, "spectra": measurements})
    return result


def external_proposals(models, ids, spectra, bundle, work, cfg, deadline):
    tag = cfg["exp_id"].replace("_", "")
    stage = work / f"{tag}_external"
    stage.mkdir(exist_ok=True)
    proposals, report = {}, {}
    jobs = external_jobs(ids, spectra, cfg, deadline)
    if not jobs:
        return {m: [] for m in models}, {m: {"jobs": 0, "completed": 0, "status": "no_supported_queries"} for m in models}
    job_path = stage / f"{tag}_jobs.jsonl"
    job_path.write_text("".join(json.dumps(job) + "\n" for job in jobs), encoding="utf-8")
    environment = assets.offline_environment(bundle, stage / "runtime")
    for i, model in enumerate(models):
        output = stage / f"{tag}_{model}_raw.jsonl"
        output.unlink(missing_ok=True)
        settings = {**cfg["external_generation"], "seed": cfg["seed"],
                    "jobs": str(job_path), "output": str(output), "work": str(stage / "subformulae")}
        allowance = (deadline - time.monotonic() - cfg["merge_reserve_seconds"]) / (len(models) - i)
        timeout = min(cfg["external_seconds_per_model"], allowance)
        if timeout <= 0:
            raise TimeoutError(f"The Apex control left no time to start {model}")
        status = "completed"
        try:
            assets.run_driver(environment, model, settings, stage / f"{tag}_{model}_settings.json", timeout)
        except subprocess.TimeoutExpired:
            status = "timed_out"
        lines = output.read_text(encoding="utf-8").splitlines(keepends=True) if output.is_file() else []
        # The timeout may interrupt the last write. Consume complete JSONL records only.
        rows = [json.loads(line) for line in lines if line.endswith("\n")]
        if status == "completed" and len(rows) != len(jobs):
            raise RuntimeError(f"{model} wrote {len(rows)} results for {len(jobs)} jobs")
        if not rows:
            raise TimeoutError(f"{model} processed zero molecules within its runtime budget")
        proposals[model] = rows
        report[model] = {"jobs": len(jobs), "completed": len(rows), "status": status,
                         "raw_structures": sum(len(row["smiles"]) for row in rows)}
    return proposals, report


def own_proposals(ids, spectra, package, cfg, deadline):
    import torch
    from . import mass_conditioned_lm

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg = mass_conditioned_lm.load(package, device)
    rows = []
    for mid in tqdm(ids, desc="Sampling mass-conditioned SMILES", miniters=5):
        if time.monotonic() + cfg["merge_reserve_seconds"] >= deadline:
            break
        views = representative_views(spectra[mid], cfg)
        smiles = mass_conditioned_lm.sample(model, model_cfg, views, cfg["mass_lm_samples"],
                                           device, cfg["mass_lm_temperature"], cfg["mass_lm_top_k"])
        rows.append({"molecule_id": mid, "smiles": smiles, "formula": None, "views": len(views)})
    if ids and not rows:
        raise TimeoutError("The mass-conditioned model processed zero molecules")
    return rows, {"jobs": len(ids), "completed": len(rows), "status": "completed" if len(rows) == len(ids) else "timed_out",
                  "raw_structures": sum(len(row["smiles"]) for row in rows)}


def key_proposals(proposals, ranks, spectra, cfg):
    """Keep single connected structures, enforce formula and observed mass, and dedupe."""
    candidates = {}
    counts = Counter()
    for model, rows in proposals.items():
        by_molecule = {}
        for row in rows:
            mid = row["molecule_id"]
            if mid not in by_molecule:
                by_molecule[mid] = set(), neutral_center(spectra[mid], cfg), {
                    smiles_to_inchikey14(s) for s in ranks[mid]
                }
            seen, mass, listed = by_molecule[mid]
            if mass <= 0:
                continue
            for smiles in row["smiles"]:
                if not isinstance(smiles, str) or not smiles or "." in smiles or len(smiles) > cfg["max_smiles_chars"]:
                    continue
                key = smiles_to_inchikey14(smiles)
                if not key or key in listed or key in seen:
                    continue
                candidate_mass, formula = catalogue.chemistry(smiles)
                if row["formula"]:
                    composition = formula_model.parse_formula(formula)
                    if composition is None or formula_model.to_formula(composition) != row["formula"]:
                        continue
                if abs(candidate_mass - mass) / mass * 1e6 > cfg["candidate_ppm"]:
                    continue
                seen.add(key)
                counts[model] += 1
                value = candidates.setdefault(mid, {}).setdefault(key, (smiles, set()))
                value[1].add(model)
    return candidates, dict(counts)


def merge(ranks, spectra, candidates, cfg, deadline):
    decisions, contenders = [], []
    for mid, proposed in tqdm(candidates.items(), desc="Comparing candidate-specific fragments", miniters=5):
        board.check_deadline(deadline)
        views = spectra[mid]
        rank1, rank2 = ranks[mid][:2]
        leader_support = families.individual_support(rank1, views, cfg)
        accepted = []
        for key, (smiles, models) in sorted(proposed.items()):
            board.check_deadline(deadline)
            coverage = families.individual_support(smiles, views, cfg)
            if coverage < max(cfg["min_proposal_support"], leader_support - cfg["rank2_support_tolerance"]):
                continue
            lead_margin = fragments.duel(rank1, smiles, views, cfg)
            runner_margin = fragments.duel(rank2, smiles, views, cfg)
            if runner_margin is None:
                continue
            lead = lead_margin is not None and coverage >= leader_support + cfg["leader_support_gain"]
            accepted.append((1 if lead else 2, coverage, runner_margin, key, smiles, sorted(models)))
        if not accepted:
            continue
        accepted.sort(key=lambda row: (row[0], -row[1], -row[2], -len(row[-1]), row[3]))
        slot, coverage, margin, key, smiles, models = accepted[0]
        if len(accepted) > 1 and fragments.duel(accepted[1][4], smiles, views, cfg) is None:
            continue
        contenders.append((slot, coverage, margin, mid, key, smiles, models))
    updated = dict(ranks)
    contenders.sort(key=lambda row: (row[0], -row[1], -row[2], row[3]))
    for slot, coverage, margin, mid, key, smiles, models in contenders[:cfg["max_promotions"]]:
        values = list(ranks[mid])
        values.insert(slot - 1, smiles)
        updated[mid] = values[:25]
        decisions.append({"molecule_id": mid, "rank": slot, "key": key, "candidate": smiles,
                          "models": models, "fragment_coverage": coverage, "rank_two_duel": margin})
    return updated, decisions


def run(cfg, work, competition, packages, locks, deadline):
    started = time.monotonic()
    output = work / "submission.csv"
    tag = cfg["exp_id"].replace("_", "")
    spectra = board.test_spectra(competition / "test.parquet", cfg)
    ranks = board.read_candidates(output, set(spectra))
    ids = routed_queries(ranks, spectra, locks, cfg, deadline)
    proposals, diagnostics = {}, {}
    if "mass_lm" in cfg["generators"] and ids:
        proposals["mass_lm"], diagnostics["mass_lm"] = own_proposals(ids, spectra, packages["mass_lm"], cfg, deadline)
    published = [m for m in cfg["generators"] if m != "mass_lm"]
    if published and ids:
        ext, stats = external_proposals(published, ids, spectra, packages["published"], work, cfg, deadline)
        proposals.update(ext)
        diagnostics.update(stats)
    candidates, counts = key_proposals(proposals, ranks, spectra, cfg)
    updated, decisions = merge(ranks, spectra, candidates, cfg, deadline)
    staged = work / f"{tag}_submission.tmp"
    pd.DataFrame([(mid, ";".join(s)) for mid, s in updated.items()],
                 columns=["molecule_id", "smiles"]).to_csv(staged, index=False)
    board.read_candidates(staged, set(spectra))
    validate(staged, set(spectra))
    report = {"status": "completed", "routed": len(ids), "protected": len(locks), "models": diagnostics,
              "mass_matched_novel_by_model": counts, "molecules_with_candidates": len(candidates),
              "promoted_rank1": sum(row["rank"] == 1 for row in decisions),
              "promoted_rank2": sum(row["rank"] == 2 for row in decisions),
              "seconds": round(time.monotonic() - started, 2)}
    (work / f"{tag}_decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    staged.replace(output)
    return report
