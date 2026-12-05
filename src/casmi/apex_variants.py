"""Compare one change with Exp_164 on the same Apex lists and spectra."""
import json
import time

import pandas as pd

from . import apex_board as board, apex_families as families, apex_targeted as targeted
from .metric import smiles_to_inchikey14
from .submission import validate


def apply_stage(ranks, offers, cfg, name, history):
    updated, decisions = board.update_ranks(ranks, offers, cfg["arm"], cfg["max_changes"])
    history.extend({**d, "stage": name} for d in decisions)
    return updated


def differences(control, variant):
    rows = []
    for mid, ranking in variant.items():
        before = [smiles_to_inchikey14(s) for s in control[mid]]
        after = [smiles_to_inchikey14(s) for s in ranking]
        if after != before:
            rows.append({"molecule_id": mid, "leader_changed": after[0] != before[0],
                         "control_leader": before[0], "variant_leader": after[0],
                         "rank_in_exp164": before.index(after[0]) + 1 if after[0] in before else None})
    return rows


def mark_overrides(history, ranks):
    for decision in history:
        final = ranks[decision["molecule_id"]][0]
        decision["overridden"] = smiles_to_inchikey14(decision["candidate"]) != smiles_to_inchikey14(final)


def run(cfg, work, competition, *, deadline, catalogue, library):
    started = time.monotonic()
    mode = cfg["variant"]
    output = work / "submission.csv"
    spectra = board.test_spectra(competition / "test.parquet", cfg)
    base = board.read_candidates(output, set(spectra))
    train = competition / "train.parquet"
    family_cfg = cfg["family_config"]
    control_family = {**family_cfg, "edge_weight": cfg["control_edge_weight"]}
    family_spectra = board.test_spectra(competition / "test.parquet", family_cfg)
    family_cache, target_cache = {}, {}
    control_history, history, reports = [], [], {}

    def family_stage(ranks, settings, log, name, locked=()):
        offers, reports[name] = families.family_offers(
            ranks, family_spectra, train, library, settings, deadline, locked=locked, cache=family_cache)
        return apply_stage(ranks, offers, settings, name, log)

    def target_stage(ranks, log, name, *, fallback=None, locks=None, fallback_locked=()):
        offers, reports[name] = targeted.targeted_offers(
            ranks, spectra, train, catalogue, library, cfg, deadline, cache=target_cache,
            locks=locks, fallback=fallback, fallback_locked=fallback_locked)
        return apply_stage(ranks, offers, cfg, name, log)

    deep = {} if mode == "deep_fallback" else None
    family_control = family_stage(base, control_family, control_history, "control_family")
    family_winners = {d["molecule_id"] for d in control_history}
    control = target_stage(family_control, control_history, "control_target",
                           fallback=deep, fallback_locked=family_winners)

    if mode == "deep_fallback":
        history = [dict(d) for d in control_history]
        variant = apply_stage(control, deep, {**cfg, "max_changes": cfg["deep_max_changes"]},
                              "deep_fallback", history)
        reports["deep_eligible"] = len(deep)
    elif mode == "target_first":
        locked = set()
        first = target_stage(base, history, "variant_target", locks=locked)
        locked.update(d["molecule_id"] for d in history if d["source"] == "measured_reference")
        variant = family_stage(first, family_cfg, history, "variant_family", locked)
        reports["measured_locks"] = len(locked)
    elif mode == "family_weight":
        first = family_stage(base, family_cfg, history, "variant_family")
        variant = target_stage(first, history, "variant_target")
    else:
        raise ValueError(f"Unknown Exp_164 comparison: {mode}")

    rows = differences(control, variant)
    mark_overrides(history, variant)
    mark_overrides(control_history, control)
    summary = {"status": "completed", "experiment": cfg["exp_id"], "variant": mode,
               "molecules": len(base), "lists_changed_vs_exp164": len(rows),
               "leaders_changed_vs_exp164": sum(row["leader_changed"] for row in rows),
               "overridden_stage_choices": sum(d["overridden"] for d in history),
               "control_overridden_stage_choices": sum(d["overridden"] for d in control_history),
               "stages": reports, "seconds": round(time.monotonic() - started, 2)}
    tag = cfg["exp_id"].replace("_", "")
    staged = work / f"{tag}_submission.tmp"
    pd.DataFrame([(mid, ";".join(s)) for mid, s in variant.items()],
                 columns=["molecule_id", "smiles"]).to_csv(staged, index=False)
    board.read_candidates(staged, set(spectra))
    validate(staged, set(spectra))
    for label, payload in [("comparison", rows), ("decisions", history),
                           ("control_decisions", control_history), ("report", summary)]:
        (work / f"{tag}_{label}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    staged.replace(output)
    print(summary, flush=True)
    return summary
