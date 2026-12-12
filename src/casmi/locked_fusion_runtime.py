"""Fail-back and post-rollback admission for the four locked-fusion variants."""
from __future__ import annotations

import csv
import base64
import codecs
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time



METRIC_RDKIT = "2026.03.3"


def inspect_inputs(config, reference, inputs, gpu_count):
    """Inspect mounted paths and worker pins without importing model code."""
    from packaging.tags import sys_tags
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    supported = set(sys_tags())
    competition = sorted(
        p.parent for p in inputs.rglob("sample_submission.csv") if (p.parent / "test.parquet").is_file()
    )
    official = []
    for wheel in inputs.rglob("rdkit-2026.3.3-*.whl"):
        try:
            name, version, _, tags = parse_wheel_filename(wheel.name)
        except InvalidWheelFilename:
            continue
        if name == "rdkit" and str(version) == "2026.3.3" and supported.intersection(tags):
            official.append(wheel.name)
    runner_paths = {}
    for tool, name in (("ICEBERG", "ice_runner.py"), ("GLACIER", "gl_runner.py")):
        runner_paths[tool] = [str(p.relative_to(inputs)) for p in sorted(inputs.rglob(name))]
    missing_extras = []
    if config["mode"] == "qwen":
        for slug in ("casmi26-edit-pilot-v1", "casmi26-exp123-qwen-v2"):
            if not any(p.is_dir() for p in inputs.rglob(slug)):
                missing_extras.append(slug)

    blockers = []
    if not competition:
        blockers.append("Competition test.parquet and sample_submission.csv were not found together")
    if not official:
        blockers.append(f"No compatible attached RDKit {METRIC_RDKIT} metric wheel")
    for tool, paths in runner_paths.items():
        if not paths:
            blockers.append(f"{tool} runner not found in attached inputs")
    required_gpus = 2 if config["mode"] == "qwen" else 1
    if gpu_count < required_gpus:
        blockers.append(f"Expected {required_gpus} GPU(s), found {gpu_count}")
    if missing_extras:
        blockers.append("Missing Qwen inputs: " + ", ".join(missing_extras))
    version = reference["forward_worker_rdkit"]
    if version != METRIC_RDKIT:
        blockers.append(f"The frozen forward code requires RDKit {version}; the project pin is {METRIC_RDKIT}. "
                        "Installing the metric wheel does not change the worker environment.")
    if reference["unresolved_assets"]:
        blockers.append("Eligibility is unverified for " + ", ".join(reference["unresolved_assets"]))
    return {
        "experiment": config["exp_id"],
        "competition_input": str(competition[0].relative_to(inputs)) if competition else None,
        "metric_wheels": sorted(set(official)),
        "forward_runners": runner_paths,
        "forward_worker_rdkit": version,
        "gpu_count": gpu_count,
        "missing_qwen_inputs": missing_extras,
        "blockers": blockers,
    }


def preflight(config, reference, *, inputs=Path("/kaggle/input"), work=Path("/kaggle/working"), gpu_count=None):
    if gpu_count is None:
        import torch
        gpu_count = torch.cuda.device_count()
    report = inspect_inputs(config, reference, inputs, gpu_count)
    _write_atomic(work / f'{config["exp_id"]}_preflight.json', json.dumps(report, indent=2).encode("utf-8"))
    print("[variant] Mounted-input preflight", json.dumps(report), flush=True)
    if report["blockers"]:
        if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
            raise RuntimeError("Scoring preflight: " + " | ".join(report["blockers"]))
        print("[variant] Preflight-only preview. Ranking cells will be skipped.", flush=True)
        return False
    return True


def _write_atomic(path, payload):
    temporary = path.with_suffix(path.suffix + ".variant-tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _structural_rows(payload, ids):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8")))
    if reader.fieldnames != ["molecule_id", "smiles"]:
        raise ValueError("Unexpected submission columns")
    found = {}
    for row in reader:
        mid = row["molecule_id"]
        guesses = (row["smiles"] or "").split(";")
        if mid in found or not 1 <= len(guesses) <= 25 or not all(guesses):
            raise ValueError(f"Invalid ranking for {mid}")
        found[mid] = guesses
    if set(found) != set(ids):
        raise ValueError("Submission IDs differ from the sample")
    return found


def record(scope, stage, status, **details):
    scope.setdefault("SWING_RECEIPTS", []).append(dict(stage=stage, status=status, **details))
    print(f"[variant] {stage} {status}", json.dumps(details, default=str), flush=True)


def optional(source, scope, stage, audits=()):
    root = Path(scope["ROOT"])
    target = root / "submission.csv"
    original = target.read_bytes()
    _structural_rows(original, scope["SAMPLE_IDS"])
    references = scope.get("SWING_REFERENCES", {}).copy()
    before = {name: (root / name).stat().st_mtime_ns for name in audits if (root / name).is_file()}
    try:
        exec(compile(source, stage, "exec"), scope)
        result = target.read_bytes()
        _structural_rows(result, scope["SAMPLE_IDS"])
        states = {}
        for name in audits:
            path = root / name
            if path.is_file() and path.stat().st_mtime_ns != before.get(name):
                state = json.loads(path.read_text(encoding="utf-8"))
                status = str(state.get("status", "recorded"))
                states[name] = status
                words = status.lower().replace("_", " ")
                if any(term in words for term in ("timeout", "timed out", "error", "failed", "deadline", "budget")):
                    raise RuntimeError(f"{name}: {status}")
        record(scope, stage, "completed", changed=result != original, audits=states)
    except Exception as error:
        if not target.exists() or target.read_bytes() != original:
            _write_atomic(target, original)
        if "SWING_REFERENCES" in scope:
            scope["SWING_REFERENCES"].clear()
            scope["SWING_REFERENCES"].update(references)
        record(scope, stage, "fallback", reason=f"{type(error).__name__}: {error}")


def finalize(scope):
    from rdkit import rdBase
    from .metric import smiles_to_inchikey14

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}")
    root = Path(scope["ROOT"])
    payload = (root / "submission.csv").read_bytes()
    rows = _structural_rows(payload, scope["SAMPLE_IDS"])
    if scope["IS_RERUN"]:
        from .submission import validate
        validate(str(root / "submission.csv"), set(scope["SAMPLE_IDS"]))
        for mid, guesses in rows.items():
            if len(guesses) != 25 or len({smiles_to_inchikey14(s) for s in guesses}) != 25:
                raise ValueError(f"{mid} requires 25 metric-distinct guesses")
    report = {
        "experiment": scope["SWING_CONFIG"]["exp_id"],
        "scored_rerun": bool(scope["IS_RERUN"]),
        "rows": len(rows),
        "output_bytes": len(payload),
        "stages": scope.get("SWING_RECEIPTS", []),
    }
    _write_atomic(root / f'{report["experiment"]}_receipt.json', json.dumps(report, indent=2).encode())
    print("[variant] Final receipt", json.dumps(report), flush=True)


def _rank_of(guesses, smiles, key):
    identity = key(smiles)
    return next((rank for rank, guess in enumerate(guesses, 1)
                 if guess == smiles or (identity and key(guess) == identity)), None)


def observe_analog_fusion(scope):
    from .metric import smiles_to_inchikey14 as key

    root = Path(scope["ROOT"])
    stage = scope["SWING_RECEIPTS"][-1]
    status = stage["status"]
    audit_path = root / "e160_0524_strat_k1_6p_h1n1_audit.json"
    fresh = stage.get("audits", {}).get(audit_path.name) == "applied"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if fresh else {}
    applied = audit.get("an2_live_applied", {}) if status == "completed" else {}
    fusion = _structural_rows((root / "submission.csv").read_bytes(), scope["SAMPLE_IDS"])
    scope["SWING_ANALOG"] = {
        "fraction": scope["SWING_CONFIG"]["analog_fraction"],
        "live": bool(audit.get("an2", {}).get("live", False)),
        "eligible": audit.get("an2", {}).get("eligible", 0),
        "chosen": audit.get("an2", {}).get("chosen", 0),
        "overlay_status": status,
        "molecules": {
            mid: {**row, "rank_after_fusion": _rank_of(fusion[mid], row["smiles"], key)}
            for mid, row in applied.items()
        },
    }
    record(scope, "analog fusion receipt", "captured", applied=len(applied))


def finish_analog_receipt(scope):
    from .metric import smiles_to_inchikey14 as key

    root = Path(scope["ROOT"])
    final = _structural_rows((root / "submission.csv").read_bytes(), scope["SAMPLE_IDS"])
    report = scope["SWING_ANALOG"]
    restored = scope.get("SWING_RESTORED", set()) if scope["SWING_RECEIPTS"][-1]["status"] == "completed" else set()
    for mid, row in report["molecules"].items():
        fused = row["rank_after_fusion"]
        rank = _rank_of(final[mid], row["smiles"], key)
        row.update(
            survived_fusion=fused is not None, rank_after_rollback=rank,
            restored_from_snapshot=mid in restored,
            rollback_erased=mid in restored and fused is not None and rank is None,
            rollback_changed_rank=mid in restored and fused != rank,
        )
    counts = {
        "applied": len(report["molecules"]),
        "survived_fusion": sum(row["survived_fusion"] for row in report["molecules"].values()),
        "rollback_erased": sum(row["rollback_erased"] for row in report["molecules"].values()),
        "final_rank_two": sum(row["rank_after_rollback"] == 2 for row in report["molecules"].values()),
    }
    added = [row for row in report["molecules"].values() if row["added_by_widening"]]
    report["additional_quartile"] = {
        "applied": len(added), "survived_fusion": sum(row["survived_fusion"] for row in added),
        "rollback_erased": sum(row["rollback_erased"] for row in added),
        "final_rank_two": sum(row["rank_after_rollback"] == 2 for row in added),
    }
    report["counts"] = counts
    _write_atomic(root / "exp200_analog_survival.json", json.dumps(report, indent=2).encode("utf-8"))
    record(scope, "analog survival report", "written", live=report["live"], **counts)


def analog_diagnostics(observe, scope):
    try:
        observe(scope)
    except Exception as error:
        record(scope, "analog survival report", "unavailable", reason=f"{type(error).__name__}: {error}")


def _view_signature(row):
    import numpy as np
    energies = np.asarray(row.collision_energy_ev, dtype=float).reshape(-1)
    return (str(row.adduct), tuple(sorted({float(v) for v in energies if math.isfinite(v)})))


def split_verification_views(spectra):
    """Reserve one complete protonated acquisition and exclude its scans from generation."""
    import pandas as pd

    development, verification = [], []
    for _, group in spectra.groupby("molecule_id", sort=True):
        by_view = {}
        for i, row in zip(group.index, group.itertuples(index=False)):
            signature = _view_signature(row)
            if signature[1]:
                by_view.setdefault(signature, []).append(i)
        if len(by_view) < 2:
            continue
        protonated = [view for view in by_view if view[0] == "[M+H]+"]
        if not protonated:
            continue
        reserved = max(protonated)
        verification.append(spectra.loc[by_view[reserved]])
        development.append(spectra.loc[[i for view in sorted(by_view) if view != reserved for i in by_view[view]]])
    if not development:
        return spectra.iloc[0:0], spectra.iloc[0:0]
    return pd.concat(development), pd.concat(verification)


def _same_certified_leader(receipts, mid, candidates, key):
    identity = key(candidates[0]) if candidates else None
    return identity is not None and receipts.get(str(mid)) == identity


def _select_proposal(guesses, data, config, key, formula_of):
    keys = {key(smiles) for smiles in guesses}
    formula = formula_of(guesses[1])
    compatible = []
    for proposal in data["proposals"]:
        smiles = proposal["smiles"]
        identity = key(smiles)
        if (
            identity and identity not in keys and identity == proposal["candidate_key"]
            and proposal["count"] >= config["qwen_min_draw_count"]
            and 0 <= proposal["ppm_error"] <= config["qwen_max_ppm"]
            and formula and formula_of(smiles) == proposal["formula"] == formula
            and math.isfinite(proposal["judge_score"])
        ):
            compatible.append(proposal)
    return max(compatible, key=lambda p: (p["judge_score"], p["count"], p["candidate_key"]), default=None)


def verify_pairs(pairs, scores, blend, rerank, formula_of, key):
    """Use the existing blend with a flat prior and complete evidence for both contenders."""
    accepted = set()
    for mid, (incumbent, candidate) in pairs.items():
        evidence = []
        for lookup in scores:
            source = lookup.get(mid, {})
            evidence.append({smiles: source.get(smiles, source.get(key(smiles)))
                             for smiles in (incumbent, candidate)})
        if not all(
            source.get(smiles) is not None and math.isfinite(source[smiles])
            for source in evidence for smiles in (incumbent, candidate)
        ):
            continue
        order = list(rerank(
            [incumbent, candidate], None, [0.5, 0.5], [formula_of(incumbent), formula_of(candidate)],
            evidence, blend, top_n=2, min_covered=2,
        ))
        if order == [1, 0]:
            accepted.add(mid)
    return accepted


def _start_qwen(scope):
    import pandas as pd
    import torch
    from .metric import smiles_to_inchikey14

    if torch.cuda.device_count() < 2:
        raise RuntimeError("Qwen branch requires two visible GPUs")
    root = Path(scope["ROOT"])
    config = scope["SWING_CONFIG"]
    qdir = root / "qwen_rank2"
    qdir.mkdir(exist_ok=True)
    for name, source in scope["SWING_QWEN_CODE"].items():
        path = qdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    frame = pd.read_csv(root / "submission.csv", dtype=str, keep_default_na=False)
    pre = pd.read_csv(root / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    before = {m: smiles_to_inchikey14(s.split(";")[0]) for m, s in zip(pre.molecule_id, pre.smiles)}
    evidence = pd.read_parquet(root / "frozen_candidate_evidence.parquet",
                               columns=["molecule_id", "processed", "library_max"])
    maxima = evidence[evidence.processed.eq(True)].groupby("molecule_id").library_max.max().to_dict()
    all_spectra = pd.read_parquet(Path(scope["COMP"]) / "test.parquet")
    positive = all_spectra.assign(pos=all_spectra.ionization_mode.astype(str).str.lower().str.startswith("pos"))
    positive_ids = set(positive.groupby("molecule_id").pos.all().loc[lambda s: s].index.astype(str))
    guesses = {m: text.split(";")[:25] for m, text in zip(frame.molecule_id, frame.smiles)}
    ids = sorted(
        (mid for mid in guesses if mid in positive_ids and maxima.get(mid, 1.0) < config["qwen_library_cutoff"]
         and before.get(mid) == smiles_to_inchikey14(guesses[mid][0])
         and not _same_certified_leader(scope["SWING_REFERENCES"], mid, guesses[mid], smiles_to_inchikey14)),
        key=lambda m: (maxima[m], m),
    )
    gen, hold = split_verification_views(all_spectra[all_spectra.molecule_id.astype(str).isin(ids)])
    usable = set(gen.molecule_id.astype(str))
    ids = [m for m in ids if m in usable]
    if not scope["IS_RERUN"] and not ids:
        smoke_ids = set(maxima) & positive_ids
        gen, hold = split_verification_views(all_spectra[all_spectra.molecule_id.astype(str).isin(smoke_ids)])
        ids = sorted(set(gen.molecule_id.astype(str)))
    if not scope["IS_RERUN"]:
        ids = ids[:config["qwen_smoke_molecules"]]
    if not ids:
        record(scope, "qwen_generation", "no_eligible_two_view_queries")
        return
    gen[gen.molecule_id.astype(str).isin(ids)].to_parquet(qdir / "generation.parquet", index=False)
    hold[hold.molecule_id.astype(str).isin(ids)].to_parquet(qdir / "verification.parquet", index=False)
    deadline = min(time.monotonic() + config["qwen_generation_budget_s"],
                   time.monotonic() + config["qwen_finish_hour"] * 3600 - (time.time() - scope["NB_T0"]))
    if deadline - time.monotonic() < 120:
        record(scope, "qwen_generation", "session_guard")
        return
    job = dict(casmi_root=str(qdir), qwen_site=str(qdir / "wheels"),
               test_parquet=str(qdir / "generation.parquet"), mids=ids,
               library_max={m: float(maxima[m]) for m in ids}, final_lists=str(qdir / "empty_refresh.csv"),
               base_lists={m: guesses[m] for m in ids}, worker_id=0,
               out_json=str(qdir / "worker_out.json"), deadline=deadline, **config["qwen_generator"])
    (qdir / "empty_refresh.csv").write_text("molecule_id,smiles\n", encoding="utf-8")
    (qdir / "worker_config.json").write_text(json.dumps(job), encoding="utf-8")
    with (qdir / "worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(qdir / "worker_boot.py")], stdout=log,
                                   stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1",
                                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                                   start_new_session=True)
    scope["SWING_QWEN_JOB"] = (process, qdir, deadline)
    record(scope, "qwen_generation", "started", eligible=len(ids))


def start_qwen(scope):
    try:
        _start_qwen(scope)
    except Exception as error:
        record(scope, "qwen_generation", "fallback", reason=f"{type(error).__name__}: {error}")


def _wait_worker(process, deadline, name):
    try:
        status = process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        import signal
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise RuntimeError(f"{name} exceeded its deadline")
    if status:
        raise RuntimeError(f"{name} exited {status}; see its log")


def _verify_worker(scope, directory, pairs, edits):
    source = codecs.decode(base64.b64decode(scope["_E160_CELL35_Z"]), "zlib").decode("utf-8")
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Expected unique source anchor in six-model verification")
        source = source.replace(old, new, 1)
    context = {
        "ROOT": str(scope["ROOT"]), "COMP": str(scope["COMP"]), "NB_T0": scope["NB_T0"],
        "IS_RERUN": True, "SWING_PAIRS": pairs, "SWING_PAIR_ROOT": str(directory),
    }
    header = """import json
from pathlib import Path
from rdkit import rdBase
from locked_fusion_support.locked_fusion_runtime import verify_pairs as SWING_VERIFY
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
_work = Path(__file__).parent
globals().update(json.loads((_work / 'verify_context.json').read_text()))
ROOT, COMP, SWING_PAIR_ROOT = Path(ROOT), Path(COMP), Path(SWING_PAIR_ROOT)
"""
    tail = "\n(_work / 'verify_winners.json').write_text(json.dumps(sorted(SWING_PAIR_WINNERS)))\n"
    (directory / "verify_context.json").write_text(json.dumps(context), encoding="utf-8")
    (directory / "verify_pairs.py").write_text(header + source + tail, encoding="utf-8")
    helper_root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1",
           "PYTHONPATH": os.pathsep.join([helper_root, os.environ.get("PYTHONPATH", "")])}
    cutoff = scope["NB_T0"] + scope["SWING_CONFIG"]["qwen_verify_finish_hour"] * 3600
    deadline = time.monotonic() + cutoff - time.time()
    if deadline <= time.monotonic():
        raise RuntimeError("No time remaining for paired forward verification")
    with (directory / "verify.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(directory / "verify_pairs.py")],
                                   stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    _wait_worker(process, deadline, "Qwen pair verification")
    return set(json.loads((directory / "verify_winners.json").read_text(encoding="utf-8")))


def _finish_qwen(scope, compare_edits):
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from .metric import smiles_to_inchikey14 as key

    state = scope.get("SWING_QWEN_JOB")
    if state is None:
        return
    process, qdir, deadline = state
    _wait_worker(process, deadline, "Qwen generation")
    root = Path(scope["ROOT"])
    path = root / "submission.csv"
    original = path.read_bytes()
    rows = _structural_rows(original, scope["SAMPLE_IDS"])
    frame = pd.read_csv(io.BytesIO(original), dtype=str, keep_default_na=False)
    config = scope["SWING_CONFIG"]
    records = json.loads((qdir / "worker_out.json").read_text(encoding="utf-8"))["per_mol"]
    weak = scope["_weak_group"](str(root), config["qwen_library_cutoff"])

    def formula_of(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(molecule) if molecule is not None else ""

    pairs = {}
    for mid in sorted(weak & records.keys()):
        guesses = rows[mid]
        if len(guesses) != 25 or _same_certified_leader(scope["SWING_REFERENCES"], mid, guesses, key):
            continue
        proposal = _select_proposal(guesses, records[mid], config, key, formula_of)
        if proposal:
            pairs[mid] = (guesses[1], proposal["smiles"])
    if not pairs:
        record(scope, "qwen_admission", "no_eligible_pairs", generated=len(records))
        return
    if not scope["IS_RERUN"]:
        record(scope, "qwen_admission", "smoke_only", pairs=len(pairs))
        return
    if time.time() - scope["NB_T0"] > config["qwen_verify_start_hour"] * 3600:
        record(scope, "qwen_admission", "session_guard", pairs=len(pairs))
        return
    pd.DataFrame([(mid, ";".join(pair)) for mid, pair in pairs.items()],
                 columns=["molecule_id", "smiles"]).to_csv(qdir / "submission.csv", index=False)
    winners = _verify_worker(scope, qdir, pairs, compare_edits)
    if not winners <= pairs.keys():
        raise ValueError("Verifier returned an unexpected molecule ID")
    if path.read_bytes() != original:
        raise RuntimeError("Unexpected write to the base during Qwen verification")
    for idx, mid in enumerate(frame.molecule_id):
        if mid in winners:
            guesses = rows[mid]
            frame.at[idx, "smiles"] = ";".join([guesses[0], pairs[mid][1], *guesses[1:24]])
    if winners:
        payload = frame.to_csv(index=False).encode("utf-8")
        checked = _structural_rows(payload, scope["SAMPLE_IDS"])
        for mid in winners:
            keys = {key(s) for s in checked[mid]}
            assert checked[mid][0] == rows[mid][0] and len(keys) == 25 and None not in keys
        _write_atomic(path, payload)
    record(scope, "qwen_admission", "completed", compared=len(pairs), admitted=len(winners))


def finish_qwen(scope, compare_edits):
    original = (Path(scope["ROOT"]) / "submission.csv").read_bytes()
    try:
        _finish_qwen(scope, compare_edits)
    except Exception as error:
        path = Path(scope["ROOT"]) / "submission.csv"
        if not path.is_file() or path.read_bytes() != original:
            _write_atomic(path, original)
        record(scope, "qwen_admission", "fallback", reason=f"{type(error).__name__}: {error}")
