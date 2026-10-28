# One-cell CPU audit of the completed v3 run. No models or training are loaded.
import os, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

V3_RELATIVE = "exp_046/v3-finishing/b72a8047058cc2f3eaa5"

def _read(path, hashes=None, root=None):
    raw = path.read_bytes()
    if hashes is not None:
        hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def _evaluate(cases, policy, cfg):
    metrics, per_query = {}, {}
    weights = np.asarray(cfg["checkpoint_views"][policy["view"]], dtype=float)
    for proxy, case in cases.items():
        rr = []
        for key in sorted(case):
            node, generated = case[key]
            rows = list(node["states"])
            seen = {r["key"] for r in rows}
            if policy["generation"] != "off":
                for row in generated["rows"]:
                    if policy["generation"] == "direct" and row["route"] == "bridge":
                        continue
                    if row["key"] not in seen:
                        rows.append(row)
                        seen.add(row["key"])
            ranker = []
            if rows:
                matrix = np.asarray([r["checkpoint_scores"] for r in rows], dtype=float)
                if not np.isfinite(matrix).all() or np.any(weights[matrix.shape[1]:]):
                    raise ValueError("Invalid or unavailable cached checkpoint columns")
                raw = matrix @ weights[:matrix.shape[1]]
                db = np.asarray([not r["generated"] for r in rows], dtype=bool)
                base = raw[db] if db.any() else raw
                scores = (raw - base.mean()) / max(float(base.std()), cfg["score_std_floor"])
                scores += policy["offset"] * np.asarray([r["generated"] for r in rows])
                ranker = [r["key"] for r, _ in sorted(zip(rows, scores), key=lambda z: (-float(z[1]), z[0]["key"]))]
            hits = sorted(node["independent_library"], key=lambda r: (-r["score"], r["key"]))
            library = list(dict.fromkeys(r["key"] for r in hits if r["score"] > 0))
            confidence = max((r["score"] for r in hits if r["key"] in library), default=0.)
            if policy["mode"] == "ranker":
                order = ranker
            else:
                # Reproduce v3's exact confidence-gated ordering, including later deduplication.
                if confidence >= cfg["fusion_tau"]:
                    head, first, second = library[:policy["lead"]], ranker, library
                else:
                    head, first, second = ranker[:cfg["fusion_lead_ranker"]], library, ranker
                tail = [item for pair in zip(first, second) for item in pair]
                longer = first if len(first) > len(second) else second
                order = head + tail + longer[min(len(first), len(second)):]
            final = list(dict.fromkeys(order + [r["key"] for r in node["tail"]]))[:cfg["slots"]]
            if len(final) != 25:
                raise ValueError("Expected 25 unique canonical-key predictions")
            rr.append(1. / (final.index(key) + 1) if key in final else 0.)
        per_query[proxy] = np.asarray(rr, dtype=float)
        metrics[proxy] = float(np.mean(rr))
    return metrics, per_query

if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or not Path("/var/colab/hostname").exists():
    raise RuntimeError("Run this cell in Google Colab; a CPU runtime is sufficient.")
from google.colab import drive
drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/casmi26/ckpts")
V3 = (ROOT / V3_RELATIVE).resolve()
if not V3.is_relative_to(ROOT.resolve()):
    raise ValueError("Source path must remain inside ckpts")
identity = _read(V3 / "run_identity.json")
if _digest(identity)[:20] != V3.name:
    raise ValueError("V3 run identity does not match its directory")
cfg = identity["config"]
V2 = (ROOT / cfg["recovery_relative"]).resolve()
if not V2.is_relative_to(ROOT.resolve()):
    raise ValueError("V2 path must remain inside ckpts")
v2_hashes, score_hashes = {}, {}
for name in ("run_identity.json", "split_manifest.json", "selected_policy.json", "recovery_metrics.json"):
    _read(V2 / name, v2_hashes, V2)
manifest = _read(V2 / "split_manifest.json")
recorded = _read(V3 / "finishing_metrics.json")
selected = _read(V3 / "finishing_policy.json")["selected"]["policy"]
if selected != recorded["selected_policy"]:
    raise ValueError("Saved calibration policy and final report disagree")
nf = len(cfg["expected_seeds"]) if cfg["compare_final_checkpoints"] else 0
cohorts = {}

for label in ("calibration", "np_report"):
    cohorts[label] = {}
    heldout = set(manifest["calibration_keys" if label == "calibration" else "report_keys"])
    for proxy in ("C1", "C2", "C3"):
        base = V2 / label / proxy
        summary = _read(base / "summary.json")
        files = sorted((base / "unary").glob("*.json"))
        if len(files) != summary["queries"] or (proxy != "C1" and {p.stem for p in files} != heldout):
            raise ValueError("Incomplete source cohort: " + label + "/" + proxy)
        case = cohorts[label][proxy] = {}
        for path in tqdm(files, desc=label + "/" + proxy + " cached scores", miniters=10):
            key = path.stem
            node = _read(path, v2_hashes, V2)
            generated = _read(base / "generation" / path.name, v2_hashes, V2)
            rows = node["states"] + generated["rows"]
            keys = sorted({r["key"] for r in rows})
            cached = _read(V3 / "checkpoint_scores" / label / proxy / path.name, score_hashes, V3)
            if cached["keys"] != keys:
                raise ValueError("Cached candidate order mismatch: " + key)
            final_scores = np.asarray(cached["final_scores"], dtype=np.float32).reshape(len(keys), nf)
            if not np.isfinite(final_scores).all():
                raise ValueError("Nonfinite cached final scores")
            lookup = {k: final_scores[i].tolist() for i, k in enumerate(keys)}
            for row in rows:
                row["checkpoint_scores"] = list(row["scores"]) + lookup[row["key"]]
            library = _read(V3 / "independent_library" / label / proxy / path.name, score_hashes, V3)
            if proxy in ("C2", "C3") and any(r["key"] in heldout for r in library["hits"]):
                raise ValueError("Held-out identity appears in spectral references")
            node["independent_library"] = library["hits"]
            case[key] = (node, generated)

if _digest(v2_hashes) != cfg["finishing_inputs"]["v2_state"]:
    raise ValueError("V2 source caches changed since the completed v3 run")
controls = {
    "selected": dict(selected),
    "same_policy_generation_off": dict(selected, generation="off", offset=0.),
    "same_view_ranker_only_no_gen": dict(selected, mode="ranker", lead=0, generation="off", offset=0.),
    "same_view_ranker_only_with_gen": dict(selected, mode="ranker", lead=0),
}
if nf:
    controls["final_ensemble_same_fusion_no_gen"] = dict(selected, view="final_ensemble", generation="off", offset=0.)
    controls["final_ensemble_same_fusion_with_gen"] = dict(selected, view="final_ensemble")
controls["best_ensemble_same_fusion_no_gen"] = dict(selected, view="best_ensemble", generation="off", offset=0.)
controls["best_ensemble_same_fusion_with_gen"] = dict(selected, view="best_ensemble")

summary_rows, delta_rows, all_metrics = [], [], {}
for label, cases in cohorts.items():
    all_metrics[label] = {}
    reference_rr = None
    for name, policy in controls.items():
        metrics, rr = _evaluate(cases, policy, cfg)
        all_metrics[label][name] = metrics
        if name == "selected":
            reference_rr = rr
            expected = recorded["arms"]["selected"] if label == "np_report" else _read(V3 / "finishing_policy.json")["selected"]["metrics"]
            if any(abs(metrics[p] - expected[p]["mrr"]) > 1e-10 for p in metrics):
                raise ValueError("Selected-policy replay did not reproduce the original " + label + " result")
        summary_rows.append(dict(cohort=label, control=name, **metrics))
        for proxy in metrics:
            d = rr[proxy] - reference_rr[proxy]
            rng = np.random.default_rng(42)
            samples = rng.choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
            delta_rows.append(dict(cohort=label, control=name, proxy=proxy,
                                   delta_vs_selected=float(d.mean()), lower95=float(lo), upper95=float(hi)))

out = ROOT / "exp_046" / "v3-cpu-controls" / _digest(dict(source=V3_RELATIVE, v2=v2_hashes, scores=score_hashes, controls=controls))[:20]
out.mkdir(parents=True, exist_ok=True)
table = pd.DataFrame(summary_rows).set_index(["cohort", "control"])
deltas = pd.DataFrame(delta_rows).set_index(["cohort", "control", "proxy"])
table.to_csv(out / "matched_controls.csv")
deltas.to_csv(out / "paired_deltas.csv")
(out / "metrics.json").write_text(json.dumps(dict(metrics=all_metrics, controls=controls, source=str(V3),
    note="Post-hoc development controls only; original selected policy unchanged. Intervals exclude selection and training uncertainty."), indent=2), encoding="utf-8")
print("\nOriginal selected-policy results reproduced on calibration and NP.")
print(table.round(6).to_string())
print("\nNP changes versus selected; positive = improvement:")
print(deltas.loc["np_report"].round(6).to_string())
print("\nSaved:", out)
print("No model loading, training, GPU scoring or changes to the original runs.")
