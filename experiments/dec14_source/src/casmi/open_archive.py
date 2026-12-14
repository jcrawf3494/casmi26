"""Write the local replay receipt. The local notebook executor freezes the final outputs."""
import csv
from datetime import datetime
import json
from .paths import WORK


def archive(root, cfg, report, commit, elapsed):
    exp = cfg["exp_id"]
    folder = root/"executed_experiments"/exp
    folder.mkdir(exist_ok=True, parents=True)
    cache = WORK/"executed_experiments"/exp
    cache.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{exp}_open_retrieval__{stamp}.ipynb"
    group = report["arms"]["rescue"]
    changed = group["structure_removed_from_pool"]
    verdict = (f"Recovered {changed['new_hits']} missing answers in simulated removal. "
               "Reference-case regression prevents approval for deployment. Test on matched lists.")
    report.update(verdict=verdict, archive=name, seconds=elapsed, base_commit=commit)
    (root/cfg["output"]).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    lines = ["# Exp_202 · Does broader retrieval recover missing structures?",
             f"2026-12-13 · J and Codex · base commit `{commit}` · CPU {elapsed:.1f} s (estimate 20–90 s).",
             "Hypothesis. A learned ranking over the union of independent spectral and documentation searches "
             "recovers missing molecules beyond a single insertion. Compare unrestricted and first-place-protected "
             "policies to the identical archived order. Reject deployment on in-pool degradation pending matched validation.",
             f"**{verdict}**",
             "The three conditions reuse the same 125 molecules. The primary lists are archived V4B outputs. "
             "Upstream training exposure is possible. The 0.526 pipeline did not produce these lists. "
             "The last condition removes the answer from the primary pool while retaining access to PubChem. "
             "It measures catalogue recovery, not genuinely novel structures.",
             "| Policy | C1 reference | C2 no reference | Simulated C3 removal | Equal-weight mean |\n"
             "|---|---:|---:|---:|---:|"]
    arms = report["arms"]
    for key in ["control", "exp193", "independent", "locked", "open", "rescue"]:
        stats = group if key == "control" else arms["rescue_vs_exp193" if key == "exp193" else key]
        scores = [v["baseline" if key in ("control","exp193") else "challenger"] for v in stats.values()]
        values = [f"{v:.6f}" for v in scores+[sum(scores)/len(scores)]]
        lines[-1] += "\n| "+key+" | "+" | ".join(values)+" |"
    details = []
    for scenario, stats in group.items():
        only = stats["full_controls_only"]
        lo, hi = stats["delta_ci95"]
        vs = arms["rescue_vs_exp193"][scenario]
        low, high = vs["delta_ci95"]
        details.append(f"- {scenario.replace('_',' ')} changed by {stats['delta']:+.5f} MRR "
                       f"(paired 95% interval {lo:+.5f} to {hi:+.5f}). "
                       f"{stats['helped']} helped, {stats['hurt']} hurt, {stats['new_leaders']} new correct leaders, "
                       f"{stats['correct_leaders_displaced']} correct leaders displaced. "
                       f"On {only['molecules']} complete controls the change was {only['delta']:+.5f}. "
                       f"Against Exp_193 the change was {vs['delta']:+.5f} ({low:+.5f} to {high:+.5f}).")
    lines.extend(["\n".join(details),
                  f"The first open policy hurt four reference cases. The rescue policy was developed after seeing "
                  f"that result. Its schedule was chosen on five development folds. This makes the report exploratory. "
                  f"The fit used {report['training_count']}/125 development queries. "
                  f"Across {report['input_rows']:,} mass-window rows we shortlisted the union of the top "
                  f"{cfg['shortlist']} by each of spectral fit, documentation and their blend. "
                  f"{report['empty_windows']} queries had no windows. {report['unverified_top25_slots']} audit slots "
                  "lacked confirmed metric keys and earned no credit. All 250 molecules were retained.",
                  "Eligibility reviewed 2026-12-13 under the captured host rulings and Exp_189 input review. "
                  "Competition-derived spectrum scores and historical predictions, permitted PubChem records and "
                  "documentation, visible competition test for acquisition counts, RDKit 2026.03.3 (BSD). "
                  "No external weights loaded. No hidden labels, NIST or network access.",
                  f"Local archive `data/executed_experiments/{exp}/{name}`. [Notebook](../../notebooks/exp_202_open_retrieval.ipynb) · "
                  "[All counts and coefficients](../../experiments/exp_202.json) · [Configuration](../../configs/exp_202.json).",
                  "`"+json.dumps(cfg)+"`"])
    (folder/"results.md").write_text("\n\n".join(lines)+"\n", encoding="utf8")
    def append(path, row):
        with path.open("a", encoding="utf8", newline="") as stream:
            if isinstance(row, str):
                stream.write(row)
            else:
                csv.writer(stream, lineterminator="\n").writerow(row)
    log = root/"experiments/experiments.csv"
    if not any(line.startswith(exp+",") for line in log.read_text("utf8").splitlines()):
        append(log, [exp, "2026-12-13", commit, "Listwise open retrieval, conditional rescue",
                     *values, "", "", "Reused V4B proxy. Equal scenario mean. Pool removal is simulated. No Kaggle run."])
        append(root/"results.md", f"\n- [Exp_202](executed_experiments/exp_202/results.md) · {name} · "
               f"C1/C2/simulated C3/mean {' / '.join(values)} · {verdict}\n")
    print(name, verdict, f"CPU {elapsed:.1f} seconds")
