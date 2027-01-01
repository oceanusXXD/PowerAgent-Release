"""Recompute published scores and read the saved decision for each model call."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data"


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def decisions(folder):
    """Interleave each structure's probe, D1 estimate, D2 attempts and final refinement."""
    outer = list(records(folder / "outer_decisions.jsonl"))
    bo = list(enumerate(records(folder / "bo_decision_log.jsonl"), 1))
    for number, step in enumerate(outer, 1):
        final = step["action"] == "SELECT_AND_REFINE"
        for line, row in bo:
            if not row["llm_active_step"]:
                continue
            if final != (row["phase"] == "final_refinement"):
                continue
            if not final and row["topology_label"] != step["topology_label"]:
                continue
            yield {"decision": "A1+A2", "source": "bo_decision_log.jsonl", "line": line,
                   **{k: row[k] for k in ("phase", "topology_label", "bo_iteration", "a1", "a2",
                                          "hybrid_direct_status", "selected_parameters")}}
        if not final:
            context = {"source": "outer_decisions.jsonl", "line": number, "round": step["round"]}
            yield {**context, "decision": "D1", "estimates": step["d1_estimates"]}
            for attempt in step["d2_attempts"]:
                yield {**context, "decision": "D2", **attempt}


def main():
    with (DATA / "summary.csv").open(encoding="utf-8-sig") as stream:
        runs = list(csv.DictReader(stream))
    gains, calls = [], Counter()
    total = feasible = 0
    print("task  seed    best FoM      gain   feasible   calls")
    for run in runs:
        task, seed = run["domain"], run["seed"]
        folder = DATA / "runs" / task / f"seed_{seed}"
        summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
        curve, valid = [], []
        for ev in records(folder / "evaluations.jsonl"):
            if ev["feasible"] and not ev["solver_failed"]:
                valid.append(ev["fom"])
            curve.append(round(max(valid), 6) if valid else None)
        best = max(valid)
        ref = float(run["baseline_ref"])
        gain = (best - ref) / abs(ref) * 100
        saved = list(records(folder / "model_decisions.jsonl"))
        assert curve == summary["best_so_far_curve"], folder
        assert len(curve) == int(run["evals_used"]) == 150, folder
        assert len(valid) == int(run["feasible_evals"]), folder
        assert best == summary["global_best_fom"] and round(best, 6) == float(run["fom"]), folder
        assert round(gain, 2) == float(run["gain_pct"]), folder
        assert saved == list(decisions(folder)), folder
        assert len(saved) == int(run["llm_calls"]) == summary["llm_usage"]["calls"], folder
        calls.update(row["decision"] for row in saved)
        total += len(curve)
        feasible += len(valid)
        if seed == "42":
            gains.append(gain)
        print(f"{task}    {seed}  {best:10.6f}  {gain:+8.2f}%   {len(valid):3}/150     {len(saved)}")
    print(f"{len(runs)} runs, {feasible}/{total} feasible, {calls.total()} decisions {dict(calls)}")
    print(f"Seed 42, {len(gains)} benchmarks, mean gain {mean(gains):+.2f}%")


if __name__ == "__main__":
    main()
