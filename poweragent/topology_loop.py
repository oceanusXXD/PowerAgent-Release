"""PowerAgent v2.1 structure search and evaluation log."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Mapping

from .optimizer import PLMABO
from .allocation import probe, refine
from .llm.cache import CachedLLM
from .outer_agent.budget import BudgetManager
from .outer_agent.decisions import DecisionChain
from .outer_agent.materialize import TopologyMaterializer
from .outer_agent.topology_archive import TopologyArchive, TopologyRecord
from .simulator.interface import Constraints, Topology


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(payload), ensure_ascii=False, default=str) + "\n")


def run_domain_topology_loop(
    domain: Any,
    *,
    output_dir: Path,
    agent_llm: Any,
    bo_llm: Any,
    total_budget: int = 150,
    n_brief: int = 30,
    n_full_min: int = 30,
    n_init: int = 5,
    seed: int = 42,
    pool_size: int = 256,
    top_k: int = 6,
    llm_interval: int = 3,
    kernel_type: str = "matern52",
    n_restarts_optimizer: int = 2,
    prompt_mode: str = "full",
    noise_std: float = 0.0,
    start_topology: Topology | None = None,
    max_materialization_attempts: int = 3,
    max_api_errors: int = 0,
    max_consecutive_api_errors: int = 3,
    max_fallback_rate: float = 0.10,
    llm_runtime: Mapping[str, Any] | None = None,
    cache_path: Path | None = None,
    replay: bool = False,
) -> Dict[str, Any]:
    """Run one v2.1 benchmark."""
    import time as _time
    import numpy as _np


    t_wall_start = _time.perf_counter()
    if total_budget < 1 or n_brief < 1 or n_init < 2:
        raise ValueError("invalid_domain_budget_protocol")
    if n_full_min < 0:
        raise ValueError("invalid_domain_budget_reserve")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_path or output_dir / "responses.jsonl"
    paths = {
        "project_context.json": output_dir / "project_context.json",
        "evaluations.jsonl": output_dir / "evaluations.jsonl",
        "bo_decision_log.jsonl": output_dir / "bo_decision_log.jsonl",
        "llm_audit.jsonl": output_dir / "llm_audit.jsonl",
        "outer_decisions.jsonl": output_dir / "outer_decisions.jsonl",
        "materialization_log.jsonl": output_dir / "materialization_log.jsonl",
        "topology_archive.json": output_dir / "topology_archive.json",
        "run_summary.json": output_dir / "run_summary.json",
    }
    for name, path in paths.items():
        if name.endswith(".jsonl"):
            path.write_text("", encoding="utf-8")

    spec = domain.spec
    run_id = output_dir.name
    constraints_map = domain.constraints_dict() if hasattr(domain, "constraints_dict") else {}
    constraints = Constraints(
        bv_min=float(constraints_map.get("bv_min", 0.0) or 0.0),
        voltage_class=spec.name,
        additional={"domain_constraints": constraints_map, "primary_objective": spec.objective_name},
    )
    budget = BudgetManager(
        N_max=total_budget,
        n_brief=min(n_brief, total_budget),
        n_full_min=max(n_full_min, 0),
    )

    class _FatalLLMError(RuntimeError):
        pass

    stats: Dict[str, Any] = {
        "sim_time_s": 0.0,
        "llm_time_s": 0.0,
        "llm_calls": 0,
        "cache_hits": 0,
        "llm_api_errors": 0,
        "consecutive_api_errors": 0,
        "fatal_api_error": None,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "service_tiers": {},
        "completion_tokens": 0,
        "F1_rejected_sketches": 0,
        "F2_solver_failures": 0,
        "F3_infeasible_evals": 0,
        "F4_llm_fallbacks": 0,
    }
    eval_curve: list[float | None] = []
    running_best_ref: list[float | None] = [None]
    current = {"phase": "init", "topology_label": None}
    state_lock = Lock()
    _fatal_http_markers = (
        "Error code: 400",
        "Error code: 401",
        "Error code: 402",
        "Error code: 403",
        "Error code: 404",
    )

    def _check_fatal_api() -> None:
        with state_lock:
            err = stats["fatal_api_error"]
        if err is not None:
            raise _FatalLLMError(err)

    def record_audit(record: Dict[str, Any]) -> None:
        with state_lock:
            stats["llm_calls"] += 1
            if record["cache_hit"]:
                stats["cache_hits"] += 1
                return
            stats["llm_time_s"] += float(record.get("latency_ms", 0.0)) / 1000.0
            usage = record.get("usage") or {}
            stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            stats["cached_tokens"] += int(usage.get("cached_tokens", 0) or 0)
            if record.get("status") == "ok":
                tier = record["service_tier"] or "unreported"
                tiers = stats["service_tiers"]
                tiers[tier] = tiers.get(tier, 0) + 1
            stats["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
            if record.get("status") == "error":
                stats["llm_api_errors"] += 1
                stats["consecutive_api_errors"] += 1
                err_str = str(record.get("error", ""))
                if (
                    any(m in err_str for m in _fatal_http_markers)
                    or stats["consecutive_api_errors"] >= max_consecutive_api_errors
                ):
                    stats["fatal_api_error"] = err_str
            else:
                stats["consecutive_api_errors"] = 0

    class _TimedDomainWrapper:
        """Proxy wrapping DomainAdapter to time evaluations and classify F2/F3 failures."""

        def __init__(self, inner: Any):
            self._inner = inner
            self.spec = inner.spec
            self._eval_idx = 0

        def run(self, topology: Topology, params: Dict[str, float]) -> Any:
            t0 = _time.perf_counter()
            result = self._inner.run(topology, params)
            dt = _time.perf_counter() - t0
            self._eval_idx += 1
            with state_lock:
                budget.consume(1)
                stats["sim_time_s"] += dt
                diag = result.diagnostics or {}
                is_solver_fail = bool(
                    diag.get("solver_failed")
                    or diag.get("error") in {"timeout", "solver_failed", "invalid_smiles", "diverged"}
                )
                if is_solver_fail:
                    stats["F2_solver_failures"] += 1
                elif not result.feasible:
                    stats["F3_infeasible_evals"] += 1
                elif result.fom is not None and _np.isfinite(result.fom):
                    cur_b = running_best_ref[0]
                    if cur_b is None or float(result.fom) > cur_b:
                        running_best_ref[0] = float(result.fom)
                eval_curve.append(running_best_ref[0])
                _append_jsonl(
                    paths["evaluations.jsonl"],
                    {
                        "evaluation": self._eval_idx,
                        "phase": current["phase"],
                        "topology_label": current["topology_label"],
                        "topology_id": topology.type_id,
                        "structural_signature": topology.structural_signature,
                        "dim": topology.dim,
                        "params": dict(result.params),
                        "fom": result.fom if (result.fom is not None and abs(result.fom) < 1e300) else None,
                        "feasible": bool(result.feasible),
                        "solver_failed": is_solver_fail,
                        "eval_time_s": round(dt, 4),
                        "diagnostics": diag,
                    },
                )
            return result

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    audited_agent_llm = (
        CachedLLM(
            agent_llm,
            paths["llm_audit.jsonl"], cache_path, replay=replay,
            actor="outer_agent", runtime=llm_runtime,
            on_audit=record_audit,
            context_provider=lambda: {"run_id": run_id, **current},
        )
        if agent_llm is not None or replay
        else None
    )
    audited_bo_llm = (
        CachedLLM(
            bo_llm,
            paths["llm_audit.jsonl"], cache_path, replay=replay,
            actor="bo_policy", runtime=llm_runtime,
            on_audit=record_audit,
            context_provider=lambda: {"run_id": run_id, **current},
        )
        if bo_llm is not None or replay
        else None
    )

    project_context = {
        "schema_version": 2,
        "run_id": run_id,
        "domain": spec.name,
        "objective": spec.objective_name,
        "constraints": constraints_map,
        "protocol": {
            "N_max": total_budget,
            "n_brief": min(n_brief, total_budget),
            "n_full_min": n_full_min,
            "n_init": n_init,
            "seed": seed,
            "inner_policy": "plmabo",
            "pool_size": pool_size,
            "top_k": top_k,
            "llm_interval": llm_interval,
            "merge_a1_a2": True,
            "kernel_type": kernel_type,
            "n_restarts_optimizer": n_restarts_optimizer,
            "d1_mode": "full",
            "d2_mode": "llm",
            "enable_d3": True,
            "resume_history": True,
        },
        "llm_runtime": dict(llm_runtime or {}),
    }
    _write_json(paths["project_context.json"], project_context)

    domain_context_text = (
        domain.render_domain_context(prompt_mode)
        if hasattr(domain, "render_domain_context")
        else spec.domain_knowledge
    )
    wrapped_domain = _TimedDomainWrapper(domain)
    def _record_bo_decision(rec: Dict[str, Any]) -> None:
        with state_lock:
            a1 = rec.get("a1") or {}
            a2 = rec.get("a2") or {}
            if rec.get("fallback_used") or a1.get("fallback_used") or (
                a2.get("fallback_used") and not a2.get("merged")
            ):
                stats["F4_llm_fallbacks"] += 1
        _append_jsonl(
            paths["bo_decision_log.jsonl"],
            {"run_id": run_id, **current, **rec},
        )
        _check_fatal_api()

    def _active_op_set(topo: Topology) -> frozenset[str]:
        ops = (topo.structure_spec or {}).get("operations", []) if isinstance(topo.structure_spec, Mapping) else []
        return frozenset(
            str(op.get("operator", ""))
            for op in ops
            if isinstance(op, Mapping) and op.get("operator")
        )

    uses_op_templates = bool(domain.operator_templates()) if hasattr(domain, "operator_templates") else False
    topology_knowledge = ""
    bo_context = domain_context_text
    if prompt_mode == "full":
        bo_context += (
            f"\nMaximize {spec.objective_name} over feasible evaluations. "
            f"Hard limits and task configuration: {json.dumps(constraints_map, ensure_ascii=False)}\n"
            "Structure is fixed during BO. Use only active parameters. Before the first feasible "
            "trial, the GP can favor high-scoring violations. Compare candidates to the closest "
            "near-feasible trials. Once feasible, look for gains that preserve tight margins. "
            "Give one short reason tied to the observed evidence."
        )
        if uses_op_templates:
            topology_knowledge = (
                "Choose edits by identifying the measured bottleneck and the cost of another "
                "probe versus refining the incumbent. Combine complementary edits in one "
                "probe when neither alone addresses it. Use these exact operator IDs, settings, "
                "parameter names and units. Copy the listed migrations and keep bounds inside "
                "their physical ranges. Invented parameter names have no simulator effect. "
                "REGISTERED_TEMPLATES=" + json.dumps(domain.operator_templates(), separators=(",", ":"))
            )
    explored_op_sets: set[frozenset[str]] = set()

    decisions = DecisionChain(
        audited_agent_llm,
        n_brief=min(n_brief, total_budget),
        n_full_min=n_full_min,
        domain_spec=spec,
        domain_context=domain_context_text,
        prompt_mode=prompt_mode,
        seed=seed,
        margin_fn=getattr(domain, "constraint_margins", None),
    )
    materializer = TopologyMaterializer(
        domain,
        allowed_operators=spec.operators if spec.operators else None,
    )
    archive = TopologyArchive()
    optimizer = PLMABO(
        wrapped_domain,
        audited_bo_llm,
        archive=archive,
        pool_size=pool_size,
        top_k=top_k,
        n_init=n_init,
        seed=seed,
        domain_context=bo_context,
        llm_interval=llm_interval,
        kernel_type=kernel_type,
        n_restarts_optimizer=n_restarts_optimizer,
        noise_std=noise_std,
        on_decision=_record_bo_decision,
    )

    baseline = start_topology if start_topology is not None else domain.baseline_topology()
    if not baseline.structure_spec:
        baseline.structure_spec = {"parent_type_id": None, "operations": []}
    baseline.bo_config = materializer.build_bo_config(baseline, constraints)
    current_topology = baseline
    explored_signatures: list[str] = []
    round_index = 1
    v_hat: Dict[int, float] = {}

    aborted_reason: str | None = None
    try:
        while budget.remaining > 0:
            label = f"T{round_index}"
            current.update({"phase": "brief_probe", "topology_label": label})
            probe_evals = min(min(n_brief, total_budget), budget.remaining)
            history = probe(optimizer, current_topology, probe_evals, n_brief, budget)
            record = TopologyRecord(
                topology=current_topology,
                history=history,
                f_best=history.f_best,
                surface_fields=history.get_surface_fields(),
                dim=current_topology.dim,
            )
            archive.append(record)
            explored_signatures.append(current_topology.structural_signature)
            if uses_op_templates:
                explored_op_sets.add(_active_op_set(current_topology))
            _write_json(paths["topology_archive.json"], archive.to_dict())

            n_rem = budget.remaining
            if n_rem <= 0:
                v_hat = {
                    idx: (float(r.f_best) if r.f_best is not None else float("-inf"))
                    for idx, r in enumerate(archive.records)
                }
                break

            current["phase"] = "outer_decision"
            v_hat = decisions.d1_potential_estimation(archive, n_rem, constraints=constraints)
            if decisions.last_d1_trace.get("fallback_used"):
                stats["F4_llm_fallbacks"] += 1
            _check_fatal_api()
            b_i = decisions.d3_budget_gate(n_rem)
            q_i = 0
            sketch: Mapping[str, Any] | None = None
            new_topology: Topology | None = None
            d2_attempts = []
            rejection_feedback = ""

            if b_i == 0:
                action = "STOP_D3"
            else:
                for attempt in range(1, max_materialization_attempts + 1):
                    q_i, sketch = decisions.d2_topology_proposal(
                        archive,
                        v_hat,
                        n_rem,
                        constraints=constraints,
                        topology_knowledge=topology_knowledge,
                        rejection_feedback=rejection_feedback,
                    )
                    d2_err = decisions.last_d2_trace.get("error")
                    if decisions.last_d2_trace.get("fallback_used"):
                        stats["F4_llm_fallbacks"] += 1
                    _check_fatal_api()
                    d2_attempts.append({"attempt": attempt, "explore": q_i, "sketch": sketch, "error": d2_err})
                    if q_i == 0:
                        if d2_err and attempt < max_materialization_attempts:
                            rejection_feedback = f"previous_d2_error:{d2_err}"
                            continue
                        break
                    parent_topo = current_topology
                    if isinstance(sketch, Mapping):
                        sketch_parent_id = sketch.get("parent_type_id")
                        for arch_rec in archive.records:
                            if arch_rec.topology.type_id == sketch_parent_id:
                                parent_topo = arch_rec.topology
                                break
                    new_topology = materializer.materialize(
                        sketch,
                        parent_topo,
                        spec.name,
                        constraints,
                        explored_signatures,
                    )
                    if new_topology is not None and uses_op_templates and _active_op_set(new_topology) in explored_op_sets:
                        dup_err = f"duplicate_operator_set:{sorted(_active_op_set(new_topology))}"
                        materializer.last_record["status"] = "rejected"
                        materializer.last_record["error"] = dup_err
                        new_topology = None
                    mat_rec = {"round": round_index, "attempt": attempt, **materializer.last_record}
                    _append_jsonl(paths["materialization_log.jsonl"], mat_rec)
                    if new_topology is not None:
                        break
                    stats["F1_rejected_sketches"] += 1
                    rejection_feedback = str(materializer.last_record.get("error") or "materialization_rejected")
                if q_i == 0:
                    action = "STOP_D2"
                elif new_topology is None:
                    action = "STOP_MATERIALIZATION"
                else:
                    action = "EXPLORE"

            decision_record = {
                "round": round_index,
                "topology_label": label,
                "topology_type": current_topology.type_id,
                "dim": current_topology.dim,
                "f_best": record.f_best,
                "n_rem": n_rem,
                "d1_estimates": v_hat,
                "d1_mode": "full",
                "d2_mode": "llm",
                "d2_explore": q_i,
                "d2_sketch": sketch,
                "d2_attempts": d2_attempts,
                "d3_gate": b_i,
                "action": action,
            }
            record.decisions = decision_record
            _append_jsonl(paths["outer_decisions.jsonl"], decision_record)
            if action != "EXPLORE":
                break
            current_topology = new_topology
            round_index += 1

        if budget.remaining > 0 and archive.records:
            winner = archive.select_winner(v_hat)
            winner_idx = archive.records.index(winner)
            winner_label = f"T{winner_idx + 1}"
            current.update({"phase": "final_refinement", "topology_label": winner_label})
            ref_evals = budget.remaining
            final_history = refine(optimizer, winner.topology, winner.history, ref_evals)
            winner.history = final_history
            winner.f_best = final_history.f_best
            winner.surface_fields = final_history.get_surface_fields()
            _append_jsonl(
                paths["outer_decisions.jsonl"],
                {
                    "action": "SELECT_AND_REFINE",
                    "winner_label": winner_label,
                    "winner_topology": winner.topology.type_id,
                    "resume_history": True,
                    "refinement_evaluations": ref_evals,
                    "final_f_best": winner.f_best,
                },
            )
    except _FatalLLMError as fatal_err:
        aborted_reason = f"fatal_llm_api_failure:{fatal_err}"
        _append_jsonl(
            paths["outer_decisions.jsonl"],
            {"action": "ABORT_FATAL_API_ERROR", "error": str(fatal_err)},
        )

    winner = archive.select_winner(v_hat) if archive.records else None
    winner_label = f"T{archive.records.index(winner) + 1}" if winner is not None else None

    feasible_recs = [
        (f"T{idx + 1}", rec)
        for idx, rec in enumerate(archive.records)
        if rec.f_best is not None
    ]
    global_best_fom = None
    global_best_label = None
    global_best_type = None
    if feasible_recs:
        global_best_label, best_rec = max(feasible_recs, key=lambda pair: float(pair[1].f_best))
        global_best_fom = float(best_rec.f_best)
        global_best_type = best_rec.topology.type_id

    anytime_checkpoints: Dict[str, float | None] = {}
    for cp in (30, 60, 90, 120, 150):
        if cp <= len(eval_curve):
            anytime_checkpoints[str(cp)] = eval_curve[cp - 1]
        elif eval_curve and total_budget >= cp:
            anytime_checkpoints[str(cp)] = eval_curve[-1]
    wall_time_s = _time.perf_counter() - t_wall_start
    gp_time_s = float(getattr(optimizer, "_gp_fit_time_s", 0.0))
    llm_expected = replay or (agent_llm is not None) or (bo_llm is not None)
    invalid_reasons: list[str] = []
    if aborted_reason:
        invalid_reasons.append(aborted_reason)
    if budget.n_used != total_budget:
        invalid_reasons.append(f"evals_used_mismatch:{budget.n_used}!={total_budget}")
    if llm_expected:
        if stats["llm_calls"] == 0:
            invalid_reasons.append("no_llm_calls_recorded")
        if stats["llm_api_errors"] > max_api_errors:
            invalid_reasons.append(f"llm_api_errors:{stats['llm_api_errors']}>{max_api_errors}")
        fb_rate = stats["F4_llm_fallbacks"] / max(stats["llm_calls"], 1)
        if stats["llm_calls"] > 0 and fb_rate > max_fallback_rate and stats["F4_llm_fallbacks"] > 1:
            invalid_reasons.append(f"llm_fallback_rate:{fb_rate:.4f}>{max_fallback_rate}")
    summary = {
        "version": "PowerAgent-v2.1",
        "ok": len(invalid_reasons) == 0,
        "invalid_reason": "; ".join(invalid_reasons) if invalid_reasons else None,
        "run_id": run_id,
        "domain": spec.name,
        "seed": seed,
        "protocol": project_context["protocol"],
        "llm_runtime": dict(llm_runtime or {}),
        "prompt_mode": prompt_mode,
        "noise_std": noise_std,
        "topologies_simulated": len(archive),
        "topology_types": [r.topology.type_id for r in archive.records],
        "topology_dims": [r.topology.dim for r in archive.records],
        "topology_signatures": [r.topology.structural_signature for r in archive.records],
        "evals_used": budget.n_used,
        "feasible_evals": max(budget.n_used - stats["F2_solver_failures"] - stats["F3_infeasible_evals"], 0),
        "feasible_run": global_best_fom is not None,
        "global_best_fom": global_best_fom,
        "global_best_label": global_best_label,
        "global_best_type": global_best_type,
        "winner_label": winner_label,
        "winner_f_best": winner.f_best if winner is not None else None,
        "anytime_checkpoints": anytime_checkpoints,
        "best_so_far_curve": [round(v, 6) if v is not None else None for v in eval_curve],
        "timing": {
            "wall_time_s": round(wall_time_s, 4),
            "sim_time_s": round(stats["sim_time_s"], 4),
            "llm_time_s": round(stats["llm_time_s"], 4),
            "gp_time_s": round(gp_time_s, 4),
        },
        "llm_usage": {
            "calls": stats["llm_calls"],
            "cache_hits": stats["cache_hits"],
            "api_calls": stats["llm_calls"] - stats["cache_hits"],
            "api_errors": stats["llm_api_errors"],
            "api_error_rate": round(stats["llm_api_errors"] / max(stats["llm_calls"], 1), 4),
            "prompt_tokens": stats["prompt_tokens"],
            "cached_tokens": stats["cached_tokens"],
            "service_tiers": stats["service_tiers"],
            "completion_tokens": stats["completion_tokens"],
        },
        "failures": {
            "F1_rejected_sketches": stats["F1_rejected_sketches"],
            "F2_solver_failures": stats["F2_solver_failures"],
            "F3_infeasible_evals": stats["F3_infeasible_evals"],
            "F4_llm_fallbacks": stats["F4_llm_fallbacks"],
        },
        "artifacts": {name: path.name for name, path in paths.items()},
        "response_cache": str(cache_path),
    }
    _write_json(paths["topology_archive.json"], archive.to_dict())
    _write_json(paths["run_summary.json"], summary)
    return summary
