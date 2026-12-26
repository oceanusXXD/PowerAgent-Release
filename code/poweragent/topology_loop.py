"""Auditable TCAD topology loop implementing the paper's D1--D3 policy."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, Mapping
from zipfile import ZIP_DEFLATED, ZipFile

from .inner_optimizer.workspace_adapter import CANONICAL_MODULE_PATH, PaperOptimizer
from .llm.audit import AuditedLLMClient
from .outer_agent.budget import BudgetManager
from .outer_agent.decisions import DecisionChain
from .outer_agent.materialize import TopologyMaterializer
from .outer_agent.topology_archive import TopologyArchive, TopologyRecord
from .simulator.interface import Constraints, Topology


AGENT_CODE_ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY_SKILL_PATH = AGENT_CODE_ROOT / "skills" / "ldmos-topology" / "SKILL.md"
SENTAURUS_SKILL_PATH = AGENT_CODE_ROOT / "skills" / "sentaurus" / "SKILL.md"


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


def _load_topology_knowledge(paths: tuple[Path, ...] | None = None) -> str:
    parts = []
    for path in paths or (TOPOLOGY_SKILL_PATH, SENTAURUS_SKILL_PATH):
        if path.is_file():
            parts.append(path.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def _write_project_specification(
    llm: AuditedLLMClient,
    project_context: Mapping[str, Any],
    topology_knowledge: str,
) -> str:
    prompt = (
        "PROJECT_SPECIFICATION\n"
        "Write one concise development design specification from the immutable "
        "context below. State the objective, constraints, topology-specific BO "
        "parameters, compositional topology operations, D1/D2/D3 policy, "
        "shared evaluation budget, and audit records. Do not invent a result and do "
        "not turn the topology knowledge into a frozen candidate catalogue.\n"
        f"PROJECT_CONTEXT={json.dumps(project_context, ensure_ascii=False)}\n"
        f"TOPOLOGY_KNOWLEDGE={topology_knowledge}"
    )
    result = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are the PowerAgent specification writer. Preserve the "
                    "provided execution protocol exactly."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    specification = result.text.strip()
    if not specification:
        raise RuntimeError("empty_project_specification")
    return specification


def _write_memory_bundle(
    output_dir: Path,
    evidence_files: Mapping[str, Path],
    *,
    simulator_name: str,
    paper_evidence: bool,
    execution_entry: Path,
    simulator_source: Path,
    skill_paths: tuple[Path, ...],
) -> Path:
    bundle_path = output_dir / "memory_bundle.zip"
    collected_evidence = {
        path.relative_to(output_dir).as_posix(): path
        for path in output_dir.rglob("*")
        if path.is_file() and path != bundle_path
    }
    for name, path in evidence_files.items():
        if path.is_file():
            collected_evidence.setdefault(name, path)
    sources = {
        f"source/agent-code/{execution_entry.name}": execution_entry,
        "source/agent-code/poweragent/topology_loop.py": Path(__file__).resolve(),
        "source/agent-code/poweragent/inner_optimizer/workspace_adapter.py": (
            AGENT_CODE_ROOT
            / "poweragent"
            / "inner_optimizer"
            / "workspace_adapter.py"
        ),
        "source/agent-code/poweragent/llm/audit.py": (
            AGENT_CODE_ROOT / "poweragent" / "llm" / "audit.py"
        ),
        "source/agent-code/poweragent/llm/scripted.py": (
            AGENT_CODE_ROOT / "poweragent" / "llm" / "scripted.py"
        ),
        "source/agent-code/poweragent/outer_agent/budget.py": (
            AGENT_CODE_ROOT / "poweragent" / "outer_agent" / "budget.py"
        ),
        "source/agent-code/poweragent/outer_agent/decisions.py": (
            AGENT_CODE_ROOT / "poweragent" / "outer_agent" / "decisions.py"
        ),
        "source/agent-code/poweragent/outer_agent/materialize.py": (
            AGENT_CODE_ROOT / "poweragent" / "outer_agent" / "materialize.py"
        ),
        "source/agent-code/poweragent/outer_agent/topology_archive.py": (
            AGENT_CODE_ROOT
            / "poweragent"
            / "outer_agent"
            / "topology_archive.py"
        ),
        "source/agent-code/poweragent/llm/prompts.py": (
            AGENT_CODE_ROOT / "poweragent" / "llm" / "prompts.py"
        ),
        f"source/agent-code/poweragent/simulator/{simulator_source.name}": simulator_source,
        "source/agent-code/poweragent/simulator/interface.py": (
            AGENT_CODE_ROOT / "poweragent" / "simulator" / "interface.py"
        ),
        "source/optimization/LLM_BO/paper_optimizers.py": CANONICAL_MODULE_PATH,
        "source/agent-code/scripts/sentaurus_bridge.py": (
            AGENT_CODE_ROOT / "scripts" / "sentaurus_bridge.py"
        ),
        "source/agent-code/poweragent/declarative/sentaurus_ldmos.py": (
            AGENT_CODE_ROOT / "poweragent" / "declarative" / "sentaurus_ldmos.py"
        ),
        "source/agent-code/poweragent/declarative/sentaurus_doe_bridge.py": (
            AGENT_CODE_ROOT / "poweragent" / "declarative" / "sentaurus_doe_bridge.py"
        ),
        "source/agent-code/poweragent/declarative/controllers.py": (
            AGENT_CODE_ROOT / "poweragent" / "declarative" / "controllers.py"
        ),
    }
    for skill_directory in (path.parent for path in skill_paths):
        if not skill_directory.is_dir():
            continue
        for path in skill_directory.rglob("*"):
            if path.is_file():
                relative = path.relative_to(AGENT_CODE_ROOT)
                sources[f"source/agent-code/{relative.as_posix()}"] = path
    sources = {name: path for name, path in sources.items() if path.is_file()}
    manifest = {
        "schema_version": 1,
        "purpose": f"Execution evidence for the {simulator_name} D1-D3 topology loop",
        "paper_evidence": paper_evidence,
        "execution_entry": f"source/agent-code/{execution_entry.name}",
        "canonical_algorithm_source": (
            "source/optimization/LLM_BO/paper_optimizers.py"
        ),
        "evidence": sorted(collected_evidence),
        "source_snapshots": sorted(sources),
    }
    with ZipFile(bundle_path, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )
        for name, path in collected_evidence.items():
            bundle.write(path, f"evidence/{name}")
        for archive_name, path in sources.items():
            bundle.write(path, archive_name)
    return bundle_path


def _sentaurus_simulator(simulator_root: Path, *, bv_min: float | None = None, on_evaluation: Callable[..., Any] | None = None):
    from .simulator.sentaurus_adapter import SentaurusTCAD

    return SentaurusTCAD(
        simulator_root,
        bv_min=bv_min,
        on_evaluation=on_evaluation,
    )


def run_topology_loop(
    *,
    simulator_root: Path,
    output_dir: Path,
    agent_llm: Any,
    bo_llm: Any,
    total_budget: int = 150,
    n_brief: int = 30,
    n_full_min: int = 30,
    n_init: int = 5,
    baseline_drift_length_um: float = 5.0,
    voltage_class: str = "120V",
    bv_min: float = 120.0,
    seed: int = 42,
    pool_size: int = 256,
    top_k: int = 6,
    max_materialization_attempts: int = 3,
    llm_runtime: Mapping[str, Any] | None = None,
    simulator_factory: Callable[..., Any] = _sentaurus_simulator,
    optimizer_factory: Callable[..., Any] = PaperOptimizer,
    simulator_name: str = "Sentaurus",
    baseline_type_id: str | None = None,
    project_context_override: Mapping[str, Any] | None = None,
    topology_knowledge_paths: tuple[Path, ...] | None = None,
    paper_evidence: bool = False,
    execution_entry: Path | None = None,
    simulator_source: Path | None = None,
) -> Dict[str, Any]:
    """Run the minimal complete hierarchy and persist every decision artifact."""
    if (
        total_budget < 1
        or n_brief < 1
        or n_full_min < 1
        or n_init < 1
        or n_init >= n_brief
        or total_budget < n_brief + n_full_min
    ):
        raise ValueError("invalid_shared_budget_protocol")
    if max_materialization_attempts < 1:
        raise ValueError("max_materialization_attempts_must_be_positive")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "project_context.json": output_dir / "project_context.json",
        "specification.md": output_dir / "specification.md",
        "evaluations.jsonl": output_dir / "evaluations.jsonl",
        "bo_decision_log.jsonl": output_dir / "bo_decision_log.jsonl",
        "llm_audit.jsonl": output_dir / "llm_audit.jsonl",
        "budget.json": output_dir / "budget.json",
        "budget_ledger.jsonl": output_dir / "budget_ledger.jsonl",
        "topology_archive.json": output_dir / "topology_archive.json",
        "outer_decisions.jsonl": output_dir / "outer_decisions.jsonl",
        "materialization_log.jsonl": output_dir / "materialization_log.jsonl",
        "state.json": output_dir / "state.json",
        "run_summary.json": output_dir / "run_summary.json",
    }
    for name, path in paths.items():
        if name.endswith(".jsonl"):
            path.write_text("", encoding="utf-8")

    budget = BudgetManager(
        N_max=total_budget,
        n_brief=n_brief,
        n_full_min=n_full_min,
    )
    skill_paths = topology_knowledge_paths or (
        TOPOLOGY_SKILL_PATH,
        SENTAURUS_SKILL_PATH,
    )
    topology_knowledge = _load_topology_knowledge(skill_paths)
    run_id = output_dir.name
    started_at = datetime.now(timezone.utc).isoformat()
    project_context = {
        "schema_version": 1,
        "run_id": run_id,
        "purpose": "paper-aligned Sentaurus topology optimization",
        "objective": "maximize feasible FOM = BV^2 / Rsp",
        "constraint": {"voltage_class": voltage_class, "BV_min_V": bv_min},
        "simulator": simulator_name,
        "baseline": {
            "label": "T1",
            "device": "single-RESURF silicon LDMOS",
            "RESURF_type": "single",
            "field_plate": "none",
            "field_oxide": "STI",
            "parameter_count": 7,
        },
        "topology_factor": None,
        "bo_parameters": [
            "DND1",
            "END1",
            "DND2",
            "END2",
            "DND3",
            "END3",
            "YPoly",
        ],
        "budget": {
            "N_max": total_budget,
            "n_brief": n_brief,
            "n_full_min": n_full_min,
            "brief_initialization": f"{n_init} LHS",
            "brief_plmabo": f"{n_brief - n_init} sequential BO evaluations",
            "final_refinement": "all remaining evaluations",
        },
        "outer_policy": {
            "D1": (
                "final feasible FOM if every remaining evaluation is assigned "
                "to final BO on each simulated topology"
            ),
            "D2": (
                "compositional topology operations with atomic parameter-space "
                "and BO-configuration migration"
            ),
            "D3": "I[n_rem >= n_brief + n_full_min]",
            "replacement_attempts": max_materialization_attempts,
        },
        "llm_runtime": dict(llm_runtime or {}),
    }
    if project_context_override:
        for key, value in project_context_override.items():
            if value is None:
                project_context.pop(key, None)
            else:
                project_context[key] = value
    _write_json(paths["project_context.json"], project_context)
    _write_json(paths["budget.json"], budget.to_dict())

    state_lock = Lock()
    current = {"phase": "project_specification", "topology_label": None}
    state: Dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "running",
        "phase": current["phase"],
        "started_at": started_at,
        "completed_at": None,
        "project_context": project_context,
        "specification": None,
        "budget": budget.to_dict(),
        "evaluations": [],
        "bo_decisions": [],
        "outer_decisions": [],
        "materializations": [],
        "llm_audits": [],
        "archive": {"records": []},
        "winner": None,
    }

    def persist_state() -> None:
        state["phase"] = current["phase"]
        state["budget"] = budget.to_dict()
        _write_json(paths["state.json"], state)

    persist_state()

    def record_evaluation(record: Dict[str, Any]) -> None:
        with state_lock:
            budget.consume(1)
            enriched = {
                **record,
                "run_id": run_id,
                "phase": current["phase"],
                "topology_label": current["topology_label"],
            }
            state["evaluations"].append(enriched)
            _append_jsonl(paths["evaluations.jsonl"], enriched)
            ledger = {
                "event": "evaluation_consumed",
                "evaluation": budget.n_used,
                "phase": current["phase"],
                "topology_label": current["topology_label"],
                **budget.to_dict(),
            }
            _append_jsonl(paths["budget_ledger.jsonl"], ledger)
            _write_json(paths["budget.json"], budget.to_dict())
            persist_state()

    def record_bo_decision(record: Dict[str, Any]) -> None:
        with state_lock:
            enriched = {
                **record,
                "run_id": run_id,
                "phase": current["phase"],
                "topology_label": current["topology_label"],
            }
            state["bo_decisions"].append(enriched)
            _append_jsonl(paths["bo_decision_log.jsonl"], enriched)
            persist_state()

    def record_audit(record: Dict[str, Any]) -> None:
        with state_lock:
            enriched = {
                **record,
                "run_id": run_id,
                "phase": current["phase"],
                "topology_label": current["topology_label"],
            }
            state["llm_audits"].append(enriched)
            persist_state()

    audited_agent_llm = AuditedLLMClient(
        agent_llm,
        paths["llm_audit.jsonl"],
        actor="outer_agent",
        on_audit=record_audit,
        context_provider=lambda: {
            "run_id": run_id,
            "phase": current["phase"],
            "topology_label": current["topology_label"],
        },
    )
    audited_bo_llm = AuditedLLMClient(
        bo_llm,
        paths["llm_audit.jsonl"],
        actor="bo_policy",
        on_audit=record_audit,
        context_provider=lambda: {
            "run_id": run_id,
            "phase": current["phase"],
            "topology_label": current["topology_label"],
        },
    )

    simulator = simulator_factory(
        simulator_root,
        bv_min=bv_min,
        on_evaluation=record_evaluation,
    )
    constraints = Constraints(bv_min=bv_min, voltage_class=voltage_class)
    decisions = DecisionChain(
        audited_agent_llm,
        n_brief=n_brief,
        n_full_min=n_full_min,
    )
    materializer = TopologyMaterializer(simulator)
    archive = TopologyArchive()
    optimizer = optimizer_factory(
        simulator,
        audited_bo_llm,
        policy="plmabo",
        pool_size=pool_size,
        top_k=top_k,
        n_init=n_init,
        seed=seed,
        initial_design="lhs",
        initial_workers=1,
        on_decision=record_bo_decision,
    )

    try:
        specification = _write_project_specification(
            audited_agent_llm,
            project_context,
            topology_knowledge,
        )
        state["specification"] = specification
        paths["specification.md"].write_text(specification + "\n", encoding="utf-8")
        persist_state()

        if baseline_type_id is None:
            baseline = simulator.materialize_drift_length(
                baseline_drift_length_um,
                constraints.voltage_class,
                existing_signatures=(),
            )
        else:
            baseline = simulator.get_topology(
                baseline_type_id,
                constraints.voltage_class,
            )
        if not baseline.structure_spec:
            baseline.structure_spec = {
                "parent_type_id": None,
                "operations": [],
            }
        baseline.bo_config = materializer.build_bo_config(baseline, constraints)
        current_topology: Topology = baseline
        explored_signatures: list[str] = []
        round_index = 1

        while True:
            label = f"T{round_index}"
            current.update({"phase": "brief_probe", "topology_label": label})
            history = optimizer.run_probe(current_topology, n_brief)
            record = TopologyRecord(
                topology=current_topology,
                history=history,
                f_best=history.f_best,
                surface_fields=history.get_surface_fields(),
                dim=current_topology.dim,
            )
            archive.append(record)
            explored_signatures.append(current_topology.structural_signature)
            topology_dir = output_dir / "topologies" / label
            _write_json(topology_dir / "topology.json", current_topology.to_dict())
            _write_json(
                topology_dir / "structure_spec.json",
                current_topology.structure_spec,
            )
            _write_json(topology_dir / "bo_config.json", current_topology.bo_config)
            _write_json(topology_dir / "probe_bo_history.json", history.to_dict())
            _write_json(topology_dir / "bo_history.json", history.to_dict())
            state["archive"] = archive.to_dict()
            _write_json(paths["topology_archive.json"], state["archive"])
            persist_state()

            n_rem = budget.remaining
            current["phase"] = "outer_decision"
            v_hat = decisions.d1_potential_estimation(
                archive,
                n_rem,
                constraints=constraints,
            )
            d1_trace = dict(decisions.last_d1_trace)
            d2_attempts = []
            rejection_feedback = ""
            q_i = 0
            sketch: Mapping[str, Any] | None = None
            for attempt in range(1, max_materialization_attempts + 1):
                q_i, sketch = decisions.d2_topology_proposal(
                    archive,
                    v_hat,
                    n_rem,
                    constraints=constraints,
                    topology_knowledge=topology_knowledge,
                    rejection_feedback=rejection_feedback,
                )
                attempt_record: Dict[str, Any] = {
                    "attempt": attempt,
                    "d2_explore": q_i,
                    "d2_sketch": sketch,
                    "rejection_feedback": rejection_feedback or None,
                    "decision_trace": dict(decisions.last_d2_trace),
                }
                d2_attempts.append(attempt_record)
                if q_i == 0:
                    break
                b_i = decisions.d3_budget_gate(n_rem)
                if b_i == 0:
                    break
                new_topology = materializer.materialize(
                    sketch,
                    current_topology,
                    constraints.voltage_class,
                    constraints,
                    explored_signatures,
                )
                materialization_record = {
                    "round": round_index,
                    "topology_label": label,
                    "parent_topology_label": label,
                    "candidate_topology_label": (
                        f"T{round_index + 1}"
                        if materializer.last_record.get("status") == "accepted"
                        else None
                    ),
                    "attempt": attempt,
                    **materializer.last_record,
                }
                state["materializations"].append(materialization_record)
                _append_jsonl(
                    paths["materialization_log.jsonl"],
                    materialization_record,
                )
                attempt_record["materialization"] = materializer.last_record
                if new_topology is not None:
                    break
                rejection_feedback = str(
                    materializer.last_record.get("error")
                    or "materialization_rejected"
                )
            else:
                new_topology = None

            b_i = decisions.d3_budget_gate(n_rem)
            action = "EXPLORE"
            if q_i == 0:
                action = "STOP_D2"
                new_topology = None
            elif b_i == 0:
                action = "STOP_D3"
                new_topology = None
            elif new_topology is None:
                action = "STOP_MATERIALIZATION"

            decision_record = {
                "round": round_index,
                "topology_label": label,
                "topology_type": current_topology.type_id,
                "structural_signature": current_topology.structural_signature,
                "f_best": record.f_best,
                "n_rem": n_rem,
                "d1_estimates": v_hat,
                "d1_trace": d1_trace,
                "d2_explore": q_i,
                "d2_sketch": sketch,
                "d2_attempts": d2_attempts,
                "d3_gate": b_i,
                "action": action,
            }
            record.decisions = decision_record
            state["outer_decisions"].append(decision_record)
            _append_jsonl(paths["outer_decisions.jsonl"], decision_record)
            state["archive"] = archive.to_dict()
            _write_json(paths["topology_archive.json"], state["archive"])
            persist_state()
            if action != "EXPLORE":
                break
            current_topology = new_topology
            round_index += 1

        current.update({"phase": "final_selection", "topology_label": None})
        winner = archive.select_winner(v_hat)
        winner_index = archive.records.index(winner)
        winner_label = f"T{winner_index + 1}"
        current.update({"phase": "final_refinement", "topology_label": winner_label})
        refinement_evaluations = budget.remaining
        final_history = optimizer.resume_refinement(
            winner.topology,
            winner.history,
            refinement_evaluations,
        )
        winner.history = final_history
        winner.f_best = final_history.f_best
        winner.surface_fields = final_history.get_surface_fields()
        _write_json(
            output_dir / "topologies" / winner_label / "bo_history.json",
            final_history.to_dict(),
        )
        selection_record = {
            "action": "SELECT_AND_REFINE",
            "winner_label": winner_label,
            "winner_topology": winner.topology.type_id,
            "winner_signature": winner.topology.structural_signature,
            "final_d1_estimates": v_hat,
            "final_d1_trace": d1_trace,
            "selection_source": "last_in_loop_d1",
            "refinement_evaluations": refinement_evaluations,
        }
        state["outer_decisions"].append(selection_record)
        _append_jsonl(paths["outer_decisions.jsonl"], selection_record)
        state["archive"] = archive.to_dict()
        feasible_records = [
            (f"T{idx + 1}", rec)
            for idx, rec in enumerate(archive.records)
            if rec.f_best is not None
        ]
        if feasible_records:
            global_label, global_rec = max(
                feasible_records, key=lambda pair: float(pair[1].f_best)
            )
            global_best_payload = {
                "topology_label": global_label,
                "topology_type": global_rec.topology.type_id,
                "structural_signature": global_rec.topology.structural_signature,
                "f_best": global_rec.f_best,
            }
        else:
            global_best_payload = {
                "topology_label": None,
                "topology_type": None,
                "structural_signature": None,
                "f_best": None,
            }
        state["global_best"] = global_best_payload
        state["winner"] = {
            **selection_record,
            "f_best": winner.f_best,
            "global_best_fom": global_best_payload["f_best"],
            "global_best_topology": global_best_payload["topology_label"],
            "history_evaluations": winner.history.n_evals,
        }
        state["status"] = "completed"
        current["phase"] = "complete"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(paths["topology_archive.json"], state["archive"])
        persist_state()
    except Exception as error:
        state["status"] = "failed"
        current["phase"] = "failed"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        state["error"] = f"{type(error).__name__}:{error}"
        persist_state()
        raise

    if budget.n_used != total_budget:
        raise RuntimeError(
            f"budget_evaluation_count_mismatch:expected={total_budget},actual={budget.n_used}"
        )
    summary = {
        "ok": True,
        "paper_evidence": paper_evidence,
        "run_id": run_id,
        "protocol": {
            "N_max": total_budget,
            "n_brief": n_brief,
            "n_full_min": n_full_min,
            "brief_split": f"{n_init} LHS + {n_brief - n_init} PLMABO",
            "policy": "plmabo",
        },
        "topologies_simulated": len(archive),
        "topology_signatures": [
            item.topology.structural_signature for item in archive.records
        ],
        "outer_decisions": len(state["outer_decisions"]),
        "winner": state["winner"],
        "global_best": state["global_best"],
        "budget": budget.to_dict(),
        "llm_runtime": dict(llm_runtime or {}),
        "artifacts": {name: str(path) for name, path in paths.items()},
        "memory_bundle": str(output_dir / "memory_bundle.zip"),
        "canonical_algorithm_source": str(CANONICAL_MODULE_PATH),
    }
    _write_json(paths["run_summary.json"], summary)
    _write_memory_bundle(
        output_dir,
        paths,
        simulator_name=simulator_name,
        paper_evidence=paper_evidence,
        execution_entry=(execution_entry or (AGENT_CODE_ROOT / "run_sentaurus_topology_loop.py")),
        simulator_source=(
            simulator_source
            or (AGENT_CODE_ROOT / "poweragent" / "simulator" / "sentaurus_adapter.py")
        ),
        skill_paths=skill_paths,
    )
    return summary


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
    inner_policy: str = "plmabo",
    pool_size: int = 256,
    top_k: int = 6,
    llm_interval: int = 1,
    merge_a1_a2: bool = False,
    kernel_type: str = "matern52",
    n_restarts_optimizer: int = 0,
    d1_mode: str = "full",
    d2_mode: str = "llm",
    enable_d3: bool = True,
    resume_history: bool = True,
    prompt_mode: str = "full",
    noise_std: float = 0.0,
    start_topology: Topology | None = None,
    max_materialization_attempts: int = 3,
    max_api_errors: int = 0,
    max_consecutive_api_errors: int = 3,
    max_fallback_rate: float = 0.10,
    llm_runtime: Mapping[str, Any] | None = None,
    write_spec: bool = False,
) -> Dict[str, Any]:
    """Domain-agnostic D1--D3 hierarchical loop supporting all 10 benchmarks and ablations."""
    import time as _time
    import numpy as _np

    from .inner_optimizer.workspace_adapter import OptimizationHistory

    t_wall_start = _time.perf_counter()
    if total_budget < 1 or n_brief < 1 or n_init < 2:
        raise ValueError("invalid_domain_budget_protocol")
    if d2_mode != "disabled" and (n_full_min < 0 or total_budget < min(n_brief, total_budget)):
        raise ValueError("invalid_domain_budget_reserve")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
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
            stats["llm_time_s"] += float(record.get("latency_ms", 0.0)) / 1000.0
            usage = record.get("usage") or {}
            stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            stats["cached_tokens"] += int(usage.get("cached_tokens", 0) or 0)
            if record.get("status") == "ok":
                raw = record["response"]["raw"] or {}
                tier = raw.get("service_tier") or "unreported"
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
        AuditedLLMClient(
            agent_llm,
            paths["llm_audit.jsonl"],
            actor="outer_agent",
            on_audit=record_audit,
            context_provider=lambda: {"run_id": run_id, **current},
        )
        if agent_llm is not None
        else None
    )
    audited_bo_llm = (
        AuditedLLMClient(
            bo_llm,
            paths["llm_audit.jsonl"],
            actor="bo_policy",
            on_audit=record_audit,
            context_provider=lambda: {"run_id": run_id, **current},
        )
        if bo_llm is not None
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
            "inner_policy": inner_policy,
            "pool_size": pool_size,
            "top_k": top_k,
            "llm_interval": llm_interval,
            "merge_a1_a2": merge_a1_a2,
            "kernel_type": kernel_type,
            "n_restarts_optimizer": n_restarts_optimizer,
            "d1_mode": d1_mode,
            "d2_mode": d2_mode,
            "enable_d3": enable_d3,
            "resume_history": resume_history,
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
        d1_mode=d1_mode,
        d2_mode=d2_mode,
        enable_d3=enable_d3,
        seed=seed,
        margin_fn=getattr(domain, "constraint_margins", None),
    )
    materializer = TopologyMaterializer(
        domain,
        allowed_operators=spec.operators if spec.operators else None,
    )
    archive = TopologyArchive()
    optimizer = PaperOptimizer(
        wrapped_domain,
        audited_bo_llm,
        policy=inner_policy,
        pool_size=pool_size,
        top_k=top_k,
        n_init=n_init,
        seed=seed,
        initial_design="lhs",
        initial_workers=1,
        domain_context=bo_context,
        llm_interval=llm_interval,
        merge_a1_a2=merge_a1_a2,
        kernel_type=kernel_type,
        n_restarts_optimizer=n_restarts_optimizer,
        noise_std=noise_std,
        on_decision=_record_bo_decision,
    )

    if write_spec and audited_agent_llm is not None and d2_mode != "disabled":
        _write_project_specification(audited_agent_llm, project_context, domain_context_text)

    baseline = start_topology if start_topology is not None else domain.baseline_topology()
    if not baseline.structure_spec:
        baseline.structure_spec = {"parent_type_id": None, "operations": []}
    baseline.bo_config = materializer.build_bo_config(baseline, constraints)
    current_topology = baseline
    explored_signatures: list[str] = []
    random_op_rng = _np.random.default_rng(seed + 7919)
    round_index = 1
    v_hat: Dict[int, float] = {}

    aborted_reason: str | None = None
    try:
        while budget.remaining > 0:
            label = f"T{round_index}"
            current.update({"phase": "brief_probe", "topology_label": label})
            probe_evals = min(min(n_brief, total_budget), budget.remaining)
            if d2_mode == "disabled":
                probe_evals = budget.remaining
            history = optimizer.run_probe(current_topology, probe_evals)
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
            if n_rem <= 0 or d2_mode == "disabled":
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
            elif d2_mode == "random_op":
                action = "STOP_D2"
                for attempt in range(1, max_materialization_attempts + 1):
                    sketch = domain.sample_random_valid_sketch(
                        current_topology,
                        random_op_rng,
                        explored_signatures,
                    )
                    if sketch is None:
                        action = "STOP_D2"
                        break
                    q_i = 1
                    candidate_topo = materializer.materialize(
                        sketch,
                        current_topology,
                        spec.name,
                        constraints,
                        explored_signatures,
                    )
                    if candidate_topo is not None and uses_op_templates and _active_op_set(candidate_topo) in explored_op_sets:
                        dup_err = f"duplicate_operator_set:{sorted(_active_op_set(candidate_topo))}"
                        materializer.last_record["status"] = "rejected"
                        materializer.last_record["error"] = dup_err
                        candidate_topo = None
                    mat_rec = {"round": round_index, "attempt": attempt, **materializer.last_record}
                    _append_jsonl(paths["materialization_log.jsonl"], mat_rec)
                    if candidate_topo is not None:
                        new_topology = candidate_topo
                        action = "EXPLORE"
                        break
                    stats["F1_rejected_sketches"] += 1
                    action = "STOP_MATERIALIZATION"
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
                "d1_mode": d1_mode,
                "d2_mode": d2_mode,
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
            if resume_history:
                final_history = optimizer.resume_refinement(winner.topology, winner.history, ref_evals)
            else:
                cold_history = OptimizationHistory()
                final_history = optimizer.run_probe(winner.topology, ref_evals)
                for obs in winner.history.observations:
                    cold_history.observations.append(obs)
                cold_history.observations.extend(final_history.observations)
                cold_history.decision_log.extend(final_history.decision_log)
                final_history = cold_history
            winner.history = final_history
            winner.f_best = final_history.f_best
            winner.surface_fields = final_history.get_surface_fields()
            _append_jsonl(
                paths["outer_decisions.jsonl"],
                {
                    "action": "SELECT_AND_REFINE",
                    "winner_label": winner_label,
                    "winner_topology": winner.topology.type_id,
                    "resume_history": resume_history,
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
    llm_expected = (agent_llm is not None) or (bo_llm is not None)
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
        "artifacts": {name: str(path) for name, path in paths.items()},
    }
    _write_json(paths["topology_archive.json"], archive.to_dict())
    _write_json(paths["run_summary.json"], summary)
    return summary
