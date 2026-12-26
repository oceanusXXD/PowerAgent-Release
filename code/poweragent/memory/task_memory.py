"""Per-run task memory: tracks topology archive, decisions, and budget within a single run."""

from __future__ import annotations

from typing import Any, Dict, List

from ..outer_agent.budget import BudgetManager
from ..outer_agent.topology_archive import TopologyArchive


class TaskMemory:
    """Per-run memory context for LLM decision prompts."""

    def __init__(self, budget: BudgetManager, archive: TopologyArchive):
        self.budget = budget
        self.archive = archive
        self.decision_log: List[Dict[str, Any]] = []
        self.project_context: Dict[str, Any] = {}

    def record_decision(self, round_idx: int, d1: dict, d2: tuple, d3: int,
                        reasoning: str = ""):
        self.decision_log.append({
            "round": round_idx,
            "d1_estimates": d1,
            "d2": {"explore": d2[0], "sketch": d2[1]},
            "d3_gate": d3,
            "reasoning": reasoning,
        })

    def set_context(self, key: str, value: Any):
        self.project_context[key] = value

    def get_context_summary(self) -> str:
        """Serialized context for LLM prompts."""
        lines = [
            f"Budget: {self.budget.remaining}/{self.budget.N_max} remaining",
            f"Topologies explored: {len(self.archive)}",
        ]
        if self.archive.records:
            best = max(
                (r.f_best for r in self.archive.records if r.f_best is not None),
                default=0.0,
            )
            lines.append(f"Best FOM across all topologies: {best:.3f}")
        if self.decision_log:
            last = self.decision_log[-1]
            lines.append(
                f"Last decision (round {last['round']}): "
                f"explore={last['d2']['explore']}, gate={last['d3_gate']}"
            )
        return "\n".join(lines)
