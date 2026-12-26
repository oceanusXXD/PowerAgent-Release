"""Domain-agnostic interface bridging heterogeneous design problems to PowerAgent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..simulator.interface import SimResult, Topology


@dataclass(frozen=True)
class DomainSpec:
    """Declarative metadata describing a scientific/engineering design domain."""

    name: str
    objective_name: str
    objective_direction: str  # "maximize" (all adapters return maximization-oriented fom)
    domain_knowledge: str
    diagnostic_description: str
    operators: Tuple[str, ...] = ()
    homogeneous_dimension: bool = False


def make_domain_topology(
    *,
    name: str,
    type_id: str,
    domain_name: str,
    param_bounds: Mapping[str, Tuple[float, float]],
    param_units: Mapping[str, str] | None = None,
    structural_parameters: Mapping[str, Any] | None = None,
    structure_spec: Mapping[str, Any] | None = None,
) -> Topology:
    """Construct a Topology compatible with PaperOptimizer and TopologyArchive."""
    names = list(param_bounds.keys())
    bounds = {k: (float(v[0]), float(v[1])) for k, v in param_bounds.items()}
    units = {k: (param_units or {}).get(k, "unitless") for k in names}
    return Topology(
        name=name,
        type_id=type_id,
        voltage_class=domain_name,
        param_names=names,
        param_bounds=bounds,
        structural_parameters=dict(structural_parameters or {}),
        structural_signature=f"{domain_name}:{type_id}",
        structure_spec=dict(structure_spec or {"type_id": type_id}),
        param_units=units,
    )


class DomainAdapter:
    """Abstract base class for heterogeneous-space benchmark simulators."""

    spec: DomainSpec

    def __init__(self) -> None:
        self.eval_count = 0
        self.records: List[Dict[str, Any]] = []

    def candidate_topologies(self) -> List[Topology]:
        """Return the ordered shared pool of heterogeneous candidate structures."""
        raise NotImplementedError

    def baseline_topology(self) -> Topology:
        """Return the starting baseline structure T1."""
        return self.candidate_topologies()[0]

    def oracle_topology(self) -> Topology:
        """Return the privileged reference topology (override per simulator domain)."""
        candidates = self.candidate_topologies()
        return candidates[-1] if len(candidates) > 1 else candidates[0]

    def constraints_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable hard constraint metadata for prompts and configs."""
        return {"domain": self.spec.name, "objective": self.spec.objective_name}

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        """Return normalized constraint margins g_c >= 0 (feasible iff all >= 0).

        Used by diagnostic-guided constrained BO inside PLMABO. Domains that do not
        override this return an empty dict and PLMABO falls back to standard targets.
        """
        del diagnostics
        return {}

    def render_domain_context(self, prompt_mode: str = "full") -> str:
        """Render per-benchmark DomainPromptSpec text under the chosen ablation mode."""
        from ..llm.domain_prompts import render_domain_prompt

        return render_domain_prompt(
            self.spec.name,
            fallback_knowledge=self.spec.domain_knowledge,
            mode=prompt_mode,
        )

    @classmethod
    def check_environment(cls) -> Dict[str, Any]:
        """Report whether external simulator dependencies and data are available."""
        return {"domain": cls.__name__, "ready": True, "install_hint": "built-in"}

    def instantiate_declarative_topology(self, spec: Mapping[str, Any]) -> Topology:
        """Optional hook for constructing a Topology directly from declarative JSON."""
        raise NotImplementedError(f"declarative_instantiation_not_implemented:{self.spec.name}")

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        """Return registered operator -> canonical simulator parameter template mapping."""
        return {}

    def materialize_topology(
        self,
        topology: Topology,
        sketch: Mapping[str, Any],
    ) -> Topology:
        """Bind active registered operators to canonical simulator parameter names & bounds.

        Prevents LLM sketches with empty `parameter_changes` or invented parameter names
        from locking newly added hardware/features at hardcoded defaults or dead dimensions.
        """
        del sketch
        templates = self.operator_templates()
        if not templates:
            return topology
        spec_map = topology.structure_spec if isinstance(topology.structure_spec, Mapping) else {}
        all_ops = list(spec_map.get("operations", []))
        delta_ops = list(spec_map.get("delta_operations", []))
        if delta_ops:
            parent_op_names = {
                str(op.get("operator", ""))
                for op in all_ops[: max(0, len(all_ops) - len(delta_ops))]
                if isinstance(op, Mapping)
            }
            added_op_names = [
                str(op.get("operator", ""))
                for op in delta_ops
                if isinstance(op, Mapping)
            ]
            dup = sorted({op for op in added_op_names if op in parent_op_names})
            if dup:
                raise ValueError(f"duplicate_active_operator:{','.join(dup)}")
            if len(set(added_op_names)) < len(added_op_names):
                raise ValueError("duplicate_operator_within_sketch")
        base = self.baseline_topology()
        canon_names = list(base.param_names)
        canon_bounds = {k: (float(v[0]), float(v[1])) for k, v in base.param_bounds.items()}
        canon_units = dict(base.param_units)
        ops = all_ops
        for op in ops:
            if not isinstance(op, Mapping):
                continue
            tmpl = templates.get(str(op.get("operator", "")))
            if not tmpl:
                continue
            for ch in tmpl.get("parameter_changes", []):
                pname = str(ch.get("name", ""))
                action = str(ch.get("action", "add"))
                if not pname:
                    continue
                if action == "add":
                    lo, hi = ch["bounds"]
                    if pname not in canon_bounds:
                        canon_names.append(pname)
                    canon_bounds[pname] = (float(lo), float(hi))
                    canon_units[pname] = str(ch.get("unit", "unitless"))
                elif action == "update" and pname in canon_bounds:
                    lo, hi = ch["bounds"]
                    canon_bounds[pname] = (float(lo), float(hi))
                    canon_units[pname] = str(ch.get("unit", canon_units.get(pname, "unitless")))
                elif action == "remove" and pname in canon_bounds:
                    canon_names.remove(pname)
                    canon_bounds.pop(pname, None)
                    canon_units.pop(pname, None)
        # Preserve valid LLM bound refinements only when clamped inside physical bounds
        llm_bounds = topology.param_bounds or {}
        for pname in canon_names:
            phys_lo, phys_hi = canon_bounds[pname]
            if pname in llm_bounds:
                cand_lo, cand_hi = float(llm_bounds[pname][0]), float(llm_bounds[pname][1])
                cl_lo = max(phys_lo, min(cand_lo, phys_hi))
                cl_hi = min(phys_hi, max(cand_hi, phys_lo))
                if cl_lo < cl_hi:
                    canon_bounds[pname] = (cl_lo, cl_hi)
        topology.param_names = canon_names
        topology.param_bounds = canon_bounds
        topology.param_units = canon_units
        return topology

    def validate_materialized_topology(
        self,
        topology: Topology,
        constraints: Any = None,
    ) -> None:
        """Optional domain-level check invoked before accepting a materialized topology."""
        del constraints
        if topology.dim < 1:
            raise ValueError("topology_requires_at_least_one_bo_parameter")

    def sample_random_valid_sketch(
        self,
        parent: Topology,
        rng: np.random.Generator,
        explored_signatures: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        """Optional equal-frequency random valid operator sketch for D2->Random Valid Op ablation."""
        del parent, rng, explored_signatures
        return None

    def get_topology(self, type_id: str, voltage_class: str = "") -> Topology:
        """TCADBackend-compatible lookup by type_id."""
        del voltage_class
        for topo in self.candidate_topologies():
            if topo.type_id == type_id:
                return topo
        raise KeyError(f"unknown_topology:{type_id}")

    def available_topologies(self, voltage_class: str = "") -> List[str]:
        """TCADBackend-compatible topology listing."""
        del voltage_class
        return [topo.type_id for topo in self.candidate_topologies()]

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        """Evaluate continuous parameters inside a given structure."""
        raise NotImplementedError

    def run(self, topology: Topology, params: Dict[str, float]) -> SimResult:
        """PaperOptimizer-compatible simulator entry point."""
        self.eval_count += 1
        result = self.evaluate(topology, params)
        self.records.append(
            {
                "evaluation": self.eval_count,
                "topology": topology.type_id,
                "dim": topology.dim,
                "fom": result.fom,
                "feasible": result.feasible,
            }
        )
        return result
