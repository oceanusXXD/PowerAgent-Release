"""Topology archive: stores records from all probed topologies."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import json
import math
from typing import Any, Dict, List, Optional

from ..optimizer import OptimizationHistory
from ..simulator.interface import Topology


@dataclass
class TopologyRecord:
    """R_i = (T_i, Theta_i, H_i, f_i_best, Z_i, d_i) from the paper."""
    topology: Topology
    history: OptimizationHistory
    f_best: Optional[float]
    surface_fields: List[List[float]]
    dim: int
    potential_estimate: Optional[float] = None
    decisions: Dict[str, Any] = field(default_factory=dict)

    @property
    def type_id(self) -> str:
        return self.topology.type_id

    @property
    def voltage_class(self) -> str:
        return self.topology.voltage_class


class TopologyArchive:
    """Archive A of all probed topologies."""

    def __init__(self):
        self.records: List[TopologyRecord] = []

    def append(self, record: TopologyRecord):
        self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> TopologyRecord:
        return self.records[idx]

    def select_winner(self, potential_estimates: Dict[int, float]) -> TopologyRecord:
        """T* = argmax v_hat_j(n_rem) among archived topologies."""
        expected_indices = set(range(len(self.records)))
        if set(potential_estimates) != expected_indices:
            return self._fallback_selection()
        for index, estimate in potential_estimates.items():
            if not math.isfinite(estimate):
                return self._fallback_selection()
            observed_best = self.records[index].f_best
            if observed_best is not None and estimate < observed_best:
                return self._fallback_selection()
        best_idx = max(potential_estimates, key=potential_estimates.get)
        return self.records[best_idx]

    def _fallback_selection(self) -> TopologyRecord:
        """Fallback: select topology with best observed f_best."""
        best_record = None
        best_fom = float("-inf")
        for r in self.records:
            if r.f_best is not None and r.f_best > best_fom:
                best_fom = r.f_best
                best_record = r
        return best_record if best_record else self.records[0]

    def summary(self) -> str:
        """Return the complete archive as one JSON line for decision prompts."""
        return self.prompt_json()

    def evidence_payload(self) -> Dict[str, Any]:
        """Serialize every simulator-backed observation used by D1 and D2."""
        records = []
        for index, record in enumerate(self.records):
            observations = record.history.prompt_records()
            records.append(
                {
                    "archive_index": index,
                    "topology": self._topology_payload(record.topology),
                    "parameter_space": {
                        "names": list(record.topology.param_names),
                        "bounds": record.topology.param_bounds,
                        "dimension": record.dim,
                    },
                    "observations": observations,
                    "fom_trajectory": [
                        observation.get("fom") for observation in observations
                    ],
                    "feasibility_trajectory": [
                        observation.get("feasible") for observation in observations
                    ],
                    "feasible_fom_trajectory": [
                        observation.get("fom")
                        for observation in observations
                        if observation.get("feasible")
                    ],
                    "infeasible_fom_trajectory": [
                        observation.get("fom")
                        for observation in observations
                        if not observation.get("feasible")
                    ],
                    "surface_field_evolution": record.surface_fields,
                    "f_best": record.f_best,
                    "n_evals": record.history.n_evals,
                    "potential_estimate": record.potential_estimate,
                    "decisions": record.decisions,
                }
            )
        return self._json_safe({"schema_version": 2, "records": records})

    def prompt_json(self) -> str:
        """Return strict, compact JSON suitable for an audited LLM request."""
        return json.dumps(
            self.evidence_payload(),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    def decision_prompt_payload(self, max_obs_per_topology: int = 30) -> Dict[str, Any]:
        """Trimmed archive payload for D1/D2 prompts (omits bloated bo_config and nested traces)."""
        records = []
        for index, record in enumerate(self.records):
            if hasattr(record.history, "compact_prompt_records"):
                observations = record.history.compact_prompt_records(max_obs_per_topology)
            else:
                observations = record.history.prompt_records()
            topo_payload = self._topology_payload(record.topology)
            topo_payload.pop("bo_config", None)
            raw_dec = record.decisions if isinstance(record.decisions, dict) else {}
            compact_dec = {
                k: raw_dec[k]
                for k in ("action", "d2_explore", "d1_estimates")
                if k in raw_dec
            }
            all_obs = record.history.prompt_records()
            records.append(
                {
                    "archive_index": index,
                    "topology": topo_payload,
                    "parameter_space": {
                        "names": list(record.topology.param_names),
                        "bounds": record.topology.param_bounds,
                        "dimension": record.dim,
                    },
                    "observations": observations,
                    "fom_trajectory": [obs.get("fom") for obs in all_obs],
                    "feasibility_trajectory": [obs.get("feasible") for obs in all_obs],
                    "feasible_fom_trajectory": [
                        obs.get("fom") for obs in all_obs if obs.get("feasible")
                    ],
                    "infeasible_fom_trajectory": [
                        obs.get("fom") for obs in all_obs if not obs.get("feasible")
                    ],
                    "surface_field_evolution": [
                        obs.get("surface_field", []) for obs in observations
                    ],
                    "f_best": record.f_best,
                    "n_evals": record.history.n_evals,
                    "potential_estimate": record.potential_estimate,
                    "decisions": compact_dec,
                }
            )
        return self._json_safe({"schema_version": 2, "records": records})

    def decision_prompt_json(self, max_obs_per_topology: int = 30) -> str:
        """Compact JSON representation of the trimmed D1/D2 prompt archive."""
        return json.dumps(
            self.decision_prompt_payload(max_obs_per_topology=max_obs_per_topology),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @staticmethod
    def _round_compact(value: Any, sig: int = 4) -> Any:
        if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return None
            if value == 0.0:
                return 0.0
            return float(f"{value:.{sig}g}")
        if isinstance(value, dict):
            return {str(k): TopologyArchive._round_compact(v, sig) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [TopologyArchive._round_compact(v, sig) for v in value]
        return value

    def compact_domain_prompt_json(
        self,
        *,
        allowed_operators: Optional[List[str]] = None,
        include_diagnostics: bool = True,
        max_obs_per_topology: int = 30,
        margin_fn: Any = None,
    ) -> str:
        """Token-lean, append-friendly D1/D2 archive JSON with explicit per-topology summary.

        Eliminates duplicated surface_field/trajectory arrays and rounds floats to 4 sig figs
        so prompts stay ~3-4x smaller and keep cache-friendly chronological order.
        """
        allowed = list(allowed_operators or [])
        records_out = []
        explored_op_sets = []
        for index, record in enumerate(self.records):
            topo = record.topology
            spec_map = topo.structure_spec if isinstance(topo.structure_spec, dict) else {}
            active_ops = sorted({
                str(op.get("operator", ""))
                for op in spec_map.get("operations", [])
                if isinstance(op, dict) and op.get("operator")
            })
            explored_op_sets.append(active_ops)
            untried_ops = [op for op in allowed if op not in active_ops]
            all_obs = list(record.history.observations)
            n_evals = len(all_obs)
            feas_obs = [o for o in all_obs if o.feasible and math.isfinite(o.fom)]
            init5_feas = [o.fom for o in all_obs[:5] if o.feasible and math.isfinite(o.fom)]
            recent5_feas = [o.fom for o in all_obs[-5:] if o.feasible and math.isfinite(o.fom)]
            best_obs = max(feas_obs, key=lambda o: o.fom) if feas_obs else None

            closest_infeas = None
            if include_diagnostics and margin_fn is not None:
                infeas_candidates = []
                for o in all_obs:
                    if not o.feasible and isinstance(o.diagnostics, dict) and not o.diagnostics.get("solver_failed"):
                        ms = margin_fn(o.diagnostics)
                        if ms:
                            viol = sum(max(0.0, -float(v)) for v in ms.values())
                            infeas_candidates.append((viol, o.fom, ms, o.diagnostics))
                if infeas_candidates:
                    infeas_candidates.sort(key=lambda t: t[0])
                    v0, f0, m0, d0 = infeas_candidates[0]
                    closest_infeas = {
                        "total_norm_violation": self._round_compact(v0),
                        "raw_fom_infeasible": self._round_compact(f0),
                        "margins": self._round_compact(m0),
                        "diag": self._round_compact(d0),
                    }

            summary: Dict[str, Any] = {
                "n_evals": n_evals,
                "n_feas": len(feas_obs),
                "fr": self._round_compact(len(feas_obs) / max(n_evals, 1)),
                "f_best": self._round_compact(record.f_best),
                "init5_best": self._round_compact(max(init5_feas)) if init5_feas else None,
                "recent5_best": self._round_compact(max(recent5_feas)) if recent5_feas else None,
                "active_operators": active_ops,
                "untried_operators": untried_ops,
            }
            if best_obs is not None:
                summary["best_feasible_params"] = self._round_compact(best_obs.params)
                if include_diagnostics:
                    summary["best_feasible_diag"] = self._round_compact(best_obs.diagnostics)
            elif closest_infeas is not None:
                summary["closest_infeasible"] = closest_infeas
            elif include_diagnostics and all_obs:
                summary["sample_infeas_diag"] = self._round_compact(all_obs[0].diagnostics)

            # Representative compact rows (top-5 feasible + most recent tail, chronological)
            if n_evals <= max_obs_per_topology:
                sel_indices = list(range(n_evals))
            else:
                keep = set(range(min(5, n_evals)))
                if feas_obs:
                    top_i = sorted(
                        (i for i, o in enumerate(all_obs) if o.feasible and math.isfinite(o.fom)),
                        key=lambda i: all_obs[i].fom,
                        reverse=True,
                    )[:8]
                    keep.update(top_i)
                for i in range(n_evals - 1, -1, -1):
                    if len(keep) >= max_obs_per_topology:
                        break
                    keep.add(i)
                sel_indices = sorted(keep)

            rows = []
            for i in sel_indices:
                o = all_obs[i]
                row: Dict[str, Any] = {
                    "i": i,
                    "p": self._round_compact(o.params),
                    "f": self._round_compact(o.fom),
                    "ok": 1 if o.feasible else 0,
                }
                if include_diagnostics and o.diagnostics:
                    d_trim = {k: v for k, v in o.diagnostics.items() if k != "topology_ops"}
                    row["d"] = self._round_compact(d_trim)
                rows.append(row)

            records_out.append({
                "archive_index": index,
                "type_id": topo.type_id,
                "dim": record.dim,
                "parent_type_id": spec_map.get("parent_type_id"),
                "summary": summary,
                "obs": rows,
            })
        payload = self._json_safe({
            "explored_operator_sets": explored_op_sets,
            "records": records_out,
        })
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    @classmethod
    def _topology_payload(cls, topology: Topology) -> Dict[str, Any]:
        if is_dataclass(topology):
            return cls._json_safe(asdict(topology))
        return cls._json_safe(
            {
                "name": topology.name,
                "type_id": topology.type_id,
                "voltage_class": topology.voltage_class,
                "param_names": topology.param_names,
                "param_bounds": topology.param_bounds,
            }
        )

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_safe(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def to_dict(self) -> Dict[str, Any]:
        return self.evidence_payload()
