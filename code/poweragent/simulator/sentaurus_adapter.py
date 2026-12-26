"""Sentaurus TCAD backend for the paper-facing PowerAgent workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from threading import Lock
from typing import Any, Callable, Dict, List, Mapping

from ..declarative.controllers import CommandResult, SentaurusController
from ..declarative.sentaurus_doe_bridge import RESULT_PREFIX
from ..declarative.sentaurus_ldmos import (
    BASELINE_PARAMETER_BOUNDS,
    BASELINE_PARAMETER_UNITS,
    SENTAURUS_RELEASE,
    assemble_sentaurus_ldmos_bundle,
    default_ldmos_project_spec,
    default_ldmos_stage_spec,
    materialize_sentaurus_bundle,
)
from .interface import Constraints, SimResult, TCADBackend, Topology


BASELINE_TYPE_ID = "SR-LDMOS-SENTAURUS"
BASELINE_STRUCTURE = {
    "resurf_type": "single",
    "field_plate": "none",
    "field_oxide": "STI",
}
REGISTERED_OPERATORS = {
    "add_resurf_region",
    "add_field_plate",
    "replace_field_oxide",
    "segment_drift_region",
    "resize_drift_region",
}


class SentaurusTCAD(TCADBackend):
    """Materialize and execute one SProcess/SDevice/SVisual evaluation."""

    def __init__(
        self,
        work_root: str | Path | None = None,
        *,
        sentaurus_python: str | Path | None = None,
        timeout_seconds: int = 7200,
        execute: bool = False,
        on_evaluation: Callable[[Dict[str, Any]], None] | None = None,
        bv_min: float | None = None,
    ) -> None:
        default_root = Path(__file__).resolve().parents[2] / "var" / "sentaurus"
        self.root = Path(work_root or default_root).expanduser().resolve()
        self.controller = SentaurusController(sentaurus_python=sentaurus_python)
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.execute = bool(execute)
        self.on_evaluation = on_evaluation
        if bv_min is not None and (
            isinstance(bv_min, bool)
            or not isinstance(bv_min, (int, float))
            or not math.isfinite(float(bv_min))
            or float(bv_min) < 0.0
        ):
            raise ValueError("invalid_bv_min")
        self.bv_min = float(bv_min) if bv_min is not None else None
        self.records: List[Dict[str, Any]] = []
        self._record_lock = Lock()

    @staticmethod
    def _baseline_topology(voltage_class: str) -> Topology:
        return Topology(
            name="Single-RESURF silicon LDMOS with no field plate and STI",
            type_id=BASELINE_TYPE_ID,
            voltage_class=voltage_class,
            param_names=list(BASELINE_PARAMETER_BOUNDS),
            param_bounds=dict(BASELINE_PARAMETER_BOUNDS),
            param_units=dict(BASELINE_PARAMETER_UNITS),
            structural_parameters=dict(BASELINE_STRUCTURE),
            structural_signature="single_RESURF|no_field_plate|STI",
            structure_spec={
                "parent_type_id": None,
                "operations": [],
                "classification": dict(BASELINE_STRUCTURE),
            },
        )

    def get_topology(self, type_id: str, voltage_class: str) -> Topology:
        if type_id not in {"SR-LDMOS", BASELINE_TYPE_ID}:
            raise ValueError(f"unknown_sentaurus_topology:{type_id}")
        return self._baseline_topology(voltage_class)

    def materialize_drift_length(
        self,
        drift_length_um: float,
        voltage_class: str,
        existing_signatures: List[str] | tuple[str, ...] | None = None,
    ) -> Topology:
        """Provide the legacy topology-loop baseline hook without adding a BO input."""
        if isinstance(drift_length_um, bool) or not isinstance(
            drift_length_um, (int, float)
        ):
            raise ValueError("invalid_drift_length")
        value = float(drift_length_um)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("invalid_drift_length")
        topology = self._baseline_topology(voltage_class)
        topology.structural_parameters["drift_length_um"] = value
        topology.structure_spec["operations"] = [
            {
                "operator": "resize_drift_region",
                "name": "set_drift_length",
                "settings": {"drift_length_um": value},
                "parameter_changes": [],
            }
        ]
        topology.structural_signature += f"|drift_length_um={value:g}"
        if topology.structural_signature in set(existing_signatures or []):
            raise ValueError(f"duplicate_topology:{topology.structural_signature}")
        return topology

    def available_topologies(self, voltage_class: str) -> List[str]:
        del voltage_class
        return [BASELINE_TYPE_ID]

    def validate_materialized_topology(
        self,
        topology: Topology,
        constraints: Constraints,
    ) -> None:
        """Reject structures that cannot be compiled into the registered decks."""
        if constraints.voltage_class != topology.voltage_class:
            raise ValueError("topology_voltage_class_mismatch")
        operations = topology.structure_spec.get("operations", [])
        if not isinstance(operations, list):
            raise ValueError("topology_operations_must_be_list")
        unsupported = [
            operation.get("operator")
            for operation in operations
            if not isinstance(operation, Mapping)
            or operation.get("operator") not in REGISTERED_OPERATORS
        ]
        if unsupported:
            raise ValueError(f"unsupported_sentaurus_topology_operations:{unsupported}")
        if set(topology.param_names) != set(topology.param_bounds):
            raise ValueError("sentaurus_parameter_schema_mismatch")
        for name, bounds in topology.param_bounds.items():
            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 2
                or not all(isinstance(value, (int, float)) for value in bounds)
                or not float(bounds[0]) < float(bounds[1])
            ):
                raise ValueError(f"invalid_sentaurus_parameter_bounds:{name}")

    def prepare_evaluation(
        self,
        topology: Topology,
        params: Mapping[str, float],
    ) -> dict[str, Any]:
        """Write a complete declarative evaluation bundle without running TCAD."""
        self._validate_parameters(topology, params)
        digest = sha256(
            json.dumps(
                {
                    "topology": topology.structural_signature,
                    "parameters": dict(params),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]
        evaluation_root = self.root / f"evaluation-{digest}"
        project_dir = evaluation_root / "swb"
        project_spec = default_ldmos_project_spec(project_dir, params)
        stage_spec = default_ldmos_stage_spec()
        bundle = assemble_sentaurus_ldmos_bundle(
            project_spec,
            stage_spec,
            topology_spec=topology.structure_spec,
        )
        artifacts = materialize_sentaurus_bundle(
            evaluation_root,
            bundle,
            overwrite=True,
        )
        return {
            "release": SENTAURUS_RELEASE,
            "evaluation_root": evaluation_root,
            "project_dir": project_dir,
            "project_spec": project_spec,
            "stage_spec": stage_spec,
            "artifacts": artifacts,
        }

    def run(self, topology: Topology, params: Dict[str, float]) -> SimResult:
        self._validate_parameters(topology, params)
        if not self.execute:
            raise RuntimeError(
                "sentaurus_execution_disabled; use prepare_evaluation() for dry materialization"
            )
        try:
            prepared = self.prepare_evaluation(topology, params)
            project_dir = Path(prepared["project_dir"])
            created = self.controller.create_project(
                prepared["project_spec"],
                execute=True,
                overwrite_script=True,
                timeout=min(self.timeout_seconds, 600),
            )
            self._require_command(created, "create_project")
            self._install_project_decks(prepared["evaluation_root"], project_dir)
            doe = self.controller.add_parameter_combination(
                project_dir,
                params,
                timeout=min(self.timeout_seconds, 600),
            )
            self._require_command(doe, "add_parameter_combination")
            nodes = self._parse_leaf_nodes(doe.stdout)
            completed = self.controller.run_nodes(
                project_dir,
                nodes,
                timeout=self.timeout_seconds,
            )
            self._require_command(completed, "run_nodes")
            result = self._load_result(
                project_dir / str(prepared["stage_spec"]["result_file"]),
                params,
            )
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            result = SimResult(
                params=dict(params),
                bv=float("nan"),
                rsp=float("nan"),
                fom=float("nan"),
                feasible=False,
                diagnostics={
                    "simulator": "Sentaurus",
                    "release": SENTAURUS_RELEASE,
                    "simulation_failed": True,
                    "simulation_error": f"{type(error).__name__}:{error}",
                },
            )
        self._record(topology, result)
        return result

    @staticmethod
    def _require_command(result: CommandResult, stage: str) -> None:
        if not result.ok:
            detail = result.error or result.stderr[-1000:] or "unknown_failure"
            raise RuntimeError(f"sentaurus_{stage}_failed:{detail}")

    @staticmethod
    def _parse_leaf_nodes(stdout: str) -> list[int]:
        line = next(
            (item for item in stdout.splitlines() if item.startswith(RESULT_PREFIX)),
            None,
        )
        if line is None:
            raise RuntimeError("sentaurus_doe_result_missing")
        payload = json.loads(line.removeprefix(RESULT_PREFIX))
        nodes = payload.get("leaf_nodes")
        if not isinstance(nodes, list) or not nodes:
            raise RuntimeError("sentaurus_doe_leaf_nodes_missing")
        return [int(node) for node in nodes]

    @staticmethod
    def _install_project_decks(bundle_root: Path, project_dir: Path) -> None:
        project_dir.mkdir(parents=True, exist_ok=True)
        for pattern in ("*.cmd", "*.tcl", "poweragent_*.json"):
            for source in Path(bundle_root).glob(pattern):
                shutil.copy2(source, project_dir / source.name)

    def _validate_parameters(
        self,
        topology: Topology,
        params: Mapping[str, float],
    ) -> None:
        if set(params) != set(topology.param_names):
            raise ValueError("continuous_parameters_do_not_match_sentaurus_schema")
        for name in topology.param_names:
            value = params[name]
            lower, upper = topology.param_bounds[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not float(lower) <= float(value) <= float(upper)
            ):
                raise ValueError(f"sentaurus_parameter_out_of_bounds:{name}")

    def _load_result(self, path: Path, params: Mapping[str, float]) -> SimResult:
        if not path.is_file():
            raise RuntimeError(f"sentaurus_result_missing:{path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("sentaurus_result_must_be_object")
        required = {"BV", "Rsp", "surface_field"}
        if not required.issubset(payload):
            raise ValueError(f"sentaurus_result_missing_fields:{sorted(required - set(payload))}")
        bv = float(payload["BV"])
        rsp = float(payload["Rsp"])
        field = [float(value) for value in payload["surface_field"]]
        if not field or rsp <= 0.0:
            raise ValueError("invalid_sentaurus_result_values")
        fom = float(payload.get("FOM", (bv * bv) / (1000.0 * rsp)))
        feasible = bool(payload.get("feasible", True))
        if self.bv_min is not None:
            feasible = feasible and bv >= self.bv_min
        diagnostics = dict(payload.get("diagnostics", {}))
        diagnostics.update(
            {
                "simulator": "Sentaurus",
                "release": SENTAURUS_RELEASE,
                "surface_field_unit": "V/cm",
                "bv_min_V": self.bv_min,
            }
        )
        return SimResult(
            params=dict(params),
            bv=bv,
            rsp=rsp,
            fom=fom,
            efield_profile=field,
            efield_peak=max(abs(value) for value in field),
            feasible=feasible,
            diagnostics=diagnostics,
        )

    def _record(self, topology: Topology, result: SimResult) -> None:
        with self._record_lock:
            record = {
                "evaluation": len(self.records) + 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "simulator": "Sentaurus",
                "release": SENTAURUS_RELEASE,
                "topology": topology.type_id,
                "structural_signature": topology.structural_signature,
                "structure_spec": topology.structure_spec,
                "parameters": result.params,
                "BV_V": result.bv,
                "Rsp_mohm_cm2": result.rsp,
                "FOM_MW_cm2": result.fom,
                "feasible": result.feasible,
                "diagnostics": result.diagnostics,
            }
            self.records.append(record)
        if self.on_evaluation is not None:
            self.on_evaluation(record)


__all__ = [
    "BASELINE_STRUCTURE",
    "BASELINE_TYPE_ID",
    "SentaurusTCAD",
]
