"""Validate and atomically materialize a compositional D2 topology sketch."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import re
from typing import Any, Iterable, Mapping, Optional

from ..simulator.interface import Constraints, TCADBackend, Topology


TOPOLOGY_OPERATORS = {
    "add_resurf_region",
    "add_field_plate",
    "replace_field_oxide",
    "segment_drift_region",
    "resize_drift_region",
}
PARAMETER_ACTIONS = {"add", "update", "remove"}


def normalize_topology_sketch(
    sketch: Mapping[str, Any] | None,
    *,
    allowed_operators: Iterable[str] | None = None,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Validate D2's operation DSL and return a JSON-safe normalized sketch."""
    if not isinstance(sketch, Mapping):
        return None, "sketch_must_be_object"
    operator_set = (
        set(allowed_operators) if allowed_operators is not None else TOPOLOGY_OPERATORS
    )
    expected = {
        "parent_type_id",
        "topology_name",
        "operations",
        "rationale",
        "defects_addressed",
    }
    required = {
        "parent_type_id",
        "topology_name",
        "operations",
        "rationale",
    }
    sketch_keys = set(sketch)
    if (sketch_keys - expected) or not required.issubset(sketch_keys):
        return None, "sketch_fields_do_not_match_schema"
    parent_type_id = sketch.get("parent_type_id")
    topology_name = sketch.get("topology_name")
    rationale = sketch.get("rationale")
    for value, error in (
        (parent_type_id, "parent_type_id_must_be_non_empty"),
        (topology_name, "topology_name_must_be_non_empty"),
        (rationale, "rationale_must_be_non_empty"),
    ):
        if not isinstance(value, str) or not value.strip():
            return None, error
    defects = sketch.get("defects_addressed")
    if defects is None or defects == []:
        defects = [rationale.strip()[:120]]
    elif (
        not isinstance(defects, list)
        or any(not isinstance(item, str) or not item.strip() for item in defects)
    ):
        return None, "defects_addressed_must_be_non_empty_strings"
    operations = sketch.get("operations")
    if not isinstance(operations, list) or not operations:
        return None, "operations_must_be_non_empty_list"

    normalized_operations = []
    changed_parameters: set[str] = set()
    for operation_index, operation in enumerate(operations):
        if not isinstance(operation, Mapping):
            return None, f"operations[{operation_index}]_must_be_object"
        if set(operation) != {"operator", "name", "settings", "parameter_changes"}:
            return None, f"operations[{operation_index}]_fields_do_not_match_schema"
        operator = operation.get("operator")
        name = operation.get("name")
        settings = operation.get("settings")
        parameter_changes = operation.get("parameter_changes")
        if operator not in operator_set:
            return None, f"operations[{operation_index}]_operator_not_supported"
        if not isinstance(name, str) or not name.strip():
            return None, f"operations[{operation_index}]_name_must_be_non_empty"
        if not isinstance(settings, Mapping) or not settings:
            return None, f"operations[{operation_index}]_settings_must_be_non_empty_object"
        if not isinstance(parameter_changes, list):
            return None, f"operations[{operation_index}]_parameter_changes_must_be_list"
        try:
            normalized_settings = json.loads(
                json.dumps(dict(settings), allow_nan=False, sort_keys=True)
            )
        except (TypeError, ValueError):
            return None, f"operations[{operation_index}]_settings_must_be_finite_json"

        normalized_changes = []
        for change_index, change in enumerate(parameter_changes):
            prefix = f"operations[{operation_index}].parameter_changes[{change_index}]"
            if not isinstance(change, Mapping):
                return None, f"{prefix}_must_be_object"
            if set(change) != {"action", "name", "bounds", "unit"}:
                return None, f"{prefix}_fields_do_not_match_schema"
            action = change.get("action")
            parameter_name = change.get("name")
            bounds = change.get("bounds")
            unit = change.get("unit")
            if action not in PARAMETER_ACTIONS:
                return None, f"{prefix}_action_not_supported"
            if not isinstance(parameter_name, str) or not parameter_name.strip():
                return None, f"{prefix}_name_must_be_non_empty"
            parameter_name = parameter_name.strip()
            if parameter_name in changed_parameters:
                return None, f"duplicate_parameter_change:{parameter_name}"
            changed_parameters.add(parameter_name)
            if action == "remove":
                if bounds is not None or unit is not None:
                    return None, f"{prefix}_remove_requires_null_bounds_and_unit"
                normalized_bounds = None
                normalized_unit = None
            else:
                if (
                    not isinstance(bounds, list)
                    or len(bounds) != 2
                    or any(type(value) not in {int, float} for value in bounds)
                ):
                    return None, f"{prefix}_bounds_must_be_numeric_pair"
                lower, upper = float(bounds[0]), float(bounds[1])
                if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                    return None, f"{prefix}_bounds_must_be_finite_and_increasing"
                if not isinstance(unit, str) or not unit.strip():
                    return None, f"{prefix}_unit_must_be_non_empty"
                normalized_bounds = [lower, upper]
                normalized_unit = unit.strip()
            normalized_changes.append(
                {
                    "action": action,
                    "name": parameter_name,
                    "bounds": normalized_bounds,
                    "unit": normalized_unit,
                }
            )
        normalized_operations.append(
            {
                "operator": operator,
                "name": name.strip(),
                "settings": normalized_settings,
                "parameter_changes": normalized_changes,
            }
        )

    return {
        "parent_type_id": parent_type_id.strip(),
        "topology_name": topology_name.strip(),
        "operations": normalized_operations,
        "rationale": rationale.strip(),
        "defects_addressed": [item.strip() for item in defects],
    }, None


class TopologyMaterializer:
    """Compile D2 operations into structure, parameter space, and BO config.

    Structural edits and parameter migrations are applied as one transaction.
    The resulting ``Topology`` is the only object consumed by the next BO probe.
    """

    def __init__(
        self,
        simulator: TCADBackend | Any,
        *,
        allowed_operators: Iterable[str] | None = None,
    ):
        self.simulator = simulator
        spec_ops = getattr(getattr(simulator, "spec", None), "operators", None)
        if allowed_operators is not None:
            self.allowed_operators = set(allowed_operators)
        elif spec_ops:
            self.allowed_operators = set(spec_ops)
        else:
            self.allowed_operators = set(TOPOLOGY_OPERATORS)
        self.last_record: dict[str, Any] = {}

    def materialize(
        self,
        sketch: Mapping[str, Any] | None,
        parent_topology: Topology,
        voltage_class: str,
        constraints: Constraints,
        explored_signatures: list[str] | None = None,
    ) -> Optional[Topology]:
        record: dict[str, Any] = {
            "sketch": dict(sketch) if isinstance(sketch, Mapping) else sketch,
            "status": "rejected",
            "error": None,
        }
        self.last_record = record
        normalized, error = normalize_topology_sketch(
            sketch,
            allowed_operators=self.allowed_operators,
        )
        if error is not None:
            record["error"] = error
            return None
        assert normalized is not None
        if normalized["parent_type_id"] != parent_topology.type_id:
            record["error"] = "parent_type_id_does_not_match_current_topology"
            return None
        try:
            topology = self._compile(
                normalized,
                parent_topology,
                voltage_class,
                constraints,
                explored_signatures or [],
            )
        except (TypeError, ValueError) as error:
            record["error"] = str(error)
            return None
        record.update(
            {
                "status": "accepted",
                "error": None,
                "structural_signature": topology.structural_signature,
                "topology_type": topology.type_id,
                "operations": normalized["operations"],
                "parameter_space": topology.param_bounds,
                "bo_config": topology.bo_config,
            }
        )
        return topology

    def _compile(
        self,
        sketch: dict[str, Any],
        parent: Topology,
        voltage_class: str,
        constraints: Constraints,
        explored_signatures: list[str],
    ) -> Topology:
        operations = sketch["operations"]
        if self._is_drift_length_only(operations):
            builder = getattr(self.simulator, "materialize_drift_length", None)
            if builder is None:
                raise ValueError("backend_has_no_drift_length_materializer")
            topology = builder(
                float(operations[0]["settings"]["drift_length_um"]),
                voltage_class,
                existing_signatures=tuple(explored_signatures),
            )
            inherited_operations = list(
                parent.structure_spec.get("operations", [])
                if isinstance(parent.structure_spec, Mapping)
                else []
            )
            topology.structure_spec = {
                "parent_type_id": parent.type_id,
                "parent_signature": parent.structural_signature,
                "operations": inherited_operations + list(operations),
                "delta_operations": list(operations),
            }
            topology.bo_config = self.build_bo_config(topology, constraints)
            return topology

        param_names = list(parent.param_names)
        param_bounds = dict(parent.param_bounds)
        param_units = dict(parent.param_units)
        for operation in operations:
            for change in operation["parameter_changes"]:
                name = change["name"]
                action = change["action"]
                if action == "add":
                    if name in param_bounds:
                        raise ValueError(f"parameter_already_exists:{name}")
                    param_names.append(name)
                    param_bounds[name] = tuple(change["bounds"])
                    param_units[name] = change["unit"]
                elif action == "update":
                    if name not in param_bounds:
                        raise ValueError(f"parameter_does_not_exist:{name}")
                    param_bounds[name] = tuple(change["bounds"])
                    param_units[name] = change["unit"]
                else:
                    if name not in param_bounds:
                        raise ValueError(f"parameter_does_not_exist:{name}")
                    param_names.remove(name)
                    param_bounds.pop(name)
                    param_units.pop(name, None)
        if not param_names:
            raise ValueError("topology_requires_at_least_one_bo_parameter")

        inherited_operations = list(
            parent.structure_spec.get("operations", [])
            if isinstance(parent.structure_spec, Mapping)
            else []
        )
        cumulative_operations = inherited_operations + list(operations)
        structure_spec: dict[str, Any] = {
            **{
                k: v
                for k, v in (parent.structure_spec or {}).items()
                if k not in {"parent_type_id", "parent_signature", "operations", "delta_operations"}
            },
            "parent_type_id": parent.type_id,
            "parent_signature": parent.structural_signature,
            "operations": cumulative_operations,
            "delta_operations": list(operations),
        }
        digest = sha256(
            json.dumps(structure_spec, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:12]
        signature = f"{parent.structural_signature or parent.type_id}|ops={digest}"
        if signature in set(explored_signatures):
            raise ValueError(f"duplicate_topology:{signature}")
        slug = re.sub(r"[^A-Za-z0-9]+", "-", sketch["topology_name"]).strip("-")
        topology = Topology(
            name=sketch["topology_name"],
            type_id=f"{slug or 'D2-topology'}-{digest[:6]}",
            voltage_class=voltage_class,
            param_names=param_names,
            param_bounds=param_bounds,
            structural_parameters=dict(parent.structural_parameters),
            structural_signature=signature,
            structure_spec=structure_spec,
            param_units=param_units,
        )
        hook = getattr(self.simulator, "materialize_topology", None)
        if hook is not None:
            topology = hook(topology, sketch)
        topology.bo_config = self.build_bo_config(topology, constraints)
        validator = getattr(self.simulator, "validate_materialized_topology", None)
        if validator is not None:
            validator(topology, constraints)
        return topology

    @staticmethod
    def _is_drift_length_only(operations: list[dict[str, Any]]) -> bool:
        return (
            len(operations) == 1
            and operations[0]["operator"] == "resize_drift_region"
            and set(operations[0]["settings"]) == {"drift_length_um"}
            and not operations[0]["parameter_changes"]
        )

    @staticmethod
    def build_bo_config(topology: Topology, constraints: Constraints | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(constraints, Mapping):
            constraint_cfg = dict(constraints)
            primary_obj = str(constraint_cfg.pop("primary_objective", "FOM"))
        elif hasattr(constraints, "bv_min") and getattr(constraints, "bv_min", None) is not None and not (
            getattr(constraints, "additional", None) and "domain_constraints" in constraints.additional
        ):
            constraint_cfg = {"BV": f">={constraints.bv_min}"}
            primary_obj = "FOM"
        else:
            additional = dict(getattr(constraints, "additional", None) or {})
            constraint_cfg = dict(additional.get("domain_constraints", additional))
            primary_obj = str(additional.get("primary_objective", "FOM"))
        return {
            "parameters": [
                {
                    "name": name,
                    "role": "optimize",
                    "range": list(topology.param_bounds[name]),
                    "unit": topology.param_units.get(name, "unspecified"),
                }
                for name in topology.param_names
            ],
            "parameter_order": list(topology.param_names),
            "dimension": topology.dim,
            "primary_objective": primary_obj,
            "constraints": constraint_cfg,
        }
