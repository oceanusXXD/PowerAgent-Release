"""Validation for declarative TCAD operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from .templates import ALLOWED_SENTARUS_TOOL_KEYS, ALLOWED_SENTARUS_TOOLS


def validate_param_bounds(params: Dict[str, float],
                          bounds: Dict[str, Tuple[float, float]]) -> List[str]:
    """Check that all parameters are within their declared bounds.

    Returns list of violation messages (empty if all valid).
    """
    violations = []
    for name, value in params.items():
        if name in bounds:
            lo, hi = bounds[name]
            if value < lo or value > hi:
                violations.append(
                    f"{name}={value:.4g} out of bounds [{lo:.4g}, {hi:.4g}]"
                )
    return violations


def validate_slot_types(keywords: Dict[str, str],
                        expected_types: Dict[str, type] = None) -> List[str]:
    """Validate that slot values are strings (basic type check)."""
    violations = []
    for key, value in keywords.items():
        if not isinstance(value, str):
            violations.append(f"Slot '{key}' must be a string, got {type(value).__name__}")
    return violations


def validate_bo_spec(spec: Mapping[str, Any]) -> List[str]:
    """Validate the static BO configuration consumed by the fixed runner."""
    violations: List[str] = []
    parameters = spec.get("parameters")
    if not isinstance(parameters, list) or not parameters:
        violations.append("parameters must be a non-empty list")
    else:
        names = set()
        for index, parameter in enumerate(parameters):
            prefix = f"parameters[{index}]"
            if not isinstance(parameter, Mapping):
                violations.append(f"{prefix} must be an object")
                continue
            name = parameter.get("name")
            role = parameter.get("role")
            if not isinstance(name, str) or not name:
                violations.append(f"{prefix}.name must be a non-empty string")
            elif name in names:
                violations.append(f"duplicate parameter name: {name}")
            else:
                names.add(name)
            if role not in {"optimize", "fixed"}:
                violations.append(f"{prefix}.role must be optimize or fixed")
            elif role == "optimize":
                bounds = parameter.get("range")
                if (
                    not isinstance(bounds, list)
                    or len(bounds) != 2
                    or not all(isinstance(value, (int, float)) for value in bounds)
                    or bounds[0] >= bounds[1]
                ):
                    violations.append(
                        f"{prefix}.range must be an increasing numeric pair"
                    )
            elif "value" not in parameter:
                violations.append(f"{prefix}.value is required for fixed parameters")

    tasks = spec.get("simulation_tasks")
    if not isinstance(tasks, list) or not tasks:
        violations.append("simulation_tasks must be a non-empty list")
    else:
        for index, task in enumerate(tasks):
            prefix = f"simulation_tasks[{index}]"
            if not isinstance(task, Mapping):
                violations.append(f"{prefix} must be an object")
                continue
            for key in ("name", "result_pattern", "x_col", "y_col"):
                if not isinstance(task.get(key), str) or not task.get(key):
                    violations.append(f"{prefix}.{key} must be a non-empty string")

    objective = spec.get("primary_objective")
    registry = spec.get("feature_registry")
    if not isinstance(objective, str) or not objective:
        violations.append("primary_objective must be a non-empty string")
    if not isinstance(registry, Mapping) or not registry:
        violations.append("feature_registry must be a non-empty object")
    elif objective and objective not in registry:
        violations.append("primary_objective must exist in feature_registry")

    for key in ("simulation_config", "bo_run_config"):
        if not isinstance(spec.get(key), Mapping) or not spec.get(key):
            violations.append(f"{key} must be a non-empty object")
    return violations


def validate_tcad_project_spec(spec: Mapping[str, Any]) -> List[str]:
    """Validate a declarative Sentaurus Workbench project specification."""
    violations: List[str] = []
    target_text = spec.get("target_project_dir")
    project_name = spec.get("project_name")
    if not isinstance(target_text, str) or not target_text:
        violations.append("target_project_dir must be a non-empty string")
    if not isinstance(project_name, str) or not project_name:
        violations.append("project_name must be a non-empty string")
    if (
        isinstance(target_text, str)
        and target_text
        and isinstance(project_name, str)
        and project_name
        and Path(target_text).expanduser().name != project_name
    ):
        violations.append("project_name must match target_project_dir basename")

    tools = spec.get("tools")
    if not isinstance(tools, list) or not tools:
        violations.append("tools must be a non-empty list")
    else:
        labels = set()
        for index, tool in enumerate(tools):
            prefix = f"tools[{index}]"
            if not isinstance(tool, Mapping):
                violations.append(f"{prefix} must be an object")
                continue
            unknown = set(tool) - ALLOWED_SENTARUS_TOOL_KEYS
            if unknown:
                violations.append(
                    f"{prefix} has unsupported keys: {sorted(unknown)}"
                )
            label = tool.get("label")
            dbtool = str(tool.get("dbtool", "")).lower()
            earlier_labels = set(labels)
            if not isinstance(label, str) or not label:
                violations.append(f"{prefix}.label must be a non-empty string")
            elif label in labels:
                violations.append(f"duplicate tool label: {label}")
            else:
                labels.add(label)
            if dbtool not in ALLOWED_SENTARUS_TOOLS:
                violations.append(f"{prefix}.dbtool is unsupported: {dbtool}")
            after = tool.get("after")
            if after is not None and after not in earlier_labels:
                violations.append(
                    f"{prefix}.after must reference an earlier tool label"
                )

    parameters = spec.get("parameters", {})
    if not isinstance(parameters, Mapping):
        violations.append("parameters must be an object")
    return violations
