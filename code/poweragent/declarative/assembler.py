"""Keyword-to-code assembler for declarative TCAD execution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat
from typing import Any, Dict, List, Mapping

import yaml

from .templates import (
    BO_FEATURE_ASSIGNMENTS,
    BO_PARAMETER_ASSIGNMENTS,
    REQUIRED_SLOTS,
    SWBPY2_SCRIPT_HEADER,
    TEMPLATES,
)
from .validator import validate_bo_spec, validate_tcad_project_spec


@dataclass
class AssembleResult:
    ok: bool
    code: str
    missing_slots: List[str]
    stage: str


@dataclass
class ConfigAssemblyResult:
    """Generated files from one declarative configuration."""

    ok: bool
    files: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def assemble(stage: str, keywords: Dict[str, str]) -> AssembleResult:
    """Assemble TCAD code from keyword dictionary.

    Validates that all required slots are filled, then substitutes into the template.
    """
    if stage not in TEMPLATES:
        return AssembleResult(
            ok=False, code="", missing_slots=[], stage=stage
        )

    required = REQUIRED_SLOTS[stage]
    missing = [slot for slot in required if slot not in keywords]

    if missing:
        return AssembleResult(
            ok=False, code="", missing_slots=missing, stage=stage
        )

    code = TEMPLATES[stage].format(**keywords)
    return AssembleResult(ok=True, code=code, missing_slots=[], stage=stage)


def assemble_project(spec: Dict[str, Dict[str, str]]) -> Dict[str, AssembleResult]:
    """Assemble all stages of a TCAD project from a complete specification."""
    results = {}
    for stage in ["sprocess", "sdevice", "svisual"]:
        if stage in spec:
            results[stage] = assemble(stage, spec[stage])
        else:
            results[stage] = AssembleResult(
                ok=False, code="",
                missing_slots=REQUIRED_SLOTS.get(stage, []),
                stage=stage,
            )
    return results


def load_declarative_spec(path: str | Path) -> Dict[str, Any]:
    """Load one YAML declarative specification without executing project code."""
    spec_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("declarative specification must be a YAML object")
    return payload


def _render_assignments(
    spec: Mapping[str, Any],
    assignments: tuple[tuple[str, str, Any], ...],
) -> str:
    blocks = [
        f"{constant} = {pformat(spec.get(key, default), sort_dicts=False, width=88)}"
        for constant, key, default in assignments
    ]
    return "\n\n".join(blocks) + "\n"


def assemble_bo_configuration(spec: Mapping[str, Any]) -> ConfigAssemblyResult:
    """Render the two static Python data modules required by the BO runner."""
    errors = validate_bo_spec(spec)
    if errors:
        return ConfigAssemblyResult(ok=False, errors=errors)
    return ConfigAssemblyResult(
        ok=True,
        files={
            "config_parameters.py": _render_assignments(
                spec, BO_PARAMETER_ASSIGNMENTS
            ),
            "config_features.py": _render_assignments(
                spec, BO_FEATURE_ASSIGNMENTS
            ),
        },
    )


def assemble_tcad_project(spec: Mapping[str, Any]) -> ConfigAssemblyResult:
    """Render a swbpy2 project-creation bridge from structured tool data."""
    errors = validate_tcad_project_spec(spec)
    if errors:
        return ConfigAssemblyResult(ok=False, errors=errors)

    target = str(Path(str(spec["target_project_dir"])).expanduser().resolve())
    project_name = str(spec["project_name"])
    tools = list(spec["tools"])
    parameters = dict(spec.get("parameters", {}))
    lines = [
        SWBPY2_SCRIPT_HEADER.rstrip(),
        f"project = Project.create({json.dumps(target)}, "
        f"name={json.dumps(project_name)}, traditional=True)",
    ]
    for tool in tools:
        arguments = [
            f"label={json.dumps(str(tool['label']))}",
            f"dbtool={json.dumps(str(tool['dbtool']).lower())}",
        ]
        if tool.get("after"):
            arguments.append(f"after={json.dumps(str(tool['after']))}")
        lines.append(f"project.add_tool({', '.join(arguments)})")
    lines.append("project.save()")

    if parameters:
        first_label = str(tools[0]["label"])
        lines.extend(
            [
                "",
                f"deck = Deck({json.dumps(target)})",
                "tree = deck.getGtree()",
                f"step = max(tree.ToolSteps({json.dumps(first_label)})) + 1",
            ]
        )
        for name, value in parameters.items():
            lines.append(
                "tree.AddParam("
                f"param={json.dumps(str(name))}, "
                f"defValue={json.dumps(str(value))}, "
                "step=step, toSave=False)"
            )
            lines.append("step += 1")
        lines.append("deck.save()")

    filename = f"{project_name}_create_project.py"
    return ConfigAssemblyResult(
        ok=True,
        files={filename: "\n".join(lines) + "\n"},
    )
