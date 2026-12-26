"""Paper-facing declarative Sentaurus bundle for silicon LDMOS evaluations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from .assembler import ConfigAssemblyResult, assemble_tcad_project


SENTAURUS_RELEASE = "W-2024.09-SP1"
REQUIRED_STAGE_FIELDS = {
    "device",
    "structure_tool",
    "structure_suffix",
    "breakdown_tool",
    "on_state_tool",
    "visual_tool",
    "contacts",
    "gate_bias_v",
    "breakdown_sweep_v",
    "on_state_drain_v",
    "threads",
    "result_file",
}

BASELINE_PARAMETER_BOUNDS = {
    "DND1": (1.0, 15.0),
    "END1": (100.0, 1000.0),
    "DND2": (1.0, 15.0),
    "END2": (100.0, 1000.0),
    "DND3": (1.0, 15.0),
    "END3": (100.0, 1000.0),
    "YPoly": (2.0, 6.0),
}

BASELINE_PARAMETER_UNITS = {
    "DND1": "1e12 cm^-2",
    "END1": "keV",
    "DND2": "1e12 cm^-2",
    "END2": "keV",
    "DND3": "1e12 cm^-2",
    "END3": "keV",
    "YPoly": "um",
}


def default_ldmos_stage_spec() -> dict[str, Any]:
    """Return the bounded stage declaration used by the appendix contract."""
    return {
        "device": "LDMOS",
        "structure_tool": "process",
        "structure_suffix": "fps",
        "breakdown_tool": "bv",
        "on_state_tool": "onstate",
        "visual_tool": "visual",
        "contacts": {
            "source": "Source",
            "drain": "Drain",
            "gate": "Gate",
        },
        "gate_bias_v": 5.0,
        "breakdown_sweep_v": 400.0,
        "on_state_drain_v": 0.1,
        "threads": 4,
        "result_file": "poweragent_result.json",
    }


def default_ldmos_project_spec(
    target_project_dir: str | Path,
    parameters: Mapping[str, float],
) -> dict[str, Any]:
    """Return the ordered SProcess/SDevice/SVisual SWB declaration."""
    target = Path(target_project_dir).expanduser().resolve()
    return {
        "target_project_dir": str(target),
        "project_name": target.name,
        "tools": [
            {"label": "process", "dbtool": "sprocess"},
            {"label": "bv", "dbtool": "sdevice", "after": "process"},
            {"label": "onstate", "dbtool": "sdevice", "after": "bv"},
            {"label": "visual", "dbtool": "svisual", "after": "onstate"},
        ],
        "parameters": dict(parameters),
    }


def validate_ldmos_stage_spec(spec: Mapping[str, Any]) -> list[str]:
    """Validate the compact stage declaration before rendering any deck."""
    errors: list[str] = []
    if set(spec) != REQUIRED_STAGE_FIELDS:
        missing = sorted(REQUIRED_STAGE_FIELDS - set(spec))
        unknown = sorted(set(spec) - REQUIRED_STAGE_FIELDS)
        if missing:
            errors.append(f"missing stage fields: {missing}")
        if unknown:
            errors.append(f"unsupported stage fields: {unknown}")

    for key in (
        "device",
        "structure_tool",
        "structure_suffix",
        "breakdown_tool",
        "on_state_tool",
        "visual_tool",
        "result_file",
    ):
        if not isinstance(spec.get(key), str) or not str(spec.get(key)).strip():
            errors.append(f"{key} must be a non-empty string")

    contacts = spec.get("contacts")
    if not isinstance(contacts, Mapping) or set(contacts) != {
        "source",
        "drain",
        "gate",
    }:
        errors.append("contacts must define source, drain, and gate")
    elif any(not isinstance(value, str) or not value for value in contacts.values()):
        errors.append("contact names must be non-empty strings")

    for key in ("gate_bias_v", "breakdown_sweep_v", "on_state_drain_v"):
        value = spec.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            errors.append(f"{key} must be a positive finite number")
    threads = spec.get("threads")
    if type(threads) is not int or threads < 1:
        errors.append("threads must be a positive integer")
    return errors


def render_sprocess_deck(
    spec: Mapping[str, Any],
    topology_spec: Mapping[str, Any],
) -> str:
    """Render the baseline LDMOS process deck and its structural-operation hook."""
    errors = validate_ldmos_stage_spec(spec)
    if errors:
        raise ValueError("; ".join(errors))
    operations = topology_spec.get("operations", [])
    if not isinstance(operations, list):
        raise ValueError("topology operations must be a list")
    operation_names = [
        str(operation.get("operator", "unknown"))
        for operation in operations
        if isinstance(operation, Mapping)
    ]
    operation_comment = ", ".join(operation_names) or "baseline_single_RESURF_STI"
    return f'''# Baseline: single RESURF, no field plate, STI.
# Structural operations compiled for this arm: {operation_comment}
math coord.ucs
math numThreads={int(spec['threads'])}

fset LDrift 8.0
fset TSi 3.0

line x location=0.0  spacing=0.02 tag=top
line x location=0.3  spacing=0.05
line x location=$TSi spacing=0.20 tag=bottom
line y location=0.0  spacing=0.05 tag=source_edge
line y location=@YPoly@ spacing=0.04 tag=gate_edge
line y location=12.0 spacing=0.10 tag=drain_edge
region Silicon xlo=top xhi=bottom ylo=source_edge yhi=drain_edge substrate
init field=Boron concentration=1.0e15 wafer.orient=100

# Three independently optimized donor implants form the single-RESURF drift.
mask name=ND1 left=@YPoly@ right=12.0
photo mask=ND1 thickness=1.0
implant Phosphorus dose=[expr @DND1@*1.0e12] energy=@END1@ tilt=0 rotation=0
strip PhotoResist
photo mask=ND1 thickness=1.0
implant Phosphorus dose=[expr @DND2@*1.0e12] energy=@END2@ tilt=0 rotation=0
strip PhotoResist
photo mask=ND1 thickness=1.0
implant Phosphorus dose=[expr @DND3@*1.0e12] energy=@END3@ tilt=0 rotation=0
strip PhotoResist
diffuse temperature=1000<C> time=30<min>

# STI field oxide over the drift-side surface.
mask name=STI left=[expr @YPoly@+0.4] right=[expr @YPoly@+2.0]
photo mask=STI negative thickness=1.0
etch Silicon anisotropic thickness=0.35
strip PhotoResist
deposit Oxide fill coord=0.0
etch Oxide cmp coord=0.0

# The materializer writes registered D2 edits as an ordered include.
#include "poweragent_topology_ops.cmd"

# Shared body, source/drain, gate, dielectric, and terminal formation.
mask name=PBODY left=0.0 right=[expr @YPoly@-0.25]
photo mask=PBODY thickness=1.0
implant Boron dose=2.0e13 energy=80 tilt=7 rotation=0
strip PhotoResist

mask name=NPLUS left=0.0 right=0.8
mask name=NPLUS left=11.2 right=12.0
photo mask=NPLUS thickness=1.0
implant Phosphorus dose=5.0e15 energy=40 tilt=0 rotation=0
strip PhotoResist
diffuse temperature=950<C> time=15<min>

diffuse time=12<min> temperature=900<C> H2O
mask name=POLY left=0.8 right=@YPoly@ negative
deposit PolySilicon anisotropic mask=POLY thickness=0.2 \
  species=Phosphorus concentration=1.0e20

mask name=CONTACT left=0.0 right=0.7 negative
mask name=CONTACT left=11.3 right=12.0 negative
deposit Oxide thickness=0.2 isotropic region.name=ild
etch Oxide thickness=1.0 anisotropic mask=CONTACT
etch material=all type=cmp coord=-0.2
deposit Aluminum thickness=0.4 anisotropic
mask name=METAL_GAP left=0.7 right=11.3 negative
etch Aluminum thickness=1.0 anisotropic mask=METAL_GAP

contact name=Gate region=PolySilicon_1 replace
contact name=Drain region=Aluminum_1.2 replace
contact name=Source region=Aluminum_1.1 replace

struct tdr=n@node@_fps
struct smesh=n@node@_fps interfaces
'''


def render_topology_operations(topology_spec: Mapping[str, Any]) -> str:
    """Compile registered D2 operations into an auditable SProcess include."""
    operations = topology_spec.get("operations", [])
    if not isinstance(operations, list):
        raise ValueError("topology operations must be a list")
    blocks = [
        "# Generated from the validated D2 operation list.",
        "# Numeric values remain Workbench parameters and are not selected by D2.",
    ]
    for index, operation in enumerate(operations, start=1):
        if not isinstance(operation, Mapping):
            raise ValueError(f"topology operation {index} must be an object")
        operator = str(operation.get("operator", ""))
        name = str(operation.get("name", f"operation_{index}"))
        settings = operation.get("settings", {})
        changes = operation.get("parameter_changes", [])
        if not isinstance(settings, Mapping):
            raise ValueError(f"topology operation {index} settings must be an object")
        if not isinstance(changes, list):
            raise ValueError(f"topology operation {index} parameter_changes must be a list")
        changed_names = [
            str(change.get("name"))
            for change in changes
            if isinstance(change, Mapping) and change.get("action") != "remove"
        ]

        def parameter_token(fragment: str, fallback: str) -> str:
            match = next(
                (parameter for parameter in changed_names if fragment in parameter.lower()),
                None,
            )
            return f"@{match}@" if match else fallback

        settings_json = json.dumps(dict(settings), ensure_ascii=True, sort_keys=True)
        blocks.extend(
            [
                "",
                f"# {index}. {operator}:{name}",
                f"# settings={settings_json}",
            ]
        )
        if operator == "add_resurf_region":
            dose = parameter_token("dose", "1.0e12")
            energy = parameter_token("energy", "80")
            blocks.extend(
                [
                    f"mask name=RESURF_{index} left=@YPoly@ right=12.0",
                    f"photo mask=RESURF_{index} thickness=1.0",
                    f"implant Boron dose={dose} energy={energy} tilt=0 rotation=0",
                    "strip PhotoResist",
                    "diffuse temperature=950<C> time=20<min>",
                ]
            )
        elif operator == "add_field_plate":
            material = str(settings.get("material", "PolySilicon"))
            deposit_material = "PolySilicon" if "poly" in material.lower() else "Aluminum"
            connection = str(
                settings.get("connection", settings.get("bias", "source"))
            ).lower()
            oxide = parameter_token("oxide", "0.2")
            length = parameter_token("length", "2.0")
            blocks.extend(
                [
                    f"deposit Oxide isotropic thickness={oxide}",
                    f"deposit {deposit_material} anisotropic thickness=0.2",
                    f"mask name=FP_{index} left=@YPoly@ right=[expr @YPoly@+{length}]",
                    f"etch {deposit_material} anisotropic mask=FP_{index}",
                ]
            )
            if "float" in connection:
                blocks.extend(
                    [
                        f"deposit Oxide isotropic thickness=0.15 ;# floating isolation for FP_{index}",
                        f"contact name=FP_FLOAT_{index} box xlo=-0.5 xhi=0.0 ylo=@YPoly@ yhi=[expr @YPoly@+{length}] replace ;# floating node",
                    ]
                )
            elif "gate" in connection:
                blocks.extend(
                    [
                        f"mask name=FP_VIA_{index} left=[expr @YPoly@-0.2] right=[expr @YPoly@+0.2]",
                        f"etch Oxide anisotropic mask=FP_VIA_{index} thickness={oxide}",
                        f"contact name=Gate box xlo=-0.5 xhi=0.0 ylo=[expr @YPoly@-0.2] yhi=[expr @YPoly@+0.2] add ;# gate-tied FP_{index}",
                    ]
                )
            else:
                blocks.extend(
                    [
                        f"mask name=FP_TIE_{index} left=0.0 right=[expr @YPoly@+0.2]",
                        f"deposit Aluminum anisotropic thickness=0.25",
                        f"etch Aluminum anisotropic mask=FP_TIE_{index}",
                        f"contact name=Source box xlo=-0.6 xhi=0.0 ylo=0.0 yhi=[expr @YPoly@+0.2] add ;# source-tied FP_{index}",
                    ]
                )
        elif operator == "replace_field_oxide":
            oxide_type = str(
                settings.get("to", settings.get("field_oxide_type", "STI"))
            ).upper()
            blocks.append(f"# Field-oxide replacement target: {oxide_type}")
            if oxide_type == "STI":
                width = parameter_token("width", "1.6")
                depth = parameter_token("depth", "0.35")
                blocks.extend(
                    [
                        f"mask name=STI_REPL_{index} left=@YPoly@ right=[expr @YPoly@+{width}]",
                        f"etch Silicon anisotropic mask=STI_REPL_{index} thickness={depth}",
                        "deposit Oxide fill coord=0.0",
                        "etch Oxide cmp coord=0.0",
                    ]
                )
            elif "LOCOS" in oxide_type:
                width = parameter_token("width", "2.0")
                thickness = parameter_token("thick", "0.45")
                blocks.extend(
                    [
                        "deposit Oxide isotropic thickness=0.02 ;# LOCOS pad oxide",
                        "deposit Nitride isotropic thickness=0.12 ;# LOCOS oxidation mask",
                        f"mask name=LOCOS_{index} left=@YPoly@ right=[expr @YPoly@+{width}]",
                        f"etch Nitride anisotropic mask=LOCOS_{index} thickness=0.15",
                        f"diffuse temperature=1050<C> time=90<min> O2 ;# LOCOS bird's-beak field oxide target={thickness}",
                        "strip Nitride",
                    ]
                )
            elif "SLOPED" in oxide_type or "TAPER" in oxide_type:
                width = parameter_token("width", "2.0")
                thickness = parameter_token("thick", "0.40")
                angle = parameter_token("angle", "35.0")
                blocks.extend(
                    [
                        f"deposit Oxide isotropic thickness={thickness}",
                        f"mask name=SLOPED_FO_{index} left=@YPoly@ right=[expr @YPoly@+{width}]",
                        f"etch Oxide directional mask=SLOPED_FO_{index} angle={angle} thickness={thickness}",
                    ]
                )
            elif oxide_type == "NONE":
                blocks.extend(
                    [
                        "strip Oxide ;# remove field oxide",
                        "deposit Oxide isotropic thickness=0.025 ;# thin gate/passivation oxide",
                    ]
                )
            else:
                raise ValueError(f"unsupported_field_oxide_type:{oxide_type}")
        elif operator == "segment_drift_region":
            dose = parameter_token("dose", "2.0e12")
            energy = parameter_token("energy", "300")
            blocks.extend(
                [
                    f"mask name=DRIFT_SEG_{index} left=@YPoly@ right=12.0",
                    f"photo mask=DRIFT_SEG_{index} thickness=1.0",
                    f"implant Phosphorus dose={dose} energy={energy} tilt=0 rotation=0",
                    "strip PhotoResist",
                ]
            )
        elif operator == "resize_drift_region":
            drift_length = settings.get("drift_length_um")
            if isinstance(drift_length, (int, float)) and not isinstance(drift_length, bool):
                blocks.append(f"fset LDrift {float(drift_length):g}")
            else:
                blocks.append("fset LDrift @drift_length_um@")
        else:
            raise ValueError(f"unsupported topology operator: {operator}")
    return "\n".join(blocks) + "\n"


def _device_header(spec: Mapping[str, Any], *, breakdown: bool = False) -> str:
    device = str(spec["device"])
    structure_tool = str(spec["structure_tool"])
    structure_suffix = str(spec["structure_suffix"])
    contacts = dict(spec["contacts"])
    break_criteria = (
        f'''  BreakCriteria {{
    Current(Contact="{contacts['source']}" AbsVal=5e-7)
    ElectricField(MaxVal=3.0e6)
  }}
'''
        if breakdown
        else ""
    )
    return f'''#setdep @node|{structure_tool}@

Device {device} {{
  File {{
    Grid      = "n@node|{structure_tool}@_{structure_suffix}.tdr"
    Current   = "@plot@"
    Plot      = "@tdrdat@"
    Parameter = "@parameter@"
  }}
  Electrode {{
    {{ Name="{contacts['source']}" Voltage=0.0 }}
    {{ Name="{contacts['drain']}"  Voltage=0.0 }}
    {{ Name="{contacts['gate']}"   Voltage=0.0 Material="PolySi" }}
  }}
  Physics {{
    Temperature = 300
    Fermi
    Mobility (
      DopingDependence
      HighFieldSaturation
      Enormal(Lombardi)
    )
    Recombination (
      SRH(DopingDependence TempDependence)
      Auger
      Avalanche(vanOverstraeten GradQuasiFermi)
    )
    EffectiveIntrinsicDensity(Slotboom)
  }}
}}

File {{ Output = "@log@" }}

Plot {{
  eDensity hDensity
  TotalCurrent/Vector eCurrent/Vector hCurrent/Vector
  ElectricField/Vector Potential SpaceCharge
  Doping DonorConcentration AcceptorConcentration
  AvalancheGeneration
}}

Math {{
  Digits = 5
  Notdamped = 20
  Iterations = 25
  ExitOnFailure
  NumberOfThreads = {int(spec['threads'])}
  Method = Blocked
  Transient = BE
  SubMethod = ILS
{break_criteria}}}
'''


def render_breakdown_deck(spec: Mapping[str, Any]) -> str:
    """Render a real SDevice breakdown deck with avalanche and field output."""
    errors = validate_ldmos_stage_spec(spec)
    if errors:
        raise ValueError("; ".join(errors))
    device = str(spec["device"])
    sweep = float(spec["breakdown_sweep_v"])
    prefix = _device_header(spec, breakdown=True)
    return prefix + f'''System {{
  {device} DUT (Source=0 Drain=d Gate=0)
  Vsource_pset vd (d 0) {{ pwl=(0 0  1 {sweep:g}) }}
}}

Solve {{
  Coupled(Iterations=100 LineSearchDamping=1e-2) {{ Poisson }}
  Coupled(Iterations=100 LineSearchDamping=1e-2) {{ Poisson Electron }}
  Coupled(Iterations=100 LineSearchDamping=1e-2) {{ Poisson Electron Hole }}
  NewCurrentPrefix = "BV_"
  Transient (
    InitialTime=0 FinalTime=1
    InitialStep=1e-3 Increment=1.5 Decrement=2
    MinStep=1e-7 MaxStep=2e-2
  ) {{ Coupled {{ Poisson Electron Hole }} }}
}}

CurrentPlot {{
  ElectricField(Maximum(Material="Silicon"))
}}
'''


def render_on_state_deck(spec: Mapping[str, Any]) -> str:
    """Render the low-drain-bias deck used to obtain specific on-resistance."""
    errors = validate_ldmos_stage_spec(spec)
    if errors:
        raise ValueError("; ".join(errors))
    device = str(spec["device"])
    gate = float(spec["gate_bias_v"])
    drain = float(spec["on_state_drain_v"])
    prefix = _device_header(spec)
    return prefix + f'''System {{
  {device} DUT (Source=0 Drain=d Gate=g)
  Vsource_pset vg (g 0) {{ pwl=(0 0  1 {gate:g}  2 {gate:g}) }}
  Vsource_pset vd (d 0) {{ pwl=(0 0  1 0  2 {drain:g}) }}
}}

Solve {{
  Coupled(Iterations=100 LineSearchDamping=1e-2) {{ Poisson }}
  Coupled(Iterations=100 LineSearchDamping=1e-2) {{ Poisson Electron }}
  Coupled(Iterations=100 LineSearchDamping=1e-2) {{ Poisson Electron Hole }}
  NewCurrentPrefix = "ON_"
  Transient (
    InitialTime=0 FinalTime=2
    InitialStep=1e-2 Increment=1.5 Decrement=2
    MinStep=1e-7 MaxStep=0.1
  ) {{ Coupled {{ Poisson Electron Hole }} }}
}}
'''


def render_visual_deck(spec: Mapping[str, Any]) -> str:
    """Render the SVisual extraction stage producing surface_field.csv and result JSON."""
    errors = validate_ldmos_stage_spec(spec)
    if errors:
        raise ValueError("; ".join(errors))
    breakdown_tool = str(spec["breakdown_tool"])
    on_state_tool = str(spec["on_state_tool"])
    result_file = str(spec["result_file"])
    drain_bias = float(spec["on_state_drain_v"])
    return f'''set dataset [load_file "n@node|{breakdown_tool}@_des.tdr" -name BV_DATA]
set plot2d [create_plot -dataset $dataset]
set cutline [create_cutline -plot $plot2d -type y -at 0.0]
export_variables -dataset $cutline \\
  -variables {{"x" "Abs(ElectricField-V)"}} \\
  -filename "surface_field.csv" -overwrite

set bv_plt [load_file "BV_n@node|{breakdown_tool}@_des.plt" -name BV_PLT]
set vd_bv [get_variable_data "Drain OuterVoltage" -dataset $bv_plt]
set bv_val [lindex $vd_bv end]

set on_plt [load_file "ON_n@node|{on_state_tool}@_des.plt" -name ON_PLT]
set id_on [get_variable_data "Drain TotalCurrent" -dataset $on_plt]
set id_val [expr {{abs([lindex $id_on end])}}]
# Active pitch area in cm^2 (12 um pitch x 1 um width = 1.2e-7 cm^2)
set active_area_cm2 1.2e-7
# Rsp in mOhm*cm^2: (Vds / Id) * area_cm2 * 1e3
set rsp_val [expr {{({drain_bias:g} / ($id_val + 1e-18)) * $active_area_cm2 * 1000.0}}]
# FOM in MW/cm^2 = BV^2 / (1000 * Rsp [mOhm*cm^2])
set fom_val [expr {{($bv_val * $bv_val) / (1000.0 * $rsp_val)}}]

set sf_vals {{}}
set fh [open "surface_field.csv" r]
gets $fh ;# skip header
while {{[gets $fh line] >= 0}} {{
  set parts [split [string trim $line] ","]
  if {{[llength $parts] >= 2}} {{
    lappend sf_vals [lindex $parts 1]
  }}
}}
close $fh

set out [open "{result_file}" w]
puts $out [format "{{\"BV\": %.6g, \"Rsp\": %.6g, \"FOM\": %.6g, \"surface_field\": [%s]}}" \\
  $bv_val $rsp_val $fom_val [join $sf_vals ", "]]
close $out
'''


def assemble_sentaurus_ldmos_bundle(
    project_spec: Mapping[str, Any],
    stage_spec: Mapping[str, Any],
    *,
    topology_spec: Mapping[str, Any],
) -> ConfigAssemblyResult:
    """Render the SWB project bridge, stage decks, and extraction contract."""
    project = assemble_tcad_project(project_spec)
    errors = list(project.errors)
    errors.extend(validate_ldmos_stage_spec(stage_spec))
    if errors:
        return ConfigAssemblyResult(ok=False, errors=errors)

    files = dict(project.files)
    files.update(
        {
            f"{stage_spec['structure_tool']}_fps.cmd": render_sprocess_deck(
                stage_spec, topology_spec
            ),
            "poweragent_topology_ops.cmd": render_topology_operations(topology_spec),
            f"{stage_spec['breakdown_tool']}_des.cmd": render_breakdown_deck(stage_spec),
            f"{stage_spec['on_state_tool']}_des.cmd": render_on_state_deck(stage_spec),
            f"{stage_spec['visual_tool']}_vis.tcl": render_visual_deck(stage_spec),
            "poweragent_topology.json": (
                json.dumps(dict(topology_spec), ensure_ascii=False, indent=2) + "\n"
            ),
            "poweragent_result_contract.json": json.dumps(
                {
                    "schema_version": 1,
                    "producer": "Sentaurus SProcess/SDevice/SVisual pipeline",
                    "result_file": stage_spec["result_file"],
                    "required": ["BV", "Rsp", "FOM", "surface_field"],
                    "fom_formula": "BV**2/(1000.0*Rsp)",
                    "surface_field_unit": "V/cm",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        }
    )
    return ConfigAssemblyResult(ok=True, files=files)


def materialize_sentaurus_bundle(
    root: str | Path,
    bundle: ConfigAssemblyResult,
    *,
    overwrite: bool = False,
) -> list[Path]:
    """Write one validated declarative bundle without invoking Sentaurus."""
    if not bundle.ok:
        raise ValueError("; ".join(bundle.errors))
    output = Path(root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for relative_name, content in bundle.files.items():
        target = (output / relative_name).resolve()
        if target.parent != output:
            raise ValueError(f"artifact escapes bundle directory: {relative_name}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"artifact already exists: {target}")
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


__all__ = [
    "BASELINE_PARAMETER_BOUNDS",
    "BASELINE_PARAMETER_UNITS",
    "SENTAURUS_RELEASE",
    "assemble_sentaurus_ldmos_bundle",
    "default_ldmos_project_spec",
    "default_ldmos_stage_spec",
    "materialize_sentaurus_bundle",
    "render_breakdown_deck",
    "render_on_state_deck",
    "render_sprocess_deck",
    "render_topology_operations",
    "render_visual_deck",
    "validate_ldmos_stage_spec",
]
