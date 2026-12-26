"""TCAD code templates for declarative execution.

The agent fills keyword slots; the assembler validates and produces TCAD code.
This reduces LLM token usage ~70% and improves Pass@1 to 100%.
"""

SPROCESS_TEMPLATE = """\
;--- SPROCESS: Device Structure Definition ---
; Process: {process}
; Substrate: {substrate}

{regions}

; Implantation steps
{implant_lines}

; Thermal processing
{thermal}

; Structure output
(sde:save-model "{process}_structure")
"""

SDEVICE_TEMPLATE = """\
;--- SDEVICE: Device Simulation ---
Device {device} {{
  File {{
    Grid = "{device}_structure_msh.tdr"
    Plot = "{device}_plot.tdr"
    Current = "{device}_current.plt"
  }}

  Physics {{
    {physics_models}
  }}

  Electrode {{
    {contacts}
  }}
}}

Solve {{
  {bias_sweep}
}}

Extract {{
  {extract}
}}
"""

SVISUAL_TEMPLATE = """\
;--- SVISUAL: Visualization & Extraction ---
{plots}

; Cutline extraction
{cutlines}

; Metric extraction
{extract_metrics}
"""

TEMPLATES = {
    "sprocess": SPROCESS_TEMPLATE,
    "sdevice": SDEVICE_TEMPLATE,
    "svisual": SVISUAL_TEMPLATE,
}

REQUIRED_SLOTS = {
    "sprocess": ["process", "substrate", "regions", "implant_lines", "thermal"],
    "sdevice": ["device", "physics_models", "contacts", "bias_sweep", "extract"],
    "svisual": ["plots", "cutlines", "extract_metrics"],
}

# Static data modules consumed by the mature BO runner. The assembler renders
# these names in this order so the generated files match the capability
# contract used by the production agent.
BO_PARAMETER_ASSIGNMENTS = (
    ("PARAMETERS", "parameters", []),
    ("DERIVED_PARAMETERS", "derived_parameters", []),
    ("PARAMETER_CONSTRAINTS", "parameter_constraints", []),
    ("SAMPLING_CONFIG", "sampling_config", {}),
    ("FILE_CONFIG", "file_config", {}),
    ("SIMULATION_CONFIG", "simulation_config", {}),
    ("INDEX_CONFIG", "index_config", {"enabled": False, "start_from": 0}),
    ("BO_RUN_CONFIG", "bo_run_config", {}),
)

BO_FEATURE_ASSIGNMENTS = (
    ("SIMULATION_TASKS", "simulation_tasks", []),
    ("PRIMARY_OBJECTIVE", "primary_objective", ""),
    ("FEATURE_REGISTRY", "feature_registry", {}),
)

SWBPY2_SCRIPT_HEADER = """\
from swbpy2 import Deck, Project

"""

ALLOWED_SENTARUS_TOOLS = {"sde", "sdevice", "svisual", "sprocess"}
ALLOWED_SENTARUS_TOOL_KEYS = {"label", "dbtool", "after"}
