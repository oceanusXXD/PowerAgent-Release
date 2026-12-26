# Sentaurus Runtime Contract

## Tool chain

Create one traditional Sentaurus Workbench project with this dependency order:

1. `process` using `sprocess` generates `n@node@_fps.tdr` and the mesh consumed
   by both electrical stages.
2. `bv` using `sdevice` applies the off-state drain ramp, enables avalanche
   physics, and records the breakdown curve plus electric field.
3. `onstate` using `sdevice` applies the declared gate bias and low drain bias
   used to extract specific on-resistance.
4. `visual` using `svisual` exports the complete silicon-surface electric-field
   profile and the bounded result record.

Target Sentaurus release `W-2024.09-SP1`. The interpreter is one executable
path from `POWERAGENT_SENTAURUS_EXECUTABLE`, or the optional
`--sentaurus-python` path when that variable is unset. It may be
`gpythonsh` or a site wrapper such as `sentaurus-python`. The value is a
single program path, not a shell command. Do not import `swbpy2` with the
ordinary project Python environment.

## Baseline parameter space

The baseline is single RESURF, no field plate, and STI. Its seven BO parameters
are `DND1`, `DND2`, `DND3` in `[1, 15]` with unit `1e12 cm^-2`; `END1`, `END2`,
`END3` in `[100, 1000]` keV; and `YPoly` in `[2, 6]` um. The topology axes and
their combinations remain structural knowledge, not a predefined candidate set.

## Declarative topology mapping

Accept only the registered operation names in the LDMOS topology skill:
`add_resurf_region`, `add_field_plate`, `replace_field_oxide`,
`segment_drift_region`, and `resize_drift_region`. Apply the ordered structural
edits and all `add`/`update`/`remove` BO-parameter migrations atomically. Validate
the rebuilt parameter schema before rendering any deck.

The SProcess generator owns geometry and doping edits. The SDevice generators
own contacts, physical models, solver settings, and voltage ramps. SVisual owns
field-profile export. The agent may select these declarations but may not emit
arbitrary shell commands or unvalidated tool code.

## Execution interface

Create the project through `Project.create`, add ordered tools, and save. Add one
complete BO parameter vector with `sentaurus_doe_bridge.py`, which calls
`Deck.getGtree().AddPath` and returns the matching leaf node IDs. The plugin
DOE editor adds values of a single existing parameter; it is not the evaluation
vector used here.

Node execution uses `scripts/sentaurus_bridge.py` with one JSON request on stdin
and one `poweragent.sentaurus-bridge/v1` response. The controller calls
`preprocess`, then `submit`, then polls `inspect` with `view=nodes` until every
requested node is `done`, a node is `failed` or `aborted`, or the timeout
expires. `POWERAGENT_SENTAURUS_ALLOWED_ROOTS` must contain the project parent.
`virtual` and `pruned` nodes are not submitted, and a `done` node is not rerun.

## Result interface

Require `poweragent_result.json` to contain:

```json
{
  "BV": 0.0,
  "Rsp": 0.0,
  "FOM": 0.0,
  "surface_field": [0.0],
  "feasible": true,
  "diagnostics": {}
}
```

Use volts for BV, milliohm-square-centimetres for Rsp, megawatts per square
centimetre for FOM, and volts per centimetre for every surface-field sample.
Recompute `FOM = BV^2 / Rsp` only when the result omits FOM and Rsp is positive.
Apply the case's BV constraint after extraction. Preserve tool failure, node
status, release, and extraction details in diagnostics.

## Paper protocol

The evaluated cases are 12 V, 48 V, 120 V, and 200 V. The representative case is
120 V, and each case uses `BV_min` equal to its voltage class. Use a shared
`N_max=150` evaluation budget, `n_brief=30`, `n_full_min=30`, and five LHS
initial evaluations followed by sequential PLMABO decisions. Use seeds 42, 43,
44, 45, and 46 for the five runs of a case. D3 permits a new topology only when
`n_remaining >= n_brief + n_full_min`. Final selection uses the last in-loop D1
forecast for every simulated topology. Final refinement resumes the selected
topology's saved BO state with all remaining evaluations.
