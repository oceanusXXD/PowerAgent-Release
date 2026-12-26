# PowerAgent

## v2.1 and the nine published benchmarks

Run these commands from `PowerAgent-Release/`, one level above this directory.

| Task | Entry point |
|---|---|
| Recompute both published leaderboards | `python analysis/compute_tables.py` |
| Check the v2.1 patch offline | `python v21_patch/test_v2_patch.py` |
| Run one v2.1 benchmark | [Single-job launcher and settings](../v21_patch/README.md) |
| Inspect the base suite used for baselines and ablations | `python code/scripts/run_experiment_suite.py --help` |

The v2.1 launcher loads the shared suite from this directory and applies [the patch](../v21_patch/v2_patch.py) in memory. The five simulator families live under `poweragent/domains/simulators/`. For the published runs, see the [data guide](../results_summary/DATA_GUIDE.md).

## Separate Sentaurus workflow

`main.py` launches the original LDMOS workflow described below. Its commands run from `code/`.

Submission code for the hierarchical LDMOS design policy. The outer agent
allocates a shared Sentaurus budget across topologies. PLMABO optimizes
continuous parameters inside one topology.

## Protocol

The evaluated cases are 12 V, 48 V, 120 V, and 200 V. The default case is 120 V,
and `BV_min` equals the voltage class. The shared budget is `N_max=150`,
`n_brief=30`, and `n_full_min=30`. Each probe starts with 5 Latin-hypercube
evaluations and continues with PLMABO through evaluation 30.

D1 forecasts the final feasible FOM of every simulated topology if that topology
receives all remaining evaluations. D2 proposes at most one registered topology
edit and does not predict its FOM. D3 is the deterministic gate
`n_remaining >= n_brief + n_full_min`. Final selection uses the last in-loop D1
forecast. Phase 3 resumes the selected topology's saved history.

The baseline is single-RESURF, no field plate, and STI. Its seven parameters are
`DND1`, `END1`, `DND2`, `END2`, `DND3`, `END3`, and `YPoly`. Registered operators
are `add_resurf_region`, `add_field_plate`, `replace_field_oxide`,
`segment_drift_region`, and `resize_drift_region`.

## Layout

```text
main.py                              # Paper Sentaurus topology loop
run_sentaurus_topology_loop.py
config.yaml                          # 150/30/30 protocol and four voltage classes
scripts/sentaurus_bridge.py          # One-request JSON Sentaurus bridge
poweragent/                          # D1--D3, PLMABO adapter, TCAD dispatch
optimization/LLM_BO/paper_optimizers.py
```

`optimization/LLM_BO/paper_optimizers.py` owns the Matérn-5/2 ARD GP, the seven
acquisition functions, and actions A1/A2. `poweragent/` owns the outer decisions,
budget, topology archive, and Sentaurus dispatch.

## Requirements

- Python 3.11 or newer
- A Sentaurus W-2024.09-SP1 installation only when `--execute` is set

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install the additional BoTorch stack only for the historical scripts under
`optimization/`:

```bash
python -m pip install -r optimization/requirements.txt
```

## LLM configuration

Copy `.env.example` to `.env` and keep the key local. For DeepSeek, set
`DEEPSEEK_API_KEY` and `DEEPSEEK_BASE_URL`. `POWERAGENT_MODEL` is optional.
`--deterministic` does not require an API key and does not replace Sentaurus
results.

## Sentaurus connection

The interpreter is one executable path. `POWERAGENT_SENTAURUS_EXECUTABLE` takes
priority over `--sentaurus-python`. Use `gpythonsh` or a site wrapper that
exports `STROOT`, `STRELEASE`, and the TCAD library path, then executes the
Sentaurus Python. Do not put shell arguments in that value.

Each Workbench call runs:

```text
<sentaurus-python> scripts/sentaurus_bridge.py <subcommand> --request-stdin
```

The process reads one JSON object and writes one
`poweragent.sentaurus-bridge/v1` object. `POWERAGENT_SENTAURUS_ALLOWED_ROOTS`
must contain the project directory. Node execution is `preprocess`, then
`submit`, then `inspect` with `view=nodes` until the requested nodes finish.
One BO evaluation is one complete parameter vector added by
`poweragent/declarative/sentaurus_doe_bridge.py`; the bridge DOE editor is not
used for that vector because it changes a single parameter rather than one
evaluation point.

Prepare a project without licensed tools:

```bash
python main.py --output-dir var/sentaurus_topology_loop/prepare-120V-seed42
```

Execute the 120 V case:

```bash
python main.py --execute --voltage-class 120V --seed 42 \
  --output-dir var/sentaurus_topology_loop/120V-seed42
```

The other cases are `12V`, `48V`, and `200V`.

## Historical optimization scripts

`optimization/run_BO_*.py` remains available for the earlier standalone BO
entries. The agent runtime imports `LLM_BO/paper_optimizers.py`.

## Outputs

Each run writes `project_context.json`, `specification.md`, evaluation and
decision logs, per-topology BO history, and `memory_bundle.zip` under the
output directory. An invalid topology sketch consumes no simulation. An
infeasible simulation stays in the history and consumes one evaluation.

## Verification

```bash
python -m pytest -q -p no:cacheprovider
```

The offline suite does not call a live LLM or a licensed Sentaurus installation.
