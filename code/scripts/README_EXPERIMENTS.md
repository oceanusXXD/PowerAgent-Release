# PowerAgent + PLMABO 10-Benchmark Suite

Run the examples below from `PowerAgent-Release/code/`. They use the base suite. The published comparison covers nine benchmarks, omitting D2-B. Its LLM results use seed 42. The five-seed command below illustrates a batch run.

For v2.1, start at the repository root and follow the [patch instructions](../../v21_patch/README.md). To reproduce the tables offline, use the [analysis script](../../analysis/README.md).

Unified orchestrator: `scripts/run_experiment_suite.py`

New CLI runs and summaries default to `var/suite_<source-hash>`. Use one checkout and
one environment per benchmark. The suite refuses to combine different code
revisions or different data and core runtime versions within a benchmark.
Keep partial logs in place and use a new root for retries. See the
[published results and setup instructions](../../README.md) for the nine-benchmark campaign.
The suite also supports D2-B separately.

## 1. Benchmarks (5 Domains x 2 = 10 Real Simulators)
- **P0 Core**:
  - `D1-A_analoggym_ota` (`poweragent/domains/simulators/analog_gym.py`, Ngspice)
  - `D2-A_mle_nomad2018` (`poweragent/domains/simulators/mlebench_lite.py`, 5-fold CV)
  - `D3-A_jahs_cifar10` (`poweragent/domains/simulators/jahs_bench_201.py`, JAHS-Bench-201, Python <=3.10)
  - `D4-A_robogrammar_steps` (`poweragent/domains/simulators/robogrammar_mujoco.py`, MuJoCo)
  - `D5-A_pybamm_fastcharge` (`poweragent/domains/simulators/pybamm_dfn_battery.py`, PyBaMM DFN)
- **P1 Extended**:
  - `D1-B_analoggym_ldo`
  - `D2-B_mle_spooky_author`
  - `D3-B_jahs_colorectal`
  - `D4-B_robogrammar_ridged_gap`
  - `D5-B_pybamm_longlife`

## 2. Key CLI Modes
- `check-env`: inspect available simulators and optimizers
- `estimate-calls`: estimate LLM calls and tokens
- `run-cpu-only`: run all 0-LLM baselines (`--include-defensive-cpu` adds Appendix D-1/D-2)
- `run-main`: run Panel A/B/C methods (supports `--domains`, `--methods`, `--seeds`, `--workers`, `--skip-existing`)
- `run-ablation`: run RQ2 outer/inner/prompt/fixed-AF ablations
- `run-sensitivity`: run `n_brief` and `llm_interval` sweeps
- `run-defensive`: run Appendix D-3 (`blinded_symbol`) and D-4 (temperature/noise) checks
- `summarize`: aggregate `run_summary.json` into Markdown, JSON, CSV, and Holm-Bonferroni paired stats

## 3. Cost-Reduced & Heterogeneous Model Flags
- Cost-reduced mode: `--llm-interval 3 --merge-a1-a2` (reduces inner `A1+A2` calls ~6x; aligns shortlist shown to LLM with evaluated pick)
- Separate outer vs inner models: `--model gpt-6.1-terra --reasoning-effort xhigh --bo-model deepseek-v4.1-flash --bo-reasoning-effort ""`

## 4. Quick Examples
```bash
# Check environment
python scripts/run_experiment_suite.py --mode check-env

# Estimate API calls (P0, cost-reduced)
python scripts/run_experiment_suite.py --mode estimate-calls --tier p0 --llm-interval 3 --merge-a1-a2

# Run D4-A poweragent_plmabo (5 seeds, cost-reduced)
python scripts/run_experiment_suite.py --mode run-main \
  --domains D4-A_robogrammar_steps --methods poweragent_plmabo \
  --seeds 42 43 44 45 46 --workers 5 --skip-existing \
  --llm-interval 3 --merge-a1-a2 \
  --provider openai --model gpt-6.1-terra --reasoning-effort xhigh --temperature 0.0

# Aggregate metrics
python scripts/run_experiment_suite.py --mode summarize
```
