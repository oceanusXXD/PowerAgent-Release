"""Tests for the refactored 5-domain x 2 = 10-benchmark Colab-ready PowerAgent suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "optimization"))

from poweragent.baselines.open_baselines import (
    run_multi_topo_hyperband,
    run_optuna_tpe,
    run_random_op_cmaes,
    run_random_op_turbo,
)
from poweragent.domains.base import DomainAdapter, DomainSpec, make_domain_topology
from poweragent.domains.simulators import BENCHMARK_SUITE_REGISTRY, BENCHMARK_TIERS
from poweragent.llm.client import MockLLMClient
from poweragent.llm.domain_prompts import DOMAIN_PROMPT_SPECS, render_domain_prompt
from poweragent.llm.runtime_config import load_llm_config
from poweragent.simulator.interface import SimResult, Topology
from poweragent.topology_loop import run_domain_topology_loop


class _ToyHeteroDomain(DomainAdapter):
    """Lightweight deterministic adapter verifying orchestrator, baselines, and ablations."""

    def __init__(self) -> None:
        super().__init__()
        self.spec = DomainSpec(
            name="analoggym_ota",
            objective_name="toy_fom",
            objective_direction="maximize",
            domain_knowledge="toy context",
            diagnostic_description="toy diag",
            operators=("add_gain_stage", "add_cascode", "add_compensation"),
        )

    def candidate_topologies(self) -> list[Topology]:
        t1 = make_domain_topology(
            name="T1_base",
            type_id="toy_base",
            domain_name=self.spec.name,
            param_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0)},
            structure_spec={"parent_type_id": None, "operations": []},
        )
        oracle = make_domain_topology(
            name="Oracle",
            type_id="toy_oracle",
            domain_name=self.spec.name,
            param_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
            structure_spec={"parent_type_id": t1.type_id, "operations": [{"operator": "add_gain_stage", "name": "s2", "settings": {}, "parameter_changes": [{"action": "add", "name": "z", "bounds": [0.0, 1.0], "unit": "u"}]}]},
        )
        return [t1, oracle]

    def sample_random_valid_sketch(self, parent: Topology, rng: np.random.Generator, explored_signatures=()):
        del explored_signatures
        used = {op.get("operator") for op in (parent.structure_spec or {}).get("operations", [])}
        avail = [op for op in self.spec.operators if op not in used]
        if not avail:
            return None
        op = str(rng.choice(avail))
        pname = f"p_{op}"
        if pname in parent.param_bounds:
            return None
        return {
            "parent_type_id": parent.type_id,
            "topology_name": f"{parent.type_id}_{op}",
            "operations": [{"operator": op, "name": op, "settings": {}, "parameter_changes": [{"action": "add", "name": pname, "bounds": [0.0, 1.0], "unit": "u"}]}],
            "rationale": "test",
            "defects_addressed": ["test"],
        }

    def evaluate(self, topology: Topology, params) -> SimResult:
        x = float(params.get("x", 0.5))
        y = float(params.get("y", 0.5))
        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        bonus = 3.0 if "add_gain_stage" in ops else 0.0
        extra = float(params.get("z", 0.0)) + 0.5 * sum(float(v) for k, v in params.items() if k.startswith("p_"))
        fom = 10.0 + 2.0 * x - (y - 0.5) ** 2 + bonus + extra
        return SimResult(params=dict(params), bv=fom, rsp=1.0, fom=fom, feasible=True, diagnostics={"margin": 1.0})


def test_registry_has_exactly_10_benchmarks() -> None:
    assert len(BENCHMARK_SUITE_REGISTRY) == 10
    assert len(BENCHMARK_TIERS["p0"]) == 5
    assert len(BENCHMARK_TIERS["p1"]) == 5
    for bid in BENCHMARK_SUITE_REGISTRY:
        assert bid in BENCHMARK_TIERS["p0"] or bid in BENCHMARK_TIERS["p1"]


def test_domain_prompt_specs_cover_all_10_and_modes() -> None:
    assert len(DOMAIN_PROMPT_SPECS) == 10
    for name in DOMAIN_PROMPT_SPECS:
        full_t = render_domain_prompt(name, mode="full")
        diag_t = render_domain_prompt(name, mode="diag_only")
        none_t = render_domain_prompt(name, mode="none")
        blind_t = render_domain_prompt(name, mode="blinded")
        assert "## Domain Physics" in full_t
        assert "## Diagnostic Interpretation" in diag_t
        assert "SYM_TASK" in blind_t
        assert "Generic black-box" in none_t


def test_provider_agnostic_runtime_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-key")
    cfg_g = load_llm_config(tmp_path / ".env", provider="gemini", temperature=0.3)
    assert cfg_g.base_url.startswith("https://generativelanguage.googleapis.com")
    assert cfg_g.temperature == pytest.approx(0.3)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-oai-key")
    cfg_o = load_llm_config(tmp_path / ".env", provider="gpt")
    assert cfg_o.base_url == "https://api.openai.com/v1"


def test_open_0llm_baselines_and_llambo_loop(tmp_path: Path) -> None:
    dom = _ToyHeteroDomain()
    s1 = run_optuna_tpe(dom, output_dir=tmp_path / "tpe", total_budget=20, seed=42, n_pool=3)
    s2 = run_random_op_turbo(dom, output_dir=tmp_path / "turbo", total_budget=20, n_brief=10, n_init=3, seed=42, n_topos=2)
    s3 = run_random_op_cmaes(dom, output_dir=tmp_path / "cma", total_budget=20, n_brief=10, seed=42, n_topos=2)
    s4 = run_multi_topo_hyperband(dom, output_dir=tmp_path / "hb", total_budget=20, n_init=3, seed=42, n_topos=3, r_min=5)
    for s in (s1, s2, s3, s4):
        assert s["evals_used"] == 20
        assert s["feasible_run"] is True
        assert s["global_best_fom"] is not None

    mock_llm = MockLLMClient()
    s_llambo = run_domain_topology_loop(
        dom,
        output_dir=tmp_path / "llambo",
        agent_llm=mock_llm,
        bo_llm=mock_llm,
        total_budget=18,
        n_brief=9,
        n_full_min=4,
        n_init=3,
        seed=42,
        inner_policy="llambo",
        prompt_mode="blinded",
        noise_std=0.02,
        d2_mode="random_op",
    )
    assert s_llambo["evals_used"] == 18
    assert s_llambo["prompt_mode"] == "blinded"
    assert s_llambo["feasible_run"] is True


def test_orchestrator_cli_and_colab_notebook_json() -> None:
    nb_path = ROOT / "notebooks" / "PowerAgent_Colab_Runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 6

    script = str(ROOT / "scripts" / "run_experiment_suite.py")
    p_env = subprocess.run([sys.executable, script, "--mode", "check-env"], capture_output=True, text=True, check=True)
    env_rep = json.loads(p_env.stdout)
    assert env_rep["total_benchmarks"] == 10

    p_est = subprocess.run([sys.executable, script, "--mode", "estimate-calls", "--tier", "p0", "--llm-interval", "3", "--merge-a1-a2"], capture_output=True, text=True, check=True)
    est_rep = json.loads(p_est.stdout)
    assert est_rep["main_table_total_calls"] == 10075


def test_materialize_rejects_duplicate_active_op_and_binds_canonical_params() -> None:
    from poweragent.outer_agent.materialize import TopologyMaterializer
    from poweragent.simulator.interface import Constraints

    class _TemplatedDomain(_ToyHeteroDomain):
        def operator_templates(self):
            return {
                "add_gain_stage": {
                    "name": "s2",
                    "settings": {"stage": 2},
                    "parameter_changes": [{"action": "add", "name": "z", "bounds": [0.0, 1.0], "unit": "u"}],
                },
                "add_cascode": {
                    "name": "casc",
                    "settings": {"mode": "c"},
                    "parameter_changes": [{"action": "add", "name": "w", "bounds": [0.0, 2.0], "unit": "u"}],
                },
            }

    dom = _TemplatedDomain()
    t1 = dom.baseline_topology()
    mat = TopologyMaterializer(dom, allowed_operators=dom.spec.operators)
    cons = Constraints(bv_min=0.0, voltage_class=dom.spec.name)
    t2 = mat.materialize(
        {
            "parent_type_id": t1.type_id,
            "topology_name": "T2_s2",
            "operations": [{"operator": "add_gain_stage", "name": "s2", "settings": {"a": 1}, "parameter_changes": []}],
            "rationale": "boost gain",
        },
        t1,
        dom.spec.name,
        cons,
        [t1.structural_signature],
    )
    assert t2 is not None
    assert "z" in t2.param_names
    dup = mat.materialize(
        {
            "parent_type_id": t2.type_id,
            "topology_name": "T3_dup",
            "operations": [{"operator": "add_gain_stage", "name": "s2b", "settings": {"a": 2}, "parameter_changes": []}],
            "rationale": "dup op",
        },
        t2,
        dom.spec.name,
        cons,
        [t1.structural_signature, t2.structural_signature],
    )
    assert dup is None
    assert "duplicate_active_operator:add_gain_stage" in str(mat.last_record["error"])


def test_domain_loop_branching_dup_op_set_and_blinded_prompt(tmp_path: Path) -> None:
    from poweragent.llm.client import ChatResult

    class _TemplatedDomain(_ToyHeteroDomain):
        def operator_templates(self):
            return {
                "add_gain_stage": {
                    "name": "s2",
                    "settings": {},
                    "parameter_changes": [{"action": "add", "name": "z", "bounds": [0.0, 1.0], "unit": "u"}],
                },
                "add_cascode": {
                    "name": "casc",
                    "settings": {},
                    "parameter_changes": [{"action": "add", "name": "w", "bounds": [0.0, 2.0], "unit": "u"}],
                },
            }

    class _BranchLLM:
        def __init__(self):
            self.prompts = []
            self.d2_calls = 0

        def chat(self, messages, **kwargs):
            del kwargs
            content = messages[-1]["content"]
            self.prompts.append(content)
            if "D1_POTENTIAL_ESTIMATION" in content:
                n_idx = content.count('"archive_index":')
                est = {str(i): 20.0 + i for i in range(max(1, n_idx))}
                return ChatResult(text=json.dumps({"estimates": est, "reasoning": "ok"}), usage={})
            if "D2_TOPOLOGY_PROPOSAL" in content:
                self.d2_calls += 1
                if self.d2_calls == 1:
                    # Branch from T1 adding add_gain_stage
                    return ChatResult(text=json.dumps({
                        "explore": 1,
                        "sketch": {
                            "parent_type_id": "toy_base",
                            "topology_name": "T2_gain",
                            "operations": [{"operator": "add_gain_stage", "name": "s2", "settings": {"stage": 2}, "parameter_changes": []}],
                            "rationale": "add gain",
                        },
                        "reasoning": "explore",
                    }), usage={})
                if self.d2_calls == 2:
                    # First attempt duplicates T2's active operator set (should be rejected & retried)
                    return ChatResult(text=json.dumps({
                        "explore": 1,
                        "sketch": {
                            "parent_type_id": "toy_base",
                            "topology_name": "T2_gain_dup",
                            "operations": [{"operator": "add_gain_stage", "name": "s2_dup", "settings": {"stage": 3}, "parameter_changes": []}],
                            "rationale": "dup op set",
                        },
                        "reasoning": "dup",
                    }), usage={})
                if self.d2_calls == 3:
                    # Branch back from T1 adding add_cascode (not T2!)
                    return ChatResult(text=json.dumps({
                        "explore": 1,
                        "sketch": {
                            "parent_type_id": "toy_base",
                            "topology_name": "T3_casc_branch",
                            "operations": [{"operator": "add_cascode", "name": "casc", "settings": {"mode": "c"}, "parameter_changes": []}],
                            "rationale": "branch from T1",
                        },
                        "reasoning": "branch",
                    }), usage={})
                return ChatResult(text=json.dumps({"explore": 0, "sketch": None, "reasoning": "done"}), usage={})
            if "NEXT iteration" in content:
                return ChatResult(text=json.dumps({"af": "EI", "reasoning": "ok"}), usage={})
            return ChatResult(text=json.dumps({"pick": 1, "reasoning": "ok"}), usage={})

    llm = _BranchLLM()
    summary = run_domain_topology_loop(
        _TemplatedDomain(),
        output_dir=tmp_path / "branch_blind",
        agent_llm=llm,
        bo_llm=llm,
        total_budget=22,
        n_brief=6,
        n_full_min=4,
        n_init=3,
        seed=42,
        prompt_mode="blinded",
    )
    assert summary["topologies_simulated"] == 3
    assert summary["topology_dims"] == [2, 3, 3]
    assert summary["failures"]["F1_rejected_sketches"] == 1
    assert summary["failures"]["F4_llm_fallbacks"] == 0
    for p in llm.prompts:
        if "D1_POTENTIAL_ESTIMATION" in p or "D2_TOPOLOGY_PROPOSAL" in p:
            assert "toy context" not in p
            assert "toy diag" not in p
            assert "SYM_TASK" in p


def test_llm_client_extract_json_and_reasoning_content_fallback() -> None:
    from types import SimpleNamespace
    from poweragent.llm.client import LLMClient, extract_json

    assert extract_json('<think>{"a":1}</think>\n```json\n{"af":"UCB","nested":{"k":2}}\n```') == {"af": "UCB", "nested": {"k": 2}}
    cli = LLMClient.__new__(LLMClient)
    cli.model = "fake"
    cli.temperature = 0.0
    cli.max_tokens = 128
    cli.max_retries = 0
    cli.reasoning_effort = None
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="", reasoning_content='{"af":"EI","pick":1}'))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )
    cli._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: fake_resp)))
    res = cli.chat([{"role": "user", "content": "hi"}])
    assert json.loads(res.text) == {"af": "EI", "pick": 1}


def test_summarize_results_seed_alignment_and_nan_safe(tmp_path: Path) -> None:
    from scripts.run_experiment_suite import summarize_results

    for meth, vals in [("poweragent_plmabo", {42: 10.0, 44: 12.0}), ("optuna_tpe", {42: 10.0, 43: 99.0, 44: 12.0}), ("baseline_std_bo", {42: 8.0, 44: 8.0})]:
        for s, v in vals.items():
            d = tmp_path / "main" / "D4-A_robogrammar_steps" / meth / f"seed_{s}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "run_summary.json").write_text(json.dumps({
                "ok": True,
                "seed": s, "global_best_fom": v, "feasible_run": True,
                "evals_used": 10, "feasible_evals": 10, "best_so_far_curve": [v] * 10,
            }), encoding="utf-8")
    rep = summarize_results(tmp_path, min_seeds=2)
    st = rep["pairwise_stats"]["main:D4-A_robogrammar_steps:pa_vs_optuna_tpe"]
    assert st["n_paired"] == 2
    assert st["cliffs_delta"] == 0.0
    assert np.isfinite(st["paired_p"]) and np.isfinite(st["p_holm"])


def test_api_failure_marks_run_not_ok_and_aborts_fast(tmp_path: Path) -> None:
    from scripts.run_experiment_suite import summarize_results

    class _AlwaysFailLLM:
        def chat(self, messages, **kwargs):
            del messages, kwargs
            raise RuntimeError("Error code: 500 - simulated outage")

    s = run_domain_topology_loop(
        _ToyHeteroDomain(),
        output_dir=tmp_path / "main" / "D4-A_robogrammar_steps" / "poweragent_plmabo" / "seed_42",
        agent_llm=_AlwaysFailLLM(),
        bo_llm=_AlwaysFailLLM(),
        total_budget=30,
        n_brief=10,
        n_full_min=5,
        n_init=3,
        seed=42,
    )
    assert s["ok"] is False
    assert "fatal_llm_api_failure" in str(s["invalid_reason"])
    assert s["llm_usage"]["api_errors"] >= 3
    assert s["evals_used"] < 30
    rep = summarize_results(tmp_path, min_seeds=1)
    assert rep["total_runs"] == 0
    assert len(rep["rejected_runs"]) == 1


def test_skip_existing_rejects_budget_and_ok_mismatch(tmp_path: Path) -> None:
    from scripts.run_experiment_suite import JobSpec, _run_one_job, BENCHMARK_SUITE_REGISTRY

    orig = BENCHMARK_SUITE_REGISTRY.get("D1-A_analoggym_ota")
    BENCHMARK_SUITE_REGISTRY["D1-A_analoggym_ota"] = lambda **kw: _ToyHeteroDomain()
    try:
        j30 = JobSpec(
            domain_id="D1-A_analoggym_ota", method_name="optuna_tpe", seed=42,
            output_root=tmp_path, budget=10, n_brief=5, n_full_min=5, n_init=3,
            pool_size=16, top_k=3, llm_interval=1, merge_a1_a2=False,
            provider="openai", model=None, reasoning_effort=None, bo_model=None,
            bo_reasoning_effort=None, temperature=0.0, skip_existing=True,
        )
        r1 = _run_one_job(j30)
        assert r1["evals_used"] == 10
        j15 = JobSpec(**{**j30.__dict__, "budget": 15})
        r2 = _run_one_job(j15)
        assert r2["evals_used"] == 15
    finally:
        if orig is not None:
            BENCHMARK_SUITE_REGISTRY["D1-A_analoggym_ota"] = orig


def test_summarize_results_enforces_min_seeds_and_detects_mixed_config(tmp_path: Path) -> None:
    from scripts.run_experiment_suite import summarize_results

    # Complete clean baseline (5 seeds)
    for s in range(42, 47):
        d = tmp_path / "main" / "D4-A_robogrammar_steps" / "baseline_std_bo" / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_summary.json").write_text(json.dumps({
            "ok": True, "seed": s, "global_best_fom": 10.0, "feasible_run": True,
            "evals_used": 150, "feasible_evals": 150, "best_so_far_curve": [10.0] * 150,
            "protocol": {"inner_policy": "standard"},
        }), encoding="utf-8")
    # 1-seed incomplete method
    d_inc = tmp_path / "main" / "D4-A_robogrammar_steps" / "optuna_tpe" / "seed_42"
    d_inc.mkdir(parents=True, exist_ok=True)
    (d_inc / "run_summary.json").write_text(json.dumps({
        "ok": True, "agent": "optuna_tpe", "seed": 42, "global_best_fom": 12.0,
        "feasible_run": True, "evals_used": 150, "feasible_evals": 150,
        "best_so_far_curve": [12.0] * 150,
    }), encoding="utf-8")
    # 5-seed mixed-model method
    for idx, s in enumerate(range(42, 47)):
        dm = tmp_path / "main" / "D4-A_robogrammar_steps" / "poweragent_plmabo" / f"seed_{s}"
        dm.mkdir(parents=True, exist_ok=True)
        (dm / "run_summary.json").write_text(json.dumps({
            "ok": True, "seed": s, "global_best_fom": 15.0, "feasible_run": True,
            "evals_used": 150, "feasible_evals": 150, "best_so_far_curve": [15.0] * 150,
            "protocol": {"inner_policy": "plmabo"},
            "llm_runtime": {"model": "model_A" if idx < 4 else "model_B"},
        }), encoding="utf-8")
    # Failed seed must be rejected
    d_bad = tmp_path / "main" / "D4-A_robogrammar_steps" / "smac3" / "seed_42"
    d_bad.mkdir(parents=True, exist_ok=True)
    (d_bad / "run_summary.json").write_text(json.dumps({
        "ok": False, "invalid_reason": "fatal_llm_api_failure", "seed": 42, "evals_used": 20,
    }), encoding="utf-8")

    rep = summarize_results(tmp_path, min_seeds=5)
    by_m = {r["method"]: r for r in rep["rows"]}
    assert by_m["baseline_std_bo"]["status"] == "OK"
    assert by_m["baseline_std_bo"]["publishable"] is True
    assert by_m["optuna_tpe"]["status"] == "INCOMPLETE"
    assert by_m["optuna_tpe"]["publishable"] is False
    assert by_m["optuna_tpe"]["gain_pct"] is None
    assert by_m["optuna_tpe"]["preliminary_gain_pct"] == pytest.approx(20.0)
    assert by_m["poweragent_plmabo"]["status"] == "MIXED_CONFIG"
    assert by_m["poweragent_plmabo"]["publishable"] is False
    assert by_m["poweragent_plmabo"]["gain_pct"] is None
    assert by_m["poweragent_plmabo"]["preliminary_gain_pct"] is None
    assert len(rep["rejected_runs"]) == 1


def test_ota_w_tail_um_changes_generated_netlist() -> None:
    from poweragent.domains.simulators.analog_gym import AnalogGymOTADomain

    dom = AnalogGymOTADomain()
    t1 = dom.baseline_topology()
    p_base = {k: 0.5 * (lo + hi) for k, (lo, hi) in t1.param_bounds.items()}
    n_lo = dom._build_netlist(t1, {**p_base, "W_tail_um": 10.0})
    n_hi = dom._build_netlist(t1, {**p_base, "W_tail_um": 220.0})
    assert n_lo != n_hi
    assert "MTAIL ntail n_tail_bias 0 0 nch_130 W=10.000u" in n_lo
    assert "MTAIL ntail n_tail_bias 0 0 nch_130 W=220.000u" in n_hi


def test_cmaes_consumes_full_budget_on_flat_infeasible_domain(tmp_path: Path) -> None:
    class _FlatInfeasDomain(_ToyHeteroDomain):
        def evaluate(self, topology: Topology, params) -> SimResult:
            return SimResult(params=dict(params), bv=0.0, rsp=0.0, fom=-100.0, feasible=False, diagnostics={"solver_failed": True})

    s = run_random_op_cmaes(_FlatInfeasDomain(), output_dir=tmp_path / "cma_flat", total_budget=40, n_brief=15, seed=42, n_topos=3)
    assert s["evals_used"] == 40
    assert s["feasible_run"] is False


def test_llm_client_fails_fast_on_402_without_retrying() -> None:
    from types import SimpleNamespace
    from poweragent.llm.client import LLMClient

    class _QuotaErr(RuntimeError):
        status_code = 402

    calls = 0

    def _boom(**kw):
        nonlocal calls
        del kw
        calls += 1
        raise _QuotaErr("daily_quota_exceeded")

    cli = LLMClient.__new__(LLMClient)
    cli.model = "fake"
    cli.temperature = 0.0
    cli.max_tokens = 128
    cli.max_retries = 8
    cli.reasoning_effort = None
    cli._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_boom)))
    with pytest.raises(_QuotaErr):
        cli.chat([{"role": "user", "content": "hi"}])
    assert calls == 1
