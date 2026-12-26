#!/usr/bin/env python3
"""Unified orchestrator for PowerAgent 5-domain x 2 = 10-benchmark Colab-ready suite.

Modes:
  check-env       Check availability of all 10 benchmarks and Panel B optimizers.
  estimate-calls  Calculate exact LLM API call counts and estimated tokens.
  ceiling-check   (0 LLM, CPU) Verify Oracle T* vs Baseline T1 ceiling gap & wall-time per eval.
  phase0          Colab fast-validation on P0 domains (2 seeds, B=60, 4 methods, interval=3+merge).
  run-cpu-only    (0 LLM, CPU) Run all 0-LLM main methods (+ optional Appendix D-1/D-2 defensive CPU).
  run-main        (RQ1 Table 1) Run 15-method Panel A/B/C suite across selected tiers/domains/seeds.
  run-ablation    (RQ2 Table 2) Run outer, inner, DomainPromptSpec, and fixed-AF ablations.
  run-sensitivity (RQ4 Table 4) Run tightness, hyperparam, throttling, and multi-API sweeps.
  run-defensive   (Appendix D) Run D-1..D-5 defensive experiments.
  summarize       Aggregate run_summary.json into Markdown, JSON, CSV, and statistical tests.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import friedmanchisquare, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PROMPT_REVISION = "v5.1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "optimization"))

from optimization.LLM_BO.paper_optimizers import LLM_INNER_POLICIES
from scripts.suite_version import check_comparable, provenance, source_id, version
from poweragent.baselines.open_baselines import (
    run_multi_topo_hyperband,
    run_optuna_tpe,
    run_random_op_cmaes,
    run_random_op_turbo,
    run_smac3,
)
from poweragent.domains.simulators import (
    AnalogGymLDODomain,
    AnalogGymOTADomain,
    BENCHMARK_SUITE_REGISTRY,
    BENCHMARK_TIERS,
    JAHSBench201Domain,
    MLEBenchLiteDomain,
    PyBaMMDFNBatteryDomain,
    RoboGrammarMuJoCoDomain,
)
from poweragent.llm.runtime_config import build_real_llm, load_llm_config
from poweragent.topology_loop import run_domain_topology_loop


# 15 open-source reproducible Panel A / B / C methods
PANEL_METHODS: Dict[str, Dict[str, Any]] = {
    "baseline_std_bo": {"kind": "fixed_t1", "inner_policy": "standard", "uses_llm": False},
    "oracle_std_bo": {"kind": "fixed_oracle", "inner_policy": "standard", "uses_llm": False},
    "oracle_plmabo": {"kind": "fixed_oracle", "inner_policy": "plmabo", "uses_llm": True},
    "smac3": {"kind": "smac3", "uses_llm": False},
    "optuna_tpe": {"kind": "optuna_tpe", "uses_llm": False},
    "random_op_turbo": {"kind": "random_op_turbo", "uses_llm": False},
    "random_op_cmaes": {"kind": "random_op_cmaes", "uses_llm": False},
    "multi_topo_hyperband": {"kind": "multi_topo_hyperband", "uses_llm": False},
    "opro_direct_llm": {"kind": "pa", "inner_policy": "direct-llm", "uses_llm": True},
    "llambo": {"kind": "pa", "inner_policy": "llambo", "uses_llm": True},
    "poweragent_lmabo": {"kind": "pa", "inner_policy": "lmabo", "uses_llm": True},
    "react_greedy_plmabo": {"kind": "pa", "inner_policy": "plmabo", "d1_mode": "greedy", "d2_mode": "llm", "enable_d3": False, "uses_llm": True},
    "poweragent_gp_hedge": {"kind": "pa", "inner_policy": "gp-hedge", "uses_llm": True},
    "poweragent_std_bo": {"kind": "pa", "inner_policy": "standard", "uses_llm": True},
    "poweragent_plmabo": {"kind": "pa", "inner_policy": "plmabo", "uses_llm": True},
}

CPU_MAIN_METHODS = [
    "baseline_std_bo",
    "oracle_std_bo",
    "smac3",
    "optuna_tpe",
    "random_op_turbo",
    "random_op_cmaes",
    "multi_topo_hyperband",
]

ABLATION_SPECS: Dict[str, Dict[str, Any]] = {
    "full": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo", "prompt_mode": "full"},
    "wo_d2": {"d1_mode": "full", "d2_mode": "disabled", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo"},
    "d2_random_op": {"d1_mode": "full", "d2_mode": "random_op", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo"},
    "wo_d1": {"d1_mode": "greedy", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo"},
    "d1_fom_only": {"d1_mode": "fom_only", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo"},
    "d1_gp_rollout": {"d1_mode": "gp_rollout", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo"},
    "wo_d3": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": False, "resume_history": True, "inner_policy": "plmabo"},
    "wo_resume": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": False, "inner_policy": "plmabo"},
    "a1_only": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "a1-only"},
    "a2_only": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "a2-only"},
    "wo_domain_prompt": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo", "prompt_mode": "none"},
    "prompt_diag_only": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "plmabo", "prompt_mode": "diag_only"},
    "constraint_aware": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "constraint-aware"},
    "random_af": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "random-af"},
    "adaptive_af": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "adaptive-af"},
    "fixed_ei": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-EI"},
    "fixed_logei": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-LogEI"},
    "fixed_pi": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-PI"},
    "fixed_ucb": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-UCB"},
    "fixed_ts": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-TS"},
    "fixed_mes": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-MES"},
    "fixed_kg": {"d1_mode": "full", "d2_mode": "llm", "enable_d3": True, "resume_history": True, "inner_policy": "fixed-KG"},
}


def resolve_domains(tier: str, domains_arg: Optional[Sequence[str]]) -> List[str]:
    if domains_arg:
        return list(domains_arg)
    if tier == "p0":
        return list(BENCHMARK_TIERS["p0"])
    if tier == "p1":
        return list(BENCHMARK_TIERS["p1"])
    return list(BENCHMARK_TIERS["p0"]) + list(BENCHMARK_TIERS["p1"])


def check_env_report() -> Dict[str, Any]:
    sim_checks = [
        {"id": "D1-A_analoggym_ota", "tier": "p0", **AnalogGymOTADomain.check_environment()},
        {"id": "D1-B_analoggym_ldo", "tier": "p1", **AnalogGymLDODomain.check_environment()},
        {"id": "D2-A_mle_nomad2018", "tier": "p0", **MLEBenchLiteDomain.check_environment(task="nomad2018")},
        {"id": "D2-B_mle_spooky_author", "tier": "p1", **MLEBenchLiteDomain.check_environment(task="spooky_author")},
        {"id": "D3-A_jahs_cifar10", "tier": "p0", **JAHSBench201Domain.check_environment()},
        {"id": "D3-B_jahs_colorectal", "tier": "p1", **JAHSBench201Domain.check_environment("colorectal_histology")},
        {"id": "D4-A_robogrammar_steps", "tier": "p0", **RoboGrammarMuJoCoDomain.check_environment()},
        {"id": "D4-B_robogrammar_ridged_gap", "tier": "p1", **RoboGrammarMuJoCoDomain.check_environment()},
        {"id": "D5-A_pybamm_fastcharge", "tier": "p0", **PyBaMMDFNBatteryDomain.check_environment()},
        {"id": "D5-B_pybamm_longlife", "tier": "p1", **PyBaMMDFNBatteryDomain.check_environment()},
    ]
    opt_checks = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("optuna", "smac", "ConfigSpace", "cma", "lightgbm", "openai", "yaml")
    }
    return {
        "python": sys.version,
        "benchmarks": sim_checks,
        "ready_count": sum(1 for c in sim_checks if c["ready"]),
        "total_benchmarks": len(sim_checks),
        "optimizers_and_deps": opt_checks,
    }


def _calls_for_run(
    *,
    budget: int,
    n_brief: int,
    n_init: int,
    avg_topos: int,
    llm_interval: int,
    merge_a1_a2: bool,
    outer_d1: bool,
    outer_d2: bool,
    inner_calls_per_step: int,
    fixed_topo: bool = False,
) -> int:
    if fixed_topo:
        bo_steps = max(budget - n_init, 0)
        outer_calls = 0
    else:
        bo_steps = avg_topos * max(n_brief - n_init, 0) + max(budget - avg_topos * n_brief, 0)
        outer_calls = avg_topos * ((1 if outer_d1 else 0) + (1 if outer_d2 else 0))
    active = math.ceil(bo_steps / max(llm_interval, 1)) if inner_calls_per_step > 0 else 0
    per_step = 1 if (merge_a1_a2 and inner_calls_per_step == 2) else inner_calls_per_step
    return outer_calls + active * per_step


def estimate_api_calls(
    *,
    tier: str = "all",
    n_seeds: int = 5,
    budget: int = 150,
    n_brief: int = 30,
    n_init: int = 5,
    avg_topos: int = 3,
    llm_interval: int = 1,
    merge_a1_a2: bool = False,
) -> Dict[str, Any]:
    p0_n = len(BENCHMARK_TIERS["p0"])
    selected_n = p0_n if tier == "p0" else (len(BENCHMARK_TIERS["p1"]) if tier == "p1" else 10)
    pm = {
        "cpu_0llm_methods": 0,
        "oracle_plmabo": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=1, llm_interval=llm_interval, merge_a1_a2=merge_a1_a2, outer_d1=False, outer_d2=False, inner_calls_per_step=2, fixed_topo=True),
        "opro_direct_llm": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=1, merge_a1_a2=False, outer_d1=True, outer_d2=True, inner_calls_per_step=1),
        "llambo": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=llm_interval, merge_a1_a2=False, outer_d1=True, outer_d2=True, inner_calls_per_step=1),
        "poweragent_lmabo": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=llm_interval, merge_a1_a2=False, outer_d1=True, outer_d2=True, inner_calls_per_step=1),
        "react_greedy_plmabo": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=llm_interval, merge_a1_a2=merge_a1_a2, outer_d1=False, outer_d2=True, inner_calls_per_step=2),
        "poweragent_gp_hedge": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=llm_interval, merge_a1_a2=merge_a1_a2, outer_d1=True, outer_d2=True, inner_calls_per_step=0),
        "poweragent_std_bo": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=llm_interval, merge_a1_a2=merge_a1_a2, outer_d1=True, outer_d2=True, inner_calls_per_step=0),
        "poweragent_plmabo": _calls_for_run(budget=budget, n_brief=n_brief, n_init=n_init, avg_topos=avg_topos, llm_interval=llm_interval, merge_a1_a2=merge_a1_a2, outer_d1=True, outer_d2=True, inner_calls_per_step=2),
    }
    main_1seed = sum(pm.values())
    total_main = main_1seed * n_seeds * selected_n
    return {
        "tier": tier,
        "n_benchmarks": selected_n,
        "n_seeds": n_seeds,
        "llm_interval": llm_interval,
        "merge_a1_a2": merge_a1_a2,
        "per_run_1seed": pm,
        "main_table_1seed_sum": main_1seed,
        "main_table_total_calls": total_main,
        "estimated_main_tokens_m": round(total_main * 3.9 / 1000.0, 2),
    }


def _load_llm_pair(
    provider: str,
    model: Optional[str],
    temperature: float = 0.0,
    reasoning_effort: Optional[str] = None,
) -> tuple[Any, Dict[str, Any]]:
    cfg = load_llm_config(
        ROOT / ".env",
        provider=provider,
        model=model,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
    return build_real_llm(cfg), {
        "service_tier": cfg.service_tier,
        "prompt_cache_key": cfg.prompt_cache_key,
        "provider": cfg.provider,
        "model": cfg.model,
        "temperature": cfg.temperature,
        "reasoning_effort": cfg.reasoning_effort,
        "max_tokens": cfg.max_tokens,
    }


@dataclass(frozen=True)
class JobSpec:
    domain_id: str
    method_name: str
    seed: int
    output_root: Path
    budget: int
    n_brief: int
    n_full_min: int
    n_init: int
    pool_size: int
    top_k: int
    llm_interval: int
    merge_a1_a2: bool
    provider: str
    model: Optional[str]
    reasoning_effort: Optional[str]
    bo_model: Optional[str]
    bo_reasoning_effort: Optional[str]
    temperature: float
    skip_existing: bool
    domain_kwargs: Optional[Dict[str, Any]] = None
    override_spec: Optional[Dict[str, Any]] = None
    subdir_prefix: str = "main"


def _resolve_llm_meta(job: JobSpec) -> Dict[str, Any]:
    cfg = load_llm_config(
        ROOT / ".env",
        provider=job.provider,
        model=job.model,
        temperature=job.temperature,
        reasoning_effort=job.reasoning_effort,
    )
    meta: Dict[str, Any] = {
        "service_tier": cfg.service_tier,
        "prompt_cache_key": cfg.prompt_cache_key,
        "prompt_revision": PROMPT_REVISION,
        "provider": cfg.provider,
        "model": cfg.model,
        "temperature": cfg.temperature,
        "reasoning_effort": cfg.reasoning_effort,
        "max_tokens": cfg.max_tokens,
    }
    eff_bo_model = job.bo_model or job.model
    eff_bo_effort = job.bo_reasoning_effort if job.bo_reasoning_effort is not None else job.reasoning_effort
    if eff_bo_model != job.model or eff_bo_effort != job.reasoning_effort:
        bo_cfg = load_llm_config(
            ROOT / ".env",
            provider=job.provider,
            model=eff_bo_model,
            temperature=job.temperature,
            reasoning_effort=eff_bo_effort,
        )
        meta["bo_model"] = bo_cfg.model
        meta["bo_reasoning_effort"] = bo_cfg.reasoning_effort
    return meta


def _read_llm_runtime(summary: Mapping[str, Any], summary_path: Path) -> Dict[str, Any]:
    rt = summary.get("llm_runtime")
    if isinstance(rt, Mapping) and rt:
        return dict(rt)
    ctx_path = summary_path.parent / "project_context.json"
    if ctx_path.is_file():
        try:
            ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
            ctx_rt = ctx.get("llm_runtime")
            if isinstance(ctx_rt, Mapping):
                return dict(ctx_rt)
        except Exception:
            pass
    return {}


def _existing_summary_matches(
    existing: Mapping[str, Any],
    summary_file: Path,
    *,
    job: JobSpec,
    domain_name: str,
    spec: Mapping[str, Any],
    kind: str,
    needs_llm: bool,
    expected_llm_meta: Mapping[str, Any],
) -> tuple[bool, str]:
    if existing.get("ok") is not True:
        return False, "not_ok"
    if int(existing.get("evals_used", -1)) != int(job.budget):
        return False, f"evals_used:{existing.get('evals_used')}!={job.budget}"
    if int(existing.get("seed", -1)) != int(job.seed):
        return False, f"seed:{existing.get('seed')}!={job.seed}"
    if existing.get("domain") != domain_name:
        return False, f"domain:{existing.get('domain')}!={domain_name}"
    if int((existing.get("llm_usage") or {}).get("api_errors", 0) or 0) > 0:
        return False, "nonzero_api_errors"

    proto = existing.get("protocol") or {}
    if kind in {"optuna_tpe", "smac3", "random_op_turbo", "random_op_cmaes", "multi_topo_hyperband"}:
        if existing.get("agent") != kind:
            return False, f"agent:{existing.get('agent')}!={kind}"
        if int(proto.get("total_budget", -1)) != int(job.budget):
            return False, f"total_budget:{proto.get('total_budget')}!={job.budget}"
        return True, "ok"

    expected_n_brief = job.budget if kind in {"fixed_t1", "fixed_oracle"} else int(spec.get("n_brief_override", job.n_brief))
    expected_n_full_min = 0 if kind in {"fixed_t1", "fixed_oracle"} else int(spec.get("n_full_min_override", job.n_full_min))
    expected_d1 = "greedy" if kind in {"fixed_t1", "fixed_oracle"} else str(spec.get("d1_mode", "full"))
    expected_d2 = "disabled" if kind in {"fixed_t1", "fixed_oracle"} else str(spec.get("d2_mode", "llm"))
    expected_proto = {
        "N_max": int(job.budget),
        "n_brief": min(expected_n_brief, int(job.budget)),
        "n_full_min": expected_n_full_min,
        "n_init": int(job.n_init),
        "inner_policy": spec.get("inner_policy", "standard" if kind in {"fixed_t1", "fixed_oracle"} else "plmabo"),
        "pool_size": int(spec.get("pool_size_override", job.pool_size)),
        "top_k": int(spec.get("top_k_override", job.top_k)),
        "llm_interval": int(spec.get("llm_interval", job.llm_interval)),
        "merge_a1_a2": bool(spec.get("merge_a1_a2", job.merge_a1_a2)),
        "kernel_type": str(spec.get("kernel_type", "matern52")),
        "n_restarts_optimizer": int(spec.get("n_restarts_optimizer", 0)),
        "d1_mode": expected_d1,
        "d2_mode": expected_d2,
        "enable_d3": bool(spec.get("enable_d3", True)),
        "resume_history": bool(spec.get("resume_history", True)),
    }
    for k, exp_v in expected_proto.items():
        if proto.get(k) != exp_v:
            return False, f"protocol.{k}:{proto.get(k)}!={exp_v}"
    if existing.get("prompt_mode", "full") != str(spec.get("prompt_mode", "full")):
        return False, "prompt_mode_mismatch"
    if abs(float(existing.get("noise_std", 0.0) or 0.0) - float(spec.get("noise_std", 0.0))) > 1e-9:
        return False, "noise_std_mismatch"
    if needs_llm:
        ex_llm = _read_llm_runtime(existing, summary_file)
        for k in ("provider", "model", "reasoning_effort", "bo_model", "bo_reasoning_effort", "max_tokens", "prompt_revision", "service_tier", "prompt_cache_key"):
            if ex_llm.get(k) != expected_llm_meta.get(k):
                return False, f"llm.{k}:{ex_llm.get(k)}!={expected_llm_meta.get(k)}"
        if abs(float(ex_llm.get("temperature", -1.0)) - float(expected_llm_meta.get("temperature", 0.0))) > 1e-9:
            return False, "llm.temperature_mismatch"
    return True, "ok"


def _run_one_job(job: JobSpec) -> Dict[str, Any]:
    out_dir = job.output_root / job.subdir_prefix / job.domain_id / job.method_name / f"seed_{job.seed}"
    summary_file = out_dir / "run_summary.json"
    domain = BENCHMARK_SUITE_REGISTRY[job.domain_id](**(job.domain_kwargs or {}))
    spec = job.override_spec or PANEL_METHODS[job.method_name]
    kind = spec.get("kind", "pa")
    needs_llm = bool(spec.get("uses_llm", False))
    stamp = provenance(job.domain_id, domain)
    package = {"optuna_tpe": "optuna", "smac3": "smac", "random_op_cmaes": "cma"}.get(kind)
    engine = {package: version(package)} if package else {}
    if needs_llm:
        engine["openai"] = version("openai")
    existing = None
    if summary_file.is_file():
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        if existing.get("provenance") != stamp or existing.get("engine_versions") != engine:
            raise ValueError(f"Unversioned or incompatible result at {out_dir}. Use a fresh --output-root.")
    elif out_dir.is_dir() and any(out_dir.iterdir()):
        raise ValueError(f"Partial logs at {out_dir}. Preserve them and use a fresh --output-root.")
    expected_llm_meta: Dict[str, Any] = _resolve_llm_meta(job) if needs_llm else {}

    if job.skip_existing and existing is not None:
        ok_match, reason = _existing_summary_matches(
            existing, summary_file, job=job, domain_name=domain.spec.name,
            spec=spec, kind=kind, needs_llm=needs_llm, expected_llm_meta=expected_llm_meta,
        )
        if ok_match:
            print(f"[SKIP] {out_dir}", flush=True)
            return existing
        print(f"[RERUN_MISMATCH] {job.domain_id} | {job.method_name} seed={job.seed} reason={reason}", flush=True)

    result = _execute_job(job, domain, spec, kind, needs_llm, out_dir)
    result.update(provenance=stamp, engine_versions=engine)
    temp = summary_file.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(summary_file)
    return result


def _execute_job(job, domain, spec, kind, needs_llm, out_dir):
    if kind == "optuna_tpe":
        return run_optuna_tpe(domain, output_dir=out_dir, total_budget=job.budget, seed=job.seed)
    if kind == "smac3":
        return run_smac3(domain, output_dir=out_dir, total_budget=job.budget, seed=job.seed)
    if kind == "random_op_turbo":
        return run_random_op_turbo(domain, output_dir=out_dir, total_budget=job.budget, n_brief=job.n_brief, n_init=job.n_init, seed=job.seed, pool_size=job.pool_size)
    if kind == "random_op_cmaes":
        return run_random_op_cmaes(domain, output_dir=out_dir, total_budget=job.budget, n_brief=job.n_brief, seed=job.seed)
    if kind == "multi_topo_hyperband":
        return run_multi_topo_hyperband(domain, output_dir=out_dir, total_budget=job.budget, n_init=job.n_init, seed=job.seed, pool_size=job.pool_size)

    agent_llm = None
    bo_llm = None
    llm_meta: Dict[str, Any] = {}
    if needs_llm:
        agent_llm, agent_meta = _load_llm_pair(
            job.provider,
            job.model,
            temperature=job.temperature,
            reasoning_effort=job.reasoning_effort,
        )
        eff_bo_model = job.bo_model or job.model
        eff_bo_effort = job.bo_reasoning_effort if job.bo_reasoning_effort is not None else job.reasoning_effort
        if eff_bo_model != job.model or eff_bo_effort != job.reasoning_effort:
            bo_llm, bo_meta = _load_llm_pair(
                job.provider,
                eff_bo_model,
                temperature=job.temperature,
                reasoning_effort=eff_bo_effort,
            )
            llm_meta = {**agent_meta, "bo_model": bo_meta["model"], "bo_reasoning_effort": bo_meta["reasoning_effort"]}
        else:
            bo_llm = agent_llm
            llm_meta = agent_meta
        llm_meta["prompt_revision"] = PROMPT_REVISION

    common_kw = dict(
        output_dir=out_dir,
        total_budget=job.budget,
        n_init=job.n_init,
        seed=job.seed,
        inner_policy=spec.get("inner_policy", "standard"),
        pool_size=int(spec.get("pool_size_override", job.pool_size)),
        top_k=int(spec.get("top_k_override", job.top_k)),
        llm_interval=int(spec.get("llm_interval", job.llm_interval)),
        merge_a1_a2=bool(spec.get("merge_a1_a2", job.merge_a1_a2)),
        kernel_type=str(spec.get("kernel_type", "matern52")),
        n_restarts_optimizer=int(spec.get("n_restarts_optimizer", 0)),
        prompt_mode=str(spec.get("prompt_mode", "full")),
        noise_std=float(spec.get("noise_std", 0.0)),
        llm_runtime=llm_meta,
    )
    if kind == "fixed_t1":
        return run_domain_topology_loop(domain, agent_llm=None, bo_llm=bo_llm, n_brief=job.budget, n_full_min=0, d1_mode="greedy", d2_mode="disabled", start_topology=domain.baseline_topology(), **common_kw)
    if kind == "fixed_oracle":
        return run_domain_topology_loop(domain, agent_llm=None, bo_llm=bo_llm, n_brief=job.budget, n_full_min=0, d1_mode="greedy", d2_mode="disabled", start_topology=domain.oracle_topology(), **common_kw)

    inner_pol = spec.get("inner_policy", "plmabo")
    use_agent = spec.get("d1_mode", "full") in {"full", "fom_only"} or spec.get("d2_mode", "llm") == "llm"
    use_bo_llm = inner_pol in LLM_INNER_POLICIES
    return run_domain_topology_loop(
        domain,
        agent_llm=agent_llm if use_agent else None,
        bo_llm=bo_llm if use_bo_llm else None,
        n_brief=int(spec.get("n_brief_override", job.n_brief)),
        n_full_min=int(spec.get("n_full_min_override", job.n_full_min)),
        d1_mode=str(spec.get("d1_mode", "full")),
        d2_mode=str(spec.get("d2_mode", "llm")),
        enable_d3=bool(spec.get("enable_d3", True)),
        resume_history=bool(spec.get("resume_history", True)),
        **common_kw,
    )


def _cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    denom = max(len(x) * len(y), 1)
    return (gt - lt) / denom


def _n_threshold(curve: Sequence[Optional[float]], target: float) -> Optional[int]:
    for idx, val in enumerate(curve, start=1):
        if val is not None and val >= target:
            return idx
    return None


def _run_config_sig(rec: Mapping[str, Any], summary_path: Path) -> tuple[Any, ...]:
    proto = rec.get("protocol") or {}
    llm_rt = _read_llm_runtime(rec, summary_path)
    return (
        int(rec.get("evals_used", 0) or 0),
        json.dumps(rec.get("engine_versions"), sort_keys=True),
        tuple(proto.get(k) for k in ("n_init", "n_brief", "n_full_min", "pool_size", "top_k", "n_restarts_optimizer")),
        llm_rt.get("provider"),
        rec.get("agent") or proto.get("inner_policy"),
        proto.get("llm_interval"),
        proto.get("merge_a1_a2"),
        proto.get("d1_mode"),
        proto.get("d2_mode"),
        proto.get("enable_d3"),
        proto.get("resume_history"),
        rec.get("prompt_mode", "full"),
        float(rec.get("noise_std", 0.0) or 0.0),
        proto.get("kernel_type"),
        llm_rt.get("model"),
        llm_rt.get("reasoning_effort"),
        llm_rt.get("bo_model"),
        llm_rt.get("bo_reasoning_effort"),
        llm_rt.get("temperature"),
        llm_rt.get("max_tokens"),
        llm_rt.get("prompt_revision"),
        llm_rt.get("service_tier"),
    )


def summarize_results(output_root: Path, *, min_seeds: int = 5) -> Dict[str, Any]:
    summaries: List[Dict[str, Any]] = []
    rejected_runs: List[Dict[str, Any]] = []
    for path in sorted(output_root.rglob("run_summary.json")):
        rel_str = str(path.relative_to(output_root))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            rejected_runs.append({"path": rel_str, "ok": False, "invalid_reason": f"bad_json:{exc}", "api_errors": None})
            continue
        api_errors = int((data.get("llm_usage") or {}).get("api_errors", 0) or 0)
        evals_used = int(data.get("evals_used", 0) or 0)
        protocol = data.get("protocol") or {}
        budget = protocol.get("N_max", protocol.get("total_budget"))
        budget_mismatch = budget is not None and evals_used != int(budget)
        if data.get("ok") is not True or api_errors > 0 or evals_used <= 0 or budget_mismatch:
            reason = "api_errors>0" if api_errors > 0 else "not_ok"
            if budget_mismatch:
                reason = f"evals_used_mismatch:{evals_used}!={budget}"
            rejected_runs.append({
                "path": rel_str,
                "ok": data.get("ok"),
                "invalid_reason": data.get("invalid_reason") or reason,
                "api_errors": api_errors,
            })
            continue
        parts = path.relative_to(output_root).parts
        if len(parts) >= 4:
            data.setdefault("_suite", parts[0])
            data.setdefault("_domain_id", parts[1])
            data.setdefault("_method", parts[2])
        data["_config_sig"] = _run_config_sig(data, path)
        summaries.append(data)

    source, gp_targets = check_comparable(summaries)
    grouped: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}
    for rec in summaries:
        grouped.setdefault(rec.get("_suite", "main"), {}).setdefault(rec.get("_domain_id", "unknown"), {}).setdefault(rec.get("_method", "unknown"), []).append(rec)

    table_rows: List[Dict[str, Any]] = []
    stats_out: Dict[str, Any] = {}
    status_counts = {"OK": 0, "INCOMPLETE": 0, "MIXED_CONFIG": 0, "DUPLICATE_SEED": 0}
    for suite, dom_map in sorted(grouped.items()):
        for dom, meth_map in sorted(dom_map.items()):
            # Always anchor Gain % to the suite's baseline_std_bo (or main/cpu_baseline baseline_std_bo)
            base_recs = meth_map.get("baseline_std_bo") or grouped.get("main", {}).get(dom, {}).get("baseline_std_bo") or grouped.get("cpu_baseline", {}).get(dom, {}).get("baseline_std_bo") or []
            ora_recs = meth_map.get("oracle_plmabo") or meth_map.get("oracle_std_bo") or grouped.get("main", {}).get(dom, {}).get("oracle_std_bo") or []
            def complete_reference(items):
                return (bool(items) and len(items) >= min_seeds
                        and len({r.get("seed") for r in items}) == len(items)
                        and len({r["_config_sig"] for r in items}) == 1)

            base_ok = complete_reference(base_recs)
            base_vals = [float(r["global_best_fom"]) for r in base_recs if r.get("global_best_fom") is not None]
            ora_vals = [float(r["global_best_fom"]) for r in ora_recs if r.get("global_best_fom") is not None]
            y_ref = float(np.mean(base_vals)) if base_vals and base_ok else None
            y_ora = float(np.mean(ora_vals)) if ora_vals and complete_reference(ora_recs) else None
            thr_20 = (y_ref + 0.20 * abs(y_ref)) if (y_ref is not None and abs(y_ref) > 1e-9) else None
            thr_50_ora = (y_ref + 0.50 * (y_ora - y_ref)) if (y_ref is not None and y_ora is not None and y_ora > y_ref) else None

            for meth, recs in sorted(meth_map.items()):
                unique_sigs = {r["_config_sig"] for r in recs}
                seeds = [r.get("seed") for r in recs]
                has_dup_seeds = len(seeds) != len(set(seeds))
                if len(unique_sigs) > 1:
                    status = "MIXED_CONFIG"
                elif has_dup_seeds:
                    status = "DUPLICATE_SEED"
                elif len(recs) < min_seeds:
                    status = "INCOMPLETE"
                else:
                    status = "OK"
                status_counts[status] += 1
                publishable = (status == "OK") and base_ok

                vals = [float(r["global_best_fom"]) for r in recs if r.get("global_best_fom") is not None]
                feas_runs = sum(1 for r in recs if r.get("feasible_run"))
                eval_tot = sum(int(r.get("evals_used", 0)) for r in recs)
                eval_feas = sum(int(r.get("feasible_evals", 0)) for r in recs)
                mean_val = float(np.mean(vals)) if vals else None
                std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                gain_pct_calc = (100.0 * (mean_val - y_ref) / max(abs(y_ref), 1e-9)) if (mean_val is not None and y_ref is not None) else None
                gain_std_calc = (100.0 * std_val / max(abs(y_ref), 1e-9)) if (vals and y_ref is not None) else None
                ora_norm_calc = (100.0 * (mean_val - y_ref) / (y_ora - y_ref)) if (mean_val is not None and y_ref is not None and y_ora is not None and abs(y_ora - y_ref) > 1e-9) else None

                gain_pct = round(gain_pct_calc, 2) if (publishable and gain_pct_calc is not None) else None
                gain_std = round(gain_std_calc, 2) if (publishable and gain_std_calc is not None) else None
                ora_norm = round(ora_norm_calc, 2) if (publishable and ora_norm_calc is not None) else None
                prelim_gain = round(gain_pct_calc, 2) if (status == "INCOMPLETE" and gain_pct_calc is not None) else None

                n20_hits = [_n_threshold(r.get("best_so_far_curve", []), thr_20) for r in recs] if thr_20 is not None else []
                n20_hits = [x for x in n20_hits if x is not None]
                n50_hits = [_n_threshold(r.get("best_so_far_curve", []), thr_50_ora) for r in recs] if thr_50_ora is not None else []
                n50_hits = [x for x in n50_hits if x is not None]

                anytime: Dict[str, Optional[float]] = {}
                for cp in ("30", "60", "90", "120", "150"):
                    cp_vals = [float(r["anytime_checkpoints"][cp]) for r in recs if r.get("anytime_checkpoints", {}).get(cp) is not None]
                    if cp_vals and y_ref is not None and publishable:
                        anytime[cp] = round(100.0 * (float(np.mean(cp_vals)) - y_ref) / max(abs(y_ref), 1e-9), 2)
                    else:
                        anytime[cp] = None

                table_rows.append({
                    "suite": suite,
                    "domain": dom,
                    "method": meth,
                    "status": status,
                    "publishable": publishable,
                    "config_consistent": len(unique_sigs) == 1,
                    "n_seeds": len(recs),
                    "feasible_runs": f"{feas_runs}/{len(recs)}",
                    "eval_fr_pct": round(100.0 * eval_feas / max(eval_tot, 1), 1),
                    "raw_mean": round(mean_val, 5) if mean_val is not None else None,
                    "raw_std": round(std_val, 5) if vals else None,
                    "gain_pct": gain_pct,
                    "gain_std": gain_std,
                    "preliminary_gain_pct": prelim_gain,
                    "oracle_norm_pct": ora_norm,
                    "n20_mean": round(float(np.mean(n20_hits)), 1) if n20_hits else None,
                    "n20_hits": f"{len(n20_hits)}/{len(recs)}",
                    "n50_ora_mean": round(float(np.mean(n50_hits)), 1) if n50_hits else None,
                    "anytime_gain_pct": anytime,
                    "wall_time_s": round(float(np.mean([r.get("timing", {}).get("wall_time_s", 0.0) for r in recs])), 2),
                    "sim_time_s": round(float(np.mean([r.get("timing", {}).get("sim_time_s", 0.0) for r in recs])), 2),
                    "gp_time_s": round(float(np.mean([r.get("timing", {}).get("gp_time_s", 0.0) for r in recs])), 2),
                    "llm_calls_mean": round(float(np.mean([r.get("llm_usage", {}).get("calls", 0) for r in recs])), 1),
                    "F1": sum(int(r.get("failures", {}).get("F1_rejected_sketches", 0)) for r in recs),
                    "F2": sum(int(r.get("failures", {}).get("F2_solver_failures", 0)) for r in recs),
                    "F3": sum(int(r.get("failures", {}).get("F3_infeasible_evals", 0)) for r in recs),
                    "F4": sum(int(r.get("failures", {}).get("F4_llm_fallbacks", 0)) for r in recs),
                })

            # Pairwise tests vs baseline_std_bo / optuna_tpe when poweragent_plmabo is present
            if "poweragent_plmabo" in meth_map:
                pa_by_seed = {
                    int(r["seed"]): float(r["global_best_fom"])
                    for r in meth_map["poweragent_plmabo"]
                    if r.get("global_best_fom") is not None and "seed" in r
                }
                for ref_m in ("optuna_tpe", "smac3", "random_op_turbo", "react_greedy_plmabo", "poweragent_lmabo", "poweragent_std_bo"):
                    if ref_m in meth_map:
                        rv_by_seed = {
                            int(r["seed"]): float(r["global_best_fom"])
                            for r in meth_map[ref_m]
                            if r.get("global_best_fom") is not None and "seed" in r
                        }
                        common_seeds = sorted(set(pa_by_seed) & set(rv_by_seed))
                        if len(common_seeds) >= 2:
                            pa_vals = [pa_by_seed[s] for s in common_seeds]
                            rv = [rv_by_seed[s] for s in common_seeds]
                            t_s, p_s = ttest_rel(pa_vals, rv)
                            t_val = float(t_s) if math.isfinite(float(t_s)) else 0.0
                            p_val = float(p_s) if math.isfinite(float(p_s)) else 1.0
                            try:
                                _, w_p = wilcoxon(pa_vals, rv)
                                w_val = float(w_p) if math.isfinite(float(w_p)) else 1.0
                            except ValueError:
                                w_val = 1.0
                            stats_out[f"{suite}:{dom}:pa_vs_{ref_m}"] = {
                                "n_paired": len(common_seeds),
                                "paired_t": t_val,
                                "paired_p": p_val,
                                "wilcoxon_p": w_val,
                                "cliffs_delta": round(_cliffs_delta(pa_vals, rv), 4),
                            }

    # Holm-Bonferroni correction over collected pairwise p-values
    p_items = sorted(stats_out.items(), key=lambda kv: kv[1]["paired_p"])
    m_tests = len(p_items)
    adjusted = 0.0
    for rank, (k, entry) in enumerate(p_items):
        adjusted = max(adjusted, min(1.0, entry["paired_p"] * (m_tests - rank)))
        entry["p_holm"] = round(adjusted, 6)

    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": source,
        "gp_targets": gp_targets,
        "rows": table_rows,
        "pairwise_stats": stats_out,
        "total_runs": len(summaries),
        "rejected_runs": rejected_runs,
        "integrity_summary": {
            "min_seeds": min_seeds,
            "valid_runs": len(summaries),
            "rejected_runs": len(rejected_runs),
            "ok_groups": status_counts["OK"],
            "incomplete_groups": status_counts["INCOMPLETE"],
            "mixed_config_groups": status_counts["MIXED_CONFIG"],
            "duplicate_seed_groups": status_counts["DUPLICATE_SEED"],
        },
    }
    (output_root / "summary_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if table_rows:
        csv_rows = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in table_rows]
        with (output_root / "summary_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    md = [
        "# PowerAgent Phase 0" if set(grouped) == {"phase0"} else "# PowerAgent Experiment Summary",
        "",
        f"Source: {source or 'unverified legacy'} | GP targets: {gp_targets or 'unknown'}",
        "",
        f"Integrity: valid={len(summaries)}, rejected={len(rejected_runs)}, min_seeds={min_seeds}, status={status_counts}",
        "",
        "| Suite | Domain | Method | Status | Seeds | FR (run / eval%) | Raw Mean ± SD | Gain (%) | Oracle-Norm (%) | N20% (hits) | Wall (s) | F1/F2/F3/F4 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in table_rows:
        raw_s = f"{r['raw_mean']} ± {r['raw_std']}" if r["raw_mean"] is not None else "—"
        gain_s = f"{r['gain_pct']} ± {r['gain_std']}" if r["gain_pct"] is not None else "—"
        md.append(
            f"| {r['suite']} | {r['domain']} | {r['method']} | {r['status']} | {r['n_seeds']} | "
            f"{r['feasible_runs']} ({r['eval_fr_pct']}%) | {raw_s} | "
            f"{gain_s} | "
            f"{r['oracle_norm_pct'] if r['oracle_norm_pct'] is not None else '—'} | "
            f"{r['n20_mean'] if r['n20_mean'] is not None else '—'} ({r['n20_hits']}) | "
            f"{r['wall_time_s']} | {r['F1']}/{r['F2']}/{r['F3']}/{r['F4']} |"
        )
    (output_root / "summary_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def _report_job(job: JobSpec, res: Mapping[str, Any]) -> None:
    label = f"{job.domain_id} | {job.method_name} seed={job.seed}"
    errors = (res.get("llm_usage") or {}).get("api_errors", 0)
    if res.get("ok") is not True or res.get("evals_used") != job.budget or errors:
        reason = str(res.get("invalid_reason") or "invalid_summary")
        # Keep provider response bodies out of console logs.
        status = re.search(r"Error code: \d{3}", reason)
        cause = status.group() if status else reason.split(":", 1)[0]
        raise RuntimeError(
            f"[FAIL] {label} evals={res.get('evals_used')}/{job.budget} api_errors={errors} reason={cause}"
        )
    print(f"[DONE] {label} best={res.get('global_best_fom')} feas={res.get('feasible_run')}", flush=True)


def _dispatch_jobs(jobs: List[JobSpec], workers: int) -> None:
    if workers <= 1:
        for job in jobs:
            _report_job(job, _run_one_job(job))
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one_job, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                _report_job(job, fut.result())
            except Exception:
                for pending in futs:
                    pending.cancel()
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description="PowerAgent 5-Domain x 2 = 10-Benchmark Orchestrator")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["check-env", "estimate-calls", "ceiling-check", "phase0", "run-cpu-only", "run-main", "run-ablation", "run-sensitivity", "run-defensive", "summarize"],
    )
    parser.add_argument("--tier", choices=["p0", "p1", "all"], default="all")
    parser.add_argument("--domains", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--ablations", nargs="+", default=None)
    parser.add_argument("--include-defensive-cpu", action="store_true")
    parser.add_argument("--skip-missing-smac", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--n-brief", type=int, default=30)
    parser.add_argument("--n-full-min", type=int, default=30)
    parser.add_argument("--n-init", type=int, default=5)
    parser.add_argument("--pool-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--llm-interval", type=int, default=1)
    parser.add_argument("--merge-a1-a2", action="store_true")
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--bo-model", default=None)
    parser.add_argument("--bo-reasoning-effort", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--min-seeds", type=int, default=5)
    parser.add_argument("--output-root", type=Path, default=Path("var") / f"suite_{source_id()[:12]}")
    args = parser.parse_args()
    if args.reasoning_effort is not None:
        os.environ["POWERAGENT_REASONING_EFFORT"] = args.reasoning_effort

    if args.mode == "check-env":
        print(json.dumps(check_env_report(), indent=2, ensure_ascii=False))
        return
    if args.mode == "estimate-calls":
        print(json.dumps(estimate_api_calls(tier=args.tier, n_seeds=len(args.seeds), budget=args.budget, n_brief=args.n_brief, n_init=args.n_init, llm_interval=args.llm_interval, merge_a1_a2=args.merge_a1_a2), indent=2, ensure_ascii=False))
        return
    target = args.output_root.resolve()
    bundled = (ROOT / "outputs").resolve()
    if target == bundled or (target.is_relative_to(bundled) and
            target.relative_to(bundled).parts[0].startswith(("suite_10benchmarks", "pilot_p0", "_archive_"))):
        parser.error("Bundled outputs are read-only. Use the default versioned directory or another --output-root.")
    print(f"[SUITE] source={source_id()[:12]} output={target}", file=sys.stderr)
    if args.mode == "summarize":
        rep = summarize_results(args.output_root, min_seeds=args.min_seeds)
        print(json.dumps({"total_runs": rep["total_runs"], "rejected_runs": len(rep["rejected_runs"]), "integrity_summary": rep["integrity_summary"], "output_md": str(args.output_root / "summary_tables.md")}, indent=2))
        return

    domains = resolve_domains(args.tier, args.domains)
    jobs: List[JobSpec] = []

    def _mk_job(
        domain_id: str,
        method_name: str,
        seed: int,
        *,
        budget: Optional[int] = None,
        n_brief: Optional[int] = None,
        n_full_min: Optional[int] = None,
        n_init: Optional[int] = None,
        llm_interval: Optional[int] = None,
        merge_a1_a2: Optional[bool] = None,
        temperature: Optional[float] = None,
        override_spec: Optional[Dict[str, Any]] = None,
        subdir_prefix: str = "main",
    ) -> JobSpec:
        return JobSpec(
            domain_id=domain_id,
            method_name=method_name,
            seed=seed,
            output_root=args.output_root,
            budget=args.budget if budget is None else budget,
            n_brief=args.n_brief if n_brief is None else n_brief,
            n_full_min=args.n_full_min if n_full_min is None else n_full_min,
            n_init=args.n_init if n_init is None else n_init,
            pool_size=args.pool_size,
            top_k=args.top_k,
            llm_interval=args.llm_interval if llm_interval is None else llm_interval,
            merge_a1_a2=args.merge_a1_a2 if merge_a1_a2 is None else merge_a1_a2,
            provider=args.provider,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            bo_model=args.bo_model,
            bo_reasoning_effort=args.bo_reasoning_effort,
            temperature=args.temperature if temperature is None else temperature,
            skip_existing=args.skip_existing,
            override_spec=override_spec,
            subdir_prefix=subdir_prefix,
        )

    if args.mode == "ceiling-check":
        for d in domains:
            for m in ("baseline_std_bo", "oracle_std_bo"):
                for s in args.seeds:
                    jobs.append(_mk_job(d, m, s, llm_interval=1, merge_a1_a2=False, subdir_prefix="cpu_baseline"))
        _dispatch_jobs(jobs, args.workers)
        return

    if args.mode == "phase0":
        p0_doms = args.domains or list(BENCHMARK_TIERS["p0"])
        p0_methods = args.methods or ["baseline_std_bo", "oracle_std_bo", "optuna_tpe", "poweragent_plmabo"]
        for d in p0_doms:
            for m in p0_methods:
                for s in (args.seeds[:2] if len(args.seeds) >= 2 else args.seeds):
                    jobs.append(_mk_job(d, m, s, budget=60, n_brief=15, n_full_min=15, n_init=5, llm_interval=3, merge_a1_a2=True, subdir_prefix="phase0"))
        _dispatch_jobs(jobs, args.workers)
        return

    if args.mode == "run-cpu-only":
        has_smac = importlib.util.find_spec("smac") is not None
        if args.methods and set(args.methods) - set(CPU_MAIN_METHODS):
            parser.error("run-cpu-only accepts only CPU_MAIN_METHODS")
        if not has_smac and "smac3" in (args.methods or CPU_MAIN_METHODS):
            if not args.skip_missing_smac:
                parser.error("SMAC is missing. Install it or explicitly use --skip-missing-smac.")
            print("[SKIP] smac3 unavailable", flush=True)
        cpu_methods = args.methods or [m for m in CPU_MAIN_METHODS if (m != "smac3" or has_smac or not args.skip_missing_smac)]
        for d in domains:
            for m in cpu_methods:
                if m == "smac3" and not has_smac:
                    continue
                for s in args.seeds:
                    jobs.append(_mk_job(d, m, s, llm_interval=1, merge_a1_a2=False, subdir_prefix="main"))
        if args.include_defensive_cpu:
            gp_specs = {
                "stdbo_matern32": {"kind": "fixed_t1", "inner_policy": "standard", "kernel_type": "matern32", "uses_llm": False},
                "stdbo_rbf": {"kind": "fixed_t1", "inner_policy": "standard", "kernel_type": "rbf", "uses_llm": False},
                "stdbo_restarts5": {"kind": "fixed_t1", "inner_policy": "standard", "n_restarts_optimizer": 5, "uses_llm": False},
                "stdbo_pool128": {"kind": "fixed_t1", "inner_policy": "standard", "pool_size_override": 128, "uses_llm": False},
                "stdbo_pool512": {"kind": "fixed_t1", "inner_policy": "standard", "pool_size_override": 512, "uses_llm": False},
            }
            for d in domains:
                for tag, sp in gp_specs.items():
                    for s in args.seeds:
                        jobs.append(_mk_job(d, tag, s, llm_interval=1, merge_a1_a2=False, override_spec=sp, subdir_prefix="defensive_d1"))
                for m in ("baseline_std_bo", "oracle_std_bo", "random_op_turbo", "random_op_cmaes"):
                    for s in args.seeds:
                        jobs.append(_mk_job(d, f"{m}_B300", s, budget=300, llm_interval=1, merge_a1_a2=False, override_spec=PANEL_METHODS[m], subdir_prefix="defensive_d2"))
        _dispatch_jobs(jobs, args.workers)
        return

    if args.mode == "run-main":
        methods = args.methods or list(PANEL_METHODS.keys())
        for d in domains:
            for m in methods:
                for s in args.seeds:
                    jobs.append(_mk_job(d, m, s, subdir_prefix="main"))
        _dispatch_jobs(jobs, args.workers)
        return

    if args.mode == "run-ablation":
        abls = args.ablations or list(ABLATION_SPECS.keys())
        for d in domains:
            for a in abls:
                sp = {**ABLATION_SPECS[a], "kind": "pa", "uses_llm": True}
                for s in args.seeds:
                    jobs.append(_mk_job(d, f"abl_{a}", s, override_spec=sp, subdir_prefix="ablation"))
        _dispatch_jobs(jobs, args.workers)
        return

    if args.mode == "run-sensitivity":
        for d in domains:
            for nb in (10, 20, 30, 40, 50):
                for s in args.seeds:
                    jobs.append(_mk_job(d, f"nbrief_{nb}", s, n_brief=nb, override_spec=PANEL_METHODS["poweragent_plmabo"], subdir_prefix="sensitivity"))
            for iv in (1, 3, 5):
                for s in args.seeds:
                    jobs.append(_mk_job(d, f"interval_{iv}", s, llm_interval=iv, merge_a1_a2=iv > 1, override_spec=PANEL_METHODS["poweragent_plmabo"], subdir_prefix="sensitivity"))
        _dispatch_jobs(jobs, args.workers)
        return

    if args.mode == "run-defensive":
        for d in domains:
            sp_blind = {"kind": "pa", "inner_policy": "plmabo", "prompt_mode": "blinded", "uses_llm": True}
            for s in args.seeds:
                jobs.append(_mk_job(d, "blinded_symbol", s, override_spec=sp_blind, subdir_prefix="defensive_d3"))
            for temp in (0.3, 0.7):
                for s in args.seeds:
                    jobs.append(_mk_job(d, f"temp_{temp}", s, temperature=temp, override_spec=PANEL_METHODS["poweragent_plmabo"], subdir_prefix="defensive_d4"))
            for nstd in (0.02, 0.05):
                sp_n = {"kind": "pa", "inner_policy": "plmabo", "noise_std": nstd, "uses_llm": True}
                for s in args.seeds:
                    jobs.append(_mk_job(d, f"noise_{int(nstd * 100)}pct", s, override_spec=sp_n, subdir_prefix="defensive_d4"))
        _dispatch_jobs(jobs, args.workers)


if __name__ == "__main__":
    main()
