"""Open-source 0-LLM Panel B baselines on the shared DomainAdapter and BudgetManager.

Implements:
  - run_optuna_tpe: Conditional mixed-space Optuna TPESampler (joint topology + continuous params).
  - run_smac3: Conditional mixed-space SMAC3 (ConfigSpace + HyperparameterOptimizationFacade).
  - run_random_op_turbo: TuRBO local trust-region GP-BO over random valid operator topologies.
  - run_random_op_cmaes: CMA-ES over random valid operator topologies.
  - run_multi_topo_hyperband: Successive Halving / Hyperband allocation over sampled valid topology pool.

Every runner writes a standardized `run_summary.json` containing `anytime_checkpoints`
at evaluations {30, 60, 90, 120, 150}, timing, and F1--F4 failure counters.
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from optimization.LLM_BO.paper_optimizers import GPModel, OptimizationHistory, compute_acquisition
from ..outer_agent.budget import BudgetManager
from ..outer_agent.materialize import TopologyMaterializer
from ..simulator.interface import Constraints, Topology


_CHECKPOINTS = (30, 60, 90, 120, 150)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _make_constraints(domain: Any) -> Constraints:
    spec = domain.spec
    cmap = domain.constraints_dict() if hasattr(domain, "constraints_dict") else {}
    return Constraints(
        bv_min=float(cmap.get("bv_min", 0.0) or 0.0),
        voltage_class=spec.name,
        additional={"domain_constraints": cmap, "primary_objective": spec.objective_name},
    )


def _sample_topology_pool(
    domain: Any,
    materializer: TopologyMaterializer,
    constraints: Constraints,
    seed: int,
    max_topologies: int = 5,
) -> List[Topology]:
    """Sample a pool of unique valid topologies starting from T1 using registered operators."""
    rng = np.random.default_rng(seed + 4242)
    base = domain.baseline_topology()
    if not base.structure_spec:
        base.structure_spec = {"parent_type_id": None, "operations": []}
    pool: List[Topology] = [base]
    sigs: List[str] = [base.structural_signature]
    parent = base
    attempts = 0
    while len(pool) < max_topologies and attempts < max_topologies * 4:
        attempts += 1
        sketch = domain.sample_random_valid_sketch(parent, rng, sigs)
        if sketch is None:
            parent = pool[int(rng.integers(0, len(pool)))]
            continue
        new_topo = materializer.materialize(sketch, parent, domain.spec.name, constraints, sigs)
        if new_topo is not None and new_topo.structural_signature not in sigs:
            pool.append(new_topo)
            sigs.append(new_topo.structural_signature)
            parent = new_topo
        else:
            parent = pool[int(rng.integers(0, len(pool)))]
    return pool


class _EvalTracker:
    """Wraps domain.run() with budget tracking, timing, failures, and anytime best curve."""

    def __init__(self, domain: Any, total_budget: int, method_name: str, seed: int) -> None:
        self.domain = domain
        self.total_budget = int(total_budget)
        self.method_name = method_name
        self.seed = int(seed)
        self.t0_wall = time.perf_counter()
        self.sim_time_s = 0.0
        self.gp_time_s = 0.0
        self.evals_used = 0
        self.best_fom: Optional[float] = None
        self.best_type: Optional[str] = None
        self.curve: List[Optional[float]] = []
        self.topos_seen: List[str] = []
        self.failures = {
            "F1_rejected_sketches": 0,
            "F2_solver_failures": 0,
            "F3_infeasible_evals": 0,
            "F4_llm_fallbacks": 0,
        }

    def eval(self, topology: Topology, params: Mapping[str, float]) -> Any:
        if self.evals_used >= self.total_budget:
            raise RuntimeError("budget_exhausted")
        clean_params = {
            k: float(np.clip(float(params[k]), topology.param_bounds[k][0], topology.param_bounds[k][1]))
            for k in topology.param_names
        }
        ts = time.perf_counter()
        res = self.domain.run(topology, clean_params)
        self.sim_time_s += time.perf_counter() - ts
        self.evals_used += 1
        if topology.type_id not in self.topos_seen:
            self.topos_seen.append(topology.type_id)
        diag = res.diagnostics or {}
        if diag.get("solver_failed") or diag.get("error") in {"timeout", "solver_failed", "diverged"}:
            self.failures["F2_solver_failures"] += 1
        elif not res.feasible:
            self.failures["F3_infeasible_evals"] += 1
        elif math.isfinite(res.fom):
            if self.best_fom is None or res.fom > self.best_fom:
                self.best_fom = float(res.fom)
                self.best_type = topology.type_id
        self.curve.append(self.best_fom)
        return res

    def finalize(self, output_dir: Path) -> Dict[str, Any]:
        checkpoints: Dict[str, Optional[float]] = {}
        for cp in _CHECKPOINTS:
            if cp <= len(self.curve):
                checkpoints[str(cp)] = self.curve[cp - 1]
            elif self.curve and self.total_budget >= cp:
                checkpoints[str(cp)] = self.curve[-1]
        summary = {
            "ok": True,
            "agent": self.method_name,
            "inner_policy": self.method_name,
            "domain": self.domain.spec.name,
            "seed": self.seed,
            "protocol": {"total_budget": self.total_budget},
            "topologies_simulated": len(self.topos_seen),
            "topology_types": list(self.topos_seen),
            "evals_used": self.evals_used,
            "feasible_evals": max(self.evals_used - self.failures["F2_solver_failures"] - self.failures["F3_infeasible_evals"], 0),
            "feasible_run": self.best_fom is not None,
            "global_best_fom": self.best_fom,
            "global_best_type": self.best_type,
            "anytime_checkpoints": checkpoints,
            "best_so_far_curve": [round(v, 6) if v is not None else None for v in self.curve],
            "timing": {
                "wall_time_s": round(time.perf_counter() - self.t0_wall, 4),
                "sim_time_s": round(self.sim_time_s, 4),
                "llm_time_s": 0.0,
                "gp_time_s": round(self.gp_time_s, 4),
            },
            "llm_usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0},
            "failures": dict(self.failures),
        }
        _write_json(output_dir / "run_summary.json", summary)
        return summary


def _penalty_score(res: Any, best_feas: Optional[float]) -> float:
    """Scalarized score keeping feasible solutions strictly above infeasible ones."""
    if res.feasible and math.isfinite(res.fom):
        return float(res.fom)
    anchor = (best_feas - 10.0) if (best_feas is not None and math.isfinite(best_feas)) else -1e3
    if math.isfinite(res.fom):
        return float(min(anchor, res.fom - 1e2))
    return float(anchor - 1e2)


def run_optuna_tpe(
    domain: Any,
    *,
    output_dir: Path,
    total_budget: int = 150,
    seed: int = 42,
    n_pool: int = 5,
) -> Dict[str, Any]:
    """Conditional mixed-space Optuna TPESampler over sampled valid topologies."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    spec = domain.spec
    constraints = _make_constraints(domain)
    materializer = TopologyMaterializer(domain, allowed_operators=spec.operators if spec.operators else None)
    pool = _sample_topology_pool(domain, materializer, constraints, seed, max_topologies=n_pool)
    tracker = _EvalTracker(domain, total_budget, "optuna_tpe", seed)

    def objective(trial: optuna.Trial) -> float:
        idx = trial.suggest_int("topology_idx", 0, len(pool) - 1)
        topo = pool[idx]
        params = {
            name: trial.suggest_float(f"{topo.type_id}::{name}", topo.param_bounds[name][0], topo.param_bounds[name][1])
            for name in topo.param_names
        }
        res = tracker.eval(topo, params)
        return _penalty_score(res, tracker.best_fom)

    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=False)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=total_budget)
    return tracker.finalize(output_dir)


def run_smac3(
    domain: Any,
    *,
    output_dir: Path,
    total_budget: int = 150,
    seed: int = 42,
    n_pool: int = 5,
) -> Dict[str, Any]:
    """Conditional mixed-space SMAC3 (requires `smac` + `ConfigSpace`)."""
    if importlib.util.find_spec("smac") is None or importlib.util.find_spec("ConfigSpace") is None:
        raise RuntimeError("smac3_not_installed: run `apt-get install -y swig && pip install smac`")
    from ConfigSpace import ConfigurationSpace
    try:
        from ConfigSpace import Categorical, EqualsCondition, Float
    except ImportError:
        from ConfigSpace.conditions import EqualsCondition
        from ConfigSpace.hyperparameters import (
            CategoricalHyperparameter as Categorical,
            UniformFloatHyperparameter as Float,
        )
    try:
        from smac import HyperparameterOptimizationFacade, Scenario
        use_smac2 = True
    except ImportError:
        from smac.facade.smac_hpo_facade import SMAC4HPO
        from smac.scenario.scenario import Scenario
        use_smac2 = False

    spec = domain.spec
    constraints = _make_constraints(domain)
    materializer = TopologyMaterializer(domain, allowed_operators=spec.operators if spec.operators else None)
    pool = _sample_topology_pool(domain, materializer, constraints, seed, max_topologies=n_pool)
    tracker = _EvalTracker(domain, total_budget, "smac3", seed)

    cs = ConfigurationSpace(seed=seed)
    topo_hp = Categorical("topology_idx", list(range(len(pool))))
    add_hp = cs.add if hasattr(cs, "add") else cs.add_hyperparameter
    add_cond = cs.add if hasattr(cs, "add") else cs.add_condition
    add_hp(topo_hp)
    for idx, topo in enumerate(pool):
        for name in topo.param_names:
            lo, hi = topo.param_bounds[name]
            hp = Float(f"t{idx}__{name}", bounds=(float(lo), float(hi))) if use_smac2 else Float(f"t{idx}__{name}", lower=float(lo), upper=float(hi))
            add_hp(hp)
            add_cond(EqualsCondition(hp, topo_hp, idx))

    def target_fn(config: Mapping[str, Any], seed: int = 0) -> float:
        del seed
        idx = int(config["topology_idx"])
        topo = pool[idx]
        params = {name: float(config[f"t{idx}__{name}"]) for name in topo.param_names}
        res = tracker.eval(topo, params)
        return -_penalty_score(res, tracker.best_fom)

    if use_smac2:
        scenario = Scenario(cs, deterministic=True, n_trials=total_budget, seed=seed, output_directory=output_dir / "smac_logs")
        smac = HyperparameterOptimizationFacade(scenario, target_fn, overwrite=True)
        smac.optimize()
    else:
        scenario = Scenario({
            "run_obj": "quality",
            "runcount-limit": total_budget,
            "cs": cs,
            "deterministic": "true",
            "output_dir": str(output_dir / "smac_logs"),
        })
        smac = SMAC4HPO(
            scenario=scenario,
            rng=np.random.RandomState(seed),
            tae_runner=lambda cfg: target_fn(cfg, seed=seed),
        )
        smac.optimize()
    return tracker.finalize(output_dir)


def run_random_op_turbo(
    domain: Any,
    *,
    output_dir: Path,
    total_budget: int = 150,
    n_brief: int = 30,
    n_init: int = 5,
    seed: int = 42,
    pool_size: int = 256,
    n_topos: int = 3,
    length_init: float = 0.8,
) -> Dict[str, Any]:
    """TuRBO-1 trust-region GP-BO across random valid operator topologies (0 LLM)."""
    spec = domain.spec
    constraints = _make_constraints(domain)
    materializer = TopologyMaterializer(domain, allowed_operators=spec.operators if spec.operators else None)
    topos = _sample_topology_pool(domain, materializer, constraints, seed, max_topologies=n_topos)
    tracker = _EvalTracker(domain, total_budget, "random_op_turbo", seed)
    rng = np.random.default_rng(seed + 101)

    alloc = [min(n_brief, total_budget) for _ in topos[:-1]]
    used_planned = sum(alloc)
    if total_budget > used_planned:
        alloc.append(total_budget - used_planned)
    else:
        alloc = [total_budget // len(topos) for _ in topos]
        alloc[-1] += total_budget - sum(alloc)

    for t_idx, (topo, b_i) in enumerate(zip(topos, alloc)):
        if b_i <= 0 or tracker.evals_used >= total_budget:
            break
        b_i = min(b_i, total_budget - tracker.evals_used)
        lower = np.asarray([topo.param_bounds[n][0] for n in topo.param_names], dtype=float)
        upper = np.asarray([topo.param_bounds[n][1] for n in topo.param_names], dtype=float)
        span = np.maximum(upper - lower, 1e-12)
        d = len(topo.param_names)
        hist = OptimizationHistory()

        n_i = min(n_init, b_i)
        for _ in range(n_i):
            u = rng.random(d)
            p = {n: float(lower[j] + u[j] * span[j]) for j, n in enumerate(topo.param_names)}
            res = tracker.eval(topo, p)
            hist.append(res.params, res.fom, res.feasible, res.efield_profile, bv=res.bv, rsp=res.rsp, diagnostics=res.diagnostics)

        length = float(length_init)
        succ_cnt = 0
        fail_cnt = 0
        fail_tol = max(3, int(math.ceil(d / 2.0)))
        best_score = max(_penalty_score(o, tracker.best_fom) for o in hist.observations) if hist.observations else -1e3

        for _ in range(b_i - n_i):
            if tracker.evals_used >= total_budget:
                break
            X = hist.get_X(topo.param_names)
            y = np.asarray([_penalty_score(o, tracker.best_fom) for o in hist.observations], dtype=float)
            valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
            if np.count_nonzero(valid) >= 2:
                tg = time.perf_counter()
                gp = GPModel(topo.param_bounds, random_state=seed + t_idx)
                gp.fit(X[valid], y[valid])
                tracker.gp_time_s += time.perf_counter() - tg
                best_idx = int(np.argmax(y[valid]))
                center_u = np.clip((X[valid][best_idx] - lower) / span, 0.0, 1.0)
                tr_lo = np.clip(center_u - 0.5 * length, 0.0, 1.0)
                tr_hi = np.clip(center_u + 0.5 * length, 0.0, 1.0)
                cands_u = tr_lo + rng.random((pool_size, d)) * np.maximum(tr_hi - tr_lo, 1e-6)
                cands_x = lower + cands_u * span
                mu, sigma = gp.predict(cands_x)
                # Thompson Sampling within trust region
                ts_scores = mu + sigma * rng.standard_normal(len(mu))
                x_next = cands_x[int(np.argmax(ts_scores))]
            else:
                x_next = lower + rng.random(d) * span
            p = {n: float(x_next[j]) for j, n in enumerate(topo.param_names)}
            res = tracker.eval(topo, p)
            hist.append(res.params, res.fom, res.feasible, res.efield_profile, bv=res.bv, rsp=res.rsp, diagnostics=res.diagnostics)
            sc = _penalty_score(res, tracker.best_fom)
            if sc > best_score + 1e-6:
                best_score = sc
                succ_cnt += 1
                fail_cnt = 0
            else:
                fail_cnt += 1
                succ_cnt = 0
            if succ_cnt >= 3:
                length = min(1.6, length * 2.0)
                succ_cnt = 0
            elif fail_cnt >= fail_tol:
                length = max(0.05, length * 0.5)
                fail_cnt = 0
    return tracker.finalize(output_dir)


def run_random_op_cmaes(
    domain: Any,
    *,
    output_dir: Path,
    total_budget: int = 150,
    n_brief: int = 30,
    seed: int = 42,
    n_topos: int = 3,
) -> Dict[str, Any]:
    """CMA-ES continuous optimization across random valid operator topologies (0 LLM)."""
    import cma

    spec = domain.spec
    constraints = _make_constraints(domain)
    materializer = TopologyMaterializer(domain, allowed_operators=spec.operators if spec.operators else None)
    topos = _sample_topology_pool(domain, materializer, constraints, seed, max_topologies=n_topos)
    tracker = _EvalTracker(domain, total_budget, "random_op_cmaes", seed)

    alloc = [total_budget // len(topos) for _ in topos]
    alloc[-1] += total_budget - sum(alloc)
    rng = np.random.default_rng(seed + 303)
    for t_idx, (topo, b_i) in enumerate(zip(topos, alloc)):
        if b_i <= 0 or tracker.evals_used >= total_budget:
            break
        lower = np.asarray([topo.param_bounds[n][0] for n in topo.param_names], dtype=float)
        upper = np.asarray([topo.param_bounds[n][1] for n in topo.param_names], dtype=float)
        span = np.maximum(upper - lower, 1e-12)
        d = len(topo.param_names)
        local_used = 0
        restart = 0
        while local_used < b_i and tracker.evals_used < total_budget:
            x0 = np.full(d, 0.5) if restart == 0 else rng.uniform(0.15, 0.85, size=d)
            es = cma.CMAEvolutionStrategy(
                x0,
                0.25,
                {
                    "bounds": [0.0, 1.0],
                    "seed": seed + t_idx * 19 + restart * 97,
                    "verbose": -9,
                    "tolflatfitness": 1000,
                    "popsize": min(8, max(4, b_i // 4)),
                },
            )
            while local_used < b_i and tracker.evals_used < total_budget and not es.stop():
                xs = es.ask()
                fit_vals = []
                for u in xs:
                    if local_used >= b_i or tracker.evals_used >= total_budget:
                        break
                    p = {n: float(lower[j] + float(np.clip(u[j], 0.0, 1.0)) * span[j]) for j, n in enumerate(topo.param_names)}
                    res = tracker.eval(topo, p)
                    local_used += 1
                    fit_vals.append(-_penalty_score(res, tracker.best_fom))
                if len(fit_vals) == len(xs):
                    es.tell(xs, fit_vals)
            restart += 1
    return tracker.finalize(output_dir)


def run_multi_topo_hyperband(
    domain: Any,
    *,
    output_dir: Path,
    total_budget: int = 150,
    n_init: int = 5,
    seed: int = 42,
    pool_size: int = 256,
    n_topos: int = 5,
    eta: int = 2,
    r_min: int = 10,
) -> Dict[str, Any]:
    """Successive Halving / Hyperband allocation over a random valid topology pool (0 LLM)."""
    spec = domain.spec
    constraints = _make_constraints(domain)
    materializer = TopologyMaterializer(domain, allowed_operators=spec.operators if spec.operators else None)
    active = _sample_topology_pool(domain, materializer, constraints, seed, max_topologies=n_topos)
    tracker = _EvalTracker(domain, total_budget, "multi_topo_hyperband", seed)
    rng = np.random.default_rng(seed + 777)

    histories: Dict[str, OptimizationHistory] = {t.type_id: OptimizationHistory() for t in active}

    def _step_topo(topo: Topology, steps: int) -> None:
        hist = histories[topo.type_id]
        lower = np.asarray([topo.param_bounds[n][0] for n in topo.param_names], dtype=float)
        upper = np.asarray([topo.param_bounds[n][1] for n in topo.param_names], dtype=float)
        span = np.maximum(upper - lower, 1e-12)
        d = len(topo.param_names)
        for _ in range(steps):
            if tracker.evals_used >= total_budget:
                break
            if hist.n_evals < n_init:
                x_next = lower + rng.random(d) * span
            else:
                X = hist.get_X(topo.param_names)
                y = np.asarray([_penalty_score(o, tracker.best_fom) for o in hist.observations], dtype=float)
                valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
                if np.count_nonzero(valid) >= 2:
                    tg = time.perf_counter()
                    gp = GPModel(topo.param_bounds, random_state=seed)
                    gp.fit(X[valid], y[valid])
                    tracker.gp_time_s += time.perf_counter() - tg
                    cands = lower + rng.random((pool_size, d)) * span
                    mu, sigma = gp.predict(cands)
                    scores = compute_acquisition("EI", mu, sigma, float(np.max(y[valid])), rng=rng)
                    x_next = cands[int(np.argmax(scores))]
                else:
                    x_next = lower + rng.random(d) * span
            p = {n: float(x_next[j]) for j, n in enumerate(topo.param_names)}
            res = tracker.eval(topo, p)
            hist.append(res.params, res.fom, res.feasible, res.efield_profile, bv=res.bv, rsp=res.rsp, diagnostics=res.diagnostics)

    round_b = max(n_init + 1, r_min)
    while len(active) > 1 and tracker.evals_used < total_budget:
        for topo in active:
            if tracker.evals_used >= total_budget:
                break
            need = max(0, round_b - histories[topo.type_id].n_evals)
            if need > 0:
                _step_topo(topo, min(need, total_budget - tracker.evals_used))
        active.sort(
            key=lambda t: (
                histories[t.type_id].f_best
                if histories[t.type_id].f_best is not None
                else float("-inf")
            ),
            reverse=True,
        )
        keep = max(1, math.ceil(len(active) / max(2, eta)))
        active = active[:keep]
        round_b *= max(2, eta)

    if tracker.evals_used < total_budget:
        _step_topo(active[0], total_budget - tracker.evals_used)
    return tracker.finalize(output_dir)


__all__ = [
    "run_multi_topo_hyperband",
    "run_optuna_tpe",
    "run_random_op_cmaes",
    "run_random_op_turbo",
    "run_smac3",
]
