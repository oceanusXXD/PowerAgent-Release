"""Outer-loop budget allocators, structured BO baselines, and Section VI extensions.

All baselines operate on the exact same DomainAdapter, shared evaluation budget N_max,
and canonical PaperOptimizer inner BO engine so comparisons are strictly apples-to-apples.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from optimization.LLM_BO.paper_optimizers import (
    GPModel,
    OptimizationHistory,
    PaperOptimizer,
    compute_acquisition,
)
from ..simulator.interface import Topology


def _best_feasible_from_histories(histories: Mapping[str, OptimizationHistory]) -> Tuple[Optional[str], Optional[float]]:
    best_id: Optional[str] = None
    best_val: Optional[float] = None
    for tid, hist in histories.items():
        fb = hist.f_best
        if fb is not None and (best_val is None or fb > best_val):
            best_val = fb
            best_id = tid
    return best_id, best_val


def _best_so_far_curve(eval_trace: Sequence[Tuple[float, bool]]) -> List[Optional[float]]:
    curve: List[Optional[float]] = []
    best: Optional[float] = None
    for val, feas in eval_trace:
        if feas and math.isfinite(val):
            if best is None or val > best:
                best = val
        curve.append(best)
    return curve


def estimate_gp_rollout_potential(
    topology: Topology,
    history: OptimizationHistory,
    remaining_budget: int,
    *,
    n_rollouts: int = 3,
    pool_size: int = 64,
    seed: int = 42,
) -> float:
    """Counterfactual GP rollout: simulate `remaining_budget` future EI steps via Thompson fantasies."""
    f_curr = history.f_best
    fallback = f_curr if f_curr is not None else history.f_best_for_bo
    X = history.get_X(topology.param_names)
    y = history.get_y()
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if np.count_nonzero(valid) < 2 or remaining_budget <= 0:
        return float(fallback)

    rng = np.random.default_rng(seed)
    lower = np.asarray([topology.param_bounds[n][0] for n in topology.param_names], dtype=float)
    upper = np.asarray([topology.param_bounds[n][1] for n in topology.param_names], dtype=float)
    gp = GPModel(topology.param_bounds, random_state=seed)
    gp.fit(X[valid], y[valid])

    # Cap fantasy horizon to 12 macro-steps scaled to remaining_budget for fast CPU execution
    horizon = min(remaining_budget, 12)
    scale_factor = math.sqrt(remaining_budget / max(horizon, 1))
    outcomes: List[float] = []
    for r in range(n_rollouts):
        X_sim = X[valid].copy()
        y_sim = y[valid].copy()
        best_sim = float(fallback)
        gp_r = gp
        for step in range(horizon):
            pool = lower + rng.random((pool_size, len(lower))) * (upper - lower)
            mu, sigma = gp_r.predict(pool)
            scores = compute_acquisition("EI", mu, sigma, best_sim, rng=rng)
            idx = int(np.argmax(scores))
            x_next = pool[idx : idx + 1]
            # Fantasy observation drawn from GP posterior predictive
            y_fantasy = float(mu[idx] + sigma[idx] * rng.standard_normal())
            if y_fantasy > best_sim:
                best_sim = y_fantasy
            X_sim = np.vstack([X_sim, x_next])
            y_sim = np.append(y_sim, y_fantasy)
            if (step + 1) % 4 == 0:
                gp_r = GPModel(topology.param_bounds, random_state=seed + r * 31 + step)
                gp_r.model.kernel = gp.model.kernel_
                gp_r.model.optimizer = None
                gp_r.fit(X_sim, y_sim)
        gain = max(0.0, best_sim - float(fallback))
        outcomes.append(float(fallback) + gain * min(scale_factor, 1.5))
    return float(np.mean(outcomes))


def estimate_saturating_curve_potential(
    history: OptimizationHistory,
    remaining_budget: int,
) -> float:
    """Fit a simple saturating power-law curve to the best-so-far trajectory."""
    obs = history.observations
    bsf: List[float] = []
    best: Optional[float] = None
    for o in obs:
        if o.feasible and math.isfinite(o.fom):
            best = o.fom if best is None else max(best, o.fom)
        if best is not None:
            bsf.append(best)
    if not bsf:
        return float("-inf")
    if len(bsf) < 3 or remaining_budget <= 0:
        return float(bsf[-1])
    # Fit bsf(t) ~ a - c * t^(-0.5) via least squares on t >= 1
    t = np.arange(1, len(bsf) + 1, dtype=float)
    phi = np.column_stack([np.ones_like(t), -1.0 / np.sqrt(t)])
    coef, *_ = np.linalg.lstsq(phi, np.asarray(bsf, dtype=float), rcond=None)
    a, c = float(coef[0]), max(0.0, float(coef[1]))
    t_future = float(len(bsf) + remaining_budget)
    pred = a - c / math.sqrt(t_future)
    return float(max(bsf[-1], pred))


class _BaseScheduler:
    """Common runner infrastructure for outer-loop allocation baselines."""

    name: str = "base"

    def __init__(
        self,
        *,
        inner_policy: str = "standard",
        llm: Any = None,
        n_init: int = 5,
        pool_size: int = 128,
        top_k: int = 6,
        seed: int = 42,
    ) -> None:
        self.inner_policy = inner_policy
        self.llm = llm
        self.n_init = n_init
        self.pool_size = pool_size
        self.top_k = top_k
        self.seed = seed

    def _make_optimizer(self, domain: Any, seed_offset: int = 0) -> PaperOptimizer:
        return PaperOptimizer(
            domain,
            self.llm,
            policy=self.inner_policy,
            pool_size=self.pool_size,
            top_k=self.top_k,
            n_init=self.n_init,
            seed=self.seed + seed_offset,
            domain_context=getattr(getattr(domain, "spec", None), "domain_knowledge", None),
        )

    def _summarize(
        self,
        histories: Dict[str, OptimizationHistory],
        eval_trace: List[Tuple[float, bool]],
        total_budget: int,
        selected_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        global_id, global_best = _best_feasible_from_histories(histories)
        return {
            "method": self.name,
            "inner_policy": self.inner_policy,
            "seed": self.seed,
            "total_budget": total_budget,
            "evals_used": len(eval_trace),
            "selected_topology": selected_id or global_id,
            "selected_best": histories[selected_id].f_best if selected_id in histories else global_best,
            "global_best_topology": global_id,
            "global_best": global_best,
            "feasible_success": global_best is not None,
            "best_so_far_curve": _best_so_far_curve(eval_trace),
            "per_topology_evals": {tid: h.n_evals for tid, h in histories.items()},
            "per_topology_best": {tid: h.f_best for tid, h in histories.items()},
        }

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        raise NotImplementedError


class UniformAllocationBaseline(_BaseScheduler):
    """Split total_budget evenly across all candidate structures."""

    name = "uniform"

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        n_top = len(topologies)
        base_b = total_budget // n_top
        rem = total_budget % n_top
        histories: Dict[str, OptimizationHistory] = {}
        trace: List[Tuple[float, bool]] = []
        for idx, topo in enumerate(topologies):
            b_i = base_b + (1 if idx < rem else 0)
            opt = self._make_optimizer(domain, seed_offset=idx * 17)
            hist = opt.run_probe(topo, b_i)
            histories[topo.type_id] = hist
            trace.extend((o.fom, o.feasible) for o in hist.observations)
        return self._summarize(histories, trace, total_budget)


class GreedyAllocationBaseline(_BaseScheduler):
    """Probe each structure for n_brief, then commit remaining budget to current-best."""

    name = "greedy"

    def __init__(self, *, n_brief: int = 15, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_brief = n_brief

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts: Dict[str, PaperOptimizer] = {}
        trace: List[Tuple[float, bool]] = []
        used = 0
        for idx, topo in enumerate(topologies):
            b_i = min(self.n_brief, total_budget - used)
            if b_i <= 0:
                break
            opt = self._make_optimizer(domain, seed_offset=idx * 17)
            hist = opt.run_probe(topo, b_i)
            histories[topo.type_id] = hist
            opts[topo.type_id] = opt
            trace.extend((o.fom, o.feasible) for o in hist.observations)
            used += b_i

        rem = total_budget - used
        winner_id, _ = _best_feasible_from_histories(histories)
        if winner_id is None:
            winner_id = topologies[0].type_id
        if rem > 0:
            winner_topo = next(t for t in topologies if t.type_id == winner_id)
            before = histories[winner_id].n_evals
            opts[winner_id].resume_refinement(winner_topo, histories[winner_id], rem)
            trace.extend((o.fom, o.feasible) for o in histories[winner_id].observations[before:])
        return self._summarize(histories, trace, total_budget, selected_id=winner_id)


class RandomAllocationBaseline(_BaseScheduler):
    """Probe each structure briefly, then commit remaining budget to a uniformly random structure."""

    name = "random_alloc"

    def __init__(self, *, n_brief: int = 15, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_brief = n_brief

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + 999)
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts: Dict[str, PaperOptimizer] = {}
        trace: List[Tuple[float, bool]] = []
        used = 0
        for idx, topo in enumerate(topologies):
            b_i = min(self.n_brief, total_budget - used)
            if b_i <= 0:
                break
            opt = self._make_optimizer(domain, seed_offset=idx * 17)
            hist = opt.run_probe(topo, b_i)
            histories[topo.type_id] = hist
            opts[topo.type_id] = opt
            trace.extend((o.fom, o.feasible) for o in hist.observations)
            used += b_i

        rem = total_budget - used
        winner_topo = topologies[int(rng.integers(0, len(histories)))]
        if rem > 0:
            before = histories[winner_topo.type_id].n_evals
            opts[winner_topo.type_id].resume_refinement(winner_topo, histories[winner_topo.type_id], rem)
            trace.extend((o.fom, o.feasible) for o in histories[winner_topo.type_id].observations[before:])
        return self._summarize(histories, trace, total_budget, selected_id=winner_topo.type_id)


class SuccessiveHalvingBaseline(_BaseScheduler):
    """Successive Halving across candidate structures under the shared budget."""

    name = "successive_halving"

    def __init__(self, *, eta: int = 2, r_min: int = 10, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = max(2, eta)
        self.r_min = max(self.n_init + 1, r_min)

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        active = list(domain.candidate_topologies())
        histories: Dict[str, OptimizationHistory] = {}
        opts = {t.type_id: self._make_optimizer(domain, seed_offset=i * 17) for i, t in enumerate(active)}
        trace: List[Tuple[float, bool]] = []
        used = 0
        round_budget = self.r_min

        while len(active) > 1 and used < total_budget:
            for topo in active:
                if used >= total_budget:
                    break
                if topo.type_id not in histories:
                    step_b = min(round_budget, total_budget - used)
                    hist = opts[topo.type_id].run_probe(topo, step_b)
                    histories[topo.type_id] = hist
                    trace.extend((o.fom, o.feasible) for o in hist.observations)
                    used += step_b
                else:
                    need = max(0, round_budget - histories[topo.type_id].n_evals)
                    step_b = min(need, total_budget - used)
                    if step_b > 0:
                        before = histories[topo.type_id].n_evals
                        opts[topo.type_id].resume_refinement(topo, histories[topo.type_id], step_b)
                        trace.extend((o.fom, o.feasible) for o in histories[topo.type_id].observations[before:])
                        used += step_b
            # Rank active arms by best feasible objective and keep top ceil(len / eta)
            active.sort(
                key=lambda t: (
                    histories[t.type_id].f_best
                    if (t.type_id in histories and histories[t.type_id].f_best is not None)
                    else float("-inf")
                ),
                reverse=True,
            )
            keep = max(1, math.ceil(len(active) / self.eta))
            active = active[:keep]
            round_budget *= self.eta

        rem = total_budget - used
        winner = active[0]
        if rem > 0:
            if winner.type_id not in histories:
                hist = opts[winner.type_id].run_probe(winner, rem)
                histories[winner.type_id] = hist
                trace.extend((o.fom, o.feasible) for o in hist.observations)
            else:
                before = histories[winner.type_id].n_evals
                opts[winner.type_id].resume_refinement(winner, histories[winner.type_id], rem)
                trace.extend((o.fom, o.feasible) for o in histories[winner.type_id].observations[before:])
        return self._summarize(histories, trace, total_budget, selected_id=winner.type_id)


class BanditBOBaseline(_BaseScheduler):
    """Bandit-BO (Nguyen et al., AAAI 2020): UCB arm selection over discrete structures + per-arm GP-BO."""

    name = "bandit_bo"

    def __init__(self, *, c_ucb: float = 1.0, batch_step: int = 3, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.c_ucb = c_ucb
        self.batch_step = batch_step

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts = {t.type_id: self._make_optimizer(domain, seed_offset=i * 17) for i, t in enumerate(topologies)}
        trace: List[Tuple[float, bool]] = []
        used = 0
        for topo in topologies:
            b_i = min(self.n_init + 1, total_budget - used)
            if b_i <= 0:
                break
            hist = opts[topo.type_id].run_probe(topo, b_i)
            histories[topo.type_id] = hist
            trace.extend((o.fom, o.feasible) for o in hist.observations)
            used += b_i

        while used < total_budget:
            vals = [histories[t.type_id].f_best_for_bo for t in topologies if t.type_id in histories]
            v_min, v_max = min(vals), max(vals)
            span = max(v_max - v_min, 1e-6)
            best_score = float("-inf")
            chosen = topologies[0]
            for topo in topologies:
                if topo.type_id not in histories:
                    continue
                h = histories[topo.type_id]
                reward = (h.f_best_for_bo - v_min) / span
                bonus = self.c_ucb * math.sqrt(math.log(max(used, 2)) / max(h.n_evals, 1))
                score = reward + bonus
                if score > best_score:
                    best_score = score
                    chosen = topo
            step_b = min(self.batch_step, total_budget - used)
            before = histories[chosen.type_id].n_evals
            opts[chosen.type_id].resume_refinement(chosen, histories[chosen.type_id], step_b)
            trace.extend((o.fom, o.feasible) for o in histories[chosen.type_id].observations[before:])
            used += step_b
        return self._summarize(histories, trace, total_budget)


class SOMVSPBaseline(_BaseScheduler):
    """Variable-size BO (Pelamatti et al., 2021 style): dimension-aware subspace allocator."""

    name = "somvsp"

    def __init__(self, *, step_size: int = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.step_size = step_size

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts = {t.type_id: self._make_optimizer(domain, seed_offset=i * 17) for i, t in enumerate(topologies)}
        trace: List[Tuple[float, bool]] = []
        used = 0
        for topo in topologies:
            b_i = min(self.n_init + 1, total_budget - used)
            if b_i <= 0:
                break
            hist = opts[topo.type_id].run_probe(topo, b_i)
            histories[topo.type_id] = hist
            trace.extend((o.fom, o.feasible) for o in hist.observations)
            used += b_i

        while used < total_budget:
            vals = [histories[t.type_id].f_best_for_bo for t in topologies if t.type_id in histories]
            v_min, v_max = min(vals), max(vals)
            span = max(v_max - v_min, 1e-6)
            best_score = float("-inf")
            chosen = topologies[0]
            for topo in topologies:
                if topo.type_id not in histories:
                    continue
                h = histories[topo.type_id]
                norm_best = (h.f_best_for_bo - v_min) / span
                # Dimension-aware under-exploration bonus: higher-dim subspaces need more samples
                dim_bonus = math.sqrt((topo.dim * math.log(max(used, 2))) / max(h.n_evals, 1))
                score = norm_best + 0.5 * dim_bonus
                if score > best_score:
                    best_score = score
                    chosen = topo
            step_b = min(self.step_size, total_budget - used)
            before = histories[chosen.type_id].n_evals
            opts[chosen.type_id].resume_refinement(chosen, histories[chosen.type_id], step_b)
            trace.extend((o.fom, o.feasible) for o in histories[chosen.type_id].observations[before:])
            used += step_b
        return self._summarize(histories, trace, total_budget)


class GPRolloutBaseline(_BaseScheduler):
    """Probe each structure for n_brief, then select refinement winner via GP counterfactual rollout."""

    name = "gp_rollout"

    def __init__(self, *, n_brief: int = 15, n_rollouts: int = 3, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_brief = n_brief
        self.n_rollouts = n_rollouts

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts: Dict[str, PaperOptimizer] = {}
        trace: List[Tuple[float, bool]] = []
        used = 0
        for idx, topo in enumerate(topologies):
            b_i = min(self.n_brief, total_budget - used)
            if b_i <= 0:
                break
            opt = self._make_optimizer(domain, seed_offset=idx * 17)
            hist = opt.run_probe(topo, b_i)
            histories[topo.type_id] = hist
            opts[topo.type_id] = opt
            trace.extend((o.fom, o.feasible) for o in hist.observations)
            used += b_i

        rem = total_budget - used
        potentials = {
            t.type_id: estimate_gp_rollout_potential(
                t, histories[t.type_id], rem, n_rollouts=self.n_rollouts, seed=self.seed + i * 13
            )
            for i, t in enumerate(topologies)
            if t.type_id in histories
        }
        winner_id = max(potentials, key=potentials.get)
        if rem > 0:
            winner_topo = next(t for t in topologies if t.type_id == winner_id)
            before = histories[winner_id].n_evals
            opts[winner_id].resume_refinement(winner_topo, histories[winner_id], rem)
            trace.extend((o.fom, o.feasible) for o in histories[winner_id].observations[before:])
        summary = self._summarize(histories, trace, total_budget, selected_id=winner_id)
        summary["predicted_potentials"] = potentials
        return summary


class FreezeThawBaseline(_BaseScheduler):
    """Freeze-Thaw / saturating learning-curve extrapolation scheduler."""

    name = "freeze_thaw"

    def __init__(self, *, n_brief: int = 15, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_brief = n_brief

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts: Dict[str, PaperOptimizer] = {}
        trace: List[Tuple[float, bool]] = []
        used = 0
        for idx, topo in enumerate(topologies):
            b_i = min(self.n_brief, total_budget - used)
            if b_i <= 0:
                break
            opt = self._make_optimizer(domain, seed_offset=idx * 17)
            hist = opt.run_probe(topo, b_i)
            histories[topo.type_id] = hist
            opts[topo.type_id] = opt
            trace.extend((o.fom, o.feasible) for o in hist.observations)
            used += b_i

        rem = total_budget - used
        potentials = {
            t.type_id: estimate_saturating_curve_potential(histories[t.type_id], rem)
            for t in topologies
            if t.type_id in histories
        }
        winner_id = max(potentials, key=potentials.get)
        if rem > 0:
            winner_topo = next(t for t in topologies if t.type_id == winner_id)
            before = histories[winner_id].n_evals
            opts[winner_id].resume_refinement(winner_topo, histories[winner_id], rem)
            trace.extend((o.fom, o.feasible) for o in histories[winner_id].observations[before:])
        summary = self._summarize(histories, trace, total_budget, selected_id=winner_id)
        summary["predicted_potentials"] = potentials
        return summary


class HybridGPLLMPotentialEstimator:
    """Section VI.1 extension: V_hat_i(b) = f_i^best + Delta_GP(b) + delta_LLM(b)."""

    def __init__(self, llm: Any = None, *, max_residual_frac: float = 0.5) -> None:
        self.llm = llm
        self.max_residual_frac = max_residual_frac

    def predict(
        self,
        topology: Topology,
        history: OptimizationHistory,
        remaining_budget: int,
        *,
        domain_knowledge: str = "",
        seed: int = 42,
    ) -> Dict[str, float]:
        f_best = history.f_best if history.f_best is not None else history.f_best_for_bo
        gp_pred = estimate_gp_rollout_potential(topology, history, remaining_budget, seed=seed)
        delta_gp = max(0.0, gp_pred - f_best)
        delta_llm = 0.0
        if self.llm is not None:
            try:
                reply = self.llm.chat_json(
                    [
                        {"role": "system", "content": domain_knowledge or "Estimate residual BO potential."},
                        {
                            "role": "user",
                            "content": (
                                f"Topology={topology.type_id}, dim={topology.dim}, f_best={f_best:.4f}, "
                                f"gp_rollout_gain={delta_gp:.4f}, remaining_budget={remaining_budget}. "
                                'Return {"delta_llm": <float>, "reasoning": "..."}'
                            ),
                        },
                    ],
                    temperature=0.0,
                )
                raw = float(reply.get("delta_llm", 0.0))
                if math.isfinite(raw):
                    delta_llm = raw
            except Exception:
                delta_llm = 0.0
        total = max(f_best, f_best + delta_gp + delta_llm)
        return {
            "f_best": float(f_best),
            "delta_gp": float(delta_gp),
            "delta_llm": float(delta_llm),
            "v_hat": float(total),
        }


class DynamicBudgetController(_BaseScheduler):
    """Section VI.2 extension: dynamic EXPLORE / CONTINUE / COMMIT every `chunk_size` evals."""

    name = "dynamic_poweragent"

    def __init__(self, *, chunk_size: int = 10, n_full_min: int = 30, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.chunk_size = max(self.n_init + 1, chunk_size)
        self.n_full_min = n_full_min

    def run(self, domain: Any, total_budget: int = 150) -> Dict[str, Any]:
        topologies = domain.candidate_topologies()
        histories: Dict[str, OptimizationHistory] = {}
        opts = {t.type_id: self._make_optimizer(domain, seed_offset=i * 17) for i, t in enumerate(topologies)}
        trace: List[Tuple[float, bool]] = []
        action_log: List[Dict[str, Any]] = []
        used = 0
        next_unexplored = 0

        # Initial probe on T1
        first = topologies[0]
        b0 = min(self.chunk_size, total_budget)
        histories[first.type_id] = opts[first.type_id].run_probe(first, b0)
        trace.extend((o.fom, o.feasible) for o in histories[first.type_id].observations)
        used += b0
        next_unexplored = 1

        committed_id: Optional[str] = None
        while used < total_budget:
            rem = total_budget - used
            if committed_id is not None or rem <= self.n_full_min:
                # Commit remaining budget to highest-potential explored topology
                if committed_id is None:
                    potentials = {
                        t.type_id: estimate_gp_rollout_potential(t, histories[t.type_id], rem, seed=self.seed + used)
                        for t in topologies
                        if t.type_id in histories
                    }
                    committed_id = max(potentials, key=potentials.get)
                    action_log.append({"evals_used": used, "action": "COMMIT", "target": committed_id})
                winner_topo = next(t for t in topologies if t.type_id == committed_id)
                before = histories[committed_id].n_evals
                opts[committed_id].resume_refinement(winner_topo, histories[committed_id], rem)
                trace.extend((o.fom, o.feasible) for o in histories[committed_id].observations[before:])
                used += rem
                break

            # Decide between EXPLORE (if unexplored topologies remain & reserve allows) vs CONTINUE
            can_explore = (next_unexplored < len(topologies)) and (rem >= self.chunk_size + self.n_full_min)
            if can_explore:
                topo = topologies[next_unexplored]
                next_unexplored += 1
                step_b = min(self.chunk_size, rem)
                histories[topo.type_id] = opts[topo.type_id].run_probe(topo, step_b)
                trace.extend((o.fom, o.feasible) for o in histories[topo.type_id].observations)
                used += step_b
                action_log.append({"evals_used": used, "action": "EXPLORE", "target": topo.type_id})
            else:
                potentials = {
                    t.type_id: estimate_gp_rollout_potential(t, histories[t.type_id], rem, seed=self.seed + used)
                    for t in topologies
                    if t.type_id in histories
                }
                target_id = max(potentials, key=potentials.get)
                target_topo = next(t for t in topologies if t.type_id == target_id)
                step_b = min(self.chunk_size, rem - self.n_full_min)
                step_b = max(1, step_b)
                before = histories[target_id].n_evals
                opts[target_id].resume_refinement(target_topo, histories[target_id], step_b)
                trace.extend((o.fom, o.feasible) for o in histories[target_id].observations[before:])
                used += step_b
                action_log.append({"evals_used": used, "action": "CONTINUE", "target": target_id})

        summary = self._summarize(histories, trace, total_budget, selected_id=committed_id)
        summary["action_log"] = action_log
        return summary
