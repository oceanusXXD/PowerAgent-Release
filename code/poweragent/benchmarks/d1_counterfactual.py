"""RQ2 Offline Counterfactual Potential Verification Harness.

Branches from identical probe checkpoints for each explored structure under multiple
remaining budgets b in (15, 30, 60, 120), estimates true continuation potential across
independent seeds, and evaluates Top-1 Accuracy, Selection Regret, MAE, Spearman rho,
and Budget-Dependent Ranking Accuracy.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence
import numpy as np
from scipy.stats import spearmanr

from optimization.LLM_BO.paper_optimizers import OptimizationHistory, PaperOptimizer
from ..baselines.schedulers import (
    estimate_gp_rollout_potential,
    estimate_saturating_curve_potential,
)
from ..simulator.interface import Topology


def _slope_predictor(history: OptimizationHistory, b: int) -> float:
    vals = [o.fom for o in history.observations if o.feasible and math.isfinite(o.fom)]
    if not vals:
        return float("-inf")
    bsf = np.maximum.accumulate(vals)
    if bsf.size < 2:
        return float(bsf[-1])
    k = min(5, bsf.size - 1)
    slope = float(bsf[-1] - bsf[-1 - k]) / float(k)
    return float(bsf[-1] + max(0.0, slope) * math.sqrt(max(b, 0)))


def evaluate_d1_predictors(
    domain_factory: Callable[[], Any],
    *,
    probe_budget: int = 12,
    horizons: Sequence[int] = (15, 30, 60),
    n_branch_seeds: int = 3,
    probe_seed: int = 42,
    extra_predictors: Mapping[str, Callable[[Topology, OptimizationHistory, int], float]] | None = None,
) -> Dict[str, Any]:
    """Run RQ2 counterfactual branching from one shared probe checkpoint."""
    probe_domain = domain_factory()
    topologies = probe_domain.candidate_topologies()
    probe_histories: Dict[str, OptimizationHistory] = {}
    for idx, topo in enumerate(topologies):
        opt = PaperOptimizer(probe_domain, None, policy="standard", pool_size=64, n_init=4, seed=probe_seed + idx * 11)
        probe_histories[topo.type_id] = opt.run_probe(topo, probe_budget)

    # Measure true counterfactual continuation potential for every (topology, horizon)
    true_potentials: Dict[int, Dict[str, float]] = {int(b): {} for b in horizons}
    for b in horizons:
        for idx, topo in enumerate(topologies):
            outcomes: List[float] = []
            for s in range(n_branch_seeds):
                branch_domain = domain_factory()
                hist_copy = copy.deepcopy(probe_histories[topo.type_id])
                opt = PaperOptimizer(
                    branch_domain,
                    None,
                    policy="standard",
                    pool_size=64,
                    n_init=4,
                    seed=probe_seed + 1000 + s * 37 + idx * 13,
                )
                opt.resume_refinement(topo, hist_copy, int(b))
                fb = hist_copy.f_best
                if fb is not None:
                    outcomes.append(float(fb))
            true_potentials[int(b)][topo.type_id] = float(np.mean(outcomes)) if outcomes else float("-inf")

    predictors: Dict[str, Callable[[Topology, OptimizationHistory, int], float]] = {
        "current_best": lambda t, h, b: float(h.f_best) if h.f_best is not None else float("-inf"),
        "recent_slope": lambda t, h, b: _slope_predictor(h, b),
        "saturating_curve": lambda t, h, b: estimate_saturating_curve_potential(h, b),
        "gp_rollout": lambda t, h, b: estimate_gp_rollout_potential(t, h, b, n_rollouts=2, seed=probe_seed),
    }
    if extra_predictors:
        predictors.update(extra_predictors)

    results: Dict[str, Any] = {}
    for name, fn in predictors.items():
        top1_hits = 0
        regrets: List[float] = []
        maes: List[float] = []
        rhos: List[float] = []
        winners_by_b: Dict[int, str] = {}
        true_winners_by_b: Dict[int, str] = {}
        for b in horizons:
            b_int = int(b)
            preds = {t.type_id: float(fn(t, probe_histories[t.type_id], b_int)) for t in topologies}
            truth = true_potentials[b_int]
            pred_winner = max(preds, key=preds.get)
            true_winner = max(truth, key=truth.get)
            winners_by_b[b_int] = pred_winner
            true_winners_by_b[b_int] = true_winner
            if pred_winner == true_winner:
                top1_hits += 1
            regrets.append(float(truth[true_winner] - truth[pred_winner]))
            tids = [t.type_id for t in topologies if math.isfinite(truth[t.type_id]) and math.isfinite(preds[t.type_id])]
            if tids:
                p_vec = [preds[tid] for tid in tids]
                y_vec = [truth[tid] for tid in tids]
                maes.append(float(np.mean(np.abs(np.asarray(p_vec) - np.asarray(y_vec)))))
                if len(tids) >= 2:
                    rho = float(spearmanr(p_vec, y_vec).statistic)
                    if math.isfinite(rho):
                        rhos.append(rho)
        # Budget-dependent ranking accuracy: pairwise agreement on whether winner switches across horizons
        h_list = [int(b) for b in horizons]
        switch_checks = 0
        switch_correct = 0
        for i in range(len(h_list)):
            for j in range(i + 1, len(h_list)):
                switch_checks += 1
                true_switch = true_winners_by_b[h_list[i]] != true_winners_by_b[h_list[j]]
                pred_switch = winners_by_b[h_list[i]] != winners_by_b[h_list[j]]
                if true_switch == pred_switch and (
                    not true_switch or (winners_by_b[h_list[i]] == true_winners_by_b[h_list[i]] and winners_by_b[h_list[j]] == true_winners_by_b[h_list[j]])
                ):
                    switch_correct += 1
        results[name] = {
            "top1_accuracy": top1_hits / max(len(horizons), 1),
            "mean_selection_regret": float(np.mean(regrets)),
            "mae": float(np.mean(maes)) if maes else float("nan"),
            "spearman_rho": float(np.mean(rhos)) if rhos else float("nan"),
            "budget_dependent_ranking_accuracy": switch_correct / max(switch_checks, 1),
            "predicted_winners": winners_by_b,
        }
    return {
        "horizons": [int(b) for b in horizons],
        "true_potentials": true_potentials,
        "predictor_metrics": results,
    }
