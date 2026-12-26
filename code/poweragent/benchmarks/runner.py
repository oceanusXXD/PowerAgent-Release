"""Unified cross-domain benchmark runner under shared budget protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ..baselines.schedulers import (
    BanditBOBaseline,
    DynamicBudgetController,
    FreezeThawBaseline,
    GPRolloutBaseline,
    GreedyAllocationBaseline,
    RandomAllocationBaseline,
    SOMVSPBaseline,
    SuccessiveHalvingBaseline,
    UniformAllocationBaseline,
)
from ..domains import DOMAIN_REGISTRY
from .metrics import summarize_runs


SCHEDULER_REGISTRY = {
    "uniform": UniformAllocationBaseline,
    "greedy": GreedyAllocationBaseline,
    "random_alloc": RandomAllocationBaseline,
    "successive_halving": SuccessiveHalvingBaseline,
    "bandit_bo": BanditBOBaseline,
    "somvsp": SOMVSPBaseline,
    "gp_rollout": GPRolloutBaseline,
    "freeze_thaw": FreezeThawBaseline,
    "dynamic_poweragent": DynamicBudgetController,
}


def run_benchmark_suite(
    *,
    domains: Sequence[str] = ("optical_absorber", "chemistry_cross_coupling"),
    methods: Sequence[str] = ("uniform", "greedy", "successive_halving", "bandit_bo", "somvsp", "gp_rollout"),
    seeds: Sequence[int] = (42, 43),
    total_budget: int = 60,
    inner_policy: str = "standard",
) -> Dict[str, Any]:
    """Run all requested (domain x method x seed) combinations under one shared budget."""
    report: Dict[str, Any] = {
        "total_budget": total_budget,
        "inner_policy": inner_policy,
        "seeds": list(seeds),
        "domains": {},
    }
    for domain_name in domains:
        if domain_name not in DOMAIN_REGISTRY:
            raise ValueError(f"unknown_domain:{domain_name}")
        domain_results: Dict[str, Any] = {}
        for method_name in methods:
            if method_name not in SCHEDULER_REGISTRY:
                raise ValueError(f"unknown_method:{method_name}")
            cls = SCHEDULER_REGISTRY[method_name]
            runs: List[Dict[str, Any]] = []
            for seed in seeds:
                domain = DOMAIN_REGISTRY[domain_name]()
                scheduler = cls(inner_policy=inner_policy, seed=int(seed), pool_size=64, n_init=4)
                runs.append(scheduler.run(domain, total_budget=total_budget))
            domain_results[method_name] = {
                "summary": summarize_runs(runs),
                "runs": [
                    {
                        "seed": r["seed"],
                        "global_best": r["global_best"],
                        "selected_topology": r["selected_topology"],
                        "evals_used": r["evals_used"],
                    }
                    for r in runs
                ],
            }
        report["domains"][domain_name] = domain_results
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generalized PowerAgent cross-domain benchmarks.")
    parser.add_argument("--domains", nargs="+", default=["optical_absorber", "chemistry_cross_coupling"])
    parser.add_argument("--methods", nargs="+", default=["uniform", "greedy", "successive_halving", "bandit_bo", "somvsp", "gp_rollout"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_benchmark_suite(
        domains=args.domains,
        methods=args.methods,
        seeds=args.seeds,
        total_budget=args.budget,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
