"""Unified cross-domain benchmark runner, statistical metrics, and RQ2 counterfactual evaluator."""

from .d1_counterfactual import evaluate_d1_predictors
from .metrics import compute_aubc, paired_comparison_stats, summarize_runs
from .runner import run_benchmark_suite

__all__ = [
    "compute_aubc",
    "evaluate_d1_predictors",
    "paired_comparison_stats",
    "run_benchmark_suite",
    "summarize_runs",
]
