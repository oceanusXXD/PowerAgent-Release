"""Unified evaluation metrics and paired statistical tests across benchmarks."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence
import numpy as np
from scipy import stats


def compute_aubc(best_so_far_curve: Sequence[Optional[float]]) -> float:
    """Area under the best-so-far curve (mean over finite steps)."""
    finite = [float(v) for v in best_so_far_curve if v is not None and math.isfinite(float(v))]
    return float(np.mean(finite)) if finite else float("nan")


def summarize_runs(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize best feasible objective, feasible rate, and AUBC across seeds."""
    bests = [float(r["global_best"]) for r in runs if r.get("global_best") is not None and math.isfinite(float(r["global_best"]))]
    aubcs = [compute_aubc(r.get("best_so_far_curve", [])) for r in runs]
    aubcs = [v for v in aubcs if math.isfinite(v)]
    n = len(runs)
    return {
        "n_runs": n,
        "feasible_rate": len(bests) / n if n else 0.0,
        "best_mean": float(np.mean(bests)) if bests else float("nan"),
        "best_std": float(np.std(bests, ddof=1)) if len(bests) > 1 else 0.0,
        "aubc_mean": float(np.mean(aubcs)) if aubcs else float("nan"),
        "aubc_std": float(np.std(aubcs, ddof=1)) if len(aubcs) > 1 else 0.0,
    }


def paired_comparison_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired difference (a - b), 95% CI, paired t-test, and Wilcoxon signed-rank p-value."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    n = diff.size
    mean_diff = float(np.mean(diff))
    if n < 2:
        return {"mean_diff": mean_diff, "ci95_low": mean_diff, "ci95_high": mean_diff, "t_p": 1.0, "wilcoxon_p": 1.0}
    se = float(np.std(diff, ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    _, t_p = stats.ttest_rel(arr_a, arr_b)
    if np.allclose(diff, 0.0):
        w_p = 1.0
    else:
        try:
            _, w_p = stats.wilcoxon(diff)
        except ValueError:
            w_p = 1.0
    return {
        "mean_diff": mean_diff,
        "ci95_low": mean_diff - t_crit * se,
        "ci95_high": mean_diff + t_crit * se,
        "t_p": float(t_p) if math.isfinite(float(t_p)) else 1.0,
        "wilcoxon_p": float(w_p) if math.isfinite(float(w_p)) else 1.0,
    }
