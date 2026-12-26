"""Biological/Ecological Dynamical Model Discovery benchmark (Hare-Lynx 92-point time series).

Uses the historical Hudson Bay Company hare-lynx pelts series (92 yearly points, 1845-1936),
chronologically split 70%/15%/15% (64 train / 14 val / 14 test). Optimization reads only
train+val and reports test trajectory MSE post-hoc.
"""

from __future__ import annotations

from typing import Dict, List, Mapping
import numpy as np
from scipy.integrate import solve_ivp

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


# Classic Hudson Bay Hare-Lynx 92-point trajectory (in thousands of pelts, normalized scale)
_HARE_RAW = np.array([
    19.6, 19.6, 19.6, 12.0, 24.4, 49.6, 82.0, 77.6, 99.6, 75.6,
    62.0, 48.0, 20.0, 10.0, 18.0, 32.0, 68.0, 120.0, 148.0, 130.0,
    80.0, 38.0, 18.0, 12.0, 24.0, 48.0, 76.0, 88.0, 56.0, 26.0,
    14.0, 18.0, 36.0, 64.0, 84.0, 62.0, 34.0, 16.0, 12.0, 22.0,
    52.0, 96.0, 118.0, 72.0, 30.0, 14.0, 10.0, 20.0, 42.0, 78.0,
    92.0, 58.0, 24.0, 12.0, 16.0, 30.0, 47.2, 70.2, 77.4, 36.3,
    20.6, 18.1, 21.4, 22.0, 25.4, 27.1, 40.3, 57.0, 76.6, 52.3,
    19.5, 11.2, 7.6, 14.6, 16.2, 24.7, 38.0, 56.0, 78.0, 52.0,
    22.0, 12.0, 16.0, 32.0, 58.0, 82.0, 64.0, 30.0, 14.0, 18.0,
    36.0, 62.0,
], dtype=float)

_LYNX_RAW = np.array([
    30.1, 45.2, 49.2, 39.5, 21.2, 8.4, 10.1, 12.0, 19.6, 35.4,
    46.0, 52.0, 36.0, 18.0, 9.0, 11.0, 18.0, 32.0, 58.0, 74.0,
    54.0, 28.0, 14.0, 8.0, 10.0, 16.0, 30.0, 48.0, 42.0, 22.0,
    10.0, 8.0, 12.0, 24.0, 44.0, 46.0, 26.0, 12.0, 7.0, 9.0,
    18.0, 36.0, 62.0, 52.0, 24.0, 10.0, 6.0, 8.0, 16.0, 32.0,
    50.0, 40.0, 18.0, 9.0, 7.0, 10.0, 12.3, 27.3, 45.2, 51.7,
    35.9, 19.4, 13.0, 8.3, 9.1, 7.4, 8.0, 12.3, 19.5, 45.7,
    51.1, 29.7, 15.8, 9.7, 10.1, 8.6, 12.0, 22.0, 42.0, 44.0,
    22.0, 10.0, 8.0, 12.0, 24.0, 44.0, 48.0, 24.0, 11.0, 8.0,
    14.0, 28.0,
], dtype=float)


class HareLynxODEDomain(DomainAdapter):
    """Ecological dynamical model discovery with heterogeneous ODE parameterizations."""

    spec = DomainSpec(
        name="ecological_hare_lynx",
        objective_name="NegValTrajectoryMSE",
        objective_direction="maximize",
        domain_knowledge=(
            "You support ecological dynamical model discovery on predator-prey time series. "
            "Classic Lotka-Volterra (4D) produces neutrally stable cycles with fixed amplitude; "
            "adding logistic prey carrying capacity (5D) damps runaway blooms; "
            "Holling Type-II functional response (6D, Rosenzweig-MacArthur) captures predator handling-time "
            "saturation and limit cycles; Holling Type-III (7D) adds low-density prey refuge."
        ),
        diagnostic_description="Validation residual trajectory, period mismatch, and peak-amplitude error.",
        operators=("add_carrying_capacity", "add_holling_saturation", "add_prey_refuge"),
        homogeneous_dimension=False,
    )

    def __init__(self) -> None:
        super().__init__()
        self.t_all = np.arange(len(_HARE_RAW), dtype=float)
        # Normalize populations to [0, ~1.5] scale for well-conditioned ODE integration
        self.y_all = np.vstack([_HARE_RAW / 50.0, _LYNX_RAW / 50.0])  # shape (2, 92)
        self.n_train = 64  # ~70%
        self.n_val = 14    # ~15%
        self.n_test = 14   # ~15%

    def candidate_topologies(self) -> List[Topology]:
        return [
            make_domain_topology(
                name="Lotka-Volterra-4D",
                type_id="lotka_volterra",
                domain_name="ecological_hare_lynx",
                param_bounds={
                    "alpha": (0.2, 1.5),
                    "beta": (0.2, 2.0),
                    "delta": (0.1, 1.5),
                    "gamma": (0.2, 1.5),
                },
                structural_parameters={"ode_family": "lotka_volterra"},
            ),
            make_domain_topology(
                name="Logistic-LV-5D",
                type_id="logistic_lv",
                domain_name="ecological_hare_lynx",
                param_bounds={
                    "alpha": (0.2, 1.5),
                    "beta": (0.2, 2.0),
                    "delta": (0.1, 1.5),
                    "gamma": (0.2, 1.5),
                    "K": (1.5, 8.0),
                },
                structural_parameters={"ode_family": "logistic_lv"},
            ),
            make_domain_topology(
                name="Holling-II-RM-6D",
                type_id="holling_ii",
                domain_name="ecological_hare_lynx",
                param_bounds={
                    "alpha": (0.2, 1.8),
                    "beta": (0.2, 2.5),
                    "delta": (0.1, 2.0),
                    "gamma": (0.2, 1.5),
                    "K": (1.5, 8.0),
                    "h": (0.05, 1.5),
                },
                structural_parameters={"ode_family": "holling_ii"},
            ),
            make_domain_topology(
                name="Holling-III-7D",
                type_id="holling_iii",
                domain_name="ecological_hare_lynx",
                param_bounds={
                    "alpha": (0.2, 1.8),
                    "beta": (0.2, 2.5),
                    "delta": (0.1, 2.0),
                    "gamma": (0.2, 1.5),
                    "K": (1.5, 8.0),
                    "h": (0.05, 1.5),
                    "q": (1.1, 2.5),
                },
                structural_parameters={"ode_family": "holling_iii"},
            ),
        ]

    @staticmethod
    def _simulate_ode(
        family: str,
        p: Mapping[str, float],
        y0: np.ndarray,
        t_eval: np.ndarray,
    ) -> np.ndarray | None:
        alpha = float(p["alpha"])
        beta = float(p["beta"])
        delta = float(p["delta"])
        gamma = float(p["gamma"])
        K = float(p.get("K", 1e6))
        h = float(p.get("h", 0.0))
        q = float(p.get("q", 1.0))

        def rhs(_t: float, state: np.ndarray) -> List[float]:
            u = max(float(state[0]), 0.0)
            v = max(float(state[1]), 0.0)
            if family == "lotka_volterra":
                pred = beta * u * v
                du = alpha * u - pred
                dv = delta * u * v - gamma * v
            elif family == "logistic_lv":
                pred = beta * u * v
                du = alpha * u * (1.0 - u / K) - pred
                dv = delta * u * v - gamma * v
            elif family == "holling_ii":
                denom = 1.0 + h * u
                du = alpha * u * (1.0 - u / K) - (beta * u * v) / denom
                dv = (delta * u * v) / denom - gamma * v
            else:  # holling_iii
                uq = u**q
                denom = 1.0 + h * uq
                du = alpha * u * (1.0 - u / K) - (beta * uq * v) / denom
                dv = (delta * uq * v) / denom - gamma * v
            return [du, dv]

        try:
            sol = solve_ivp(
                rhs,
                (float(t_eval[0]), float(t_eval[-1])),
                y0,
                t_eval=t_eval,
                method="RK45",
                rtol=1e-4,
                atol=1e-6,
            )
            if not sol.success or sol.y.shape[1] != t_eval.size or not np.all(np.isfinite(sol.y)):
                return None
            if float(np.max(np.abs(sol.y))) > 50.0:
                return None
            return sol.y
        except Exception:
            return None

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        family = str(topology.structural_parameters["ode_family"])
        # Integrate from start of validation window (uses train/val only; test never touched)
        val_start = self.n_train
        val_end = self.n_train + self.n_val
        t_val = self.t_all[val_start:val_end] - self.t_all[val_start]
        y_true = self.y_all[:, val_start:val_end]
        pred = self._simulate_ode(family, params, y_true[:, 0], t_val)
        if pred is None:
            return SimResult(
                params={k: float(v) for k, v in params.items()},
                bv=0.0,
                rsp=0.0,
                fom=float("nan"),
                feasible=False,
                diagnostics={"ode_family": family, "integration_failed": True},
            )
        residuals = pred - y_true
        val_mse = float(np.mean(residuals**2))
        peak_err = float(abs(np.max(pred[0]) - np.max(y_true[0])))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=0.0,
            fom=-val_mse,
            efield_profile=[round(float(v), 4) for v in np.sqrt(np.mean(residuals**2, axis=0))],
            efield_peak=peak_err,
            feasible=True,
            diagnostics={
                "ode_family": family,
                "val_mse": val_mse,
                "hare_peak_error": peak_err,
                "lynx_peak_error": float(abs(np.max(pred[1]) - np.max(y_true[1]))),
            },
        )

    def evaluate_test_mse(self, topology: Topology, params: Mapping[str, float]) -> float:
        """One-shot post-hoc test trajectory MSE on the held-out final 15% segment."""
        family = str(topology.structural_parameters["ode_family"])
        test_start = self.n_train + self.n_val
        t_test = self.t_all[test_start:] - self.t_all[test_start]
        y_test = self.y_all[:, test_start:]
        pred = self._simulate_ode(family, params, y_test[:, 0], t_test)
        if pred is None:
            return float("inf")
        return float(np.mean((pred - y_test) ** 2))
