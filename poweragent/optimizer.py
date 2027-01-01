"""PLMABO v2.1. Warped GP search with feasibility gating and joint A1/A2 proposals."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF
from .llm.cache import CacheMiss


AF_NAMES = ("EI", "LogEI", "PI", "UCB", "TS", "MES", "KG")
def _log_mask(lower: np.ndarray, upper: np.ndarray, ratio: float = 15.0) -> np.ndarray:
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return (lo > 0.0) & (hi > lo) & ((hi / np.maximum(lo, 1e-300)) >= ratio)


def _to_warped_unit(X: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = _log_mask(lo, hi)
    u = np.empty_like(arr, dtype=float)
    if np.any(~mask):
        span = np.maximum(hi[~mask] - lo[~mask], 1e-12)
        u[..., ~mask] = (arr[..., ~mask] - lo[~mask]) / span
    if np.any(mask):
        l_lo = np.log(lo[mask])
        l_hi = np.log(hi[mask])
        u[..., mask] = (np.log(np.clip(arr[..., mask], lo[mask], hi[mask])) - l_lo) / np.maximum(l_hi - l_lo, 1e-12)
    return np.clip(u, 0.0, 1.0)


def _from_warped_unit(u: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    uu = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = _log_mask(lo, hi)
    x = np.empty_like(uu, dtype=float)
    if np.any(~mask):
        x[..., ~mask] = lo[~mask] + uu[..., ~mask] * (hi[~mask] - lo[~mask])
    if np.any(mask):
        l_lo = np.log(lo[mask])
        l_hi = np.log(hi[mask])
        x[..., mask] = np.exp(l_lo + uu[..., mask] * (l_hi - l_lo))
    return np.clip(x, lo, hi)


def _recent_feas_rate(history: Any, window: int = 15) -> float:
    obs = history.observations[-window:] if history and history.observations else []
    if not obs:
        return 1.0
    return sum(1 for o in obs if o.feasible) / len(obs)


def _dup_mask(candidates: np.ndarray, history: Any, names: List[str], lower: np.ndarray, upper: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    if history is None or not history.observations:
        return np.zeros(candidates.shape[0], dtype=bool)
    X_obs = history.get_X(names)
    if X_obs.size == 0:
        return np.zeros(candidates.shape[0], dtype=bool)
    cand_u = _to_warped_unit(candidates, lower, upper)
    obs_u = _to_warped_unit(X_obs, lower, upper)
    dup = np.zeros(candidates.shape[0], dtype=bool)
    for i in range(0, candidates.shape[0], 128):
        blk = cand_u[i : i + 128, None, :]
        d_inf = np.max(np.abs(blk - obs_u[None, :, :]), axis=2)
        dup[i : i + 128] = np.min(d_inf, axis=1) < tol
    return dup


def _jsonable(value: Any) -> Any:
    """Convert NumPy-rich records to JSON-safe Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass
class Observation:
    """One simulator-backed observation."""

    params: Dict[str, float]
    fom: float
    feasible: bool
    efield_profile: List[float] = field(default_factory=list)
    bv: float = 0.0
    rsp: float = 0.0
    efield_peak: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(
            {
                "parameters": self.params,
                "fom": self.fom,
                "feasible": self.feasible,
                "bv": self.bv,
                "rsp": self.rsp,
                "surface_field": self.efield_profile,
                "efield_peak": self.efield_peak,
                "diagnostics": self.diagnostics,
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Observation":
        return cls(
            params={
                str(name): float(value)
                for name, value in payload.get(
                    "parameters", payload.get("params", {})
                ).items()
            },
            fom=float("nan") if payload.get("fom") is None else float(payload["fom"]),
            feasible=bool(payload.get("feasible", True)),
            efield_profile=[
                float(value)
                for value in payload.get(
                    "surface_field", payload.get("efield_profile", [])
                )
            ],
            bv=float("nan") if payload.get("bv") is None else float(payload.get("bv", 0.0)),
            rsp=float("nan") if payload.get("rsp") is None else float(payload.get("rsp", 0.0)),
            efield_peak=float(payload.get("efield_peak", 0.0) or 0.0),
            diagnostics=dict(payload.get("diagnostics", {})),
        )


class OptimizationHistory:
    """Ordered simulator evidence and policy decisions for one topology."""

    def __init__(
        self,
        observations: Iterable[Observation] | None = None,
        decision_log: Iterable[Mapping[str, Any]] | None = None,
    ):
        self.observations = list(observations or [])
        self.decision_log = [_jsonable(dict(item)) for item in decision_log or []]
        self._param_names: List[str] = []
        if self.observations:
            self._param_names = list(self.observations[0].params)

    def append(
        self,
        params: Mapping[str, float],
        fom: float,
        feasible: bool = True,
        efield_profile: Sequence[float] | None = None,
        *,
        bv: float = 0.0,
        rsp: float = 0.0,
        efield_peak: float = 0.0,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> Observation:
        normalized = {str(name): float(value) for name, value in params.items()}
        if not self._param_names:
            self._param_names = list(normalized)
        observation = Observation(
            params=normalized,
            fom=float(fom),
            feasible=bool(feasible),
            efield_profile=[float(value) for value in efield_profile or []],
            bv=float(bv),
            rsp=float(rsp),
            efield_peak=float(efield_peak),
            diagnostics=dict(diagnostics or {}),
        )
        self.observations.append(observation)
        return observation

    @property
    def n_evals(self) -> int:
        return len(self.observations)

    @property
    def f_best(self) -> float | None:
        values = [
            observation.fom
            for observation in self.observations
            if observation.feasible and np.isfinite(observation.fom)
        ]
        return max(values) if values else None

    @property
    def f_best_for_bo(self) -> float:
        feasible = self.f_best
        if feasible is not None:
            return feasible
        values = [
            observation.fom
            for observation in self.observations
            if np.isfinite(observation.fom)
        ]
        return max(values) if values else 0.0

    def get_X(self, param_names: Sequence[str] | None = None) -> np.ndarray:
        names = list(param_names or self._param_names)
        return np.asarray(
            [[observation.params[name] for name in names] for observation in self.observations],
            dtype=float,
        )

    def get_y(self) -> np.ndarray:
        return np.asarray([item.fom for item in self.observations], dtype=float)

    def get_surface_fields(self) -> List[List[float]]:
        return [list(item.efield_profile) for item in self.observations]

    def fom_trajectory(self) -> List[float]:
        return [float(item.fom) for item in self.observations]

    def prompt_records(self) -> List[Dict[str, Any]]:
        return [item.to_dict() for item in self.observations]

    def compact_prompt_records(self, max_records: int = 30) -> List[Dict[str, Any]]:
        n = len(self.observations)
        if n <= max_records:
            return self.prompt_records()
        feas_indices = [
            i for i, obs in enumerate(self.observations)
            if obs.feasible and np.isfinite(obs.fom)
        ]
        top_feas = sorted(
            feas_indices, key=lambda i: self.observations[i].fom, reverse=True
        )[: min(10, max_records)]
        selected = set(top_feas)
        for i in range(n - 1, -1, -1):
            if len(selected) >= max_records:
                break
            selected.add(i)
        return [self.observations[i].to_dict() for i in sorted(selected)]

    @staticmethod
    def _compact_val(v: Any, sig: int = 4) -> Any:
        if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
            return v
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            if not np.isfinite(fv):
                return None
            return 0.0 if fv == 0.0 else float(f"{fv:.{sig}g}")
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, Mapping):
            return {str(k): OptimizationHistory._compact_val(x, sig) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [OptimizationHistory._compact_val(x, sig) for x in v]
        return v

    def append_only_compact_records(self, include_diagnostics: bool = True) -> List[Dict[str, Any]]:
        """Append-only rounded chronological history preserving prompt-cache prefix."""
        out: List[Dict[str, Any]] = []
        for idx, obs in enumerate(self.observations):
            row: Dict[str, Any] = {
                "i": idx,
                "p": self._compact_val(obs.params),
                "f": self._compact_val(obs.fom),
                "ok": 1 if obs.feasible else 0,
            }
            if include_diagnostics:
                if obs.diagnostics:
                    d_trim = {k: v for k, v in obs.diagnostics.items() if k != "topology_ops"}
                    row["d"] = self._compact_val(d_trim)
                elif obs.efield_profile:
                    row["sf"] = self._compact_val(obs.efield_profile)
            out.append(row)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "parameter_order": list(self._param_names),
            "observations": [item.to_dict() for item in self.observations],
            "decision_log": _jsonable(self.decision_log),
            "n_evals": self.n_evals,
            "f_best": self.f_best,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OptimizationHistory":
        history = cls(
            observations=[
                Observation.from_dict(item)
                for item in payload.get("observations", [])
            ],
            decision_log=payload.get("decision_log", []),
        )
        if payload.get("parameter_order"):
            history._param_names = list(payload["parameter_order"])
        return history


class GPModel:
    """Matérn-5/2 ARD GP over fixed physical bounds."""

    def __init__(
        self,
        bounds: Mapping[str, Sequence[float]] | int,
        *,
        random_state: int = 42,
        kernel_type: str = "matern52",
        n_restarts_optimizer: int = 2,
        noise_std: float = 0.0,
    ):
        if isinstance(bounds, int):
            self.param_names = [f"x{index}" for index in range(bounds)]
            self.lower = np.zeros(bounds, dtype=float)
            self.upper = np.ones(bounds, dtype=float)
        else:
            self.param_names = list(bounds)
            self.lower = np.asarray([bounds[name][0] for name in self.param_names], dtype=float)
            self.upper = np.asarray([bounds[name][1] for name in self.param_names], dtype=float)
        self.scale = np.maximum(self.upper - self.lower, 1e-12)
        self.kernel_type = kernel_type.lower()
        self.n_restarts_optimizer = max(2, int(n_restarts_optimizer))
        dimension = len(self.param_names)
        if self.kernel_type == "matern52":
            base_kernel = Matern(
                length_scale=np.full(dimension, 0.3),
                length_scale_bounds=(0.005, 6.0),
                nu=2.5,
            )
        elif self.kernel_type == "matern32":
            base_kernel = Matern(
                length_scale=np.full(dimension, 0.3),
                length_scale_bounds=(0.005, 6.0),
                nu=1.5,
            )
        elif self.kernel_type == "rbf":
            base_kernel = RBF(
                length_scale=np.full(dimension, 0.3),
                length_scale_bounds=(0.005, 6.0),
            )
        else:
            raise ValueError(f"unsupported_kernel_type:{kernel_type}")
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * base_kernel
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=self.n_restarts_optimizer,
            random_state=random_state,
        )
        self.is_fitted = False

    def to_unit(self, X: np.ndarray) -> np.ndarray:
        return _to_warped_unit(X, self.lower, self.upper)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPModel":
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float).reshape(-1)
        valid = np.isfinite(y_array) & np.all(np.isfinite(X_array), axis=1)
        if np.count_nonzero(valid) < 2:
            raise ValueError("at_least_two_finite_observations_required")
        self.model.fit(self.to_unit(X_array[valid]), y_array[valid])
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise ValueError("gp_not_fitted")
        mean, sigma = self.model.predict(self.to_unit(X), return_std=True)
        return np.asarray(mean, dtype=float), np.maximum(np.asarray(sigma, dtype=float), 1e-12)

    def posterior(
        self,
        X: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return posterior marginals and joint covariance for pool methods."""
        if not self.is_fitted:
            raise ValueError("gp_not_fitted")
        mean, covariance = self.model.predict(self.to_unit(X), return_cov=True)
        covariance = np.asarray(covariance, dtype=float)
        covariance = (covariance + covariance.T) / 2.0
        covariance += np.eye(covariance.shape[0]) * 1e-12
        sigma = np.sqrt(np.maximum(np.diag(covariance), 1e-24))
        return np.asarray(mean, dtype=float), sigma, covariance

    def state(self) -> Dict[str, Any]:
        return {
            "kernel": str(self.model.kernel_ if self.is_fitted else self.model.kernel),
            "kernel_type": self.kernel_type,
            "input_scaling": "per-dimension min-max over physical bounds",
            "output_scaling": "standardized by GaussianProcessRegressor",
            "alpha": 1e-6,
            "optimizer_restarts": self.n_restarts_optimizer,
        }


def compute_acquisition(
    name: str,
    mean: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    *,
    rng: np.random.Generator | None = None,
    covariance: np.ndarray | None = None,
    xi: float = 0.01,
    kappa: float = 2.0,
    mes_samples: int = 50,
) -> np.ndarray:
    """Score a shared candidate pool with one paper acquisition function."""
    if name not in AF_NAMES:
        raise ValueError(f"unknown_acquisition:{name}")
    generator = rng or np.random.default_rng(0)
    mu = np.asarray(mean, dtype=float).reshape(-1)
    std = np.maximum(np.asarray(sigma, dtype=float).reshape(-1), 1e-12)
    improvement = mu - float(f_best) - xi
    z_xi = improvement / std
    z_zero = (mu - float(f_best)) / std
    if name == "EI":
        return improvement * norm.cdf(z_xi) + std * norm.pdf(z_xi)
    if name == "LogEI":
        z = z_xi
        log_h = np.empty_like(z)
        positive = z >= 0
        log_h[positive] = np.logaddexp(
            norm.logpdf(z[positive]),
            np.log(np.maximum(z[positive], 1e-300)) + log_ndtr(z[positive]),
        )
        moderate = (z < 0) & (z >= -10)
        log_phi = norm.logpdf(z[moderate])
        log_term = np.log(-z[moderate]) + log_ndtr(z[moderate])
        ratio = np.minimum(np.exp(log_term - log_phi), 1.0 - 1e-15)
        log_h[moderate] = log_phi + np.log1p(-ratio)
        tail = z < -10
        log_h[tail] = norm.logpdf(z[tail]) - 2.0 * np.log(-z[tail])
        return np.log(std) + log_h
    if name == "PI":
        return norm.cdf(z_xi)
    if name == "UCB":
        return mu + kappa * std
    if name == "TS":
        if covariance is None:
            return mu + std * generator.standard_normal(mu.shape)
        return generator.multivariate_normal(mu, covariance, check_valid="ignore")
    if name == "MES":
        if covariance is None:
            draws = generator.normal(mu, std, size=(mes_samples, mu.size))
        else:
            draws = generator.multivariate_normal(
                mu,
                covariance,
                size=mes_samples,
                check_valid="ignore",
            )
        sampled_maxima = np.max(draws, axis=1)
        gamma = (sampled_maxima[:, None] - mu[None, :]) / std[None, :]
        log_cdf = log_ndtr(gamma)
        mills_ratio = np.exp(np.clip(norm.logpdf(gamma) - log_cdf, -745, 700))
        entropy_reduction = 0.5 * gamma * mills_ratio - log_cdf
        return np.maximum(np.mean(entropy_reduction, axis=0), 0.0)

    # Independent-normal one-step KG approximation: the value of observing
    # candidate i is its expected increase over the best remaining posterior
    # mean, rather than improvement over the incumbent observation.
    if mu.size == 1:
        other_best = np.asarray([float(f_best)])
    else:
        order = np.argsort(mu)
        largest, second_largest = mu[order[-1]], mu[order[-2]]
        other_best = np.full_like(mu, largest)
        other_best[order[-1]] = second_largest
    z_kg = (mu - other_best) / std
    expected_after = (
        other_best
        + (mu - other_best) * norm.cdf(z_kg)
        + std * norm.pdf(z_kg)
    )
    return np.maximum(expected_after - np.max(mu), 0.0)


class PLMABO:
    def __init__(self, simulator, llm, *, archive, pool_size=256, top_k=6, n_init=5,
                 seed=42, on_decision=None, domain_context=None, llm_interval=3,
                 kernel_type="matern52", n_restarts_optimizer=2, noise_std=0.0):
        self.archive = archive
        self.policy = "plmabo"
        self.domain_context = domain_context
        self.simulator = simulator
        self.llm = llm
        self.pool_size = int(pool_size)
        self.top_k = int(top_k)
        self.n_init = int(n_init)
        self.seed = int(seed)
        self.on_decision = on_decision
        self.llm_interval = int(llm_interval)
        self.kernel_type = kernel_type.lower()
        self.n_restarts_optimizer = int(n_restarts_optimizer)
        self.noise_std = float(max(0.0, noise_std))
        self._gp_fit_time_s = 0.0
        self._last_selected_af = "EI"
        seed_sequence = np.random.SeedSequence(self.seed)
        design_seed, candidate_seed, policy_seed, acquisition_seed = (
            seed_sequence.spawn(4)
        )
        self.design_rng = np.random.default_rng(design_seed)
        self.candidate_rng = np.random.default_rng(candidate_seed)
        self.policy_rng = np.random.default_rng(policy_seed)
        self.acquisition_rng = np.random.default_rng(acquisition_seed)

    def run_probe(self, topology: Any, n_evals: int, *, first=False) -> OptimizationHistory:
        if n_evals < 1:
            raise ValueError("n_evals_must_be_positive")
        self._last_selected_af = "EI"
        history = OptimizationHistory()
        n_initial = min(self.n_init, n_evals)
        for params in self._initial_points(topology, n_initial):
            self._evaluate(topology, params, history)
        n_bo = n_evals - n_initial
        for iteration in range(n_bo):
            self._bo_step(topology, history, iteration, n_bo)
            if first and history.n_evals >= 18 and history.f_best is not None:
                feasible = [o for o in history.observations if o.feasible]
                previous = [o.fom for o in history.observations[:-8]
                            if o.feasible and o.fom is not None and np.isfinite(o.fom)]
                if len(feasible) >= 10 and previous:
                    best = max(previous)
                    if (history.f_best - best) / max(abs(best), 1e-9) < 0.005:
                        break
        return history

    def resume_refinement(
        self,
        topology: Any,
        history: OptimizationHistory,
        n_evals: int,
    ) -> OptimizationHistory:
        # The last probe may belong to a different topology than the winner.
        self._last_selected_af = next(
            (d["selected_af"] for d in reversed(history.decision_log)
             if d.get("selected_af") in AF_NAMES),
            "EI",
        )
        for iteration in range(n_evals):
            self._bo_step(topology, history, iteration, n_evals)
        return history

    @staticmethod
    def _space(topology: Any) -> tuple[List[str], np.ndarray, np.ndarray]:
        names = list(topology.param_names)
        lower = np.asarray([topology.param_bounds[name][0] for name in names], dtype=float)
        upper = np.asarray([topology.param_bounds[name][1] for name in names], dtype=float)
        return names, lower, upper

    def _evaluate(
        self,
        topology: Any,
        params: Mapping[str, float],
        history: OptimizationHistory,
    ) -> Observation:
        result = self.simulator.run(topology, dict(params))
        obs_fom = result.fom
        if self.noise_std > 0.0 and obs_fom is not None and np.isfinite(obs_fom):
            scale = max(abs(float(obs_fom)), 1.0)
            obs_fom = float(obs_fom) + float(self.policy_rng.normal(0.0, self.noise_std * scale))
        return history.append(
            result.params,
            obs_fom,
            result.feasible,
            result.efield_profile,
            bv=result.bv,
            rsp=result.rsp,
            efield_peak=result.efield_peak,
            diagnostics=result.diagnostics,
        )

    @staticmethod
    def _gp_targets(history: OptimizationHistory) -> tuple[np.ndarray, float]:
        """Feasibility-penalized GP targets (never mutates raw Observation.fom)."""
        obs_list = history.observations
        foms = np.asarray([float(o.fom) for o in obs_list], dtype=float)
        crashes = np.asarray(
            [bool((o.diagnostics or {}).get("solver_failed")) for o in obs_list],
            dtype=bool,
        )
        feas_mask = np.asarray([bool(o.feasible) for o in obs_list], dtype=bool) & np.isfinite(foms) & ~crashes
        if np.any(feas_mask):
            f_vals = foms[feas_mask]
            f_min = float(np.min(f_vals))
            f_max = float(np.max(f_vals))
            span = max(f_max - f_min, abs(f_max) * 0.1, 1.0)
            infeas_cap = f_min - 0.5 * span
            crash_floor = infeas_cap - 1.5 * span
            y_bo = np.empty_like(foms)
            for i, o in enumerate(obs_list):
                if feas_mask[i]:
                    y_bo[i] = foms[i]
                elif crashes[i]:
                    y_bo[i] = crash_floor
                elif np.isfinite(foms[i]):
                    y_bo[i] = float(np.clip(min(foms[i], infeas_cap), crash_floor, infeas_cap))
                else:
                    y_bo[i] = np.nan
            return y_bo, f_max

        nc_mask = np.isfinite(foms) & ~crashes
        if np.any(nc_mask):
            nc_vals = foms[nc_mask]
            nc_min = float(np.min(nc_vals))
            nc_max = float(np.max(nc_vals))
            span = max(nc_max - nc_min, abs(nc_max) * 0.1, 1.0)
            crash_floor = nc_min - 1.0 * span
            y_bo = np.where(crashes, crash_floor, foms)
            return y_bo, nc_max
        return history.get_y(), history.f_best_for_bo

    def _margin_fn(self) -> Callable[[Mapping[str, Any]], Dict[str, float]] | None:
        fn = getattr(self.simulator, "constraint_margins", None)
        return fn if callable(fn) else None

    def _collect_margins(self, history: OptimizationHistory) -> tuple[List[str], np.ndarray]:
        fn = self._margin_fn()
        if fn is None or not history.observations:
            return [], np.empty((0, 0), dtype=float)
        dicts = [fn(o.diagnostics or {}) for o in history.observations]
        if not dicts or not dicts[0]:
            return [], np.empty((0, 0), dtype=float)
        keys = sorted(dicts[0].keys())
        mat = np.asarray(
            [[float(d.get(k, -1.0)) if np.isfinite(float(d.get(k, -1.0))) else -1.0 for k in keys] for d in dicts],
            dtype=float,
        )
        return keys, mat

    def _fit_constraint_gps(
        self,
        topology: Any,
        history: OptimizationHistory,
        keys: Sequence[str],
        margin_mat: np.ndarray,
    ) -> Dict[str, GPModel]:
        X = history.get_X(topology.param_names)
        gps: Dict[str, GPModel] = {}
        for j, name in enumerate(keys):
            y_c = margin_mat[:, j]
            if np.count_nonzero(np.isfinite(y_c)) >= 2 and np.std(y_c[np.isfinite(y_c)]) > 1e-8:
                gp_c = GPModel(
                    topology.param_bounds,
                    random_state=self.seed + 17 * (j + 1),
                    kernel_type=self.kernel_type,
                    n_restarts_optimizer=2,
                )
                try:
                    gp_c.fit(X, y_c)
                    gps[name] = gp_c
                except Exception:
                    pass
        return gps

    def _predict_feas_and_margins(
        self,
        constraint_gps: Mapping[str, GPModel],
        keys: Sequence[str],
        margin_mat: np.ndarray,
        candidates: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, List[str]]:
        n_c = candidates.shape[0]
        p_feas = np.ones(n_c, dtype=float)
        min_margin = np.full(n_c, 1e6, dtype=float)
        limiting = ["none"] * n_c
        for j, name in enumerate(keys):
            if name in constraint_gps:
                mc, sc = constraint_gps[name].predict(candidates)
            else:
                val = float(np.median(margin_mat[:, j]))
                mc = np.full(n_c, val, dtype=float)
                sc = np.full(n_c, 0.1, dtype=float)
            prob_c = np.clip(norm.cdf(mc / np.maximum(sc, 1e-6)), 1e-4, 1.0)
            p_feas *= prob_c
            worse = mc < min_margin
            min_margin = np.where(worse, mc, min_margin)
            for idx in np.where(worse)[0]:
                limiting[int(idx)] = name
        if np.all(min_margin > 1e5):
            min_margin = np.zeros(n_c, dtype=float)
        return np.clip(p_feas, 1e-4, 1.0), min_margin, limiting

    def _fit_gp(self, topology: Any, history: OptimizationHistory) -> GPModel:
        gp = GPModel(
            topology.param_bounds,
            random_state=self.seed,
            kernel_type=self.kernel_type,
            n_restarts_optimizer=self.n_restarts_optimizer,
        )
        keys, margin_mat = self._collect_margins(history)
        if keys and history.f_best is None:
            # Phase 1: Feasibility-recovery target maximizes negative violation instead of raw infeasible FoM.
            viol = np.sum(np.maximum(0.0, -margin_mat), axis=1)
            bonus = np.min(margin_mat, axis=1)
            y_rec = -viol + 0.05 * np.clip(bonus, -2.0, 1.0)
            return gp.fit(history.get_X(topology.param_names), y_rec)
        if keys and history.f_best is not None:
            feas = np.asarray([bool(o.feasible) for o in history.observations], dtype=bool)
            y_raw = history.get_y()
            feas_ok = feas & np.isfinite(y_raw)
            if np.count_nonzero(feas_ok) >= 3:
                # Fit objective GP solely on feasible observations so infeasible cliffs do not distort lengths.
                return gp.fit(history.get_X(topology.param_names)[feas_ok], y_raw[feas_ok])
        y_bo, _ = self._gp_targets(history)
        return gp.fit(history.get_X(topology.param_names), y_bo)

    @staticmethod
    def _pool_posterior_summary(mean: np.ndarray, sigma: np.ndarray) -> Dict[str, Any]:
        return {
            "pool_size": int(mean.size),
            "mean_min": float(np.min(mean)),
            "mean_median": float(np.median(mean)),
            "mean_max": float(np.max(mean)),
            "mean_std": float(np.std(mean)),
            "sigma_min": float(np.min(sigma)),
            "sigma_median": float(np.median(sigma)),
            "sigma_max": float(np.max(sigma)),
            "sigma_mean": float(np.mean(sigma)),
            "sigma_p90": float(np.percentile(sigma, 90)),
        }

    def _initial_points(self: Any, topology: Any, count: int) -> List[Dict[str, float]]:
        names, lower, upper = self._space(topology)
        unit = qmc.LatinHypercube(d=len(names), seed=self.seed).random(count)
        physical = _from_warped_unit(unit, lower, upper)
        pts = [{name: float(row[idx]) for idx, name in enumerate(names)} for row in physical]
        if not self.archive.records or count < 3:
            return pts
        archive = self.archive
        cands: List[tuple[float, Mapping[str, Any]]] = []
        for rec in archive.records:
            for obs in rec.history.observations:
                if obs.feasible and obs.fom is not None and np.isfinite(obs.fom):
                    cands.append((float(obs.fom), obs.params))
        if not cands:
            return pts
        cands.sort(key=lambda x: x[0], reverse=True)
        idx_map = {n: i for i, n in enumerate(names)}
        n_seed = min(2, len(cands), count - 1)
        seen_donors = set()
        seeded = 0
        for _, dparams in cands:
            sig = tuple(sorted((k, round(float(v), 6)) for k, v in dparams.items() if k in idx_map))
            if not sig or sig in seen_donors:
                continue
            seen_donors.add(sig)
            p = dict(pts[seeded])
            for k, v in dparams.items():
                if k in idx_map:
                    ci = idx_map[k]
                    lo_i, hi_i = float(lower[ci]), float(upper[ci])
                    u_val = float(_to_warped_unit(np.asarray([float(v)]), np.asarray([lo_i]), np.asarray([hi_i]))[0])
                    if seeded > 0:
                        u_val = float(np.clip(u_val + self.design_rng.normal(0.0, 0.04), 0.0, 1.0))
                    p[k] = float(_from_warped_unit(np.asarray([u_val]), np.asarray([lo_i]), np.asarray([hi_i]))[0])
            pts[seeded] = p
            seeded += 1
            if seeded >= n_seed:
                break
        return pts

    # ---- Upgrade 3a: Warped trust-region + 1D coordinate steps + boundary-edge probes ----
    def _candidate_pool(self: Any, topology: Any, history: Any = None, margin_mat: np.ndarray | None = None):
        names, lower, upper = self._space(topology)
        d = len(names)
        global_u = self.candidate_rng.random((self.pool_size, d))
        if history is None or not history.observations:
            return names, _from_warped_unit(global_u, lower, upper)
        X_obs = history.get_X(names)
        center_idx = None
        if history.f_best is not None:
            feas_i = [i for i, o in enumerate(history.observations) if o.feasible and np.isfinite(o.fom)]
            if feas_i:
                center_idx = max(feas_i, key=lambda i: history.observations[i].fom)
        elif margin_mat is not None and margin_mat.shape[0] == len(history.observations):
            viols = np.sum(np.maximum(0.0, -margin_mat), axis=1)
            center_idx = int(np.argmin(viols))
        if center_idx is None:
            return names, _from_warped_unit(global_u, lower, upper)
        center_u = _to_warped_unit(X_obs[center_idx], lower, upper)
        low_fr = len(history.observations) >= 10 and _recent_feas_rate(history, 15) < 0.55
        radii = ((0.03, 160), (0.09, 144), (0.20, 112)) if low_fr else ((0.06, 128), (0.16, 128), (0.32, 128))
        blocks = [global_u]
        for radius, cnt in radii:
            blocks.append(np.clip(center_u + self.candidate_rng.normal(0.0, radius, size=(cnt, d)), 0.0, 1.0))
        # 1D coordinate line-search probes around incumbent (±0.05, ±0.12 in warped space)
        coord_rows = []
        for c in range(d):
            for step in (-0.12, -0.05, 0.05, 0.12):
                r = center_u.copy()
                r[c] = float(np.clip(r[c] + step, 0.0, 1.0))
                coord_rows.append(r)
        if coord_rows:
            blocks.append(np.asarray(coord_rows, dtype=float))
        # Boundary-edge probes: snap 1-2 dims toward 0.0 or 1.0
        edge_u = np.repeat(center_u[None, :], 32, axis=0)
        for row_i in range(32):
            k_dims = 1 if row_i < 16 else min(2, d)
            cols = self.candidate_rng.choice(d, size=k_dims, replace=False)
            for c in cols:
                edge_u[row_i, c] = 0.0 if self.candidate_rng.random() < 0.5 else 1.0
        blocks.append(edge_u)
        all_u = np.vstack(blocks)
        return names, _from_warped_unit(all_u, lower, upper)

    # ---- Upgrade 4: GP-gated Hybrid-A2 with near_bound_dims statistical hint ----
    def _merged_a1_a2(self: Any, topology, history, gp, remaining_budget, pool_summary, policy_records, build_shortlist_for_af):
        compact_hist = policy_records
        ref_af = self._last_selected_af if self._last_selected_af in AF_NAMES else "EI"
        ref_shortlist, ref_indices = build_shortlist_for_af(ref_af)
        names, lower, upper = self._space(topology)
        fr15 = round(_recent_feas_rate(history, 15), 3)
        near_bound_dims: Dict[str, str] = {}
        if history.f_best is not None:
            feas_obs = [o for o in history.observations if o.feasible and o.fom is not None and np.isfinite(o.fom)]
            if feas_obs:
                best_o = max(feas_obs, key=lambda o: o.fom)
                bu = _to_warped_unit(np.asarray([float(best_o.params[n]) for n in names]), lower, upper)
                for i, n in enumerate(names):
                    if bu[i] <= 0.06:
                        near_bound_dims[n] = "low"
                    elif bu[i] >= 0.94:
                        near_bound_dims[n] = "high"

        system_prefix = self.domain_context + "\n\n" if self.domain_context else ""
        static_meta: Dict[str, Any] = {}
        if self.domain_context:
            static_meta["parameter_bounds"] = _jsonable(
                {k: [OptimizationHistory._compact_val(v[0]), OptimizationHistory._compact_val(v[1])]
                 for k, v in topology.param_bounds.items()}
            )
            static_meta["active_operators"] = [
                op["operator"] for op in (topology.structure_spec or {}).get("operations", [])
                if "operator" in op
            ]
        payload: Dict[str, Any] = {
            **static_meta,
            "history": compact_hist,
            "evaluations_so_far": history.n_evals,
            "feasible_count": sum(int(o.feasible) for o in history.observations),
            "recent_15_feas_rate": fr15,
            "near_bound_dims": near_bound_dims,
            "feasible_best_fom": OptimizationHistory._compact_val(history.f_best),
            "remaining_budget": int(remaining_budget),
            "steps_until_next_choice": min(self.llm_interval, remaining_budget),
            "gp_summary": OptimizationHistory._compact_val(dict(pool_summary)),
            "current_af": ref_af,
            "current_shortlist": _jsonable(ref_shortlist),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    system_prefix
                    + "You are Action A1+A2 combined (Hybrid-A2). Choose one candidate rank from "
                    "current_shortlist for THIS evaluation and one acquisition function for the NEXT "
                    "iterations. When recent_15_feas_rate < 0.65 OR near_bound_dims is non-empty "
                    "(or you see a clearly superior feasible-region or boundary move missing from "
                    "the shortlist), you MAY emit an optional \"direct_params\" object with exact "
                    "in-bounds values (partial keys patch the best feasible point; omit or null to "
                    "use `pick`). Note: direct_params will be checked by the constraint GP before "
                    "acceptance. Maximize the best feasible score."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Pick integer rank 1..K from `current_shortlist` and one AF from "
                    "{EI, LogEI, PI, UCB, TS, MES, KG}. Return JSON only: "
                    '{"af":"<AF>","pick":<integer 1..K>,"reasoning":"<brief>",'
                    '"direct_params":<optional dict or null>}.\n'
                    f"EVIDENCE={json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
                ),
            },
        ]
        selected_af = ref_af
        pick_idx = 0
        fallback = True
        reasoning = "fallback_merged_a1_a2_v21"
        direct_candidate: Optional[Dict[str, float]] = None
        try:
            reply = self.llm.chat_json(messages, temperature=0.0)
            proposed_af = str(reply.get("af", ""))
            if proposed_af in AF_NAMES:
                selected_af = proposed_af
            raw_pick = reply.get("pick")
            if not isinstance(raw_pick, bool) and isinstance(raw_pick, (int, np.integer)):
                cand_rank = int(raw_pick)
                if 1 <= cand_rank <= len(ref_shortlist):
                    pick_idx = cand_rank - 1
                    fallback = proposed_af not in AF_NAMES
            dp = reply.get("direct_params")
            if isinstance(dp, Mapping) and dp:
                bounds_map = {n: (float(lower[i]), float(upper[i])) for i, n in enumerate(names)}
                base_p = None
                if history.f_best is not None:
                    feas_obs = [o for o in history.observations if o.feasible and o.fom is not None and np.isfinite(o.fom)]
                    if feas_obs:
                        base_p = dict(max(feas_obs, key=lambda o: o.fom).params)
                if base_p is None and history.observations:
                    base_p = dict(history.observations[-1].params)
                if base_p is not None:
                    valid_changes = 0
                    cand_p = dict(base_p)
                    for k, v in dp.items():
                        if k in bounds_map and isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v)):
                            lo, hi = bounds_map[k]
                            cand_p[k] = float(np.clip(float(v), lo, hi))
                            valid_changes += 1
                    if valid_changes >= 1 and set(names).issubset(cand_p.keys()):
                        arr = np.asarray([[cand_p[n] for n in names]], dtype=float)
                        if not _dup_mask(arr, history, names, lower, upper, tol=1e-3)[0]:
                            direct_candidate = {n: float(cand_p[n]) for n in names}
            reasoning = str(reply.get("reasoning", ""))
        except CacheMiss:
            raise
        except Exception as error:
            reasoning = f"{type(error).__name__}:{error}"
        pick_idx = min(max(pick_idx, 0), len(ref_shortlist) - 1)
        self._direct_candidate = direct_candidate
        self.last_a1 = {"selected_af": selected_af, "ref_af": ref_af, "reasoning": reasoning, "fallback_used": fallback, "merged": True, "v21": True}
        self.last_a2 = {"selected_rank": pick_idx + 1, "reasoning": reasoning, "fallback_used": fallback, "merged": True, "v21": True}
        return selected_af, pick_idx, ref_shortlist, ref_indices

    # ---- Execute v2.1 BO step with GP-gated direct_params acceptance ----
    def _bo_step(self: Any, topology: Any, history: Any, iteration: int, total_steps: int) -> None:
        self._direct_candidate = None
        started = perf_counter()
        try:
            gp = self._fit_gp(topology, history)
        except ValueError:
            names, lower, upper = self._space(topology)
            rand_vals = _from_warped_unit(self.candidate_rng.random(len(names)), lower, upper)
            selected_params = {name: float(rand_vals[i]) for i, name in enumerate(names)}
            self._evaluate(topology, selected_params, history)
            self._record_decision(history, {"bo_iteration": iteration + 1, "policy": self.policy, "selected_af": "random_fallback", "selected_parameters": selected_params, "fallback_reason": "fewer_than_two_finite_observations"})
            return
        finally:
            self._gp_fit_time_s += perf_counter() - started

        m_keys, m_mat = self._collect_margins(history)
        names, candidates = self._candidate_pool(topology, history=history, margin_mat=m_mat if m_keys else None)
        _, lower_b, upper_b = self._space(topology)
        dup_flags = _dup_mask(candidates, history, names, lower_b, upper_b, tol=1e-3)
        if np.any(~dup_flags):
            candidates = candidates[~dup_flags]
        mean, sigma, covariance = gp.posterior(candidates)
        p_feas_pool = min_margin_pool = limiting_pool = c_gps = None
        if m_keys:
            started = perf_counter()
            c_gps = self._fit_constraint_gps(topology, history, m_keys, m_mat)
            self._gp_fit_time_s += perf_counter() - started
            p_feas_pool, min_margin_pool, limiting_pool = self._predict_feas_and_margins(c_gps, m_keys, m_mat, candidates)
        pool_summary = self._pool_posterior_summary(mean, sigma)
        if p_feas_pool is not None:
            pool_summary["p_feas_mean"] = float(np.mean(p_feas_pool))
            pool_summary["p_feas_max"] = float(np.max(p_feas_pool))
        policy_records = history.compact_prompt_records()
        llm_active_step = (iteration % self.llm_interval == 0)

        if m_keys and history.f_best is None:
            viols = np.sum(np.maximum(0.0, -m_mat), axis=1)
            bonus = np.min(m_mat, axis=1)
            f_best_bo = float(np.max(-viols + 0.05 * np.clip(bonus, -2.0, 1.0)))
        elif m_keys and history.f_best is not None:
            f_best_bo = float(history.f_best)
        else:
            _, f_best_bo = self._gp_targets(history)

        low_fr = len(history.observations) >= 10 and _recent_feas_rate(history, 15) < 0.55
        feas_pow = 2.0 if low_fr else 1.0
        eff_p_feas = np.power(np.clip(p_feas_pool, 0.0, 1.0), feas_pow) if p_feas_pool is not None else None
        cands_unit = _to_warped_unit(candidates, lower_b, upper_b)

        def _diverse_top_k(scores: np.ndarray, k: int) -> np.ndarray:
            order = np.argsort(scores)[::-1]
            if k <= 1:
                return order[:k]
            picked = [int(order[0])]
            min_dist = 0.08 * np.sqrt(max(cands_unit.shape[1], 1))
            for idx in order[1:]:
                idx_i = int(idx)
                if np.all(np.linalg.norm(cands_unit[picked] - cands_unit[idx_i], axis=1) >= min_dist):
                    picked.append(idx_i)
                    if len(picked) >= k:
                        break
            if len(picked) < k:
                for idx in order[1:]:
                    idx_i = int(idx)
                    if idx_i not in picked:
                        picked.append(idx_i)
                        if len(picked) >= k:
                            break
            return np.asarray(picked, dtype=int)

        def _format_shortlist(indices: np.ndarray, af_scores: np.ndarray) -> List[Dict[str, Any]]:
            items = []
            for rank, pool_idx in enumerate(indices, start=1):
                i = int(pool_idx)
                entry: Dict[str, Any] = {
                    "rank": rank,
                    "parameters": {name: float(candidates[i, col]) for col, name in enumerate(names)},
                    "gp_mean": float(mean[i]),
                    "gp_sigma": float(sigma[i]),
                    "acquisition_score": float(af_scores[i]),
                }
                if p_feas_pool is not None:
                    entry["p_feas"] = float(p_feas_pool[i])
                if min_margin_pool is not None and limiting_pool is not None:
                    entry["pred_min_margin"] = float(min_margin_pool[i])
                    entry["pred_limiting_constraint"] = limiting_pool[i]
                items.append(entry)
            return items

        def _build_shortlist_for_af(af_name: str):
            af_scores = compute_acquisition(af_name, mean, sigma, f_best_bo, rng=self.acquisition_rng, covariance=covariance)
            if eff_p_feas is not None:
                if history.f_best is None:
                    sc_norm = (af_scores - np.min(af_scores)) / max(float(np.ptp(af_scores)), 1e-9)
                    af_scores = 0.4 * sc_norm + 0.6 * eff_p_feas
                else:
                    if af_name == "LogEI":
                        af_scores = af_scores + feas_pow * np.log(np.maximum(p_feas_pool, 1e-4))
                    elif af_name in {"EI", "PI", "MES", "KG"}:
                        af_scores = np.maximum(af_scores, 0.0) * eff_p_feas
                    else:
                        y_min_feas = min(float(o.fom) for o in history.observations if o.feasible and np.isfinite(o.fom))
                        af_scores = y_min_feas + (af_scores - y_min_feas) * eff_p_feas
            indices = _diverse_top_k(af_scores, min(self.top_k, len(af_scores)))
            return _format_shortlist(indices, af_scores), indices

        if llm_active_step:
            selected_af, selected_rank, shortlist, shortlist_indices = self._merged_a1_a2(
                topology, history, gp, total_steps - iteration, pool_summary, policy_records, _build_shortlist_for_af
            )
            self._last_selected_af = selected_af
        else:
            selected_af = self._last_selected_af
            shortlist, shortlist_indices = _build_shortlist_for_af(selected_af)
            selected_rank = 0

        selected_pool_index = int(shortlist_indices[selected_rank])
        pick_params = {name: float(candidates[selected_pool_index, col]) for col, name in enumerate(names)}
        direct_cand = self._direct_candidate
        direct_status = "none"
        used_direct = False
        if direct_cand is not None:
            dx = np.asarray([[direct_cand[n] for n in names]], dtype=float)
            dx_u = _to_warped_unit(dx[0], lower_b, upper_b)
            near_b = bool(np.any((dx_u <= 0.05) | (dx_u >= 0.95)))
            if c_gps is not None and m_keys:
                d_pf, d_mm, _ = self._predict_feas_and_margins(c_gps, m_keys, m_mat, dx)
                dpf = float(d_pf[0])
                dmm = float(d_mm[0])
                ppf = float(p_feas_pool[selected_pool_index]) if p_feas_pool is not None else 0.5
                pmm = float(min_margin_pool[selected_pool_index]) if min_margin_pool is not None else 0.0
                if history.f_best is None:
                    ok_gate = (dpf >= ppf - 0.10) or (dmm >= pmm - 0.10)
                else:
                    ok_gate = low_fr or (dpf >= 0.45) or (near_b and dpf >= 0.25)
            else:
                ok_gate = True
                dpf = 1.0
            if ok_gate:
                selected_params = dict(direct_cand)
                used_direct = True
                direct_status = f"accepted(pf={dpf:.2f})"
            else:
                selected_params = pick_params
                direct_status = f"rejected_low_pf(pf={dpf:.2f})"
        else:
            selected_params = pick_params

        self._evaluate(topology, selected_params, history)
        self._record_decision(history, {
            "bo_iteration": iteration + 1,
            "policy": self.policy,
            "selected_af": selected_af,
            "llm_active_step": llm_active_step,
            "candidate_pool_size": int(candidates.shape[0]),
            "shortlist_size": len(shortlist),
            "shortlist": shortlist,
            "selected_rank": selected_rank + 1,
            "selected_parameters": selected_params,
            "hybrid_direct": used_direct,
            "hybrid_direct_status": direct_status,
            "low_fr_sharpened": low_fr,
            "a1": self.last_a1 if llm_active_step else None,
            "a2": self.last_a2 if llm_active_step else None,
            "pool_posterior_summary": pool_summary,
        })

    def _record_decision(
        self,
        history: OptimizationHistory,
        decision: Mapping[str, Any],
    ) -> None:
        record = _jsonable(dict(decision))
        history.decision_log.append(record)
        if self.on_decision is not None:
            self.on_decision(record)
