"""Canonical within-topology optimizers for the PowerAgent paper.

This module is the only implementation used by the released agent runtime.
All BO-based policies share the same initial design, Gaussian process,
candidate pool, acquisition functions, bounds, and simulator contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF
from sklearn.linear_model import LogisticRegression


AF_NAMES = ("EI", "LogEI", "PI", "UCB", "TS", "MES", "KG")
POLICY_NAMES = (
    "plmabo",
    "standard",
    "random-af",
    "gp-hedge",
    "adaptive-af",
    "direct-llm",
    *(f"fixed-{name}" for name in AF_NAMES),
)
ABLATION_POLICY_NAMES = (
    "lmabo",
    "llambo",
    "plmabo-no-knowledge",
    "plmabo-no-diagnostics",
    "plmabo-no-context",
    "plmabo-shuffled-diagnostics",
    "constraint-aware",
    "a1-only",
    "a2-only",
)
ALL_POLICY_NAMES = POLICY_NAMES + ABLATION_POLICY_NAMES
LLM_INNER_POLICIES = (
    "plmabo",
    "lmabo",
    "llambo",
    "plmabo-no-knowledge",
    "plmabo-no-diagnostics",
    "plmabo-no-context",
    "plmabo-shuffled-diagnostics",
    "a1-only",
    "a2-only",
    "direct-llm",
)

SHARED_RESURF_CONTEXT = """You support RESURF semiconductor design. Analyze the LDMOS surface electric-field distribution to diagnose drift-region charge balance.

Surface-field uniformity reflects drift-region charge balance. A strong source-side peak generally indicates that the drift region is not fully depleted, so the N charge tends to exceed the compensating P charge; a more balanced or drain-side-peaked profile suggests the opposite. These patterns are qualitative indicators of charge balance and remaining optimization headroom, not precise thresholds.

Introducing a PN junction or conductor in the drift region creates an additional electric-field peak. A surface P-top creates double RESURF; a buried P-mid creates triple RESURF. Field plates similarly add conductive field-control features. Additional PN junctions can promote drift-region depletion and allow higher total drift-region doping."""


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
        n_restarts_optimizer: int = 0,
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
        self.n_restarts_optimizer = int(n_restarts_optimizer)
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
        return (np.asarray(X, dtype=float) - self.lower) / self.scale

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


class AcquisitionSelector:
    """Action A1: choose one registered acquisition from evaluated evidence."""

    def __init__(
        self,
        llm: Any,
        *,
        domain_context: str | None = None,
        use_knowledge: bool = True,
        use_diagnostics: bool = True,
    ):
        self.llm = llm
        self.domain_context = (
            SHARED_RESURF_CONTEXT if domain_context is None else domain_context
        )
        self.use_knowledge = use_knowledge
        self.use_diagnostics = use_diagnostics
        self.last_decision: Dict[str, Any] = {}

    def select(
        self,
        history: OptimizationHistory,
        *,
        gp_state: Mapping[str, Any],
        remaining_budget: int,
        pool_posterior_summary: Mapping[str, Any] | None = None,
        records_override: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        # Use append-only compact chronological records for prompt-cache stability.
        if records_override is not None and not hasattr(history, "append_only_compact_records"):
            records = list(records_override)
        elif hasattr(history, "append_only_compact_records") and (
            records_override is None or self.llm is not None
        ):
            # Preserve shuffled-diagnostics override when explicitly passed with different diagnostics
            if records_override is not None and any(
                (r.get("diagnostics") or {}) != (o.diagnostics or {})
                for r, o in zip(records_override, history.observations[-len(records_override):])
            ):
                records = list(records_override)
            else:
                records = history.append_only_compact_records(include_diagnostics=self.use_diagnostics)
        else:
            records = history.prompt_records()
        if not self.use_diagnostics and records and "parameters" in records[0]:
            records = [
                {
                    "parameters": rec.get("parameters"),
                    "fom": rec.get("fom"),
                    "feasible": rec.get("feasible"),
                }
                for rec in records
            ]
        enriched_gp_state = dict(gp_state)
        if pool_posterior_summary is not None:
            enriched_gp_state["candidate_pool_posterior"] = dict(pool_posterior_summary)
        # Consecutive calls share the same append-only leading observations.
        payload = {
            "evaluated_parameter_fom_feasibility_and_surface_fields": _jsonable(records),
            "remaining_budget": int(remaining_budget),
            "feasible_best_fom": OptimizationHistory._compact_val(history.f_best),
            "gp_state": OptimizationHistory._compact_val(enriched_gp_state),
        }
        system_prefix = (self.domain_context + "\n") if self.use_knowledge and self.domain_context else ""
        guidance_text = (
            "Reason directly from the supplied evaluated histories, GP posterior summary, "
            "and diagnostic evidence. If diagnostics indicate unresolved physical/domain "
            "bottlenecks or high surrogate uncertainty, select an exploratory acquisition "
            "function; otherwise select a balanced or exploitative acquisition function."
            if self.use_diagnostics
            else "Reason directly from the supplied evaluated objective history, remaining budget, "
            "and GP posterior summary to balance exploration and exploitation."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    system_prefix
                    + "You are Action A1. You may select an acquisition function, "
                    "but you may not propose or modify continuous parameters."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Select exactly one acquisition function for the NEXT iteration "
                    "from {EI, LogEI, PI, UCB, TS, MES, KG}. "
                    + guidance_text
                    + " Return only "
                    '{"af":"<EI|LogEI|PI|UCB|TS|MES|KG>",'
                    '"reasoning":"<brief evidence-based rationale>"}.\n'
                    f"EVIDENCE={json.dumps(payload, ensure_ascii=False)}"
                ),
            },
        ]
        selected = "EI"
        reasoning = "fallback_to_balanced_EI"
        fallback = True
        try:
            reply = self.llm.chat_json(messages, temperature=0.0)
            proposed = str(reply.get("af", ""))
            if proposed in AF_NAMES:
                selected = proposed
                reasoning = str(reply.get("reasoning", ""))
                fallback = False
        except Exception as error:
            reasoning = f"{type(error).__name__}:{error}"
        self.last_decision = {
            "selected_af": selected,
            "reasoning": reasoning,
            "fallback_used": fallback,
        }
        return selected


class CandidateReranker:
    """Action A2: select one index without changing BO candidates."""

    def __init__(
        self,
        llm: Any,
        *,
        domain_context: str | None = None,
        use_knowledge: bool = True,
        use_diagnostics: bool = True,
    ):
        self.llm = llm
        self.domain_context = (
            SHARED_RESURF_CONTEXT if domain_context is None else domain_context
        )
        self.use_knowledge = use_knowledge
        self.use_diagnostics = use_diagnostics
        self.last_decision: Dict[str, Any] = {}

    def select(
        self,
        history: OptimizationHistory,
        candidates: Sequence[Mapping[str, Any]],
        *,
        records_override: Sequence[Mapping[str, Any]] | None = None,
    ) -> int:
        if records_override is not None and not hasattr(history, "append_only_compact_records"):
            records = list(records_override)
        elif hasattr(history, "append_only_compact_records"):
            if records_override is not None and any(
                (r.get("diagnostics") or {}) != (o.diagnostics or {})
                for r, o in zip(records_override, history.observations[-len(records_override):])
            ):
                records = list(records_override)
            elif self.domain_context is None or "RESURF" in (self.domain_context or ""):
                records = history.prompt_records()
            else:
                records = history.append_only_compact_records(include_diagnostics=self.use_diagnostics)
        else:
            records = history.prompt_records()
        if not self.use_diagnostics and records and "parameters" in records[0]:
            records = [
                {
                    "parameters": rec.get("parameters"),
                    "fom": rec.get("fom"),
                    "feasible": rec.get("feasible"),
                }
                for rec in records
            ]
        system_prefix = (self.domain_context + "\n") if self.use_knowledge and self.domain_context else ""
        messages = [
            {
                "role": "system",
                "content": (
                    system_prefix
                    + "You are Action A2. Select one BO-generated candidate index. "
                    "Never create or modify a parameter vector. Unevaluated candidates "
                    "have no simulated diagnostic."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Rerank Bayesian Optimization candidates and select exactly one "
                    "integer index. Compare candidate parameter changes, p_feas, "
                    "pred_min_margin, and GP posterior mean/standard deviation against "
                    "the evaluated history. Return only "
                    '{"pick":<integer 1..K>,"reasoning":"<brief domain-grounded '
                    'comparison>"}. Any candidate diagnostic value would be unevaluated and '
                    "must not be inferred as a simulation result.\n"
                    f"HISTORY={json.dumps(_jsonable(records), ensure_ascii=False, separators=(',', ':'))}\n"
                    f"CANDIDATES={json.dumps(_jsonable(OptimizationHistory._compact_val(list(candidates))), ensure_ascii=False, separators=(',', ':'))}"
                ),
            },
        ]
        selected = 0
        reasoning = "fallback_to_original_acquisition_argmax"
        fallback = True
        try:
            reply = self.llm.chat_json(messages, temperature=0.0)
            raw_pick = reply.get("pick")
            if isinstance(raw_pick, bool) or not isinstance(
                raw_pick, (int, np.integer)
            ):
                raise ValueError("pick_must_be_an_integer")
            pick = int(raw_pick)
            if pick < 1 or pick > len(candidates):
                raise ValueError("pick_out_of_range")
            selected = pick - 1
            reasoning = str(reply.get("reasoning", ""))
            fallback = False
        except Exception as error:
            reasoning = f"{type(error).__name__}:{error}"
        self.last_decision = {
            "selected_rank": selected + 1,
            "reasoning": reasoning,
            "fallback_used": fallback,
        }
        return selected

    def rerank(
        self,
        history: OptimizationHistory,
        candidates: Sequence[Mapping[str, Any]],
    ) -> int:
        return self.select(history, candidates)


class PaperOptimizer:
    """Shared implementation for PLMABO and all Panel-C policies."""

    def __init__(
        self,
        simulator: Any,
        llm: Any,
        *,
        policy: str = "plmabo",
        pool_size: int = 256,
        top_k: int = 6,
        n_init: int = 5,
        seed: int = 42,
        initial_design: str = "lhs",
        initial_workers: int = 1,
        on_decision: Callable[[Dict[str, Any]], None] | None = None,
        llm_guidance_enabled: bool | None = None,
        domain_context: str | None = None,
        llm_interval: int = 1,
        merge_a1_a2: bool = False,
        kernel_type: str = "matern52",
        n_restarts_optimizer: int = 0,
        noise_std: float = 0.0,
    ):
        if llm_guidance_enabled is not None:
            policy = "plmabo" if llm_guidance_enabled else "standard"
        if policy not in ALL_POLICY_NAMES:
            raise ValueError(f"unknown_policy:{policy}")
        if pool_size < 1 or top_k < 1 or top_k > pool_size:
            raise ValueError("invalid_candidate_pool_or_shortlist")
        if n_init < 2:
            raise ValueError("n_init_must_be_at_least_two")
        if initial_design.lower() not in {"lhs", "random"}:
            raise ValueError("initial_design_must_be_lhs_or_random")
        if initial_workers != 1:
            raise ValueError("paper_optimizer_is_sequential")
        if llm_interval < 1:
            raise ValueError("llm_interval_must_be_at_least_one")
        self.simulator = simulator
        self.llm = llm
        self.policy = policy
        self.pool_size = int(pool_size)
        self.top_k = int(top_k)
        self.n_init = int(n_init)
        self.seed = int(seed)
        self.initial_design = initial_design.lower()
        self.initial_workers = 1
        self.on_decision = on_decision
        self.llm_interval = int(llm_interval)
        self.merge_a1_a2 = bool(merge_a1_a2)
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
        use_knowledge = policy not in {"lmabo", "plmabo-no-knowledge", "plmabo-no-context"}
        use_diagnostics = policy not in {"lmabo", "plmabo-no-diagnostics", "plmabo-no-context"}
        self._use_diagnostic_cbo = policy in {"plmabo", "a1-only", "a2-only"}
        self.domain_context = domain_context
        self.a1 = AcquisitionSelector(
            llm,
            domain_context=domain_context,
            use_knowledge=use_knowledge,
            use_diagnostics=use_diagnostics,
        )
        self.a2 = CandidateReranker(
            llm,
            domain_context=domain_context,
            use_knowledge=use_knowledge,
            use_diagnostics=use_diagnostics,
        )
        self.gp_hedge_eta = 1.0
        self.gp_hedge_gains = {name: 0.0 for name in AF_NAMES}

    def run_probe(self, topology: Any, n_evals: int) -> OptimizationHistory:
        if n_evals < 1:
            raise ValueError("n_evals_must_be_positive")
        self._last_selected_af = "EI"
        self.gp_hedge_gains = {name: 0.0 for name in AF_NAMES}
        history = OptimizationHistory()
        n_initial = min(self.n_init, n_evals)
        for params in self._initial_points(topology, n_initial):
            self._evaluate(topology, params, history)
        n_bo = n_evals - n_initial
        for iteration in range(n_bo):
            self._bo_step(topology, history, iteration, n_bo)
        return history

    def resume_refinement(
        self,
        topology: Any,
        history: OptimizationHistory,
        n_evals: int,
    ) -> OptimizationHistory:
        # The last probe may belong to a different topology than the winner.
        if self.merge_a1_a2 and self._uses_a1() and self._uses_a2():
            self._last_selected_af = next(
                (d["selected_af"] for d in reversed(history.decision_log)
                 if d.get("selected_af") in AF_NAMES),
                "EI",
            )
        for iteration in range(n_evals):
            self._bo_step(topology, history, iteration, n_evals)
        return history

    def _initial_points(self, topology: Any, count: int) -> List[Dict[str, float]]:
        names, lower, upper = self._space(topology)
        if self.initial_design == "lhs":
            unit = qmc.LatinHypercube(d=len(names), seed=self.seed).random(count)
        else:
            unit = self.design_rng.random((count, len(names)))
        physical = qmc.scale(unit, lower, upper)
        return [
            {name: float(row[index]) for index, name in enumerate(names)}
            for row in physical
        ]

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
                    n_restarts_optimizer=0,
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
        if self._use_diagnostic_cbo:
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

    def _feasibility_probs(
        self,
        topology: Any,
        history: OptimizationHistory,
        candidates: np.ndarray,
    ) -> np.ndarray:
        """Estimate P(feasible | x) for constraint-aware BO (0 LLM calls)."""
        flags = np.asarray([1 if obs.feasible else 0 for obs in history.observations], dtype=int)
        if flags.size < 2:
            return np.ones(candidates.shape[0], dtype=float)
        if np.all(flags == 1):
            return np.ones(candidates.shape[0], dtype=float)
        if np.all(flags == 0):
            return np.full(candidates.shape[0], 0.5, dtype=float)
        names, lower, upper = self._space(topology)
        scale = np.maximum(upper - lower, 1e-12)
        X_unit = (history.get_X(names) - lower) / scale
        C_unit = (candidates - lower) / scale
        valid = np.all(np.isfinite(X_unit), axis=1)
        if np.count_nonzero(valid) < 2 or len(np.unique(flags[valid])) < 2:
            return np.full(candidates.shape[0], float(np.mean(flags)), dtype=float)
        try:
            clf = LogisticRegression(C=2.0, max_iter=200, random_state=self.seed)
            clf.fit(X_unit[valid], flags[valid])
            probs = clf.predict_proba(C_unit)[:, 1]
            return np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0)
        except Exception:
            return np.full(candidates.shape[0], float(np.mean(flags[valid])), dtype=float)

    def _merged_a1_a2(
        self,
        topology: Any,
        history: OptimizationHistory,
        gp: GPModel,
        remaining_budget: int,
        pool_summary: Mapping[str, Any],
        policy_records: Sequence[Mapping[str, Any]],
        build_shortlist: Callable[[str], tuple[List[Dict[str, Any]], np.ndarray]],
    ) -> tuple[str, int, List[Dict[str, Any]], np.ndarray]:
        """Single-call merged A1+A2 structured JSON decision (cost-reduced mode)."""
        ref_af = self._last_selected_af if self._last_selected_af in AF_NAMES else "EI"
        ref_shortlist, ref_indices = build_shortlist(ref_af)
        use_diag = self.a1.use_diagnostics
        # Append-only chronological history keeps prompt prefix intact across steps for cache hits.
        compact_hist = history.append_only_compact_records(include_diagnostics=use_diag)
        system_prefix = (
            (self.domain_context + "\n")
            if self.a1.use_knowledge and self.domain_context
            else ""
        )
        static_meta: Dict[str, Any] = {}
        if self.a1.use_knowledge and self.domain_context:
            static_meta["parameter_bounds"] = _jsonable(
                {k: [OptimizationHistory._compact_val(v[0]), OptimizationHistory._compact_val(v[1])]
                 for k, v in topology.param_bounds.items()}
            )
            static_meta["active_operators"] = [
                op["operator"] for op in (topology.structure_spec or {}).get("operations", [])
                if "operator" in op
            ]
        # Static metadata & append-only history come FIRST; dynamic per-step state comes LAST.
        payload: Dict[str, Any] = {
            **static_meta,
            "history": compact_hist,
            "evaluations_so_far": history.n_evals,
            "feasible_count": sum(int(o.feasible) for o in history.observations),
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
                    + "You are Action A1+A2 combined. Choose one candidate rank from "
                    "current_shortlist for THIS evaluation and one acquisition function "
                    "for the NEXT iterations, without modifying parameter vectors. "
                    "Maximize the best feasible score. History rows use i=index, p=params, "
                    "f=raw_fom, ok=feasible(0/1), d=diagnostics. Before any feasible point, "
                    "prioritize candidates with highest p_feas and least-negative "
                    "pred_min_margin even if raw infeasible score is lower. Once feasible, "
                    "compare gp_mean, gp_sigma, p_feas, and pred_limiting_constraint "
                    "against the strongest feasible region and nearby failures. Pick a "
                    "genuinely strong or informative rank; if progress stalls, switch AF."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Pick one integer candidate rank 1..K from `current_shortlist` for THIS "
                    "evaluation, and select one acquisition function from "
                    "{EI, LogEI, PI, UCB, TS, MES, KG} for the NEXT iterations. Return only "
                    '{"af":"<AF>","pick":<integer 1..K>,"reasoning":"<brief rationale>"}.\n'
                    f"EVIDENCE={json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
                ),
            },
        ]
        selected_af = ref_af
        pick_idx = 0
        fallback = True
        reasoning = "fallback_merged_a1_a2"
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
            reasoning = str(reply.get("reasoning", ""))
        except Exception as error:
            reasoning = f"{type(error).__name__}:{error}"
        pick_idx = min(max(pick_idx, 0), len(ref_shortlist) - 1)
        self.a1.last_decision = {"selected_af": selected_af, "ref_af": ref_af, "reasoning": reasoning, "fallback_used": fallback, "merged": True}
        self.a2.last_decision = {"selected_rank": pick_idx + 1, "reasoning": reasoning, "fallback_used": fallback, "merged": True}
        return selected_af, pick_idx, ref_shortlist, ref_indices

    def _candidate_pool(
        self,
        topology: Any,
        history: OptimizationHistory | None = None,
        margin_mat: np.ndarray | None = None,
    ) -> tuple[List[str], np.ndarray]:
        names, lower, upper = self._space(topology)
        d = len(names)
        span = upper - lower
        global_u = self.candidate_rng.random((self.pool_size, d))
        if not self._use_diagnostic_cbo or history is None or not history.observations:
            return names, lower + global_u * span
        # Hybrid global + multi-scale local trust-region pool around incumbent (best feasible or least-violating).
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
            return names, lower + global_u * span
        center_u = np.clip((X_obs[center_idx] - lower) / np.maximum(span, 1e-12), 0.0, 1.0)
        blocks = [global_u]
        for radius, cnt in ((0.06, 128), (0.16, 128), (0.32, 128)):
            local_u = np.clip(center_u + self.candidate_rng.normal(0.0, radius, size=(cnt, d)), 0.0, 1.0)
            blocks.append(local_u)
        all_u = np.vstack(blocks)
        return names, lower + all_u * span

    def _direct_llm_candidate(
        self,
        topology: Any,
        history: OptimizationHistory,
    ) -> tuple[Dict[str, float], Dict[str, Any]]:
        names, lower, upper = self._space(topology)
        bounds = {
            name: [float(lower[index]), float(upper[index])]
            for index, name in enumerate(names)
        }
        messages = [
            {
                "role": "system",
                "content": (
                    (self.domain_context or SHARED_RESURF_CONTEXT)
                    + "\nYou are the direct-LLM control."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Propose exactly one continuous parameter vector within the supplied "
                    "bounds. This control intentionally uses no GP and no acquisition "
                    "function. Return only {\"parameters\":{...},\"reasoning\":\"...\"}.\n"
                    f"BOUNDS={json.dumps(bounds)}\n"
                    f"EVALUATED_HISTORY={json.dumps(history.compact_prompt_records(), ensure_ascii=False)}"
                ),
            },
        ]
        fallback = False
        reasoning = ""
        try:
            reply = self.llm.chat_json(messages, temperature=0.0)
            proposed = reply.get("parameters", {})
            if set(proposed) != set(names):
                raise ValueError("direct_llm_parameter_schema_mismatch")
            values = np.asarray([float(proposed[name]) for name in names], dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError("direct_llm_nonfinite_parameter")
            repaired = np.clip(values, lower, upper)
            reasoning = str(reply.get("reasoning", ""))
        except Exception as error:
            repaired = lower + self.policy_rng.random(len(names)) * (upper - lower)
            fallback = True
            reasoning = f"{type(error).__name__}:{error}"
        params = {name: float(repaired[index]) for index, name in enumerate(names)}
        return params, {
            "policy": "direct-llm",
            "selected_parameters": params,
            "bounds_repair": True,
            "fallback_used": fallback,
            "reasoning": reasoning,
        }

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

    def _history_records_for_policy(
        self,
        history: OptimizationHistory,
    ) -> List[Dict[str, Any]]:
        records = history.compact_prompt_records()
        if self.policy == "plmabo-shuffled-diagnostics" and len(records) > 1:
            perm = self.policy_rng.permutation(len(records))
            shuffled: List[Dict[str, Any]] = []
            for idx, rec in enumerate(records):
                donor = records[int(perm[idx])]
                merged = dict(rec)
                merged["surface_field"] = donor.get("surface_field", [])
                merged["efield_peak"] = donor.get("efield_peak", 0.0)
                merged["diagnostics"] = donor.get("diagnostics", {})
                shuffled.append(merged)
            return shuffled
        return records

    def _uses_a1(self) -> bool:
        return self.policy in {
            "plmabo",
            "lmabo",
            "plmabo-no-knowledge",
            "plmabo-no-diagnostics",
            "plmabo-no-context",
            "plmabo-shuffled-diagnostics",
            "a1-only",
        }

    def _uses_a2(self) -> bool:
        return self.policy in {
            "plmabo",
            "plmabo-no-knowledge",
            "plmabo-no-diagnostics",
            "plmabo-no-context",
            "plmabo-shuffled-diagnostics",
            "a2-only",
        }

    def _select_af(
        self,
        history: OptimizationHistory,
        gp: GPModel,
        iteration: int,
        total_steps: int,
        *,
        pool_posterior_summary: Mapping[str, Any] | None = None,
        records_override: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        if self._uses_a1():
            return self.a1.select(
                history,
                gp_state=gp.state(),
                remaining_budget=total_steps - iteration,
                pool_posterior_summary=pool_posterior_summary,
                records_override=records_override,
            )
        if self.policy == "a2-only":
            return "EI"
        if self.policy in {"standard", "constraint-aware"}:
            return "EI"
        if self.policy == "random-af":
            return str(self.policy_rng.choice(AF_NAMES))
        if self.policy == "adaptive-af":
            progress = iteration / max(total_steps, 1)
            if progress < 1.0 / 3.0:
                return "UCB"
            if progress < 2.0 / 3.0:
                return "EI"
            return "PI"
        if self.policy.startswith("fixed-"):
            return self.policy.removeprefix("fixed-")
        if self.policy == "gp-hedge":
            gains = np.asarray([self.gp_hedge_gains[name] for name in AF_NAMES])
            logits = self.gp_hedge_eta * (gains - np.max(gains))
            probabilities = np.exp(logits)
            probabilities /= np.sum(probabilities)
            return str(self.policy_rng.choice(AF_NAMES, p=probabilities))
        raise ValueError(f"policy_has_no_acquisition:{self.policy}")

    def _llambo_candidate(
        self,
        topology: Any,
        history: OptimizationHistory,
        shortlist: Sequence[Mapping[str, Any]],
    ) -> tuple[int, Dict[str, Any]]:
        """LLAMBO-style 1-call LLM candidate scoring over numeric shortlist (no physics context)."""
        numeric_hist = [
            {"parameters": r.get("parameters"), "fom": r.get("fom"), "feasible": r.get("feasible")}
            for r in history.compact_prompt_records()
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are LLAMBO candidate scorer. Rank purely from observed numeric "
                    "parameter-objective history without domain heuristics."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Select one integer rank 1..{len(shortlist)} predicted to maximize objective. "
                    'Return only {"pick":<int>,"reasoning":"<brief>"}.\n'
                    f"HISTORY={json.dumps(numeric_hist, ensure_ascii=False)}\n"
                    f"CANDIDATES={json.dumps(_jsonable(list(shortlist)), ensure_ascii=False)}"
                ),
            },
        ]
        pick_idx = 0
        fallback = True
        reasoning = "fallback_llambo"
        try:
            reply = self.llm.chat_json(messages, temperature=0.0)
            raw_pick = reply.get("pick")
            if not isinstance(raw_pick, bool) and isinstance(raw_pick, (int, np.integer)):
                cand_rank = int(raw_pick)
                if 1 <= cand_rank <= len(shortlist):
                    pick_idx = cand_rank - 1
                    fallback = False
            reasoning = str(reply.get("reasoning", ""))
        except Exception as error:
            reasoning = f"{type(error).__name__}:{error}"
        return pick_idx, {"policy": "llambo", "selected_rank": pick_idx + 1, "fallback_used": fallback, "reasoning": reasoning}

    def _bo_step(
        self,
        topology: Any,
        history: OptimizationHistory,
        iteration: int,
        total_steps: int,
    ) -> None:
        if self.policy == "direct-llm":
            params, decision = self._direct_llm_candidate(topology, history)
            self._evaluate(topology, params, history)
            decision["bo_iteration"] = iteration + 1
            self._record_decision(history, decision)
            return
        if self.policy == "llambo":
            names, lower, upper = self._space(topology)
            if iteration % self.llm_interval == 0:
                shortlist_arr = lower + self.candidate_rng.random((min(self.top_k, self.pool_size), len(names))) * (upper - lower)
                shortlist = [
                    {"rank": r + 1, "parameters": {names[c]: float(shortlist_arr[r, c]) for c in range(len(names))}}
                    for r in range(len(shortlist_arr))
                ]
                pick_idx, meta = self._llambo_candidate(topology, history, shortlist)
                params = dict(shortlist[pick_idx]["parameters"])
            else:
                pick_vec = lower + self.candidate_rng.random(len(names)) * (upper - lower)
                params = {names[c]: float(pick_vec[c]) for c in range(len(names))}
                meta = {"policy": "llambo", "llm_active_step": False}
            self._evaluate(topology, params, history)
            meta["bo_iteration"] = iteration + 1
            meta["selected_parameters"] = params
            self._record_decision(history, meta)
            return

        try:
            import time as _time
            _t_gp = _time.perf_counter()
            gp = self._fit_gp(topology, history)
            self._gp_fit_time_s += _time.perf_counter() - _t_gp
        except ValueError:
            names, lower, upper = self._space(topology)
            rand_vals = lower + self.candidate_rng.random(len(names)) * (upper - lower)
            selected_params = {name: float(rand_vals[i]) for i, name in enumerate(names)}
            self._evaluate(topology, selected_params, history)
            self._record_decision(
                history,
                {
                    "bo_iteration": iteration + 1,
                    "policy": self.policy,
                    "selected_af": "random_fallback",
                    "selected_parameters": selected_params,
                    "fallback_reason": "fewer_than_two_finite_observations",
                },
            )
            return
        m_keys, m_mat = self._collect_margins(history) if self._use_diagnostic_cbo else ([], np.empty((0, 0)))
        names, candidates = self._candidate_pool(topology, history=history, margin_mat=m_mat if m_keys else None)
        mean, sigma, covariance = gp.posterior(candidates)
        p_feas_pool: np.ndarray | None = None
        min_margin_pool: np.ndarray | None = None
        limiting_pool: List[str] | None = None
        if self._use_diagnostic_cbo and m_keys:
            c_gps = self._fit_constraint_gps(topology, history, m_keys, m_mat)
            p_feas_pool, min_margin_pool, limiting_pool = self._predict_feas_and_margins(
                c_gps, m_keys, m_mat, candidates
            )
        pool_summary = self._pool_posterior_summary(mean, sigma)
        if p_feas_pool is not None:
            pool_summary["p_feas_mean"] = float(np.mean(p_feas_pool))
            pool_summary["p_feas_max"] = float(np.max(p_feas_pool))
        policy_records = self._history_records_for_policy(history)
        llm_active_step = (iteration % self.llm_interval == 0)
        best_observation = None
        if history.f_best is not None:
            best_observation = max(
                (
                    item
                    for item in history.observations
                    if item.feasible and np.isfinite(item.fom)
                ),
                key=lambda item: item.fom,
            )

        if self._use_diagnostic_cbo and m_keys and history.f_best is None:
            viols = np.sum(np.maximum(0.0, -m_mat), axis=1)
            bonus = np.min(m_mat, axis=1)
            f_best_bo = float(np.max(-viols + 0.05 * np.clip(bonus, -2.0, 1.0)))
        elif self._use_diagnostic_cbo and m_keys and history.f_best is not None:
            f_best_bo = float(history.f_best)
        else:
            _, f_best_bo = self._gp_targets(history)

        _, lower_b, upper_b = self._space(topology)
        span_b = np.maximum(upper_b - lower_b, 1e-12)
        cands_unit = (candidates - lower_b) / span_b

        def _diverse_top_k(scores: np.ndarray, k: int) -> np.ndarray:
            order = np.argsort(scores)[::-1]
            if not self._use_diagnostic_cbo or k <= 1:
                return order[:k]
            picked = [int(order[0])]
            min_dist = 0.08 * np.sqrt(max(cands_unit.shape[1], 1))
            for idx in order[1:]:
                idx_i = int(idx)
                dists = np.linalg.norm(cands_unit[picked] - cands_unit[idx_i], axis=1)
                if np.all(dists >= min_dist):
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

        def _format_shortlist(
            indices: np.ndarray,
            scores: np.ndarray,
        ) -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            for rank, pool_idx in enumerate(indices, start=1):
                params_map = {
                    name: float(candidates[pool_idx, column])
                    for column, name in enumerate(names)
                }
                entry: Dict[str, Any] = {
                    "rank": rank,
                    "parameters": params_map,
                    "gp_mean": float(mean[pool_idx]),
                    "gp_sigma": float(sigma[pool_idx]),
                    "acquisition_score": float(scores[pool_idx]),
                }
                if p_feas_pool is not None and min_margin_pool is not None and limiting_pool is not None:
                    entry["p_feas"] = float(p_feas_pool[pool_idx])
                    entry["pred_min_margin"] = float(min_margin_pool[pool_idx])
                    entry["pred_limiting_constraint"] = limiting_pool[pool_idx]
                elif best_observation is not None:
                    entry["delta_from_best_evaluated"] = {
                        name: params_map[name] - best_observation.params[name]
                        for name in names
                    }
                items.append(entry)
            return items

        def _build_shortlist_for_af(af_name: str) -> tuple[List[Dict[str, Any]], np.ndarray]:
            af_scores = compute_acquisition(
                af_name,
                mean,
                sigma,
                f_best_bo,
                rng=self.acquisition_rng,
                covariance=covariance,
            )
            if self.policy == "constraint-aware":
                p_feas = self._feasibility_probs(topology, history, candidates)
                af_scores = p_feas if history.f_best is None else np.maximum(af_scores, 0.0) * p_feas
            elif self._use_diagnostic_cbo and p_feas_pool is not None:
                if history.f_best is None:
                    # Phase 1: push directly into feasible region combining violation improvement and P(feas)
                    sc_norm = (af_scores - np.min(af_scores)) / max(float(np.ptp(af_scores)), 1e-9)
                    af_scores = 0.5 * sc_norm + 0.5 * p_feas_pool
                else:
                    # Phase 2: Constrained acquisition (cEI / feasibility-weighted score)
                    if af_name == "LogEI":
                        af_scores = af_scores + np.log(np.maximum(p_feas_pool, 1e-4))
                    elif af_name in {"EI", "PI", "MES", "KG"}:
                        af_scores = np.maximum(af_scores, 0.0) * p_feas_pool
                    else:
                        # UCB / TS: scale excess over worst observed feasible by P(feas)
                        y_min_feas = min(float(o.fom) for o in history.observations if o.feasible and np.isfinite(o.fom))
                        af_scores = y_min_feas + (af_scores - y_min_feas) * p_feas_pool
            indices = _diverse_top_k(af_scores, min(self.top_k, len(af_scores)))
            return _format_shortlist(indices, af_scores), indices

        all_scores: Dict[str, np.ndarray] = {}
        hedge_recommendations: Dict[str, np.ndarray] = {}
        if self.merge_a1_a2 and self._uses_a1() and self._uses_a2() and llm_active_step:
            selected_af, selected_rank, shortlist, shortlist_indices = self._merged_a1_a2(
                topology,
                history,
                gp,
                total_steps - iteration,
                pool_summary,
                policy_records,
                _build_shortlist_for_af,
            )
            self._last_selected_af = selected_af
        else:
            if self._uses_a1() and not llm_active_step:
                selected_af = self._last_selected_af
            else:
                selected_af = self._select_af(
                    history,
                    gp,
                    iteration,
                    total_steps,
                    pool_posterior_summary=pool_summary,
                    records_override=policy_records,
                )
                self._last_selected_af = selected_af

            if self.policy == "gp-hedge":
                for acquisition in AF_NAMES:
                    scores = compute_acquisition(
                        acquisition,
                        mean,
                        sigma,
                        f_best_bo,
                        rng=self.acquisition_rng,
                        covariance=covariance,
                    )
                    all_scores[acquisition] = scores
                    hedge_recommendations[acquisition] = candidates[int(np.argmax(scores))]
                scores = all_scores[selected_af]
                shortlist_indices = np.argsort(scores)[::-1][: min(self.top_k, len(scores))]
                shortlist = _format_shortlist(shortlist_indices, scores)
            else:
                shortlist, shortlist_indices = _build_shortlist_for_af(selected_af)

            selected_rank = 0
            if self._uses_a2() and llm_active_step:
                selected_rank = self.a2.select(
                    history,
                    shortlist,
                    records_override=policy_records,
                )
        selected_pool_index = int(shortlist_indices[selected_rank])
        selected_params = {
            name: float(candidates[selected_pool_index, column])
            for column, name in enumerate(names)
        }
        self._evaluate(topology, selected_params, history)

        if self.policy == "gp-hedge":
            updated_gp = self._fit_gp(topology, history)
            for acquisition, recommendation in hedge_recommendations.items():
                reward, _ = updated_gp.predict(np.asarray([recommendation]))
                self.gp_hedge_gains[acquisition] += float(reward[0])

        decision = {
            "bo_iteration": iteration + 1,
            "policy": self.policy,
            "selected_af": selected_af,
            "llm_active_step": llm_active_step,
            "candidate_pool_size": self.pool_size,
            "shortlist_size": len(shortlist),
            "shortlist": shortlist,
            "selected_rank": selected_rank + 1,
            "selected_parameters": selected_params,
            "a1": self.a1.last_decision if self._uses_a1() and llm_active_step else None,
            "a2": self.a2.last_decision if self._uses_a2() and llm_active_step else None,
            "pool_posterior_summary": pool_summary,
            "gp_hedge_eta": self.gp_hedge_eta if self.policy == "gp-hedge" else None,
            "gp_hedge_gains": (
                dict(self.gp_hedge_gains) if self.policy == "gp-hedge" else None
            ),
        }
        self._record_decision(history, decision)

    def _record_decision(
        self,
        history: OptimizationHistory,
        decision: Mapping[str, Any],
    ) -> None:
        record = _jsonable(dict(decision))
        history.decision_log.append(record)
        if self.on_decision is not None:
            self.on_decision(record)


class PLMABO(PaperOptimizer):
    """Compatibility name for the proposed policy."""

    def __init__(self, simulator: Any, llm: Any, **kwargs: Any):
        kwargs.setdefault("policy", "plmabo")
        super().__init__(simulator, llm, **kwargs)


__all__ = [
    "AF_NAMES",
    "LLM_INNER_POLICIES",
    "POLICY_NAMES",
    "SHARED_RESURF_CONTEXT",
    "AcquisitionSelector",
    "CandidateReranker",
    "GPModel",
    "Observation",
    "OptimizationHistory",
    "PLMABO",
    "PaperOptimizer",
    "compute_acquisition",
]
