"""D1, D2, D3 decision chain for the outer agent."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
import logging
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..llm.client import LLMClient, MockLLMClient
from ..llm.prompts import (
    D1_PROMPT_TEMPLATE,
    D2_PROMPT_TEMPLATE,
    GENERIC_D1_PROMPT_TEMPLATE,
    GENERIC_D2_PROMPT_TEMPLATE,
    RESURF_KNOWLEDGE,
)
from .materialize import TOPOLOGY_OPERATORS, normalize_topology_sketch
from .topology_archive import TopologyArchive

logger = logging.getLogger(__name__)
_MISSING = object()


class DecisionChain:
    """Implements the D1/D2/D3 decision chain from the paper."""

    def __init__(
        self,
        llm: LLMClient | MockLLMClient | None,
        n_brief: int,
        n_full_min: int,
        *,
        domain_spec: Any = None,
        domain_context: Optional[str] = None,
        prompt_mode: str = "full",
        d1_mode: str = "full",
        d2_mode: str = "llm",
        enable_d3: bool = True,
        seed: int = 42,
        margin_fn: Any = None,
    ):
        if d1_mode not in {"full", "fom_only", "greedy", "gp_rollout"}:
            raise ValueError(f"unsupported_d1_mode:{d1_mode}")
        if d2_mode not in {"llm", "disabled", "random_op"}:
            raise ValueError(f"unsupported_d2_mode:{d2_mode}")
        self.llm = llm
        self.n_brief = n_brief
        self.n_full_min = n_full_min
        self.domain_spec = domain_spec
        self.domain_context = domain_context
        self.prompt_mode = (prompt_mode or "full").strip().lower()
        self.d1_mode = d1_mode
        self.d2_mode = d2_mode
        self.enable_d3 = bool(enable_d3)
        self.seed = int(seed)
        self.margin_fn = margin_fn
        self._allowed_operators = (
            set(domain_spec.operators)
            if domain_spec is not None and getattr(domain_spec, "operators", None)
            else set(TOPOLOGY_OPERATORS)
        )
        self.last_trace: Dict[str, Any] = {}
        self.last_d1_trace: Dict[str, Any] = {}
        self.last_d2_trace: Dict[str, Any] = {}

    def _strip_diagnostics_from_archive_json(self, archive: TopologyArchive) -> str:
        payload = archive.decision_prompt_payload()
        for rec in payload.get("records", []):
            rec["surface_field_evolution"] = []
            for obs in rec.get("observations", []):
                obs["surface_field"] = []
                obs["efield_peak"] = 0.0
                obs["diagnostics"] = {}
        return self._compact_json(payload)

    def d1_potential_estimation(self, archive: TopologyArchive,
                                n_rem: int,
                                constraints: Any = None) -> Dict[int, float]:
        """Forecast each topology's FOM if it receives all remaining final-BO budget.

        Returns {topology_index: v_hat_j(n_rem)}.
        """
        if self.d1_mode == "greedy":
            estimates = {
                idx: (
                    float(rec.f_best)
                    if rec.f_best is not None and math.isfinite(float(rec.f_best))
                    else float("-inf")
                )
                for idx, rec in enumerate(archive.records)
            }
            for idx, rec in enumerate(archive.records):
                rec.potential_estimate = estimates[idx]
            trace = {
                "decision": "D1_POTENTIAL_ESTIMATION",
                "mode": "greedy",
                "n_rem": n_rem,
                "estimates": estimates,
                "fallback_used": False,
                "fallback_indices": {},
                "error": None,
            }
            self.last_d1_trace = trace
            self.last_trace = trace
            return estimates

        if self.d1_mode == "gp_rollout":
            from ..baselines.schedulers import estimate_gp_rollout_potential

            estimates = {}
            for idx, rec in enumerate(archive.records):
                try:
                    val = float(
                        estimate_gp_rollout_potential(
                            rec.topology,
                            rec.history,
                            max(int(n_rem), 0),
                            n_rollouts=2,
                            seed=self.seed + idx * 17,
                        )
                    )
                    if not math.isfinite(val):
                        val = float(rec.f_best) if rec.f_best is not None else float("-inf")
                except Exception:
                    val = float(rec.f_best) if rec.f_best is not None else float("-inf")
                estimates[idx] = val
                rec.potential_estimate = val
            trace = {
                "decision": "D1_POTENTIAL_ESTIMATION",
                "mode": "gp_rollout",
                "n_rem": n_rem,
                "estimates": estimates,
                "fallback_used": False,
                "fallback_indices": {},
                "error": None,
            }
            self.last_d1_trace = trace
            self.last_trace = trace
            return estimates

        parsed_output: Dict[str, Any] = {}
        call_error: Optional[str] = None
        try:
            if self.domain_spec is None:
                archive_json = (
                    self._strip_diagnostics_from_archive_json(archive)
                    if self.d1_mode == "fom_only"
                    else archive.decision_prompt_json()
                )
                knowledge = "" if self.d1_mode == "fom_only" else RESURF_KNOWLEDGE
                prompt = D1_PROMPT_TEMPLATE.format(
                    resurf_knowledge=knowledge,
                    n_rem=n_rem,
                    archive_json=archive_json,
                    constraints_json=self._compact_json(
                        self._constraints_payload(constraints)
                    ),
                )
            else:
                archive_json = archive.compact_domain_prompt_json(
                    allowed_operators=list(self.domain_spec.operators),
                    include_diagnostics=(self.d1_mode != "fom_only"),
                    max_obs_per_topology=25,
                    margin_fn=self.margin_fn if self.d1_mode != "fom_only" else None,
                )
                effective_knowledge = (
                    self.domain_context
                    if self.domain_context is not None
                    else self.domain_spec.domain_knowledge
                )
                knowledge = "" if self.d1_mode == "fom_only" else effective_knowledge
                if self.d1_mode == "fom_only":
                    diag_desc = "none (objective trajectory only)"
                elif self.prompt_mode in {"none", "blinded"}:
                    diag_desc = "recorded numeric diagnostic channels only"
                else:
                    diag_desc = self.domain_spec.diagnostic_description
                prompt = GENERIC_D1_PROMPT_TEMPLATE.format(
                    domain_name=self.domain_spec.name,
                    objective_name=self.domain_spec.objective_name,
                    domain_knowledge=knowledge,
                    diagnostic_description=diag_desc,
                    n_rem=n_rem,
                    archive_json=archive_json,
                    constraints_json=self._compact_json(
                        self._constraints_payload(constraints)
                    ),
                )
            messages = [{"role": "user", "content": prompt}]
            result = self.llm.chat_json(messages, temperature=0.0)
            if isinstance(result, Mapping):
                parsed_output = dict(result)
            else:
                call_error = "response_must_be_object"
        except Exception as error:
            call_error = f"{type(error).__name__}:{error}"
            logger.warning("D1: LLM call failed (%s), using fallback", error)

        estimates_raw = parsed_output.get("estimates", {})
        raw_is_mapping = isinstance(estimates_raw, Mapping)
        estimates: Dict[int, float] = {}
        fallback_indices: Dict[str, str] = {}
        for index, record in enumerate(archive.records):
            observed_best = self._observed_best(record.f_best)
            raw_value = (
                estimates_raw.get(str(index), estimates_raw.get(index, _MISSING))
                if raw_is_mapping
                else _MISSING
            )
            invalid_reason = self._invalid_estimate_reason(raw_value, observed_best)
            if call_error is not None:
                invalid_reason = "llm_call_failed"
            elif not raw_is_mapping:
                invalid_reason = "estimates_must_be_object"

            if invalid_reason is None:
                estimate = float(raw_value)
            else:
                estimate = observed_best if observed_best is not None else float("-inf")
                fallback_indices[str(index)] = invalid_reason
            estimates[index] = estimate
            record.potential_estimate = estimate

        trace = {
            "decision": "D1_POTENTIAL_ESTIMATION",
            "n_rem": n_rem,
            "forecast_assumption": (
                "all_remaining_evaluations_to_this_topology_final_bo"
            ),
            "parsed_output": parsed_output,
            "reasoning": (
                parsed_output.get("reasoning", "")
                if isinstance(parsed_output.get("reasoning", ""), str)
                else ""
            ),
            "estimates": estimates,
            "fallback_used": bool(fallback_indices),
            "fallback_indices": fallback_indices,
            "error": call_error,
        }
        self.last_d1_trace = trace
        self.last_trace = trace
        return estimates

    def d2_topology_proposal(self, archive: TopologyArchive,
                             potential_estimates: Dict[int, float],
                             n_rem: int,
                             constraints: Any = None,
                             topology_knowledge: str = "",
                             rejection_feedback: Optional[Sequence[str] | str] = None,
                             ) -> Tuple[int, Optional[Dict[str, Any]]]:
        """D2: Decide whether to explore a new topology.

        Returns (q_i, topology_sketch).
        q_i = 1 means explore, q_i = 0 means stop.
        The sketch composes structural operators and declares every resulting
        BO-parameter migration. Invalid replies conservatively stop exploration.
        """
        if self.d2_mode == "disabled":
            trace = {
                "decision": "D2_TOPOLOGY_PROPOSAL",
                "mode": "disabled",
                "n_rem": n_rem,
                "explore": 0,
                "sketch": None,
                "fallback_used": False,
                "error": None,
            }
            self.last_d2_trace = trace
            self.last_trace = trace
            return (0, None)

        parsed_output: Dict[str, Any] = {}
        call_error: Optional[str] = None
        try:
            if self.domain_spec is None:
                prompt = D2_PROMPT_TEMPLATE.format(
                    resurf_knowledge=RESURF_KNOWLEDGE,
                    archive_json=archive.decision_prompt_json(),
                    potential_json=self._compact_json(
                        {
                            str(index): (
                                float(value) if math.isfinite(float(value)) else None
                            )
                            for index, value in potential_estimates.items()
                        }
                    ),
                    constraints_json=self._compact_json(
                        self._constraints_payload(constraints)
                    ),
                    topology_knowledge=topology_knowledge or "No additional topology knowledge supplied.",
                    rejection_feedback_json=self._compact_json(
                        self._rejection_feedback_payload(rejection_feedback)
                    ),
                    n_rem=n_rem,
                    n_brief=self.n_brief,
                    n_full_min=self.n_full_min,
                )
            else:
                effective_knowledge = (
                    self.domain_context
                    if self.domain_context is not None
                    else self.domain_spec.domain_knowledge
                )
                if self.prompt_mode in {"none", "blinded"}:
                    diag_desc = "recorded numeric diagnostic channels only"
                    topo_knowledge = (
                        "Compose registered operators using only observed numeric "
                        "trajectories and feasibility outcomes."
                    )
                else:
                    diag_desc = self.domain_spec.diagnostic_description
                    topo_knowledge = (
                        topology_knowledge
                        if topology_knowledge and topology_knowledge != effective_knowledge
                        else "Select registered operators not yet active on the chosen parent topology."
                    )
                prompt = GENERIC_D2_PROMPT_TEMPLATE.format(
                    domain_name=self.domain_spec.name,
                    domain_knowledge=effective_knowledge,
                    diagnostic_description=diag_desc,
                    registered_operators=", ".join(self.domain_spec.operators),
                    archive_json=archive.compact_domain_prompt_json(
                        allowed_operators=list(self.domain_spec.operators),
                        include_diagnostics=True,
                        max_obs_per_topology=25,
                        margin_fn=self.margin_fn,
                    ),
                    potential_json=self._compact_json(
                        {
                            str(index): (
                                float(value) if math.isfinite(float(value)) else None
                            )
                            for index, value in potential_estimates.items()
                        }
                    ),
                    constraints_json=self._compact_json(
                        self._constraints_payload(constraints)
                    ),
                    topology_knowledge=topo_knowledge,
                    rejection_feedback_json=self._compact_json(
                        self._rejection_feedback_payload(rejection_feedback)
                    ),
                    n_rem=n_rem,
                    n_brief=self.n_brief,
                    n_full_min=self.n_full_min,
                )
            messages = [{"role": "user", "content": prompt}]
            result = self.llm.chat_json(messages, temperature=0.0)
            if isinstance(result, Mapping):
                parsed_output = dict(result)
            else:
                call_error = "response_must_be_object"
        except Exception as error:
            call_error = f"{type(error).__name__}:{error}"
            logger.warning("D2: LLM call failed (%s), defaulting to stop", error)

        q_i, sketch, validation_error = self._validate_d2_output(
            parsed_output,
            allowed_operators=self._allowed_operators,
        )
        if call_error is not None:
            q_i, sketch = 0, None
            validation_error = "llm_call_failed"
        trace = {
            "decision": "D2_TOPOLOGY_PROPOSAL",
            "n_rem": n_rem,
            "parsed_output": parsed_output,
            "reasoning": (
                parsed_output.get("reasoning", "")
                if isinstance(parsed_output.get("reasoning", ""), str)
                else ""
            ),
            "explore": q_i,
            "sketch": sketch,
            "fallback_used": validation_error is not None,
            "error": call_error or validation_error,
        }
        self.last_d2_trace = trace
        self.last_trace = trace
        return (q_i, sketch)

    def d3_budget_gate(self, n_rem: int) -> int:
        """D3: Deterministic budget check.

        b_i = I[n_rem >= n_brief + n_full_min]
        """
        if not self.enable_d3:
            return 1
        return 1 if n_rem >= self.n_brief + self.n_full_min else 0

    @staticmethod
    def _observed_best(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def _invalid_estimate_reason(
        value: Any, observed_best: Optional[float]
    ) -> Optional[str]:
        if value is _MISSING:
            return "missing_index"
        if isinstance(value, bool):
            return "estimate_must_be_numeric"
        try:
            estimate = float(value)
        except (TypeError, ValueError):
            return "estimate_must_be_numeric"
        if not math.isfinite(estimate):
            return "estimate_must_be_finite"
        if observed_best is not None and estimate < observed_best:
            return "estimate_below_observed_best"
        return None

    @staticmethod
    def _validate_d2_output(
        payload: Mapping[str, Any],
        *,
        allowed_operators: Any = None,
    ) -> Tuple[int, Optional[Dict[str, Any]], Optional[str]]:
        expected_fields = {"explore", "sketch", "reasoning"}
        if set(payload) != expected_fields:
            return 0, None, "output_fields_do_not_match_schema"
        explore = payload.get("explore")
        reasoning = payload.get("reasoning")
        if type(explore) is not int or explore not in {0, 1}:
            return 0, None, "explore_must_be_zero_or_one"
        if not isinstance(reasoning, str) or not reasoning.strip():
            return 0, None, "reasoning_must_be_non_empty"
        sketch = payload.get("sketch")
        if explore == 0:
            if sketch is not None:
                return 0, None, "stopped_decision_requires_null_sketch"
            return 0, None, None
        normalized, error = normalize_topology_sketch(
            sketch,
            allowed_operators=allowed_operators,
        )
        if error is not None:
            return 0, None, error
        return 1, normalized, None

    @staticmethod
    def _constraints_payload(constraints: Any) -> Dict[str, Any]:
        if constraints is None:
            return {}
        if is_dataclass(constraints):
            return asdict(constraints)
        if isinstance(constraints, Mapping):
            return dict(constraints)
        return {
            name: getattr(constraints, name)
            for name in ("bv_min", "voltage_class", "additional")
            if hasattr(constraints, name)
        }

    @staticmethod
    def _rejection_feedback_payload(
        rejection_feedback: Optional[Sequence[str] | str],
    ) -> list[str]:
        if rejection_feedback is None:
            return []
        if isinstance(rejection_feedback, str):
            return [rejection_feedback]
        return [str(item) for item in rejection_feedback]

    @staticmethod
    def _compact_json(payload: Any) -> str:
        return json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
