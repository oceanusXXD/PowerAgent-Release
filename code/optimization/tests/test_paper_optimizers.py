"""Contract tests for the paper-authoritative optimizer module."""

from __future__ import annotations

from dataclasses import dataclass, field
import json

import numpy as np
import pytest

from LLM_BO.paper_optimizers import (
    AF_NAMES,
    POLICY_NAMES,
    OptimizationHistory,
    PaperOptimizer,
    compute_acquisition,
)


@dataclass
class Topology:
    param_bounds: dict = field(
        default_factory=lambda: {
            "a": (0.0, 1.0),
            "b": (10.0, 20.0),
            "c": (-2.0, 2.0),
        }
    )
    param_names: list = field(default_factory=lambda: ["a", "b", "c"])
    type_id: str = "T1"
    voltage_class: str = "80V"


@dataclass
class Result:
    params: dict
    fom: float
    feasible: bool = True
    bv: float = 80.0
    rsp: float = 5.0
    efield_profile: list = field(default_factory=lambda: [1.0, 0.7, 1.1])
    efield_peak: float = 1.1
    diagnostics: dict = field(default_factory=lambda: {"source": "fake"})


class Simulator:
    def __init__(self):
        self.calls = []

    def run(self, topology, params):
        del topology
        self.calls.append(dict(params))
        score = 3.0 - (params["a"] - 0.4) ** 2 - (params["b"] - 16.0) ** 2 / 25
        score -= (params["c"] + 0.2) ** 2
        return Result(params=dict(params), fom=float(score))


class LLM:
    def __init__(self, *, invalid=False):
        self.invalid = invalid
        self.calls = []

    def chat_json(self, messages, **kwargs):
        del kwargs
        prompt = messages[-1]["content"]
        self.calls.append(messages)
        if "NEXT iteration" in prompt:
            return {"af": "not-an-af" if self.invalid else "EI", "reasoning": "test"}
        if "Rerank Bayesian Optimization candidates" in prompt:
            return {"pick": 999 if self.invalid else 1, "reasoning": "test"}
        if "BOUNDS=" in prompt:
            bounds = json.loads(prompt.split("BOUNDS=", 1)[1].split("\n", 1)[0])
            return {
                "parameters": {
                    name: (limits[0] + limits[1]) / 2 for name, limits in bounds.items()
                },
                "reasoning": "midpoint",
            }
        return {}


def test_seven_acquisitions_are_finite_and_semantically_distinct():
    mean = np.asarray([0.1, 0.5, 0.9])
    sigma = np.asarray([0.2, 0.3, 0.4])
    scores = {}
    for name in AF_NAMES:
        scores[name] = compute_acquisition(
            name, mean, sigma, 0.4, rng=np.random.default_rng(7)
        )
        assert scores[name].shape == mean.shape
        assert np.all(np.isfinite(scores[name]))
    assert not np.allclose(scores["KG"], scores["EI"])

    mes = compute_acquisition(
        "MES",
        np.asarray([-10.0, 1.0]),
        np.asarray([0.1, 0.1]),
        0.0,
        rng=np.random.default_rng(3),
    )
    assert mes[1] > mes[0]

    log_ei = compute_acquisition(
        "LogEI",
        np.asarray([-100.0, -50.0]),
        np.ones(2),
        0.0,
    )
    assert np.all(np.isfinite(log_ei))
    assert log_ei[1] > log_ei[0]

    ts_independent = compute_acquisition(
        "TS",
        np.zeros(2),
        np.ones(2),
        0.0,
        rng=np.random.default_rng(11),
        covariance=np.eye(2),
    )
    ts_correlated = compute_acquisition(
        "TS",
        np.zeros(2),
        np.ones(2),
        0.0,
        rng=np.random.default_rng(11),
        covariance=np.asarray([[1.0, 0.9], [0.9, 1.0]]),
    )
    assert not np.allclose(ts_independent, ts_correlated)


def test_all_policies_run_same_five_lhs_plus_five_sequential_steps():
    topology = Topology()
    initial_points = None
    for policy in POLICY_NAMES:
        simulator = Simulator()
        llm = LLM()
        decisions = []
        optimizer = PaperOptimizer(
            simulator,
            llm,
            policy=policy,
            pool_size=16,
            top_k=3,
            n_init=5,
            seed=42,
            on_decision=decisions.append,
        )
        history = optimizer.run_probe(topology, 10)
        assert history.n_evals == 10
        assert len(simulator.calls) == 10
        assert len(decisions) == 5
        lhs = simulator.calls[:5]
        if initial_points is None:
            initial_points = lhs
        else:
            assert lhs == initial_points
        expected_llm_calls = 10 if policy == "plmabo" else 5 if policy == "direct-llm" else 0
        assert len(llm.calls) == expected_llm_calls


def test_a1_and_a2_invalid_replies_use_balanced_ei_and_original_argmax():
    optimizer = PaperOptimizer(
        Simulator(),
        LLM(invalid=True),
        policy="plmabo",
        pool_size=12,
        top_k=3,
        n_init=5,
        seed=4,
    )
    history = optimizer.run_probe(Topology(), 6)
    decision = history.decision_log[0]
    assert decision["selected_af"] == "EI"
    assert decision["selected_rank"] == 1
    assert decision["a1"]["fallback_used"] is True
    assert decision["a2"]["fallback_used"] is True


def test_a2_rejects_non_integer_numeric_pick():
    class FloatPickLLM(LLM):
        def chat_json(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            self.calls.append(messages)
            if "NEXT iteration" in prompt:
                return {"af": "EI", "reasoning": "test"}
            return {"pick": 1.9, "reasoning": "not an integer"}

    optimizer = PaperOptimizer(
        Simulator(), FloatPickLLM(), pool_size=12, top_k=6, n_init=5, seed=4
    )
    history = optimizer.run_probe(Topology(), 6)
    assert history.decision_log[0]["selected_rank"] == 1
    assert history.decision_log[0]["a2"]["fallback_used"] is True


def test_a2_receives_evaluated_fields_but_no_unevaluated_candidate_fields():
    llm = LLM()
    optimizer = PaperOptimizer(
        Simulator(), llm, pool_size=12, top_k=3, n_init=5, seed=9
    )
    optimizer.run_probe(Topology(), 6)
    a2_prompt = llm.calls[1][-1]["content"]
    history_text, candidate_text = a2_prompt.split("CANDIDATES=", 1)
    assert "surface_field" in history_text
    assert "surface_field" not in candidate_text
    assert "gp_mean" in candidate_text
    assert "gp_sigma" in candidate_text


def test_default_shortlist_is_top_six():
    optimizer = PaperOptimizer(
        Simulator(), LLM(), pool_size=12, n_init=5, seed=6
    )
    history = optimizer.run_probe(Topology(), 6)
    assert history.decision_log[0]["shortlist_size"] == 6


def test_candidate_rng_is_independent_of_policy_rng():
    topology = Topology()
    standard = PaperOptimizer(
        Simulator(), LLM(), policy="standard", pool_size=8, seed=12
    )
    random_af = PaperOptimizer(
        Simulator(), LLM(), policy="random-af", pool_size=8, seed=12
    )
    _, standard_first = standard._candidate_pool(topology)
    _, random_first = random_af._candidate_pool(topology)
    random_af.policy_rng.choice(AF_NAMES)
    _, standard_second = standard._candidate_pool(topology)
    _, random_second = random_af._candidate_pool(topology)
    assert np.allclose(standard_first, random_first)
    assert np.allclose(standard_second, random_second)


def test_history_round_trip_preserves_infeasible_evidence_and_feasible_best():
    history = OptimizationHistory()
    history.append({"x": 0.1}, 2.0, True, [1.0, 0.8])
    history.append({"x": 0.2}, 9.0, False, [1.4, 0.4])
    restored = OptimizationHistory.from_dict(history.to_dict())
    assert restored.n_evals == 2
    assert restored.f_best == pytest.approx(2.0)
    assert restored.f_best_for_bo == pytest.approx(2.0)
    assert restored.observations[1].feasible is False
    assert restored.get_surface_fields()[1] == [1.4, 0.4]


def test_merged_a1_a2_evaluates_exact_shortlist_shown_to_llm():
    class MergedPickLLM:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, **kwargs):
            del kwargs
            self.calls.append(messages[-1]["content"])
            return {"af": "UCB", "pick": 2, "reasoning": "pick #2 from current_shortlist"}

    llm = MergedPickLLM()
    optimizer = PaperOptimizer(
        Simulator(),
        llm,
        policy="plmabo",
        pool_size=24,
        top_k=4,
        n_init=5,
        seed=7,
        llm_interval=3,
        merge_a1_a2=True,
    )
    history = optimizer.run_probe(Topology(), 7)
    d0 = history.decision_log[0]
    assert d0["a1"]["merged"] is True
    assert d0["a1"]["ref_af"] == "EI"
    assert d0["a1"]["selected_af"] == "UCB"
    assert d0["selected_rank"] == 2
    payload = json.loads(llm.calls[0].split("EVIDENCE=", 1)[1])
    assert payload["current_af"] == "EI"
    assert payload["current_shortlist"][1]["parameters"] == d0["selected_parameters"]
    assert history.decision_log[1]["selected_af"] == "UCB"


def test_gp_targets_penalize_infeasible_and_clamp_solver_crashes():
    history = OptimizationHistory()
    history.append({"a": 0.2, "b": 12.0, "c": 0.0}, 10.0, True)
    history.append({"a": 0.4, "b": 15.0, "c": 0.0}, 12.0, True)
    history.append({"a": 0.6, "b": 17.0, "c": 0.0}, 99.0, False)
    history.append({"a": 0.8, "b": 19.0, "c": 0.0}, -1e3, False, diagnostics={"solver_failed": True})
    y_bo, f_best = PaperOptimizer._gp_targets(history)
    assert f_best == pytest.approx(12.0)
    assert y_bo[0] == pytest.approx(10.0)
    assert y_bo[1] == pytest.approx(12.0)
    assert y_bo[2] < y_bo[0]
    assert y_bo[3] < y_bo[2]
    assert y_bo[3] > -100.0
    # Raw history remains untouched
    assert history.get_y()[2] == pytest.approx(99.0)


def test_compact_prompt_records_keeps_top_feasible_and_recent_in_order():
    history = OptimizationHistory()
    for i in range(45):
        fom = 100.0 if i == 3 else float(i)
        history.append({"x": float(i)}, fom, feasible=(i != 44))
    compact = history.compact_prompt_records(max_records=30)
    assert len(compact) == 30
    xs = [r["parameters"]["x"] for r in compact]
    assert xs == sorted(xs)
    assert 3.0 in xs
    assert 44.0 in xs
