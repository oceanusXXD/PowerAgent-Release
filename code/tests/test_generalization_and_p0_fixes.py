"""Regression tests for P0/P1 fixes, cross-domain benchmarks, structured BO baselines, and RQ2 harness."""

from __future__ import annotations

import json
import math
from pathlib import Path

from optimization.LLM_BO.paper_optimizers import GPModel, OptimizationHistory, PaperOptimizer
from poweragent.baselines.schedulers import (
    BanditBOBaseline,
    DynamicBudgetController,
    FreezeThawBaseline,
    GPRolloutBaseline,
    GreedyAllocationBaseline,
    HybridGPLLMPotentialEstimator,
    SOMVSPBaseline,
    SuccessiveHalvingBaseline,
    UniformAllocationBaseline,
)
from poweragent.benchmarks.d1_counterfactual import evaluate_d1_predictors
from poweragent.benchmarks.metrics import paired_comparison_stats
from poweragent.benchmarks.runner import run_benchmark_suite
from poweragent.declarative.sentaurus_ldmos import (
    assemble_sentaurus_ldmos_bundle,
    render_topology_operations,
    render_visual_deck,
)
from poweragent.domains import (
    HareLynxODEDomain,
    OpticalMultilayerDomain,
    SummitReactionDomain,
    TrussTopologyDomain,
    YAHPOStyleMLDomain,
)
from poweragent.outer_agent.decisions import DecisionChain
from poweragent.outer_agent.materialize import TopologyMaterializer
from poweragent.outer_agent.topology_archive import TopologyArchive, TopologyRecord
from poweragent.simulator.interface import Constraints, Topology
from poweragent.simulator.sentaurus_adapter import SentaurusTCAD


def _strip_comments(script: str) -> list[str]:
    return [
        line.strip()
        for line in script.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_p0_locos_and_floating_field_plate_produce_distinct_sprocess_instructions():
    spec_sti = {
        "operations": [
            {"operator": "replace_field_oxide", "name": "sti", "settings": {"to": "STI"}, "parameter_changes": []},
        ]
    }
    spec_locos = {
        "operations": [
            {"operator": "replace_field_oxide", "name": "locos", "settings": {"to": "LOCOS"}, "parameter_changes": []},
        ]
    }
    assert _strip_comments(render_topology_operations(spec_sti)) != _strip_comments(
        render_topology_operations(spec_locos)
    )

    fp_float = {
        "operations": [
            {
                "operator": "add_field_plate",
                "name": "fp_f",
                "settings": {"material": "PolySilicon", "connection": "floating"},
                "parameter_changes": [],
            }
        ]
    }
    fp_source = {
        "operations": [
            {
                "operator": "add_field_plate",
                "name": "fp_s",
                "settings": {"material": "PolySilicon", "connection": "source"},
                "parameter_changes": [],
            }
        ]
    }
    assert _strip_comments(render_topology_operations(fp_float)) != _strip_comments(
        render_topology_operations(fp_source)
    )


def test_p0_visual_deck_generates_result_json_with_correct_fom_unit_formula():
    stage_spec = {
        "device": "LDMOS",
        "structure_tool": "sprocess",
        "structure_suffix": "fps",
        "breakdown_tool": "sdevice_bv",
        "on_state_tool": "sdevice_on",
        "visual_tool": "svisual",
        "result_file": "poweragent_result.json",
        "contacts": {"source": "Source", "drain": "Drain", "gate": "Gate"},
        "breakdown_sweep_v": 150.0,
        "gate_bias_v": 5.0,
        "on_state_drain_v": 0.1,
        "threads": 4,
    }
    tcl = render_visual_deck(stage_spec)
    assert "poweragent_result.json" in tcl
    assert "1000.0 * $rsp_val" in tcl


def test_p0_multi_round_materialization_preserves_parent_operations():
    class DummyBackend:
        pass

    parent = Topology(
        name="T1",
        type_id="T1",
        voltage_class="120V",
        param_names=["DND1"],
        param_bounds={"DND1": (1.0, 15.0)},
        structural_signature="T1",
        structure_spec={"parent_type_id": None, "operations": []},
        param_units={"DND1": "1e12 cm^-2"},
    )
    mat = TopologyMaterializer(DummyBackend())
    t2 = mat.materialize(
        {
            "parent_type_id": "T1",
            "topology_name": "DoubleRESURF",
            "operations": [
                {
                    "operator": "add_resurf_region",
                    "name": "p_top",
                    "settings": {"region": "P-top"},
                    "parameter_changes": [
                        {"action": "add", "name": "p_top_dose_cm2", "bounds": [1e11, 5e12], "unit": "cm^-2"}
                    ],
                }
            ],
            "rationale": "add p-top",
            "defects_addressed": ["peak"],
        },
        parent,
        "120V",
        Constraints(bv_min=120.0, voltage_class="120V"),
        ["T1"],
    )
    assert t2 is not None
    t3 = mat.materialize(
        {
            "parent_type_id": t2.type_id,
            "topology_name": "DoubleRESURF-FP",
            "operations": [
                {
                    "operator": "add_field_plate",
                    "name": "fp",
                    "settings": {"material": "PolySilicon", "connection": "floating"},
                    "parameter_changes": [
                        {"action": "add", "name": "fp_length_um", "bounds": [0.5, 4.0], "unit": "um"}
                    ],
                }
            ],
            "rationale": "add field plate",
            "defects_addressed": ["drain peak"],
        },
        t2,
        "120V",
        Constraints(bv_min=120.0, voltage_class="120V"),
        ["T1", t2.structural_signature],
    )
    assert t3 is not None
    assert [op["operator"] for op in t3.structure_spec["operations"]] == [
        "add_resurf_region",
        "add_field_plate",
    ]
    rendered = render_topology_operations(t3.structure_spec)
    assert "@p_top_dose_cm2@" in rendered
    assert "@fp_length_um@" in rendered


def test_p0_fom_unit_conversion_and_nan_failure_excluded_from_gp(tmp_path):
    adapter = SentaurusTCAD(tmp_path, bv_min=100.0, execute=False)
    res_file = tmp_path / "res.json"
    res_file.write_text(
        json.dumps({"BV": 120.0, "Rsp": 1.44, "surface_field": [1e5, 2e5]}),
        encoding="utf-8",
    )
    res = adapter._load_result(res_file, {"DND1": 5.0})
    assert abs(res.fom - 10.0) < 1e-6

    # Verify NaN observation is excluded from GP fitting
    gp = GPModel({"x": (0.0, 1.0)})
    gp.fit([[0.1], [0.5], [0.9]], [1.0, float("nan"), 2.0])
    mu, sigma = gp.predict([[0.5]])
    assert math.isfinite(float(mu[0])) and float(sigma[0]) > 0.0


def test_p1_a1_receives_candidate_pool_posterior_and_negative_d1_works():
    class CaptureLLM:
        def __init__(self):
            self.messages = []
        def chat_json(self, messages, **kwargs):
            self.messages.append(messages)
            content = messages[-1]["content"]
            if "Action A1" in messages[0]["content"] or "acquisition function" in content:
                return {"af": "UCB", "reasoning": "ok"}
            return {"pick": 1, "reasoning": "ok"}

    domain = OpticalMultilayerDomain(task="absorber")
    topo = domain.baseline_topology()
    llm = CaptureLLM()
    opt = PaperOptimizer(domain, llm, policy="plmabo-shuffled-diagnostics", pool_size=16, top_k=3, n_init=3, seed=42)
    hist = opt.run_probe(topo, 5)
    assert hist.n_evals == 5
    a1_payload = llm.messages[0][-1]["content"]
    assert "candidate_pool_posterior" in a1_payload

    # Negative objective D1 validation (e.g. -MSE or -weight)
    archive = TopologyArchive()
    h_neg = OptimizationHistory()
    h_neg.append({"x": 1.0}, -5.0, feasible=True)
    archive.append(TopologyRecord(topology=topo, history=h_neg, f_best=-5.0, surface_fields=[], dim=topo.dim))
    class NegLLM:
        def chat_json(self, messages, **kwargs):
            return {"estimates": {"0": -2.5}, "reasoning": "improves toward 0"}
    dc = DecisionChain(NegLLM(), n_brief=5, n_full_min=5)
    est = dc.d1_potential_estimation(archive, 10)
    assert est == {0: -2.5}
    assert dc.last_d1_trace["fallback_used"] is False


def test_all_five_cross_domain_benchmarks_evaluate_cleanly():
    domains = [
        OpticalMultilayerDomain(task="absorber"),
        OpticalMultilayerDomain(task="filter"),
        YAHPOStyleMLDomain(dataset="breast_cancer"),
        SummitReactionDomain(),
        HareLynxODEDomain(),
        TrussTopologyDomain(),
    ]
    for dom in domains:
        topos = dom.candidate_topologies()
        assert len(topos) >= 4
        for topo in topos[:2]:
            mid = {k: 0.5 * (lo + hi) for k, (lo, hi) in topo.param_bounds.items()}
            res = dom.run(topo, mid)
            assert isinstance(res.feasible, bool)
            assert math.isfinite(res.fom) or not res.feasible


def test_structured_bo_baselines_and_rq2_counterfactual_harness():
    suite = run_benchmark_suite(
        domains=["optical_absorber", "chemistry_cross_coupling"],
        methods=["uniform", "greedy", "successive_halving", "bandit_bo", "somvsp", "gp_rollout", "freeze_thaw", "dynamic_poweragent"],
        seeds=[42],
        total_budget=30,
    )
    for dom_name in ("optical_absorber", "chemistry_cross_coupling"):
        for method_name, payload in suite["domains"][dom_name].items():
            assert payload["runs"][0]["evals_used"] == 30
            assert payload["summary"]["feasible_rate"] == 1.0

    # RQ2 Counterfactual verification
    rq2 = evaluate_d1_predictors(
        lambda: OpticalMultilayerDomain(task="absorber"),
        probe_budget=6,
        horizons=(5, 10),
        n_branch_seeds=2,
        probe_seed=42,
    )
    assert "gp_rollout" in rq2["predictor_metrics"]
    assert 0.0 <= rq2["predictor_metrics"]["gp_rollout"]["top1_accuracy"] <= 1.0

    # Hybrid estimator & paired stats
    dom = SummitReactionDomain()
    topo = dom.baseline_topology()
    opt = PaperOptimizer(dom, None, policy="standard", pool_size=16, n_init=3, seed=42)
    h = opt.run_probe(topo, 6)
    est = HybridGPLLMPotentialEstimator().predict(topo, h, 20)
    assert est["v_hat"] >= est["f_best"]
    stats_out = paired_comparison_stats([0.85, 0.87, 0.86], [0.80, 0.81, 0.82])
    assert stats_out["mean_diff"] > 0.0
