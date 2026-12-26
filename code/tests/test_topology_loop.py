"""End-to-end contract tests for the 20-evaluation D1--D3 loop."""

import json
import math
from zipfile import ZipFile

from poweragent.llm.client import ChatResult
from poweragent.llm.scripted import ScriptedDevelopmentLLM
from poweragent.simulator.interface import SimResult, Topology
from poweragent.topology_loop import run_topology_loop


class FakeTopologyDevsim:
    """Fast simulator with the same structural/continuous separation."""

    def __init__(self, simulator_root, *, bv_min=None, on_evaluation=None):
        del simulator_root
        self.bv_min = bv_min
        self.on_evaluation = on_evaluation
        self.records = []

    @staticmethod
    def _normalize_length(length):
        value = float(length)
        index = round((value - 3.0) / 0.4)
        snapped = 3.0 + index * 0.4
        if not 3.0 <= value <= 10.0 or not math.isclose(
            value,
            snapped,
            abs_tol=1e-9,
        ):
            raise ValueError("invalid_drift_length")
        return round(value, 1)

    def materialize_drift_length(
        self,
        length,
        voltage_class,
        *,
        existing_signatures=(),
    ):
        value = self._normalize_length(length)
        signature = f"SR-LDMOS|drift_length_um={value:.1f}"
        if signature in existing_signatures:
            raise ValueError("duplicate_topology")
        bounds = {
            "background_log10_cm3": (15.0, 15.7),
            "surface_peak_log10_cm3": (15.2, 16.7),
            "vertical_sigma_um": (0.3, 2.0),
        }
        return Topology(
            name=f"fake LDMOS {value:.1f} um",
            type_id=("SR-LDMOS" if value == 5.0 else f"SR-LDMOS-Ld{value:.1f}um"),
            voltage_class=voltage_class,
            param_names=list(bounds),
            param_bounds=bounds,
            structural_parameters={"drift_length_um": value},
            structural_signature=signature,
        )

    def run(self, topology, params):
        length = topology.structural_parameters["drift_length_um"]
        fom = length * 100.0 + sum(params.values()) * 1e-3
        bv = 80.0 + length
        profile = [length, length * 0.8, length * 1.1, length * 0.9]
        result = SimResult(
            params=dict(params),
            bv=bv,
            rsp=5.0,
            fom=fom,
            efield_profile=profile,
            efield_peak=max(profile),
            feasible=self.bv_min is None or bv >= self.bv_min,
            diagnostics={
                "surface_field": profile,
                "field_nonuniformity": max(profile) - min(profile),
                "drift_length_um": length,
            },
        )
        record = {
            "evaluation": len(self.records) + 1,
            "topology": topology.type_id,
            "structural_parameters": topology.structural_parameters,
            "structural_signature": topology.structural_signature,
            "parameters": dict(params),
            "BV_V": result.bv,
            "Rsp_mohm_cm2": result.rsp,
            "FOM_MW_cm2": result.fom,
            "feasible": result.feasible,
            "diagnostics": result.diagnostics,
        }
        self.records.append(record)
        if self.on_evaluation is not None:
            self.on_evaluation(record)
        return result


class EarlyStopLLM(ScriptedDevelopmentLLM):
    def chat(self, messages, **kwargs):
        prompt = messages[-1].get("content", "") if messages else ""
        if "D2_TOPOLOGY_PROPOSAL" in prompt:
            return ChatResult(
                text=json.dumps(
                    {
                        "explore": 0,
                        "sketch": None,
                        "reasoning": "Refine the observed topology.",
                    }
                ),
                usage={"prompt_tokens": 0, "completion_tokens": 0},
            )
        return super().chat(messages, **kwargs)


class ReplacementLLM(ScriptedDevelopmentLLM):
    def __init__(self, *, actor):
        super().__init__(actor=actor)
        self.replacement_calls = 0

    def chat(self, messages, **kwargs):
        prompt = messages[-1].get("content", "") if messages else ""
        if "D2_TOPOLOGY_PROPOSAL" not in prompt:
            return super().chat(messages, **kwargs)
        self.replacement_calls += 1
        if self.replacement_calls == 1:
            explore, length = 1, 5.0
        elif self.replacement_calls == 2:
            explore, length = 1, 6.2
        else:
            explore, length = 0, None
        sketch = (
            {
                "parent_type_id": "SR-LDMOS",
                "topology_name": f"LDMOS with {length:.1f} um drift region",
                "operations": [
                    {
                        "operator": "resize_drift_region",
                        "name": "set_drift_length",
                        "settings": {"drift_length_um": length},
                        "parameter_changes": [],
                    }
                ],
                "rationale": "Try a distinct development structure.",
                "defects_addressed": ["surface-field imbalance"],
            }
            if explore
            else None
        )
        return ChatResult(
            text=json.dumps(
                {
                    "explore": explore,
                    "sketch": sketch,
                    "reasoning": "Replacement-path fixture.",
                }
            ),
            usage={"prompt_tokens": 0, "completion_tokens": 0},
        )


def test_scripted_loop_exercises_explore_d3_stop_and_resume(tmp_path):
    output_dir = tmp_path / "scripted-topology-loop"
    summary = run_topology_loop(
        simulator_root=tmp_path,
        output_dir=output_dir,
        agent_llm=ScriptedDevelopmentLLM(actor="outer-agent"),
        bo_llm=ScriptedDevelopmentLLM(actor="bo-policy"),
        llm_runtime={"provider": "scripted", "model": "test"},
        simulator_factory=FakeTopologyDevsim,
        total_budget=20,
        n_brief=5,
        n_full_min=5,
        n_init=2,
        bv_min=80.0,
    )

    assert summary["ok"] is True
    assert summary["paper_evidence"] is False
    assert summary["budget"] == {
        "N_max": 20,
        "n_brief": 5,
        "n_full_min": 5,
        "n_used": 20,
        "remaining": 0,
    }
    assert summary["topologies_simulated"] == 3
    assert summary["topology_signatures"] == [
        "SR-LDMOS|drift_length_um=5.0",
        "SR-LDMOS|drift_length_um=6.2",
        "SR-LDMOS|drift_length_um=7.4",
    ]
    for label in ("T1", "T2", "T3"):
        topology_dir = output_dir / "topologies" / label
        topology = json.loads((topology_dir / "topology.json").read_text())
        structure = json.loads((topology_dir / "structure_spec.json").read_text())
        bo_config = json.loads((topology_dir / "bo_config.json").read_text())
        if label == "T1":
            assert structure["operations"] == []
        else:
            assert structure["operations"]
        assert bo_config["parameter_order"] == topology["param_names"]
        assert bo_config["dimension"] == len(topology["param_names"])
        assert {
            item["name"]: item["range"] for item in bo_config["parameters"]
        } == topology["param_bounds"]

    outer = [
        json.loads(line)
        for line in (output_dir / "outer_decisions.jsonl").read_text().splitlines()
    ]
    assert [item["action"] for item in outer] == [
        "EXPLORE",
        "EXPLORE",
        "STOP_D3",
        "SELECT_AND_REFINE",
    ]
    assert outer[-1]["selection_source"] == "last_in_loop_d1"
    assert outer[-1]["final_d1_estimates"] == outer[2]["d1_estimates"]
    assert outer[2]["n_rem"] == 5
    assert outer[2]["d2_explore"] == 1
    assert outer[2]["d3_gate"] == 0

    evaluations = [
        json.loads(line)
        for line in (output_dir / "evaluations.jsonl").read_text().splitlines()
    ]
    assert len(evaluations) == 20
    assert [item["topology_label"] for item in evaluations].count("T1") == 5
    assert [item["topology_label"] for item in evaluations].count("T2") == 5
    assert [item["topology_label"] for item in evaluations].count("T3") == 10
    assert all(
        "drift_length_um" not in item["parameters"] for item in evaluations
    )

    bo_decisions = [
        json.loads(line)
        for line in (output_dir / "bo_decision_log.jsonl").read_text().splitlines()
    ]
    assert len(bo_decisions) == 14
    assert {item["topology_label"] for item in bo_decisions} == {"T1", "T2", "T3"}

    audits = [
        json.loads(line)
        for line in (output_dir / "llm_audit.jsonl").read_text().splitlines()
    ]
    names = {item["decision"] for item in audits}
    assert {
        "project_specification",
        "D1_potential_estimation",
        "D2_topology_proposal",
        "A1_acquisition_selection",
        "A2_candidate_reranking",
    } <= names
    assert sum(item["decision"] == "D1_potential_estimation" for item in audits) == 3
    assert any(
        item["context"]["topology_label"] == "T2"
        and item["decision"] == "A1_acquisition_selection"
        for item in audits
    )
    bundle_path = output_dir / "memory_bundle.zip"
    assert bundle_path.is_file()
    with ZipFile(bundle_path) as bundle:
        names = set(bundle.namelist())
    assert "evidence/topologies/T1/topology.json" in names
    assert "evidence/topologies/T3/bo_history.json" in names
    assert (
        "source/agent-code/poweragent/inner_optimizer/workspace_adapter.py"
        in names
    )
    assert (
        "source/agent-code/scripts/sentaurus_bridge.py"
        in names
    )
    assert not any("devsim" in name for name in names)


def test_d2_early_stop_assigns_every_remaining_evaluation_to_winner(tmp_path):
    output_dir = tmp_path / "early-stop"
    summary = run_topology_loop(
        simulator_root=tmp_path,
        output_dir=output_dir,
        agent_llm=EarlyStopLLM(actor="outer-agent"),
        bo_llm=ScriptedDevelopmentLLM(actor="bo-policy"),
        simulator_factory=FakeTopologyDevsim,
        total_budget=20,
        n_brief=5,
        n_full_min=5,
        n_init=2,
        bv_min=80.0,
    )
    assert summary["budget"]["n_used"] == 20
    assert summary["topologies_simulated"] == 1
    assert summary["winner"]["refinement_evaluations"] == 15
    outer = [
        json.loads(line)
        for line in (output_dir / "outer_decisions.jsonl").read_text().splitlines()
    ]
    assert [item["action"] for item in outer] == [
        "STOP_D2",
        "SELECT_AND_REFINE",
    ]


def test_duplicate_sketch_is_replaced_without_consuming_budget(tmp_path):
    output_dir = tmp_path / "replacement"
    summary = run_topology_loop(
        simulator_root=tmp_path,
        output_dir=output_dir,
        agent_llm=ReplacementLLM(actor="outer-agent"),
        bo_llm=ScriptedDevelopmentLLM(actor="bo-policy"),
        simulator_factory=FakeTopologyDevsim,
        total_budget=20,
        n_brief=5,
        n_full_min=5,
        n_init=2,
        bv_min=80.0,
    )
    materializations = [
        json.loads(line)
        for line in (output_dir / "materialization_log.jsonl").read_text().splitlines()
    ]
    assert [item["status"] for item in materializations[:2]] == [
        "rejected",
        "accepted",
    ]
    assert "duplicate_topology" in materializations[0]["error"]
    assert summary["budget"]["n_used"] == 20
    assert summary["topologies_simulated"] == 2
    evaluations = [
        json.loads(line)
        for line in (output_dir / "evaluations.jsonl").read_text().splitlines()
    ]
    assert len(evaluations) == 20
