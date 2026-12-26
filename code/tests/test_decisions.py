"""Strict tests for the paper's D1/D2/D3 decision contracts."""

import json

import pytest

from poweragent.inner_optimizer.history import OptHistory
from poweragent.llm.audit import AuditedLLMClient
from poweragent.llm.client import MockLLMClient
from poweragent.outer_agent.decisions import DecisionChain
from poweragent.outer_agent.topology_archive import TopologyArchive, TopologyRecord
from poweragent.simulator.interface import Constraints, Topology


class ScriptedLLM:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    def chat_json(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        return self.payload


def _record(type_id: str, first_fom: float, second_fom: float) -> TopologyRecord:
    topology = Topology(
        name=f"{type_id}_80V",
        type_id=type_id,
        voltage_class="80V",
        param_names=["surface_doping"],
        param_bounds={"surface_doping": (1.0, 8.0)},
    )
    history = OptHistory()
    history.append(
        {"surface_doping": 3.0},
        first_fom,
        False,
        [4.0, 1.0, 0.5],
        bv=70.0,
        rsp=2.5,
        efield_peak=4.0,
        diagnostics={"failure": "BV constraint"},
    )
    history.append(
        {"surface_doping": 4.0},
        second_fom,
        True,
        [3.0, 2.0, 1.0],
        bv=85.0,
        rsp=2.0,
        efield_peak=3.0,
        diagnostics={"surface_field_source": "DEVSIM"},
    )
    return TopologyRecord(
        topology=topology,
        history=history,
        f_best=second_fom,
        surface_fields=history.get_surface_fields(),
        dim=1,
    )


@pytest.fixture
def sample_archive():
    archive = TopologyArchive()
    archive.append(_record("T1", 8.5, 9.0))
    return archive


def _prompt_from(llm: ScriptedLLM) -> str:
    return llm.calls[-1]["messages"][-1]["content"]


def _d2_sketch():
    return {
        "parent_type_id": "T1",
        "topology_name": "double RESURF with field plate",
        "operations": [
            {
                "operator": "add_resurf_region",
                "name": "p_top",
                "settings": {
                    "polarity": "p",
                    "placement": "surface_above_drift",
                    "junction_to": "n_drift",
                },
                "parameter_changes": [
                    {
                        "action": "add",
                        "name": "p_top_dose_cm2",
                        "bounds": [1.0e11, 5.0e12],
                        "unit": "cm^-2",
                    }
                ],
            }
        ],
        "rationale": "redistribute the observed drain-side field peak",
        "defects_addressed": ["localized drain-side field"],
    }


class TestD3:
    def test_gate_uses_exact_five_plus_five_boundary(self):
        decisions = DecisionChain(ScriptedLLM({}), n_brief=5, n_full_min=5)
        assert decisions.d3_budget_gate(10) == 1
        assert decisions.d3_budget_gate(11) == 1
        assert decisions.d3_budget_gate(9) == 0
        assert decisions.d3_budget_gate(0) == 0


class TestD1:
    def test_serializes_every_observation_and_writes_valid_estimate(
        self, sample_archive
    ):
        llm = ScriptedLLM(
            {"estimates": {"0": 10.25}, "reasoning": "trajectory and fields"}
        )
        decisions = DecisionChain(llm, n_brief=5, n_full_min=5)

        constraints = Constraints(bv_min=80.0, voltage_class="80V")
        estimates = decisions.d1_potential_estimation(
            sample_archive,
            15,
            constraints=constraints,
        )

        assert estimates == {0: 10.25}
        assert sample_archive[0].potential_estimate == 10.25
        assert decisions.last_d1_trace["fallback_used"] is False
        prompt = _prompt_from(llm)
        assert "D1_POTENTIAL_ESTIMATION" in prompt
        assert "assign all 15 remaining evaluations to final BO" in prompt
        assert "The remaining budget is not split across topologies" in prompt
        assert (
            'CASE_CONSTRAINTS_JSON={"additional":{},"bv_min":80.0,'
            '"voltage_class":"80V"}' in prompt
        )
        assert "1.2e12" not in prompt
        archive_line = next(
            line for line in prompt.splitlines() if line.startswith("ARCHIVE_JSON=")
        )
        payload = json.loads(archive_line.removeprefix("ARCHIVE_JSON="))
        observations = payload["records"][0]["observations"]
        assert len(observations) == 2
        assert observations[0]["parameters"] == {"surface_doping": 3.0}
        assert observations[0]["feasible"] is False
        assert observations[0]["bv"] == 70.0
        assert observations[0]["rsp"] == 2.5
        assert observations[0]["surface_field"] == [4.0, 1.0, 0.5]
        assert payload["records"][0]["surface_field_evolution"] == [
            [4.0, 1.0, 0.5],
            [3.0, 2.0, 1.0],
        ]
        assert llm.calls[0]["kwargs"] == {"temperature": 0.0}
        assert decisions.last_d1_trace["forecast_assumption"] == (
            "all_remaining_evaluations_to_this_topology_final_bo"
        )

    def test_falls_back_per_index_for_missing_nonfinite_and_below_best(self):
        archive = TopologyArchive()
        archive.append(_record("T1", 8.0, 9.0))
        archive.append(_record("T2", 10.0, 11.0))
        archive.append(_record("T3", 12.0, 13.0))
        llm = ScriptedLLM(
            {
                "estimates": {"0": 8.99, "1": "nan"},
                "reasoning": "invalid test",
            }
        )
        decisions = DecisionChain(llm, n_brief=5, n_full_min=5)

        estimates = decisions.d1_potential_estimation(archive, 10)

        assert estimates == {0: 9.0, 1: 11.0, 2: 13.0}
        assert [record.potential_estimate for record in archive.records] == [
            9.0,
            11.0,
            13.0,
        ]
        assert decisions.last_d1_trace["fallback_indices"] == {
            "0": "estimate_below_observed_best",
            "1": "estimate_must_be_finite",
            "2": "missing_index",
        }

    def test_call_failure_falls_back_and_remains_auditable(self, sample_archive):
        decisions = DecisionChain(
            ScriptedLLM(error=RuntimeError("offline")),
            n_brief=5,
            n_full_min=5,
        )

        assert decisions.d1_potential_estimation(sample_archive, 15) == {0: 9.0}
        assert decisions.last_trace == decisions.last_d1_trace
        assert decisions.last_trace["fallback_used"] is True
        assert decisions.last_trace["error"] == "RuntimeError:offline"


class TestD2:
    def test_accepts_compositional_topology_and_parameter_migration(self, sample_archive):
        llm = ScriptedLLM(
            {
                "explore": 1,
                "sketch": _d2_sketch(),
                "reasoning": "FOM improvement slowed while the field became balanced",
            }
        )
        decisions = DecisionChain(llm, n_brief=5, n_full_min=5)
        constraints = Constraints(
            bv_min=80.0,
            voltage_class="80V",
            additional={"drift_length_um": [4.0, 12.0]},
        )

        q_i, sketch = decisions.d2_topology_proposal(
            sample_archive,
            {0: 10.25},
            15,
            constraints=constraints,
            topology_knowledge="Qualitative LDMOS structure knowledge.",
            rejection_feedback=["previous length duplicated T1"],
        )

        assert q_i == 1
        assert sketch == _d2_sketch()
        assert decisions.last_d2_trace["fallback_used"] is False
        prompt = _prompt_from(llm)
        assert "D2_TOPOLOGY_PROPOSAL" in prompt
        assert "POTENTIAL_ESTIMATES_JSON={\"0\":10.25}" in prompt
        assert 'CASE_CONSTRAINTS_JSON={"additional":{"drift_length_um":[4.0,12.0]}' in prompt
        assert "Qualitative LDMOS structure knowledge." in prompt
        assert "previous length duplicated T1" in prompt
        assert "1.2e12" not in prompt
        assert "30%" not in prompt
        assert "not a candidate list" in prompt
        assert "Materialization atomically rebuilds" in prompt

    @pytest.mark.parametrize(
        "payload,expected_error",
        [
            (
                {
                    "explore": 1,
                    "sketch": _d2_sketch(),
                    "reasoning": "explore",
                    "predicted_fom": 99.0,
                },
                "output_fields_do_not_match_schema",
            ),
            (
                {
                    "explore": 1,
                    "sketch": {**_d2_sketch(), "predicted_fom": 99.0},
                    "reasoning": "explore",
                },
                "sketch_fields_do_not_match_schema",
            ),
            (
                {"explore": 0, "sketch": _d2_sketch(), "reasoning": "stop"},
                "stopped_decision_requires_null_sketch",
            ),
        ],
    )
    def test_invalid_or_fom_predicting_reply_stops_conservatively(
        self, sample_archive, payload, expected_error
    ):
        decisions = DecisionChain(ScriptedLLM(payload), n_brief=5, n_full_min=5)

        assert decisions.d2_topology_proposal(sample_archive, {0: 10.0}, 15) == (
            0,
            None,
        )
        assert decisions.last_d2_trace["fallback_used"] is True
        assert decisions.last_d2_trace["error"] == expected_error

    def test_valid_stop_has_no_fallback(self, sample_archive):
        decisions = DecisionChain(
            ScriptedLLM(
                {
                    "explore": 0,
                    "sketch": None,
                    "reasoning": "current field and FOM trajectory favor refinement",
                }
            ),
            n_brief=5,
            n_full_min=5,
        )

        assert decisions.d2_topology_proposal(sample_archive, {0: 10.0}, 15) == (
            0,
            None,
        )
        assert decisions.last_d2_trace["fallback_used"] is False

    def test_call_failure_stops_and_records_error(self, sample_archive):
        decisions = DecisionChain(
            ScriptedLLM(error=TimeoutError("timeout")),
            n_brief=5,
            n_full_min=5,
        )

        assert decisions.d2_topology_proposal(sample_archive, {0: 10.0}, 15) == (
            0,
            None,
        )
        assert decisions.last_trace == decisions.last_d2_trace
        assert decisions.last_trace["fallback_used"] is True
        assert decisions.last_trace["error"] == "TimeoutError:timeout"


def test_audited_llm_recognizes_d1_and_d2_markers(tmp_path):
    audit_path = tmp_path / "llm_audit.jsonl"
    client = AuditedLLMClient(MockLLMClient(), audit_path, actor="outer_agent")

    client.chat_json([{"role": "user", "content": "D1_POTENTIAL_ESTIMATION"}])
    client.chat_json([{"role": "user", "content": "D2_TOPOLOGY_PROPOSAL"}])

    records = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [record["decision"] for record in records] == [
        "D1_potential_estimation",
        "D2_topology_proposal",
    ]
