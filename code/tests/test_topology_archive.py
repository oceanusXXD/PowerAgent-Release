"""Tests for topology archive selection and complete evidence serialization."""

import json

from poweragent.inner_optimizer.history import OptHistory
from poweragent.outer_agent.topology_archive import TopologyArchive, TopologyRecord
from poweragent.simulator.interface import Topology


def _make_record(type_id: str, f_best: float) -> TopologyRecord:
    topo = Topology(
        name=f"{type_id}_80V", type_id=type_id,
        voltage_class="80V", param_names=["p1"],
        param_bounds={"p1": (0, 1)},
    )
    history = OptHistory()
    history.append(
        {"p1": 0.25},
        f_best - 1.0,
        False,
        [3.0, 1.0],
        bv=75.0,
        rsp=3.0,
        diagnostics={"failure": "BV constraint"},
    )
    history.append(
        {"p1": 0.5},
        f_best,
        True,
        [2.0, 1.5],
        bv=85.0,
        rsp=2.0,
        diagnostics={"source": "DEVSIM"},
    )
    return TopologyRecord(
        topology=topo, history=history,
        f_best=f_best, surface_fields=history.get_surface_fields(), dim=1,
    )


class TestTopologyArchive:
    def test_append_and_len(self):
        archive = TopologyArchive()
        archive.append(_make_record("SR-LDMOS", 9.0))
        archive.append(_make_record("DR-LDMOS", 12.0))
        assert len(archive) == 2

    def test_select_winner_by_potential(self):
        archive = TopologyArchive()
        archive.append(_make_record("SR-LDMOS", 9.0))
        archive.append(_make_record("DR-LDMOS", 12.0))
        winner = archive.select_winner({0: 10.0, 1: 14.0})
        assert winner.type_id == "DR-LDMOS"

    def test_fallback_selection(self):
        archive = TopologyArchive()
        archive.append(_make_record("SR-LDMOS", 9.0))
        archive.append(_make_record("DR-LDMOS", 12.0))
        winner = archive.select_winner({})
        assert winner.type_id == "DR-LDMOS"  # highest f_best

    def test_partial_or_semantically_invalid_potential_map_falls_back(self):
        archive = TopologyArchive()
        archive.append(_make_record("SR-LDMOS", 9.0))
        archive.append(_make_record("DR-LDMOS", 12.0))

        assert archive.select_winner({0: 100.0}).type_id == "DR-LDMOS"
        assert archive.select_winner({0: 10.0, 1: 11.0}).type_id == "DR-LDMOS"
        assert archive.select_winner({0: 10.0, 1: float("nan")}).type_id == "DR-LDMOS"

    def test_summary_not_empty(self):
        archive = TopologyArchive()
        archive.append(_make_record("SR-LDMOS", 9.0))
        summary = archive.summary()
        assert "SR-LDMOS" in summary
        assert '"f_best":9.0' in summary
        assert "\n" not in summary

    def test_evidence_payload_preserves_complete_ordered_history(self):
        archive = TopologyArchive()
        archive.append(_make_record("SR-LDMOS", 9.0))

        payload = archive.to_dict()
        record = payload["records"][0]

        assert payload["schema_version"] == 2
        assert record["archive_index"] == 0
        assert record["topology"]["type_id"] == "SR-LDMOS"
        assert record["parameter_space"] == {
            "names": ["p1"],
            "bounds": {"p1": [0, 1]},
            "dimension": 1,
        }
        assert record["fom_trajectory"] == [8.0, 9.0]
        assert record["feasibility_trajectory"] == [False, True]
        assert record["feasible_fom_trajectory"] == [9.0]
        assert record["infeasible_fom_trajectory"] == [8.0]
        assert record["surface_field_evolution"] == [[3.0, 1.0], [2.0, 1.5]]
        assert record["observations"][0] == {
            "parameters": {"p1": 0.25},
            "fom": 8.0,
            "feasible": False,
            "bv": 75.0,
            "rsp": 3.0,
            "surface_field": [3.0, 1.0],
            "efield_peak": 0.0,
            "diagnostics": {"failure": "BV constraint"},
        }
        assert json.loads(archive.prompt_json()) == payload
