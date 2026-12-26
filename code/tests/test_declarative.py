"""Tests for declarative execution (template assembly and validation)."""

import pytest

from poweragent.declarative.assembler import assemble, assemble_project
from poweragent.declarative.validator import validate_param_bounds, validate_slot_types


class TestAssembler:
    def test_assemble_complete(self):
        keywords = {
            "process": "LDMOS_80V",
            "substrate": "p-type Si <100>",
            "regions": "region drift n-type",
            "implant_lines": "implant phosphorus dose=1e12",
            "thermal": "diffuse time=30 temp=1000",
        }
        result = assemble("sprocess", keywords)
        assert result.ok
        assert "LDMOS_80V" in result.code
        assert result.missing_slots == []

    def test_assemble_missing_slots(self):
        keywords = {"process": "test", "substrate": "si"}
        result = assemble("sprocess", keywords)
        assert not result.ok
        assert "regions" in result.missing_slots

    def test_assemble_unknown_stage(self):
        result = assemble("unknown_stage", {})
        assert not result.ok

    def test_assemble_project_all_stages(self):
        spec = {
            "sprocess": {
                "process": "LDMOS", "substrate": "Si",
                "regions": "drift", "implant_lines": "implant P",
                "thermal": "diffuse",
            },
            "sdevice": {
                "device": "LDMOS", "physics_models": "Mobility",
                "contacts": "gate drain source", "bias_sweep": "Vd 0 to 100",
                "extract": "BV Rsp",
            },
            "svisual": {
                "plots": "IV curve", "cutlines": "surface",
                "extract_metrics": "FOM",
            },
        }
        results = assemble_project(spec)
        assert all(r.ok for r in results.values())


class TestValidator:
    def test_params_within_bounds(self):
        params = {"drift_doping": 3e16, "drift_length": 7.0}
        bounds = {"drift_doping": (1e15, 8e16), "drift_length": (3.0, 12.0)}
        violations = validate_param_bounds(params, bounds)
        assert violations == []

    def test_params_out_of_bounds(self):
        params = {"drift_doping": 1e17}  # exceeds 8e16
        bounds = {"drift_doping": (1e15, 8e16)}
        violations = validate_param_bounds(params, bounds)
        assert len(violations) == 1

    def test_slot_types(self):
        keywords = {"process": "test", "substrate": 123}
        violations = validate_slot_types(keywords)
        assert len(violations) == 1
