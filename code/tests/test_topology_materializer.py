"""Compositional D2 topology materialization tests."""

from poweragent.outer_agent.materialize import TopologyMaterializer
from poweragent.simulator.interface import Constraints, Topology


class Backend:
    def materialize_drift_length(
        self,
        length,
        voltage_class,
        *,
        existing_signatures,
    ):
        signature = f"drift_length_um={length:.1f}"
        if signature in existing_signatures:
            raise ValueError("duplicate_topology")
        bounds = {"doping": (1.0, 2.0)}
        return Topology(
            name=f"development LDMOS Ld={length:.1f}um",
            type_id=("SR-LDMOS" if length == 5.0 else f"SR-LDMOS-Ld{length:.1f}um"),
            voltage_class=voltage_class,
            param_names=list(bounds),
            param_bounds=bounds,
            structural_parameters={"drift_length_um": length},
            structural_signature=signature,
        )


def _parent():
    return Backend().materialize_drift_length(
        5.0,
        "80V",
        existing_signatures=(),
    )


def _resize_sketch(length=6.2):
    return {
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
        "rationale": "Address the observed field imbalance.",
        "defects_addressed": ["drain-side field concentration"],
    }


def _combined_sketch():
    return {
        "parent_type_id": "SR-LDMOS",
        "topology_name": "double RESURF with source-connected field plate",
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
            },
            {
                "operator": "add_field_plate",
                "name": "source_plate",
                "settings": {
                    "material": "metal",
                    "connection": "source",
                    "dielectric": "SiO2",
                },
                "parameter_changes": [
                    {
                        "action": "add",
                        "name": "field_plate_length_um",
                        "bounds": [0.5, 4.0],
                        "unit": "um",
                    }
                ],
            },
        ],
        "rationale": "Redistribute the surface field with two coupled controls.",
        "defects_addressed": ["localized drain-side field"],
    }


def test_resize_operator_keeps_structural_length_out_of_bo_vector():
    materializer = TopologyMaterializer(Backend())
    topology = materializer.materialize(
        _resize_sketch(),
        _parent(),
        "80V",
        Constraints(bv_min=80.0, voltage_class="80V"),
        [],
    )
    assert topology is not None
    assert topology.structural_parameters == {"drift_length_um": 6.2}
    assert "drift_length_um" not in topology.param_names
    assert topology.bo_config["parameter_order"] == ["doping"]
    assert materializer.last_record["status"] == "accepted"


def test_combined_operations_rebuild_parameter_space_and_bo_config():
    materializer = TopologyMaterializer(Backend())
    topology = materializer.materialize(
        _combined_sketch(),
        _parent(),
        "80V",
        Constraints(bv_min=80.0, voltage_class="80V"),
        [],
    )
    assert topology is not None
    assert topology.param_names == [
        "doping",
        "p_top_dose_cm2",
        "field_plate_length_um",
    ]
    assert topology.param_bounds["p_top_dose_cm2"] == (1.0e11, 5.0e12)
    assert topology.dim == 3
    assert topology.bo_config["parameter_order"] == topology.param_names
    assert topology.bo_config["dimension"] == 3
    assert [item["operator"] for item in topology.structure_spec["operations"]] == [
        "add_resurf_region",
        "add_field_plate",
    ]


def test_materializer_rejects_duplicate_without_returning_topology():
    materializer = TopologyMaterializer(Backend())
    topology = materializer.materialize(
        _resize_sketch(),
        _parent(),
        "80V",
        Constraints(bv_min=80.0, voltage_class="80V"),
        ["drift_length_um=6.2"],
    )
    assert topology is None
    assert materializer.last_record["error"] == "duplicate_topology"


def test_materializer_rejects_invalid_parameter_migration():
    materializer = TopologyMaterializer(Backend())
    sketch = _combined_sketch()
    sketch["operations"][0]["parameter_changes"][0]["action"] = "update"
    topology = materializer.materialize(
        sketch,
        _parent(),
        "80V",
        Constraints(bv_min=80.0, voltage_class="80V"),
        [],
    )
    assert topology is None
    assert materializer.last_record["error"] == "parameter_does_not_exist:p_top_dose_cm2"
