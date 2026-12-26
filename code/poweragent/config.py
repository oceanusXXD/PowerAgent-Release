"""Configuration loading and validation."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str = None) -> Dict[str, Any]:
    if config_path is None:
        config_path = os.environ.get(
            "POWERAGENT_CONFIG",
            str(Path(__file__).parent.parent / "config.yaml"),
        )
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    _validate(cfg)
    return cfg


def _validate(cfg: Dict[str, Any]):
    budget = cfg.get("budget", {})
    assert budget.get("N_max") == 150
    assert budget.get("n_brief") == 30
    assert budget.get("n_full_min") == 30
    assert budget["n_brief"] + budget["n_full_min"] <= budget["N_max"]

    run = cfg.get("run", {})
    assert run.get("mode") == "sentaurus_topology_loop"
    assert run.get("voltage_class") == "120V"
    assert run.get("voltage_classes") == ["12V", "48V", "120V", "200V"]
    assert run.get("baseline_topology") == "T1/single-RESURF/no-field-plate/STI"
    simulator = cfg.get("simulator", {})
    assert simulator.get("backend") == "sentaurus"
    assert simulator.get("release") == "W-2024.09-SP1"
    assert simulator.get("python_executable_env") == "POWERAGENT_SENTAURUS_EXECUTABLE"
    assert cfg.get("optimizer", {}).get("n_init_per_topology") == 5
    assert cfg.get("outer_policy", {}).get("final_selection") == "last_in_loop_d1"
    assert cfg.get("outer_policy", {}).get("topology_exploration_enabled") is True
    cases = {item["name"]: item["bv_min_V"] for item in cfg.get("cases", [])}
    assert cases == {"12V": 12.0, "48V": 48.0, "120V": 120.0, "200V": 200.0}
