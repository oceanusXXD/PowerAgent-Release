"""Public CLI contract tests; no network or real simulator is invoked."""

from pathlib import Path

from run_sentaurus_topology_loop import (
    DEFAULT_ENV_FILE,
    VOLTAGE_BV_MIN,
    parse_args,
)
from poweragent.config import load_config


def test_cli_defaults_match_the_paper_protocol():
    args = parse_args([])
    assert args.total_budget == 150
    assert args.n_brief == 30
    assert args.n_full_min == 30
    assert args.n_init == 5
    assert args.voltage_class == "120V"
    assert args.bv_min is None
    assert args.sentaurus_python is None
    assert args.env_file == DEFAULT_ENV_FILE
    assert args.env_file == Path(__file__).resolve().parents[1] / ".env"
    assert VOLTAGE_BV_MIN == {
        "12V": 12.0,
        "48V": 48.0,
        "120V": 120.0,
        "200V": 200.0,
    }


def test_voltage_class_choices_are_the_four_paper_cases():
    for voltage_class in ("12V", "48V", "120V", "200V"):
        assert parse_args(["--voltage-class", voltage_class]).voltage_class == voltage_class


def test_checked_in_configuration_is_the_paper_sentaurus_protocol():
    config = load_config()
    assert config["run"]["mode"] == "sentaurus_topology_loop"
    assert config["run"]["voltage_class"] == "120V"
    assert config["budget"] == {
        "N_max": 150,
        "n_brief": 30,
        "n_full_min": 30,
    }
    assert config["optimizer"]["n_init_per_topology"] == 5
    assert config["simulator"]["backend"] == "sentaurus"
    assert config["simulator"]["release"] == "W-2024.09-SP1"
    assert config["outer_policy"]["final_selection"] == "last_in_loop_d1"
    assert config["outer_policy"]["topology_exploration_enabled"] is True
