"""Public CLI defaults for the paper Sentaurus topology loop."""

from run_sentaurus_topology_loop import parse_args


def test_topology_cli_defaults_to_the_paper_protocol():
    args = parse_args([])
    assert args.total_budget == 150
    assert args.n_brief == 30
    assert args.n_full_min == 30
    assert args.n_init == 5
    assert args.voltage_class == "120V"


def test_topology_cli_exposes_deterministic_evidence_mode():
    assert parse_args(["--deterministic"]).deterministic is True
