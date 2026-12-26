"""The agent project must re-export, not implement, paper acquisitions."""

from poweragent.inner_optimizer import acquisition
from poweragent.inner_optimizer.workspace_adapter import (
    CANONICAL_MODULE_PATH,
    POLICY_NAMES,
)
from LLM_BO import paper_optimizers as canonical


def test_all_paper_acquisitions_are_canonical_exports():
    assert tuple(acquisition.AF_NAMES) == (
        "EI",
        "LogEI",
        "PI",
        "UCB",
        "TS",
        "MES",
        "KG",
    )
    assert acquisition.compute_acquisition is canonical.compute_acquisition
    assert acquisition.compute_af is canonical.compute_acquisition
    assert POLICY_NAMES is canonical.POLICY_NAMES
    assert CANONICAL_MODULE_PATH.name == "paper_optimizers.py"
    assert CANONICAL_MODULE_PATH.parent.name == "LLM_BO"
