"""Verify that every inner-optimizer compatibility module has one owner."""

from poweragent.inner_optimizer.action_a1 import AcquisitionSelector
from poweragent.inner_optimizer.action_a2 import CandidateReranker
from poweragent.inner_optimizer.gp_model import GPModel
from poweragent.inner_optimizer.history import Observation, OptHistory
from poweragent.inner_optimizer.plmabo import PLMABO, PaperOptimizer
from LLM_BO import paper_optimizers as canonical


def test_inner_optimizer_symbols_are_identity_reexports():
    assert PaperOptimizer is canonical.PaperOptimizer
    assert PLMABO is canonical.PLMABO
    assert OptHistory is canonical.OptimizationHistory
    assert Observation is canonical.Observation
    assert GPModel is canonical.GPModel
    assert AcquisitionSelector is canonical.AcquisitionSelector
    assert CandidateReranker is canonical.CandidateReranker
