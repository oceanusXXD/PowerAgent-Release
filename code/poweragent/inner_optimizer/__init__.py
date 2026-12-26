"""Thin imports for the canonical optimizer owned by ``optimization``."""

from .workspace_adapter import (
    AF_NAMES,
    AcquisitionSelector,
    CandidateReranker,
    GPModel,
    Observation,
    OptimizationHistory,
    POLICY_NAMES,
    PLMABO,
    PaperOptimizer,
    compute_acquisition,
)

OptHistory = OptimizationHistory
compute_af = compute_acquisition

__all__ = [
    "AF_NAMES",
    "AcquisitionSelector",
    "CandidateReranker",
    "GPModel",
    "Observation",
    "OptHistory",
    "OptimizationHistory",
    "POLICY_NAMES",
    "PLMABO",
    "PaperOptimizer",
    "compute_acquisition",
    "compute_af",
]
