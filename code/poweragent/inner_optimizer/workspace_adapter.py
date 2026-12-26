"""Import the canonical paper optimizer from the in-repository algorithm module.

``optimization`` owns every BO policy and algorithm implementation. This
module is the single, explicit package boundary used by ``poweragent``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys


AGENT_CODE_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_REPOSITORY_ROOT = AGENT_CODE_ROOT / "optimization"

if not CANONICAL_REPOSITORY_ROOT.is_dir():
    raise ImportError(
        "canonical_optimizer_repository_not_found:"
        f"{CANONICAL_REPOSITORY_ROOT}"
    )

canonical_path = str(CANONICAL_REPOSITORY_ROOT)
if canonical_path not in sys.path:
    sys.path.insert(0, canonical_path)

_canonical = importlib.import_module("LLM_BO.paper_optimizers")
CANONICAL_MODULE_PATH = Path(_canonical.__file__).resolve()

PaperOptimizer = _canonical.PaperOptimizer
PLMABO = _canonical.PLMABO
OptimizationHistory = _canonical.OptimizationHistory
Observation = _canonical.Observation
AF_NAMES = _canonical.AF_NAMES
POLICY_NAMES = _canonical.POLICY_NAMES
GPModel = _canonical.GPModel
compute_acquisition = _canonical.compute_acquisition
AcquisitionSelector = _canonical.AcquisitionSelector
CandidateReranker = _canonical.CandidateReranker

__all__ = [
    "AF_NAMES",
    "AcquisitionSelector",
    "CANONICAL_MODULE_PATH",
    "CANONICAL_REPOSITORY_ROOT",
    "CandidateReranker",
    "GPModel",
    "Observation",
    "OptimizationHistory",
    "POLICY_NAMES",
    "PLMABO",
    "PaperOptimizer",
    "compute_acquisition",
]
