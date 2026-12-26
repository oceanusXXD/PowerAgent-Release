"""Compatibility exports for canonical optimization history records."""

from .workspace_adapter import Observation, OptimizationHistory

OptHistory = OptimizationHistory

__all__ = ["Observation", "OptimizationHistory", "OptHistory"]
