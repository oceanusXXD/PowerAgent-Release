"""Compatibility exports for the canonical acquisition implementation."""

from .workspace_adapter import AF_NAMES, compute_acquisition

compute_af = compute_acquisition

__all__ = ["AF_NAMES", "compute_acquisition", "compute_af"]
