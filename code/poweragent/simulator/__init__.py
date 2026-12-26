"""TCAD simulation backend abstraction."""

from pathlib import Path
from typing import Any

from .interface import Constraints, SimResult, TCADBackend, Topology


def build_backend(
    name: str = "sentaurus",
    *,
    simulator_root: str | Path | None = None,
    **kwargs: Any,
) -> TCADBackend:
    if name == "sentaurus":
        from .sentaurus_adapter import SentaurusTCAD

        return SentaurusTCAD(simulator_root, **kwargs)
    raise ValueError(f"Unknown backend: {name}")


__all__ = [
    "Constraints",
    "SimResult",
    "TCADBackend",
    "Topology",
    "build_backend",
]
