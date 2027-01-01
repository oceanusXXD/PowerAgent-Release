"""Abstract TCAD backend interface and data types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class Topology:
    """A device topology with its associated parameter space."""
    name: str
    type_id: str
    voltage_class: str
    param_names: List[str]
    param_bounds: Dict[str, Tuple[float, float]]
    structural_parameters: Dict[str, Any] = field(default_factory=dict)
    structural_signature: str = ""
    structure_spec: Dict[str, Any] = field(default_factory=dict)
    param_units: Dict[str, str] = field(default_factory=dict)
    bo_config: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return len(self.param_names)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type_id": self.type_id,
            "voltage_class": self.voltage_class,
            "param_names": list(self.param_names),
            "param_bounds": dict(self.param_bounds),
            "structural_parameters": dict(self.structural_parameters),
            "structural_signature": self.structural_signature,
            "structure_spec": dict(self.structure_spec),
            "param_units": dict(self.param_units),
            "bo_config": dict(self.bo_config),
        }


@dataclass
class SimResult:
    """Result from a single TCAD simulation."""
    params: Dict[str, float]
    bv: float
    rsp: float
    fom: float
    efield_profile: List[float] = field(default_factory=list)
    efield_peak: float = 0.0
    feasible: bool = True
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "BV": round(self.bv, 3),
            "Rsp": round(self.rsp, 4),
            "FOM": round(self.fom, 3),
            "E_peak": round(self.efield_peak, 4),
            "feasible": self.feasible,
        }


@dataclass
class Constraints:
    """Design constraints for optimization."""
    bv_min: float
    voltage_class: str
    additional: Dict[str, Any] = field(default_factory=dict)


class TCADBackend(ABC):
    """Abstract TCAD simulation backend."""

    @abstractmethod
    def get_topology(self, type_id: str, voltage_class: str) -> Topology:
        """Return a topology definition for the given type and voltage class."""

    @abstractmethod
    def run(self, topology: Topology, params: Dict[str, float]) -> SimResult:
        """Execute one simulation and return the result."""

    @abstractmethod
    def available_topologies(self, voltage_class: str) -> List[str]:
        """Return list of available topology type_ids for a voltage class."""
