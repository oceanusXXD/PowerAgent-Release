"""Cross-domain heterogeneous design space benchmarks for generalized PowerAgent."""

from .base import DomainAdapter, DomainSpec, make_domain_topology
from .chemistry_reaction import SummitReactionDomain
from .ecological_ode import HareLynxODEDomain
from .ml_hpo import YAHPOStyleMLDomain
from .optical_multilayer import OpticalMultilayerDomain
from .analog_opamp import AnalogOpAmpDomain
from .automl_digits import AutoMLDigitsDomain
from .optical_wide_angle import WideAngleOpticalDomain
from .truss_topology import TrussTopologyDomain

DOMAIN_REGISTRY = {
    "optical_absorber": lambda: OpticalMultilayerDomain(task="absorber"),
    "optical_filter": lambda: OpticalMultilayerDomain(task="filter"),
    "ml_hpo_breast_cancer": lambda: YAHPOStyleMLDomain(dataset="breast_cancer"),
    "ml_hpo_wine": lambda: YAHPOStyleMLDomain(dataset="wine"),
    "ml_hpo_digits": lambda: YAHPOStyleMLDomain(dataset="digits"),
    "chemistry_cross_coupling": lambda: SummitReactionDomain(),
    "ecological_hare_lynx": lambda: HareLynxODEDomain(),
    "truss_10bar": lambda: TrussTopologyDomain(),
    "optical_wide_angle_tmm": lambda: WideAngleOpticalDomain(),
    "analog_opamp_circuit": lambda: AnalogOpAmpDomain(),
    "automl_digits_3fold": lambda: AutoMLDigitsDomain(),
}

__all__ = [
    "DOMAIN_REGISTRY",
    "DomainAdapter",
    "DomainSpec",
    "HareLynxODEDomain",
    "OpticalMultilayerDomain",
    "SummitReactionDomain",
    "TrussTopologyDomain",
    "YAHPOStyleMLDomain",
    "make_domain_topology",
]
