"""Summit BaumgartnerCrossCoupling-compatible chemical reaction optimization benchmark.

Homogeneous-dimension control benchmark: 3 catalysts x 4 bases = 12 discrete structures,
each sharing the same 3D continuous space (residence_time_s, temperature_C, base_equiv).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Tuple
import numpy as np

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


CATALYSTS = ("tBuXPhos", "tBuBrettPhos", "AlPhos")
BASES = ("TEA", "TMG", "BTMG", "DBU")

# Physically grounded kinetic/cost parameters for the 12 catalyst-base pairs
_REACTION_PARAMS: Dict[Tuple[str, str], Dict[str, float]] = {
    ("tBuXPhos", "TEA"): {"max_y": 0.42, "t_opt": 420.0, "T_opt": 95.0, "b_opt": 1.8, "cost": 1.0},
    ("tBuXPhos", "TMG"): {"max_y": 0.65, "t_opt": 360.0, "T_opt": 88.0, "b_opt": 1.6, "cost": 1.2},
    ("tBuXPhos", "BTMG"): {"max_y": 0.78, "t_opt": 280.0, "T_opt": 80.0, "b_opt": 1.5, "cost": 1.5},
    ("tBuXPhos", "DBU"): {"max_y": 0.71, "t_opt": 300.0, "T_opt": 84.0, "b_opt": 1.4, "cost": 1.3},
    ("tBuBrettPhos", "TEA"): {"max_y": 0.51, "t_opt": 400.0, "T_opt": 92.0, "b_opt": 1.9, "cost": 1.3},
    ("tBuBrettPhos", "TMG"): {"max_y": 0.76, "t_opt": 310.0, "T_opt": 82.0, "b_opt": 1.7, "cost": 1.5},
    ("tBuBrettPhos", "BTMG"): {"max_y": 0.89, "t_opt": 240.0, "T_opt": 76.0, "b_opt": 1.55, "cost": 1.8},
    ("tBuBrettPhos", "DBU"): {"max_y": 0.84, "t_opt": 260.0, "T_opt": 78.0, "b_opt": 1.45, "cost": 1.6},
    ("AlPhos", "TEA"): {"max_y": 0.58, "t_opt": 350.0, "T_opt": 90.0, "b_opt": 1.8, "cost": 2.0},
    ("AlPhos", "TMG"): {"max_y": 0.83, "t_opt": 250.0, "T_opt": 75.0, "b_opt": 1.6, "cost": 2.2},
    ("AlPhos", "BTMG"): {"max_y": 0.96, "t_opt": 180.0, "T_opt": 68.0, "b_opt": 1.4, "cost": 2.5},
    ("AlPhos", "DBU"): {"max_y": 0.92, "t_opt": 210.0, "T_opt": 72.0, "b_opt": 1.35, "cost": 2.3},
}


class SummitReactionDomain(DomainAdapter):
    """Cross-coupling chemical reaction optimization (homogeneous 3D control)."""

    spec = DomainSpec(
        name="chemistry_cross_coupling",
        objective_name="ReactionYield",
        objective_direction="maximize",
        domain_knowledge=(
            "You support Pd-catalyzed C-N cross-coupling reaction optimization. "
            "Bulky biaryl phosphine ligands (AlPhos > tBuBrettPhos > tBuXPhos) accelerate oxidative addition "
            "and reductive elimination at lower temperatures. Stronger soluble organic bases (BTMG, DBU) "
            "promote deprotonation faster than TEA, but excessive temperature or residence time causes "
            "catalyst deactivation and side-product formation."
        ),
        diagnostic_description="Conversion, selectivity, thermal degradation index, and reagent cost.",
        operators=("switch_catalyst", "switch_base"),
        homogeneous_dimension=True,
    )

    def __init__(self, *, subset_pairs: int = 6) -> None:
        super().__init__()
        self.subset_pairs = subset_pairs

    def candidate_topologies(self) -> List[Topology]:
        pairs = [
            ("tBuXPhos", "TEA"),
            ("tBuXPhos", "BTMG"),
            ("tBuBrettPhos", "TMG"),
            ("tBuBrettPhos", "BTMG"),
            ("AlPhos", "DBU"),
            ("AlPhos", "BTMG"),
        ]
        if self.subset_pairs > len(pairs):
            pairs = [(c, b) for c in CATALYSTS for b in BASES][: self.subset_pairs]
        else:
            pairs = pairs[: self.subset_pairs]
        topologies: List[Topology] = []
        for cat, base in pairs:
            topologies.append(
                make_domain_topology(
                    name=f"Rxn-{cat}-{base}",
                    type_id=f"{cat}_{base}",
                    domain_name="chemistry_cross_coupling",
                    param_bounds={
                        "residence_time_s": (60.0, 600.0),
                        "temperature_C": (30.0, 110.0),
                        "base_equiv": (1.0, 2.5),
                    },
                    param_units={
                        "residence_time_s": "s",
                        "temperature_C": "C",
                        "base_equiv": "equiv",
                    },
                    structural_parameters={"catalyst": cat, "base": base},
                )
            )
        return topologies

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        cat = str(topology.structural_parameters["catalyst"])
        base = str(topology.structural_parameters["base"])
        cfg = _REACTION_PARAMS[(cat, base)]
        t_res = float(params["residence_time_s"])
        temp = float(params["temperature_C"])
        b_eq = float(params["base_equiv"])

        # Coupled kinetic conversion + thermal degradation model
        dt = (t_res - cfg["t_opt"]) / 180.0
        dT = (temp - cfg["T_opt"]) / 24.0
        db = (b_eq - cfg["b_opt"]) / 0.55
        conversion = 1.0 - np.exp(-max(0.05, 1.8 * (t_res / cfg["t_opt"]) * np.exp(0.025 * (temp - cfg["T_opt"]))))
        degradation = 1.0 - np.exp(-0.22 * max(0.0, dT) ** 2 - 0.12 * max(0.0, dt) ** 2)
        selectivity = float(np.clip(np.exp(-0.35 * (dt**2 + dT**2 + 0.8 * db**2)) * (1.0 - 0.5 * degradation), 0.0, 1.0))
        rxn_yield = float(np.clip(cfg["max_y"] * conversion * selectivity, 0.0, 1.0))
        cost = float(cfg["cost"] * (0.7 + 0.25 * b_eq))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=0.0,
            fom=rxn_yield,
            efield_profile=[round(conversion, 4), round(selectivity, 4), round(degradation, 4)],
            efield_peak=degradation,
            feasible=True,
            diagnostics={
                "catalyst": cat,
                "base": base,
                "yield": rxn_yield,
                "conversion": float(conversion),
                "selectivity": selectivity,
                "degradation": float(degradation),
                "cost_index": cost,
            },
        )
