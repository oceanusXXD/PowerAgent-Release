"""Mechanical Engineering 10-bar Planar Truss Topology & Sizing Optimization (2D FEM).

Exact linear-elastic 2D truss stiffness matrix solver with removable structural members
(heterogeneous dimensions 6D-10D). Objective: maximize -weight subject to stress and
nodal displacement constraints.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple
import numpy as np

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


# Standard 10-bar cantilever truss geometry (inches)
_NODES_IN = np.array([
    [720.0, 360.0],  # 0: Node 1
    [720.0, 0.0],    # 1: Node 2
    [360.0, 360.0],  # 2: Node 3
    [360.0, 0.0],    # 3: Node 4
    [0.0, 360.0],    # 4: Node 5 (fixed)
    [0.0, 0.0],      # 5: Node 6 (fixed)
], dtype=float)

# 10 bars as (node_i, node_j) 0-indexed
_BARS: Tuple[Tuple[int, int], ...] = (
    (4, 2),  # Bar 1: top left
    (2, 0),  # Bar 2: top right
    (5, 3),  # Bar 3: bottom left
    (3, 1),  # Bar 4: bottom right
    (2, 3),  # Bar 5: mid vertical
    (0, 1),  # Bar 6: right vertical
    (4, 3),  # Bar 7: left diag down
    (5, 2),  # Bar 8: left diag up
    (2, 1),  # Bar 9: right diag down
    (3, 0),  # Bar 10: right diag up
)

# Material: Aluminum (E = 10^7 psi, rho = 0.1 lb/in^3, sigma_max = 25000 psi, u_max = 2.0 in)
_E_PSI = 1.0e7
_RHO_LB_IN3 = 0.1
_SIGMA_MAX_PSI = 25000.0
_U_MAX_IN = 2.0


def solve_truss_fem(active_bars: Sequence[int], areas_in2: Sequence[float]) -> Dict[str, object]:
    """Assemble and solve global 2D truss stiffness system K u = F."""
    n_dof = 12
    K = np.zeros((n_dof, n_dof), dtype=float)
    lengths: List[float] = []
    cos_sin: List[Tuple[float, float]] = []

    for bar_idx, area in zip(active_bars, areas_in2):
        ni, nj = _BARS[bar_idx]
        dx = _NODES_IN[nj, 0] - _NODES_IN[ni, 0]
        dy = _NODES_IN[nj, 1] - _NODES_IN[ni, 1]
        L = float(np.hypot(dx, dy))
        c, s = dx / L, dy / L
        lengths.append(L)
        cos_sin.append((c, s))
        k_val = (_E_PSI * float(area)) / L
        k_local = k_val * np.array([
            [c * c, c * s, -c * c, -c * s],
            [c * s, s * s, -c * s, -s * s],
            [-c * c, -c * s, c * c, c * s],
            [-c * s, -s * s, c * s, s * s],
        ])
        dofs = [2 * ni, 2 * ni + 1, 2 * nj, 2 * nj + 1]
        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k_local[a, b]

    # Downward loads P = -100,000 lb at Node 2 (idx 1) and Node 4 (idx 3)
    F = np.zeros(n_dof, dtype=float)
    F[2 * 1 + 1] = -100000.0
    F[2 * 3 + 1] = -100000.0

    # Free DOFs: nodes 0, 1, 2, 3 (DOFs 0..7); nodes 4, 5 fixed
    free = list(range(8))
    K_ff = K[np.ix_(free, free)]
    if np.linalg.cond(K_ff) > 1e12:
        return {"singular": True}
    u = np.zeros(n_dof, dtype=float)
    u[free] = np.linalg.solve(K_ff, F[free])

    stresses: List[float] = []
    weight = 0.0
    for (bar_idx, area), L, (c, s) in zip(zip(active_bars, areas_in2), lengths, cos_sin):
        ni, nj = _BARS[bar_idx]
        du = (u[2 * nj] - u[2 * ni]) * c + (u[2 * nj + 1] - u[2 * ni + 1]) * s
        sigma = (_E_PSI / L) * du
        stresses.append(float(abs(sigma)))
        weight += _RHO_LB_IN3 * float(area) * L

    max_stress = max(stresses) if stresses else float("inf")
    max_disp = float(np.max(np.abs(u[free])))
    feasible = (max_stress <= _SIGMA_MAX_PSI) and (max_disp <= _U_MAX_IN)
    return {
        "singular": False,
        "weight_lb": float(weight),
        "stresses_psi": stresses,
        "stress_utilization": [s / _SIGMA_MAX_PSI for s in stresses],
        "max_stress_psi": float(max_stress),
        "max_disp_in": max_disp,
        "feasible": feasible,
    }


class TrussTopologyDomain(DomainAdapter):
    """10-bar planar truss topology & continuous cross-sectional area sizing."""

    spec = DomainSpec(
        name="truss_10bar",
        objective_name="NegWeight_lb",
        objective_direction="maximize",
        domain_knowledge=(
            "You support planar 10-bar cantilever truss topology and sizing optimization. "
            "Removing lightly stressed redundant members (e.g., bar 5, bar 6, or opposing right diagonals) "
            "reduces structural weight and search dimensionality, while primary tension/compression chords "
            "(bars 1, 3, 7, 8, 9) govern tip deflection (<= 2.0 in) and stress (<= 25,000 psi)."
        ),
        diagnostic_description="Per-member stress utilization ratios and maximum nodal deflection.",
        operators=("remove_bar", "restore_bar"),
        homogeneous_dimension=False,
    )

    def candidate_topologies(self) -> List[Topology]:
        configs = [
            ("Full-10Bar", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            ("9Bar-NoMidVert", [0, 1, 2, 3, 5, 6, 7, 8, 9]),
            ("8Bar-NoVert5-NoDiag10", [0, 1, 2, 3, 5, 6, 7, 8]),
            ("8Bar-NoVert5-NoDiag9", [0, 1, 2, 3, 5, 6, 7, 9]),
            ("7Bar-PrunedTruss", [0, 1, 2, 3, 5, 7, 8]),
        ]
        topologies: List[Topology] = []
        for tid, bars in configs:
            bounds = {f"A_bar{b + 1}": (0.1, 35.0) for b in bars}
            units = {k: "in^2" for k in bounds}
            topologies.append(
                make_domain_topology(
                    name=f"Truss-{tid}",
                    type_id=tid,
                    domain_name="truss_10bar",
                    param_bounds=bounds,
                    param_units=units,
                    structural_parameters={"active_bars": bars},
                )
            )
        return topologies

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        bars = list(topology.structural_parameters["active_bars"])
        areas = [float(params[name]) for name in topology.param_names]
        res = solve_truss_fem(bars, areas)
        if res.get("singular"):
            return SimResult(
                params={k: float(v) for k, v in params.items()},
                bv=0.0,
                rsp=0.0,
                fom=float("nan"),
                feasible=False,
                diagnostics={"singular_stiffness": True},
            )
        weight = float(res["weight_lb"])
        util = [round(float(v), 4) for v in res["stress_utilization"]]
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=0.0,
            fom=-weight,
            efield_profile=util,
            efield_peak=float(max(util)),
            feasible=bool(res["feasible"]),
            diagnostics={
                "weight_lb": weight,
                "max_stress_psi": float(res["max_stress_psi"]),
                "max_disp_in": float(res["max_disp_in"]),
                "stress_utilization": util,
                "n_bars": len(bars),
            },
        )
