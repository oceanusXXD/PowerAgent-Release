"""Optical Multilayer Thin-Film Design benchmark via Transfer Matrix Method (TMM).

Evaluates stratified optical stacks (Air -> layers -> Cr/Si substrate) over 400-2000 nm
using exact normal-incidence 2x2 characteristic transfer matrices.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple
import numpy as np

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


# Complex refractive indices n(lambda) + i*k(lambda) (approximate dispersive models, 400-2000 nm)
def _refractive_index(material: str, wl_nm: np.ndarray) -> np.ndarray:
    wl_um = wl_nm / 1000.0
    m = material.upper()
    if m == "AIR":
        return np.ones_like(wl_um, dtype=np.complex128)
    if m == "SIO2":
        n = 1.45 + 0.0035 / (wl_um**2)
        return n.astype(np.complex128)
    if m == "MGF2":
        n = 1.375 + 0.0025 / (wl_um**2)
        return n.astype(np.complex128)
    if m == "TIO2":
        n = 2.25 + 0.045 / (wl_um**2)
        return n.astype(np.complex128)
    if m == "SI":
        n = 3.45 + 0.12 / (wl_um**2)
        k = 0.08 * np.exp(-((wl_um - 0.45) / 0.28) ** 2) + 0.002
        return (n + 1j * k).astype(np.complex128)
    if m == "GE":
        n = 4.05 + 0.18 / (wl_um**2)
        k = 0.55 * np.exp(-((wl_um - 0.65) / 0.65) ** 2) + 0.05
        return (n + 1j * k).astype(np.complex128)
    if m == "TI":
        n = 2.1 + 1.4 * wl_um
        k = 2.8 + 1.5 * wl_um
        return (n + 1j * k).astype(np.complex128)
    if m == "CR":
        n = 2.6 + 1.1 * wl_um
        k = 3.4 + 1.8 * wl_um
        return (n + 1j * k).astype(np.complex128)
    raise ValueError(f"unknown_optical_material:{material}")


def tmm_spectrum(
    materials: Sequence[str],
    thicknesses_nm: Sequence[float],
    wl_nm: np.ndarray,
    substrate: str = "Cr",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact normal-incidence reflectance R, transmittance T, absorption A."""
    n0 = _refractive_index("Air", wl_nm)
    ns = _refractive_index(substrate, wl_nm)
    n_wl = wl_nm.size

    m00 = np.ones(n_wl, dtype=np.complex128)
    m01 = np.zeros(n_wl, dtype=np.complex128)
    m10 = np.zeros(n_wl, dtype=np.complex128)
    m11 = np.ones(n_wl, dtype=np.complex128)

    for mat, d_nm in zip(materials, thicknesses_nm):
        nj = _refractive_index(mat, wl_nm)
        delta = 2.0 * np.pi * nj * float(d_nm) / wl_nm
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)
        a00 = cos_d
        a01 = -1j * sin_d / nj
        a10 = -1j * nj * sin_d
        a11 = cos_d
        n00 = m00 * a00 + m01 * a10
        n01 = m00 * a01 + m01 * a11
        n10 = m10 * a00 + m11 * a10
        n11 = m10 * a01 + m11 * a11
        m00, m01, m10, m11 = n00, n01, n10, n11

    denom = (m00 + m01 * ns) * n0 + (m10 + m11 * ns)
    num_r = (m00 + m01 * ns) * n0 - (m10 + m11 * ns)
    r = num_r / denom
    t = (2.0 * n0) / denom
    R = np.clip(np.abs(r) ** 2, 0.0, 1.0)
    T = np.clip((np.real(ns) / np.real(n0)) * (np.abs(t) ** 2), 0.0, 1.0)
    A = np.clip(1.0 - R - T, 0.0, 1.0)
    return R, T, A


DEFAULT_OPTICAL_STACKS: List[Tuple[str, Tuple[str, ...]]] = [
    ("3L_SiO2_TiO2_Ti", ("SiO2", "TiO2", "Ti")),
    ("4L_SiO2_TiO2_Ge_Ti", ("SiO2", "TiO2", "Ge", "Ti")),
    ("5L_MgF2_SiO2_TiO2_Ge_Ti", ("MgF2", "SiO2", "TiO2", "Ge", "Ti")),
    ("6L_MgF2_TiO2_Si_Ge_Ti_SiO2", ("MgF2", "TiO2", "Si", "Ge", "Ti", "SiO2")),
    ("8L_Grad_Dielectric_Metal", ("MgF2", "SiO2", "TiO2", "Si", "Ge", "Ti", "SiO2", "Ge")),
]


class OpticalMultilayerDomain(DomainAdapter):
    """Variable-layer optical multilayer thin-film design (TMM physics)."""

    spec = DomainSpec(
        name="optical_multilayer",
        objective_name="MeanAbsorption_or_NegFilterRMSE",
        objective_direction="maximize",
        domain_knowledge=(
            "You support optical multilayer thin-film design via Transfer Matrix Method (TMM). "
            "Top low-index dielectric layers (MgF2, SiO2) provide anti-reflection impedance matching "
            "to air, high-index spacers (TiO2, Si) create Fabry-Perot interference resonances, and "
            "lossy semiconductor/metal layers (Ge, Ti, Cr) absorb broadband radiation. "
            "Sharp reflection peaks in the diagnostic spectrum indicate destructive interference mismatch "
            "or insufficient layer count for broadband coverage."
        ),
        diagnostic_description="32-point absorption/transmission spectrum over 400-2000 nm and peak reflectance band.",
        operators=("add_layer", "remove_layer", "replace_material"),
        homogeneous_dimension=False,
    )

    def __init__(
        self,
        *,
        task: str = "absorber",
        n_wavelengths: int = 32,
        thickness_bounds_nm: Tuple[float, float] = (5.0, 300.0),
    ) -> None:
        super().__init__()
        if task not in {"absorber", "filter"}:
            raise ValueError(f"unknown_optical_task:{task}")
        self.task = task
        self.wl_nm = np.linspace(400.0, 2000.0, n_wavelengths)
        self.thickness_bounds_nm = thickness_bounds_nm
        self.substrate = "Cr" if task == "absorber" else "SiO2"
        # Bandpass target centered at 1000 nm for filter task
        self.target_T = np.exp(-0.5 * ((self.wl_nm - 1000.0) / 180.0) ** 2)

    def candidate_topologies(self) -> List[Topology]:
        topologies: List[Topology] = []
        for stack_id, materials in DEFAULT_OPTICAL_STACKS:
            bounds = {
                f"d{i + 1}_{mat}_nm": self.thickness_bounds_nm
                for i, mat in enumerate(materials)
            }
            units = {k: "nm" for k in bounds}
            topologies.append(
                make_domain_topology(
                    name=f"OpticalStack-{stack_id}",
                    type_id=stack_id,
                    domain_name=f"optical_{self.task}",
                    param_bounds=bounds,
                    param_units=units,
                    structural_parameters={"materials": list(materials), "n_layers": len(materials)},
                    structure_spec={"materials": list(materials), "substrate": self.substrate},
                )
            )
        return topologies

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        materials = list(topology.structural_parameters["materials"])
        thicknesses = [float(params[name]) for name in topology.param_names]
        R, T, A = tmm_spectrum(materials, thicknesses, self.wl_nm, substrate=self.substrate)
        if self.task == "absorber":
            objective = float(np.mean(A))
            spectrum = [round(float(v), 4) for v in A]
            worst_idx = int(np.argmin(A))
            diagnostics = {
                "mean_absorption": objective,
                "min_absorption": float(np.min(A)),
                "worst_wavelength_nm": float(self.wl_nm[worst_idx]),
                "mean_reflectance": float(np.mean(R)),
                "total_thickness_nm": float(sum(thicknesses)),
                "n_layers": len(materials),
            }
        else:
            rmse = float(np.sqrt(np.mean((T - self.target_T) ** 2)))
            objective = -rmse
            spectrum = [round(float(v), 4) for v in T]
            worst_idx = int(np.argmax(np.abs(T - self.target_T)))
            diagnostics = {
                "filter_rmse": rmse,
                "max_abs_error": float(np.max(np.abs(T - self.target_T))),
                "worst_wavelength_nm": float(self.wl_nm[worst_idx]),
                "total_thickness_nm": float(sum(thicknesses)),
                "n_layers": len(materials),
            }
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=0.0,
            fom=objective,
            efield_profile=spectrum,
            efield_peak=float(np.max(R)),
            feasible=True,
            diagnostics=diagnostics,
        )
