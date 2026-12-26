"""Omnidirectional TE/TM oblique-incidence multilayer optical absorber (200 wavelengths x 4 angles x 2 pol)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology
from .optical_multilayer import _refractive_index, DEFAULT_OPTICAL_STACKS


def _fresnel_tmm_absorption_angle(
    materials: List[str],
    thicknesses_nm: List[float],
    wavelengths_nm: np.ndarray,
    theta0_rad: float,
    polarization: str = "TE",
) -> np.ndarray:
    """Exact oblique-incidence Fresnel TMM for TE or TM polarization on Cr substrate."""
    n0 = 1.0 + 0.0j
    n_sub = _refractive_index("Cr", wavelengths_nm)
    sin_t0 = math.sin(theta0_rad)
    cos_t0 = math.cos(theta0_rad)

    m00 = np.ones_like(wavelengths_nm, dtype=np.complex128)
    m01 = np.zeros_like(wavelengths_nm, dtype=np.complex128)
    m10 = np.zeros_like(wavelengths_nm, dtype=np.complex128)
    m11 = np.ones_like(wavelengths_nm, dtype=np.complex128)

    for mat, d_nm in zip(materials, thicknesses_nm):
        nj = _refractive_index(mat, wavelengths_nm)
        cos_tj = np.sqrt(1.0 - (n0 * sin_t0 / nj) ** 2 + 0j)
        # Ensure physically decaying wave branch
        cos_tj = np.where(np.imag(nj * cos_tj) < 0, -cos_tj, cos_tj)
        delta = 2.0 * np.pi * nj * cos_tj * d_nm / wavelengths_nm
        qj = (nj * cos_tj) if polarization == "TE" else (nj / np.where(np.abs(cos_tj) < 1e-12, 1e-12, cos_tj))
        cd = np.cos(delta)
        sd = np.sin(delta)
        a00, a01 = cd, -1j * sd / qj
        a10, a11 = -1j * qj * sd, cd
        n00 = m00 * a00 + m01 * a10
        n01 = m00 * a01 + m01 * a11
        n10 = m10 * a00 + m11 * a10
        n11 = m10 * a01 + m11 * a11
        m00, m01, m10, m11 = n00, n01, n10, n11

    cos_ts = np.sqrt(1.0 - (n0 * sin_t0 / n_sub) ** 2 + 0j)
    cos_ts = np.where(np.imag(n_sub * cos_ts) < 0, -cos_ts, cos_ts)
    q0 = (n0 * cos_t0) if polarization == "TE" else (n0 / cos_t0)
    qs = (n_sub * cos_ts) if polarization == "TE" else (n_sub / np.where(np.abs(cos_ts) < 1e-12, 1e-12, cos_ts))

    num = (m00 + m01 * qs) * q0 - (m10 + m11 * qs)
    den = (m00 + m01 * qs) * q0 + (m10 + m11 * qs)
    r = num / np.where(np.abs(den) < 1e-18, 1e-18, den)
    R = np.clip(np.abs(r) ** 2, 0.0, 1.0)
    return 1.0 - R


class WideAngleOpticalDomain(DomainAdapter):
    """Engineering-grade omnidirectional TE/TM broadband absorber (4 angles x 2 pol x 200 wavelengths)."""

    def __init__(self, n_wavelengths: int = 200) -> None:
        self.wavelengths_nm = np.linspace(400.0, 2000.0, n_wavelengths)
        self.angles_deg = (0.0, 30.0, 45.0, 60.0)
        super().__init__()
        self.spec = DomainSpec(
            name="optical_wide_angle_tmm",
            objective_name="Wide-Angle TE/TM Absorption",
            objective_direction="maximize",
            domain_knowledge="Omnidirectional oblique-incidence (0/30/45/60 deg) TE/TM Fresnel TMM multilayer absorber on Cr substrate.",
            diagnostic_description="Per-angle and TE/TM polarization absorption breakdown.",
        )

    def candidate_topologies(self) -> List[Any]:
        topos = []
        for stack_id, mats in DEFAULT_OPTICAL_STACKS:
            bounds = {f"d_{i+1}_{m}": (10.0, 300.0) for i, m in enumerate(mats)}
            topos.append(
                make_domain_topology(
                    name=f"WideAngle-{stack_id}",
                    type_id=stack_id,
                    domain_name=self.spec.name,
                    param_bounds=bounds,
                    param_units={k: "nm" for k in bounds},
                    structure_spec={"materials": list(mats), "angles_deg": list(self.angles_deg)},
                )
            )
        return topos

    def evaluate(self, topology: Any, params: Mapping[str, float]) -> Dict[str, Any]:
        mats = list(topology.structure_spec["materials"])
        d_list = [float(params[f"d_{i+1}_{m}"]) for i, m in enumerate(mats)]
        per_angle = {}
        te_vals, tm_vals = [], []
        for ang in self.angles_deg:
            rad = math.radians(ang)
            a_te = float(np.mean(_fresnel_tmm_absorption_angle(mats, d_list, self.wavelengths_nm, rad, "TE")))
            a_tm = float(np.mean(_fresnel_tmm_absorption_angle(mats, d_list, self.wavelengths_nm, rad, "TM")))
            per_angle[f"abs_{int(ang)}deg"] = round(0.5 * (a_te + a_tm), 4)
            te_vals.append(a_te)
            tm_vals.append(a_tm)
        obj = float(0.5 * (np.mean(te_vals) + np.mean(tm_vals)))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=0.0,
            rsp=0.0,
            fom=obj,
            efield_profile=[per_angle[f"abs_{int(a)}deg"] for a in self.angles_deg],
            efield_peak=float(per_angle["abs_0deg"] - per_angle["abs_60deg"]),
            feasible=bool(math.isfinite(obj)),
            diagnostics={
                **per_angle,
                "te_mean": round(float(np.mean(te_vals)), 4),
                "tm_mean": round(float(np.mean(tm_vals)), 4),
                "angle_drop_0_to_60": round(per_angle["abs_0deg"] - per_angle["abs_60deg"], 4),
            },
        )
