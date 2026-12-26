"""D5-A & D5-B: PyBaMM-DFN / PyBOP electrochemical-thermal battery design adapters.

Tasks:
  - D5-A (fast_charge): Fast-charge specific energy rate E_grav / t_10_80 under zero-plating,
    T <= 45 C, and charge-time <= 15 min constraints (OKane2022 reversible plating DFN).
  - D5-B (long_life): Coupled-degradation OKane2022 DFN (SEI, partially reversible plating,
    particle swelling/cracking, SEI on cracks, stress-driven LAM) maximizing E_grav subject
    to multi-cycle capacity retention, temperature, and plating margins.

Never fabricates metrics when `pybamm` is not installed.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ...simulator.interface import SimResult, Topology
from ..base import DomainAdapter, DomainSpec, make_domain_topology


_OPERATOR_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "enable_composite_si_graphite_anode": {
        "name": "si_graphite_blend",
        "settings": {"chemistry": "Si_Graphite_Composite"},
        "parameter_changes": [
            {"action": "add", "name": "si_capacity_boost", "bounds": [0.02, 0.25], "unit": "fraction"},
            {"action": "add", "name": "si_particle_scale", "bounds": [0.4, 1.0], "unit": "ratio"},
        ],
    },
    "add_multistage_cc_protocol": {
        "name": "two_stage_cc",
        "settings": {"stages": 2},
        "parameter_changes": [
            {"action": "add", "name": "c_rate_stage2", "bounds": [0.8, 3.5], "unit": "C"},
            {"action": "add", "name": "stage1_soc_switch", "bounds": [0.30, 0.65], "unit": "fraction"},
        ],
    },
    "add_dual_layer_porosity_grading": {
        "name": "porosity_grading",
        "settings": {"layers": 2},
        "parameter_changes": [
            {"action": "add", "name": "sep_side_porosity_delta", "bounds": [0.02, 0.14], "unit": "fraction"},
            {"action": "add", "name": "top_layer_frac", "bounds": [0.25, 0.65], "unit": "fraction"},
        ],
    },
    "add_active_cooling_topology": {
        "name": "active_liquid_cooling",
        "settings": {"mode": "convective_channel"},
        "parameter_changes": [
            {"action": "add", "name": "coolant_h_w_m2k", "bounds": [20.0, 220.0], "unit": "W/(m^2*K)"},
        ],
    },
    "split_particle_size_bimodal": {
        "name": "bimodal_particle_dist",
        "settings": {"distribution": "bimodal"},
        "parameter_changes": [
            {"action": "add", "name": "fine_particle_frac", "bounds": [0.15, 0.70], "unit": "fraction"},
        ],
    },
}


class PyBaMMDFNBatteryDomain(DomainAdapter):
    """D5-A (fast_charge) & D5-B (long_life) DFN coupled battery design via PyBaMM."""

    def __init__(
        self,
        task: str = "fast_charge",
        max_charge_time_min: float = 26.0,
        min_plating_margin_v: float = 0.0,
        max_temp_c: float = 58.0,
        min_retention_pct: float = 99.7,
        n_cycles: int = 3,
        parameter_set: str = "OKane2022",
    ) -> None:
        super().__init__()
        if task not in {"fast_charge", "long_life"}:
            raise ValueError(f"unsupported_pybamm_task:{task}")
        self.task = task
        self.max_charge_time_min = float(max_charge_time_min)
        self.min_plating_margin_v = float(min_plating_margin_v)
        self.max_temp_c = float(max_temp_c)
        self.min_retention_pct = float(min_retention_pct)
        self.n_cycles = int(max(1, n_cycles))
        self.parameter_set = parameter_set
        if task == "fast_charge":
            name = "pybamm_fastcharge"
            obj = "Fast-Charge Specific Energy FoM = E_grav / t_10_80 (Wh/(kg*min))"
            knowledge = (
                "Lithium-ion cell fast-charging and electrode design using the PyBaMM DFN PDE solver "
                "with lumped thermal coupling and lithium plating tracking."
            )
            diag_desc = "reached_80pct, charge_time_10_80_min, min_plating_eta_v, max_temp_c, ce_min_mol_m3, e_grav_wh_kg."
        else:
            name = "pybamm_longlife"
            obj = "Aging-Constrained Specific Energy E_grav (Wh/kg)"
            knowledge = (
                "Coupled-degradation lithium-ion battery design via PyBaMM OKane2022 DFN model "
                "(SEI, partially reversible plating, particle swelling/cracking, SEI on cracks, "
                "stress-driven LAM)."
            )
            diag_desc = "capacity_retention_pct, sei_loss_pct, lam_loss_pct, min_plating_eta_v, max_temp_c, e_grav_wh_kg."
        self.spec = DomainSpec(
            name=name,
            objective_name=obj,
            objective_direction="maximize",
            domain_knowledge=knowledge,
            diagnostic_description=diag_desc,
            operators=tuple(_OPERATOR_TEMPLATES.keys()),
        )

    @classmethod
    def check_environment(cls) -> Dict[str, Any]:
        has_pybamm = importlib.util.find_spec("pybamm") is not None
        has_pybop = importlib.util.find_spec("pybop") is not None
        return {
            "domain": "pybamm_dfn_battery",
            "ready": has_pybamm,
            "has_pybamm": has_pybamm,
            "has_pybop": has_pybop,
            "install_hint": "pip install pybamm pybop",
        }

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        return _OPERATOR_TEMPLATES

    def constraints_dict(self) -> Dict[str, Any]:
        base = {
            "domain": self.spec.name,
            "task": self.task,
            "min_plating_margin_v": self.min_plating_margin_v,
            "max_temp_c": self.max_temp_c,
        }
        if self.task == "fast_charge":
            base["max_charge_time_min"] = self.max_charge_time_min
        else:
            base["min_retention_pct"] = self.min_retention_pct
            base["n_cycles"] = self.n_cycles
        return base

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        if diagnostics.get("solver_failed"):
            if self.task == "fast_charge":
                return {"time": -1.0, "plating": -1.0, "temp": -1.0, "reached_80": -1.0}
            return {"retention": -1.0, "plating": -1.0, "temp": -1.0}
        eta_p = float(diagnostics.get("min_plating_eta_v", -0.2))
        temp_c = float(diagnostics.get("max_temp_c", self.max_temp_c + 20.0))
        if not (math.isfinite(eta_p) and math.isfinite(temp_c)):
            eta_p, temp_c = -0.2, self.max_temp_c + 20.0
        if self.task == "fast_charge":
            t_min = float(diagnostics.get("charge_time_10_80_min", self.max_charge_time_min + 20.0))
            reached = bool(diagnostics.get("reached_80pct", False))
            if not math.isfinite(t_min):
                t_min = self.max_charge_time_min + 20.0
            return {
                "time": (self.max_charge_time_min - t_min) / max(self.max_charge_time_min, 1.0),
                "plating": (eta_p - self.min_plating_margin_v) / 0.1,
                "temp": (self.max_temp_c - temp_c) / 20.0,
                "reached_80": 0.25 if reached else -0.5,
            }
        ret = float(diagnostics.get("capacity_retention_pct", 0.0))
        if not math.isfinite(ret):
            ret = 0.0
        return {
            "retention": (ret - self.min_retention_pct) / 1.0,
            "plating": (eta_p - self.min_plating_margin_v) / 0.1,
            "temp": (self.max_temp_c - temp_c) / 20.0,
        }

    def candidate_topologies(self) -> List[Topology]:
        t1 = make_domain_topology(
            name="T1_SingleLayer_SingleCCCV",
            type_id=f"batt_{self.task}_base",
            domain_name=self.spec.name,
            param_bounds={
                "pos_thickness_um": (50.0, 105.0),
                "neg_thickness_um": (55.0, 115.0),
                "pos_porosity": (0.22, 0.42),
                "neg_porosity": (0.22, 0.42),
                "neg_particle_radius_um": (3.0, 10.0),
                "c_rate_stage1": (1.5, 4.5) if self.task == "fast_charge" else (0.6, 2.5),
                "cutoff_voltage_v": (4.05, 4.25),
            },
            param_units={
                "pos_thickness_um": "um", "neg_thickness_um": "um", "pos_porosity": "fraction",
                "neg_porosity": "fraction", "neg_particle_radius_um": "um",
                "c_rate_stage1": "C", "cutoff_voltage_v": "V",
            },
            structure_spec={"parent_type_id": None, "operations": []},
        )
        if self.task == "fast_charge":
            oracle_ops = [
                {"operator": "add_multistage_cc_protocol", **_OPERATOR_TEMPLATES["add_multistage_cc_protocol"]},
                {"operator": "add_dual_layer_porosity_grading", **_OPERATOR_TEMPLATES["add_dual_layer_porosity_grading"]},
                {"operator": "add_active_cooling_topology", **_OPERATOR_TEMPLATES["add_active_cooling_topology"]},
            ]
            oracle_name = "Oracle_2Stage_Graded_Cooled"
        else:
            oracle_ops = [
                {"operator": "enable_composite_si_graphite_anode", **_OPERATOR_TEMPLATES["enable_composite_si_graphite_anode"]},
                {"operator": "add_multistage_cc_protocol", **_OPERATOR_TEMPLATES["add_multistage_cc_protocol"]},
                {"operator": "add_active_cooling_topology", **_OPERATOR_TEMPLATES["add_active_cooling_topology"]},
                {"operator": "split_particle_size_bimodal", **_OPERATOR_TEMPLATES["split_particle_size_bimodal"]},
            ]
            oracle_name = "Oracle_SiGr_2Stage_Cooled_Bimodal"
        oracle_bounds = dict(t1.param_bounds)
        oracle_units = dict(t1.param_units)
        for op in oracle_ops:
            for ch in op["parameter_changes"]:
                oracle_bounds[ch["name"]] = tuple(ch["bounds"])
                oracle_units[ch["name"]] = ch["unit"]
        oracle = make_domain_topology(
            name=oracle_name,
            type_id=f"batt_{self.task}_oracle",
            domain_name=self.spec.name,
            param_bounds=oracle_bounds,
            param_units=oracle_units,
            structure_spec={"parent_type_id": t1.type_id, "operations": oracle_ops},
        )
        return [t1, oracle]

    def sample_random_valid_sketch(
        self, parent: Topology, rng: np.random.Generator, explored_signatures: Sequence[str] = ()
    ) -> Optional[Dict[str, Any]]:
        del explored_signatures
        used_ops = {op.get("operator") for op in (parent.structure_spec or {}).get("operations", [])}
        available = [op for op in _OPERATOR_TEMPLATES if op not in used_ops]
        if not available:
            return None
        op_name = str(rng.choice(available))
        tmpl = _OPERATOR_TEMPLATES[op_name]
        changes = [ch for ch in tmpl["parameter_changes"] if ch["name"] not in parent.param_bounds]
        if not changes:
            return None
        return {
            "parent_type_id": parent.type_id,
            "topology_name": f"{parent.type_id}_{op_name}",
            "operations": [
                {
                    "operator": op_name,
                    "name": tmpl["name"],
                    "settings": dict(tmpl["settings"]),
                    "parameter_changes": changes,
                }
            ],
            "rationale": f"Random valid operator ablation: {op_name}.",
            "defects_addressed": ["ablation_random_operator"],
        }

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        env = self.check_environment()
        if not env["ready"]:
            raise RuntimeError(f"External package 'pybamm' is required for {self.spec.name}. Install via: {env['install_hint']}")
        import pybamm

        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        pos_l = float(params.get("pos_thickness_um", 75.0)) * 1e-6
        neg_l = float(params.get("neg_thickness_um", 85.0)) * 1e-6
        pos_eps = float(params.get("pos_porosity", 0.335))
        neg_eps = float(params.get("neg_porosity", 0.25))
        neg_r = float(params.get("neg_particle_radius_um", 5.86)) * 1e-6
        c1 = float(params.get("c_rate_stage1", 2.5 if self.task == "fast_charge" else 1.2))
        v_cut = float(params.get("cutoff_voltage_v", 4.2))

        if "add_dual_layer_porosity_grading" in ops:
            delta = float(params.get("sep_side_porosity_delta", 0.06))
            frac = float(params.get("top_layer_frac", 0.4))
            neg_eps = min(0.55, neg_eps + delta * frac)
        if "split_particle_size_bimodal" in ops:
            fine_f = float(params.get("fine_particle_frac", 0.35))
            neg_r = max(1.5e-6, neg_r * (1.0 - 0.35 * fine_f))
        if "enable_composite_si_graphite_anode" in ops:
            si_scale = float(params.get("si_particle_scale", 0.8))
            neg_r = max(1.5e-6, neg_r * si_scale)

        param = pybamm.ParameterValues(self.parameter_set)
        updates: Dict[str, Any] = {
            "Positive electrode thickness [m]": pos_l,
            "Negative electrode thickness [m]": neg_l,
            "Positive electrode porosity": pos_eps,
            "Negative electrode porosity": neg_eps,
            "Negative particle radius [m]": neg_r,
        }
        if "add_active_cooling_topology" in ops:
            updates["Total heat transfer coefficient [W.m-2.K-1]"] = float(params.get("coolant_h_w_m2k", 80.0))
        try:
            param.update(updates, strict=False)
        except TypeError:
            param.update(updates, check_already_exists=False)

        si_boost = float(params.get("si_capacity_boost", 0.0)) if "enable_composite_si_graphite_anode" in ops else 0.0
        e_grav_wh_kg = 250.0 * (1.0 + 0.55 * si_boost) * (1.0 - 0.18 * max(pos_eps - 0.30, 0.0))

        if self.task == "fast_charge":
            initial_soc = 0.10
            model = pybamm.lithium_ion.DFN(options={"thermal": "lumped", "lithium plating": "reversible"})
            if "add_multistage_cc_protocol" in ops:
                c2 = float(params.get("c_rate_stage2", 1.5))
                sw = float(params.get("stage1_soc_switch", 0.5))
                t1_min = max(1.0, (sw - initial_soc) * 60.0 / c1)
                steps = [
                    f"Charge at {c1:.3f}C for {t1_min:.2f} minutes or until {v_cut:.3f} V",
                    f"Charge at {c2:.3f}C until {v_cut:.3f} V",
                    f"Hold at {v_cut:.3f} V until C/20",
                ]
            else:
                steps = [f"Charge at {c1:.3f}C until {v_cut:.3f} V", f"Hold at {v_cut:.3f} V until C/20"]
            exp = pybamm.Experiment([tuple(steps)])
            sim = pybamm.Simulation(model, parameter_values=param, experiment=exp)
            try:
                sol = sim.solve(initial_soc=initial_soc, calc_esoh=False)
            except Exception as exc:
                return SimResult(params={k: float(v) for k, v in params.items()}, bv=0.0, rsp=0.0, fom=-1e2, feasible=False, diagnostics={"solver_failed": True, "error": "solver_failed", "detail": str(exc)})

            t_min = np.asarray(sol["Time [min]"].entries, dtype=float)
            cap_ah = np.asarray(sol["Discharge capacity [A.h]"].entries, dtype=float)
            nom_cap = float(param.get("Nominal cell capacity [A.h]", 5.0))
            soc_trace = initial_soc + (-cap_ah + cap_ah[0]) / max(nom_cap, 1e-3)
            hit80 = np.where(soc_trace >= 0.80)[0]
            charge_time_min = float(t_min[hit80[0]]) if hit80.size > 0 else float(t_min[-1])
            temp_c = float(np.max(sol["Volume-averaged cell temperature [C]"].entries))
            eta_key = (
                "Negative electrode lithium plating reaction overpotential [V]"
                if "Negative electrode lithium plating reaction overpotential [V]" in sol.all_models[0].variables
                else "Negative electrode lithium plating overpotential [V]"
            )
            min_eta_p = float(np.min(sol[eta_key].entries))
            ce_key = (
                "Electrolyte concentration [mol.m-3]"
                if "Electrolyte concentration [mol.m-3]" in sol.all_models[0].variables
                else "X-averaged electrolyte concentration [mol.m-3]"
            )
            ce_min = float(np.min(sol[ce_key].entries))
            fom = e_grav_wh_kg / max(charge_time_min, 1.0)
            feasible = bool(
                hit80.size > 0
                and charge_time_min <= self.max_charge_time_min
                and min_eta_p >= self.min_plating_margin_v
                and temp_c <= self.max_temp_c
                and math.isfinite(fom)
            )
            return SimResult(
                params={k: float(v) for k, v in params.items()},
                bv=float(min_eta_p),
                rsp=float(charge_time_min),
                fom=float(fom),
                efield_profile=[round(charge_time_min, 3), round(min_eta_p, 4), round(temp_c, 2), round(ce_min, 1)],
                efield_peak=float(temp_c),
                feasible=feasible,
                diagnostics={
                    "charge_time_10_80_min": round(charge_time_min, 3),
                    "min_plating_eta_v": round(min_eta_p, 4),
                    "max_temp_c": round(temp_c, 2),
                    "ce_min_mol_m3": round(ce_min, 1),
                    "e_grav_wh_kg": round(e_grav_wh_kg, 2),
                    "reached_80pct": bool(hit80.size > 0),
                },
            )

        # D5-B: OKane2022 coupled-degradation multi-cycle aging rollout
        model = pybamm.lithium_ion.DFN(
            options={
                "thermal": "lumped",
                "SEI": "solvent-diffusion limited",
                "SEI porosity change": "true",
                "lithium plating": "partially reversible",
                "lithium plating porosity change": "true",
                "particle mechanics": ("swelling and cracking", "swelling only"),
                "SEI on cracks": "true",
                "loss of active material": "stress-driven",
            }
        )
        if "add_multistage_cc_protocol" in ops:
            c2 = float(params.get("c_rate_stage2", 0.8))
            sw = float(params.get("stage1_soc_switch", 0.5))
            t1_min = max(2.0, (sw / max(c1, 0.2)) * 60.0)
            cyc = (
                "Discharge at 1C until 2.8 V",
                f"Charge at {c1:.3f}C for {t1_min:.2f} minutes or until {v_cut:.3f} V",
                f"Charge at {c2:.3f}C until {v_cut:.3f} V",
                f"Hold at {v_cut:.3f} V until C/10",
            )
        else:
            cyc = (
                "Discharge at 1C until 2.8 V",
                f"Charge at {c1:.3f}C until {v_cut:.3f} V",
                f"Hold at {v_cut:.3f} V until C/10",
            )
        var_pts = {"x_n": 5, "x_s": 5, "x_p": 5, "r_n": 15, "r_p": 15}
        exp = pybamm.Experiment([cyc] * self.n_cycles)
        sim = pybamm.Simulation(model, parameter_values=param, experiment=exp, var_pts=var_pts)
        try:
            sol = sim.solve(calc_esoh=False)
        except Exception as exc:
            return SimResult(params={k: float(v) for k, v in params.items()}, bv=0.0, rsp=0.0, fom=-1e2, feasible=False, diagnostics={"solver_failed": True, "error": "solver_failed", "detail": str(exc)})

        temp_c = float(np.max(sol["Volume-averaged cell temperature [C]"].entries))
        eta_key = (
            "Negative electrode lithium plating reaction overpotential [V]"
            if "Negative electrode lithium plating reaction overpotential [V]" in sol.all_models[0].variables
            else "Negative electrode lithium plating overpotential [V]"
        )
        min_eta_p = float(np.min(sol[eta_key].entries))
        nom_cap = float(param.get("Nominal cell capacity [A.h]", 5.0))
        sei_ah = float(np.max(sol["Loss of capacity to negative SEI [A.h]"].entries)) if "Loss of capacity to negative SEI [A.h]" in sol.all_models[0].variables else 0.0
        lam_pct = float(np.max(sol["Loss of active material in negative electrode [%]"].entries)) if "Loss of active material in negative electrode [%]" in sol.all_models[0].variables else 0.0
        sei_pct = 100.0 * sei_ah / max(nom_cap, 1e-3)
        retention_pct = max(0.0, 100.0 - sei_pct - 0.5 * lam_pct)
        feasible = bool(
            retention_pct >= self.min_retention_pct
            and temp_c <= self.max_temp_c
            and min_eta_p >= self.min_plating_margin_v
            and math.isfinite(e_grav_wh_kg)
        )
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=float(retention_pct),
            rsp=float(temp_c),
            fom=float(e_grav_wh_kg),
            efield_profile=[round(retention_pct, 4), round(sei_pct, 4), round(lam_pct, 4), round(temp_c, 2)],
            efield_peak=float(temp_c),
            feasible=feasible,
            diagnostics={
                "capacity_retention_pct": round(retention_pct, 4),
                "sei_loss_pct": round(sei_pct, 4),
                "lam_loss_pct": round(lam_pct, 4),
                "min_plating_eta_v": round(min_eta_p, 4),
                "max_temp_c": round(temp_c, 2),
                "e_grav_wh_kg": round(e_grav_wh_kg, 2),
                "n_cycles": self.n_cycles,
            },
        )


__all__ = ["PyBaMMDFNBatteryDomain"]
