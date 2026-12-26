"""Analytical/MNA CMOS Analog Op-Amp Topology & Sizing Benchmark (4 heterogeneous topologies, hard spec constraints)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping

from ..simulator.interface import SimResult, Topology
from .base import DomainAdapter, DomainSpec, make_domain_topology


class AnalogOpAmpDomain(DomainAdapter):
    """CMOS analog op-amp topology + sizing with hard DC gain (>=60 dB), UGBW (>=10 MHz), PM (>=60 deg) specs."""

    def __init__(self, c_load_pf: float = 5.0) -> None:
        self.c_load = c_load_pf * 1e-12
        self.vdd = 1.8
        self.mu_n_cox = 240e-6
        self.mu_p_cox = 95e-6
        self.lambda_n = 0.08
        self.lambda_p = 0.10
        self.c_ox = 8.5e-3  # F/m^2
        super().__init__()
        self.spec = DomainSpec(
            name="analog_opamp_circuit",
            objective_name="Op-Amp FoM (MHz*pF/mA)",
            objective_direction="maximize",
            domain_knowledge="CMOS analog op-amp topology & sizing (analytical/gm-Id MNA model). Hard constraints: DC Gain >= 60 dB, UGBW >= 10 MHz, PM >= 60 deg, saturation headroom.",
            diagnostic_description="DC Gain (dB), UGBW (MHz), Phase Margin (deg), Power (mW), saturation headroom.",
        )

    def candidate_topologies(self) -> List[Any]:
        return [
            make_domain_topology(
                type_id="5T_OTA",
                name="OpAmp-5T_OTA",
                domain_name=self.spec.name,
                param_bounds={
                    "W_in_um": (5.0, 200.0),
                    "L_in_um": (0.18, 2.0),
                    "W_load_um": (5.0, 150.0),
                    "L_load_um": (0.18, 2.0),
                    "I_tail_uA": (40.0, 800.0),
                },
                structure_spec={"arch": "5T_OTA"},
            ),
            make_domain_topology(
                type_id="Telescopic_Cascode",
                name="OpAmp-Telescopic_Cascode",
                domain_name=self.spec.name,
                param_bounds={
                    "W_in_um": (10.0, 250.0),
                    "L_in_um": (0.18, 1.5),
                    "W_casc_um": (10.0, 200.0),
                    "L_casc_um": (0.18, 1.5),
                    "W_load_um": (10.0, 200.0),
                    "L_load_um": (0.18, 1.5),
                    "I_tail_uA": (50.0, 900.0),
                },
                structure_spec={"arch": "Telescopic_Cascode"},
            ),
            make_domain_topology(
                type_id="TwoStage_Miller",
                name="OpAmp-TwoStage_Miller",
                domain_name=self.spec.name,
                param_bounds={
                    "W1_um": (10.0, 200.0),
                    "L1_um": (0.18, 1.5),
                    "W2_um": (20.0, 350.0),
                    "L2_um": (0.18, 1.5),
                    "I1_uA": (40.0, 500.0),
                    "I2_uA": (80.0, 1200.0),
                    "C_c_pF": (0.5, 10.0),
                    "R_z_kOhm": (0.1, 15.0),
                },
                structure_spec={"arch": "TwoStage_Miller"},
            ),
            make_domain_topology(
                type_id="Folded_Cascode",
                name="OpAmp-Folded_Cascode",
                domain_name=self.spec.name,
                param_bounds={
                    "W_in_um": (10.0, 250.0),
                    "L_in_um": (0.18, 1.5),
                    "W_fold_um": (10.0, 220.0),
                    "L_fold_um": (0.18, 1.5),
                    "W_casc_n_um": (10.0, 200.0),
                    "L_casc_n_um": (0.18, 1.5),
                    "W_casc_p_um": (10.0, 220.0),
                    "L_casc_p_um": (0.18, 1.5),
                    "I_in_uA": (40.0, 600.0),
                    "I_out_uA": (40.0, 600.0),
                },
                structure_spec={"arch": "Folded_Cascode"},
            ),
        ]

    def evaluate(self, topology: Any, params: Mapping[str, float]) -> Dict[str, Any]:
        arch = topology.structure_spec["arch"]
        if arch == "5T_OTA":
            W_in, L_in = params["W_in_um"], params["L_in_um"]
            W_ld, L_ld = params["W_load_um"], params["L_load_um"]
            I_d = params["I_tail_uA"] * 0.5e-6
            gm1 = math.sqrt(2.0 * self.mu_n_cox * (W_in / L_in) * I_d)
            ro1 = 1.0 / ((self.lambda_n / L_in) * I_d)
            ro2 = 1.0 / ((self.lambda_p / L_ld) * I_d)
            r_out = (ro1 * ro2) / (ro1 + ro2)
            gain_v = gm1 * r_out
            c_par = self.c_ox * (W_in * L_in + W_ld * L_ld) * 1e-12 * 0.65
            ugbw = gm1 / (2.0 * math.pi * (self.c_load + c_par))
            p2 = (math.sqrt(2.0 * self.mu_p_cox * (W_ld / L_ld) * I_d)) / (2.0 * math.pi * max(c_par, 1e-14))
            pm = 90.0 - math.degrees(math.atan(ugbw / max(p2, 1.0)))
            i_tot = params["I_tail_uA"] * 1e-6
            vov_sum = math.sqrt(2.0 * I_d / (self.mu_n_cox * W_in / L_in)) + math.sqrt(2.0 * I_d / (self.mu_p_cox * W_ld / L_ld))
            headroom_ok = vov_sum < 1.1
        elif arch == "Telescopic_Cascode":
            W_in, L_in = params["W_in_um"], params["L_in_um"]
            W_c, L_c = params["W_casc_um"], params["L_casc_um"]
            W_ld, L_ld = params["W_load_um"], params["L_load_um"]
            I_d = params["I_tail_uA"] * 0.5e-6
            gm1 = math.sqrt(2.0 * self.mu_n_cox * (W_in / L_in) * I_d)
            gmc = math.sqrt(2.0 * self.mu_n_cox * (W_c / L_c) * I_d)
            ro1 = 1.0 / ((self.lambda_n / L_in) * I_d)
            roc = 1.0 / ((self.lambda_n / L_c) * I_d)
            ro_ld = 1.0 / ((self.lambda_p / L_ld) * I_d)
            r_dn = gmc * roc * ro1
            r_up = 0.7 * gmc * ro_ld * ro_ld
            r_out = (r_dn * r_up) / (r_dn + r_up)
            gain_v = gm1 * r_out
            c_node = self.c_ox * (W_in * L_in + W_c * L_c) * 1e-12 * 0.55
            c_out = self.c_load + self.c_ox * (W_c * L_c + W_ld * L_ld) * 1e-12 * 0.4
            ugbw = gm1 / (2.0 * math.pi * c_out)
            p2 = gmc / (2.0 * math.pi * max(c_node, 1e-14))
            pm = 90.0 - math.degrees(math.atan(ugbw / max(p2, 1.0)))
            i_tot = params["I_tail_uA"] * 1e-6
            vov_sum = (
                math.sqrt(2.0 * I_d / (self.mu_n_cox * W_in / L_in))
                + math.sqrt(2.0 * I_d / (self.mu_n_cox * W_c / L_c))
                + 2.0 * math.sqrt(2.0 * I_d / (self.mu_p_cox * W_ld / L_ld))
            )
            headroom_ok = vov_sum < 1.05
        elif arch == "TwoStage_Miller":
            W1, L1 = params["W1_um"], params["L1_um"]
            W2, L2 = params["W2_um"], params["L2_um"]
            I1 = params["I1_uA"] * 0.5e-6
            I2 = params["I2_uA"] * 1e-6
            Cc = params["C_c_pF"] * 1e-12
            Rz = params["R_z_kOhm"] * 1e3
            gm1 = math.sqrt(2.0 * self.mu_n_cox * (W1 / L1) * I1)
            gm2 = math.sqrt(2.0 * self.mu_p_cox * (W2 / L2) * I2)
            ro1 = 1.0 / ((self.lambda_n / L1) * I1)
            ro2 = 1.0 / ((self.lambda_p / L2) * I2)
            gain_v = (gm1 * ro1 * 0.5) * (gm2 * ro2 * 0.5)
            ugbw = gm1 / (2.0 * math.pi * Cc)
            c_par2 = self.c_ox * W2 * L2 * 1e-12 * 0.6
            p2 = gm2 / (2.0 * math.pi * (self.c_load + c_par2))
            # RHP zero hurts PM if Rz < 1/gm2; LHP zero boosts PM if Rz > 1/gm2,
            # while parasitic third pole p3 = 1/(2*pi*Rz*c_par1) degrades PM for large Rz.
            c_par1 = self.c_ox * (W1 * L1 + W2 * L2) * 1e-12 * 0.25 + 20e-15
            p3 = 1.0 / (2.0 * math.pi * max(Rz, 1.0) * c_par1)
            z_inv = (1.0 / max(gm2, 1e-9)) - Rz
            if abs(z_inv) < 1e-12:
                z_phase = 0.0
            elif z_inv > 0:
                fz_rhp = 1.0 / (2.0 * math.pi * Cc * z_inv)
                z_phase = -math.degrees(math.atan(ugbw / fz_rhp))
            else:
                fz_lhp = 1.0 / (2.0 * math.pi * Cc * (-z_inv))
                z_phase = math.degrees(math.atan(ugbw / fz_lhp))
            pm = 90.0 - math.degrees(math.atan(ugbw / max(p2, 1.0))) - math.degrees(math.atan(ugbw / max(p3, 1.0))) + z_phase
            pm = max(0.0, min(95.0, pm))
            i_tot = (params["I1_uA"] + params["I2_uA"]) * 1e-6
            headroom_ok = (math.sqrt(2.0 * I1 / (self.mu_n_cox * W1 / L1)) < 0.6) and (
                math.sqrt(2.0 * I2 / (self.mu_p_cox * W2 / L2)) < 0.6
            )
        else:  # Folded_Cascode
            W_in, L_in = params["W_in_um"], params["L_in_um"]
            W_f, L_f = params["W_fold_um"], params["L_fold_um"]
            W_cn, L_cn = params["W_casc_n_um"], params["L_casc_n_um"]
            W_cp, L_cp = params["W_casc_p_um"], params["L_casc_p_um"]
            I_in = params["I_in_uA"] * 0.5e-6
            I_out = params["I_out_uA"] * 1e-6
            gm1 = math.sqrt(2.0 * self.mu_n_cox * (W_in / L_in) * I_in)
            gm_f = math.sqrt(2.0 * self.mu_p_cox * (W_f / L_f) * I_out)
            gm_cn = math.sqrt(2.0 * self.mu_n_cox * (W_cn / L_cn) * I_out)
            ro_in = 1.0 / ((self.lambda_n / L_in) * I_in)
            ro_f = 1.0 / ((self.lambda_p / L_f) * I_out)
            ro_cn = 1.0 / ((self.lambda_n / L_cn) * I_out)
            ro_cp = 1.0 / ((self.lambda_p / L_cp) * I_out)
            r_up = gm_f * ro_f * (ro_in * ro_cp / (ro_in + ro_cp))
            r_dn = gm_cn * ro_cn * ro_cn
            r_out = (r_up * r_dn) / (r_up + r_dn)
            gain_v = gm1 * r_out
            c_fold = self.c_ox * (W_in * L_in + W_f * L_f + W_cp * L_cp) * 1e-12 * 0.5
            c_out = self.c_load + self.c_ox * (W_f * L_f + W_cn * L_cn) * 1e-12 * 0.35
            ugbw = gm1 / (2.0 * math.pi * c_out)
            p2 = gm_f / (2.0 * math.pi * max(c_fold, 1e-14))
            pm = 90.0 - math.degrees(math.atan(ugbw / max(p2, 1.0)))
            i_tot = (params["I_in_uA"] + 2.0 * params["I_out_uA"]) * 1e-6
            headroom_ok = (math.sqrt(2.0 * I_out / (self.mu_p_cox * W_f / L_f)) + math.sqrt(2.0 * I_out / (self.mu_n_cox * W_cn / L_cn))) < 1.1

        gain_db = 20.0 * math.log10(max(gain_v, 1.0))
        ugbw_mhz = ugbw * 1e-6
        i_tot_ma = max(i_tot * 1e3, 1e-6)
        fom = ugbw_mhz * (self.c_load * 1e12) / i_tot_ma  # MHz * pF / mA

        m_gain = gain_db - 60.0
        m_bw = ugbw_mhz - 10.0
        m_pm = pm - 60.0
        feasible = bool(headroom_ok and m_gain >= 0.0 and m_bw >= 0.0 and m_pm >= 0.0 and math.isfinite(fom))
        margin = min(m_gain / 60.0, m_bw / 10.0, m_pm / 60.0, 0.1 if headroom_ok else -0.5)
        # Smooth penalized score for BO surrogate when infeasible
        score = fom if feasible else (fom * 0.1 - 500.0 * abs(min(margin, 0.0)))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=float(gain_db),
            rsp=float(i_tot_ma),
            fom=float(fom if feasible else score),
            efield_profile=[round(gain_db, 2), round(ugbw_mhz, 2), round(pm, 2)],
            efield_peak=float(margin),
            feasible=feasible,
            diagnostics={
                "gain_dB": round(gain_db, 2),
                "ugbw_MHz": round(ugbw_mhz, 2),
                "phase_margin_deg": round(pm, 2),
                "i_total_mA": round(i_tot_ma, 3),
                "headroom_ok": headroom_ok,
                "constraint_margin": round(float(margin), 4),
            },
        )
