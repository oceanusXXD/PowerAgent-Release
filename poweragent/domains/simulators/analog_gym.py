"""D1-A & D1-B: AnalogGym open-source Ngspice circuit synthesis & sizing adapters.

Reference: AnalogGym (arXiv:2409.08534), https://github.com/CODA-Team/AnalogGym
Simulator: Ngspice batch mode (.op + .ac), optional SkyWater SKY130 PDK via ANALOGGYM_SKY130_LIB.

Never fabricates metrics when Ngspice is missing: check_environment() reports ready=False and
evaluate() raises RuntimeError.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ...simulator.interface import SimResult, Topology
from ..base import DomainAdapter, DomainSpec, make_domain_topology


_BUILTIN_130NM_MODEL = """
* Open generic 130nm long-channel-aware BSIM-like Level-1 fallback model card (used only if ANALOGGYM_SKY130_LIB unset)
.model nch_130 nmos level=1 vto=0.40 kp=240u gamma=0.45 phi=0.7 lambda=0.015 cgso=0.25n cgdo=0.25n cbd=0.4n cbs=0.4n
.model pch_130 pmos level=1 vto=-0.42 kp=95u gamma=0.45 phi=0.7 lambda=0.018 cgso=0.25n cgdo=0.25n cbd=0.4n cbs=0.4n
"""

_OTA_OPERATORS: Dict[str, Dict[str, Any]] = {
    "add_gain_stage": {
        "name": "stage2_cs",
        "settings": {"stage_type": "common_source"},
        "parameter_changes": [
            {"action": "add", "name": "W2_um", "bounds": [20.0, 350.0], "unit": "um"},
            {"action": "add", "name": "L2_um", "bounds": [0.18, 1.5], "unit": "um"},
            {"action": "add", "name": "I2_uA", "bounds": [80.0, 1200.0], "unit": "uA"},
        ],
    },
    "add_cascode": {
        "name": "cascode_branch",
        "settings": {"device": "nmos_pmos_cascode"},
        "parameter_changes": [
            {"action": "add", "name": "W_casc_um", "bounds": [10.0, 220.0], "unit": "um"},
            {"action": "add", "name": "L_casc_um", "bounds": [0.18, 1.2], "unit": "um"},
            {"action": "add", "name": "V_bias_casc_V", "bounds": [0.65, 1.35], "unit": "V"},
        ],
    },
    "add_compensation": {
        "name": "miller_rc",
        "settings": {"scheme": "miller_with_nulling_resistor"},
        "parameter_changes": [
            {"action": "add", "name": "C_c_pF", "bounds": [0.5, 10.0], "unit": "pF"},
            {"action": "add", "name": "R_z_kOhm", "bounds": [0.1, 15.0], "unit": "kOhm"},
        ],
    },
    "add_current_mirror_load": {
        "name": "active_mirror_load",
        "settings": {"mirror_ratio_enabled": True},
        "parameter_changes": [
            {"action": "add", "name": "mirror_ratio", "bounds": [1.0, 6.0], "unit": "ratio"},
        ],
    },
    "add_class_ab_output": {
        "name": "class_ab_driver",
        "settings": {"driver": "floating_class_ab"},
        "parameter_changes": [
            {"action": "add", "name": "W_ab_um", "bounds": [15.0, 260.0], "unit": "um"},
            {"action": "add", "name": "I_ab_q_uA", "bounds": [10.0, 150.0], "unit": "uA"},
        ],
    },
}

_LDO_OPERATORS: Dict[str, Dict[str, Any]] = {
    "add_buffer_stage": {
        "name": "source_follower_buffer",
        "settings": {"stage": "gate_buffer"},
        "parameter_changes": [
            {"action": "add", "name": "W_buf_um", "bounds": [20.0, 300.0], "unit": "um"},
            {"action": "add", "name": "I_buf_uA", "bounds": [10.0, 200.0], "unit": "uA"},
        ],
    },
    "add_cascode_ea": {
        "name": "cascode_error_amp",
        "settings": {"topology": "cascode_ea"},
        "parameter_changes": [
            {"action": "add", "name": "W_ea_casc_um", "bounds": [10.0, 180.0], "unit": "um"},
            {"action": "add", "name": "V_ea_casc_V", "bounds": [0.7, 1.35], "unit": "V"},
        ],
    },
    "add_dynamic_miller_comp": {
        "name": "dynamic_miller_rc",
        "settings": {"scheme": "miller_tracking_zero"},
        "parameter_changes": [
            {"action": "add", "name": "C_m_pF", "bounds": [0.5, 12.0], "unit": "pF"},
            {"action": "add", "name": "R_m_kOhm", "bounds": [0.2, 25.0], "unit": "kOhm"},
        ],
    },
    "add_feedforward_psrr": {
        "name": "psrr_feedforward_cap",
        "settings": {"path": "vin_to_pass_gate"},
        "parameter_changes": [
            {"action": "add", "name": "C_ff_pF", "bounds": [0.2, 8.0], "unit": "pF"},
            {"action": "add", "name": "R_ff_kOhm", "bounds": [0.1, 10.0], "unit": "kOhm"},
        ],
    },
    "add_adaptive_bias": {
        "name": "adaptive_load_bias",
        "settings": {"mode": "load_tracking"},
        "parameter_changes": [
            {"action": "add", "name": "k_adapt_bias", "bounds": [0.05, 0.8], "unit": "ratio"},
        ],
    },
}


def _grab_spice_val(stdout: str, pattern: str) -> float:
    m = re.search(pattern, stdout, re.IGNORECASE)
    if not m:
        return float("nan")
    try:
        return float(m.group(1))
    except ValueError:
        return float("nan")


def _sample_random_op_sketch(
    parent: Topology,
    operators: Mapping[str, Dict[str, Any]],
    rng: np.random.Generator,
) -> Optional[Dict[str, Any]]:
    used_ops = {op.get("operator") for op in (parent.structure_spec or {}).get("operations", [])}
    available = [op for op in operators if op not in used_ops]
    if not available:
        return None
    op_name = str(rng.choice(available))
    tmpl = operators[op_name]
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


def _check_ngspice_env(domain_name: str) -> Dict[str, Any]:
    # Windows packages may ship the GUI as ngspice.exe. Only the console build prints measurements.
    ngspice = shutil.which("ngspice_con") or shutil.which("ngspice")
    sky130 = os.getenv("ANALOGGYM_SKY130_LIB", "")
    return {
        "domain": domain_name,
        "ready": ngspice is not None,
        "ngspice_path": ngspice,
        "sky130_lib_configured": bool(sky130 and Path(sky130).is_file()),
        "install_hint": "conda install -c conda-forge 'ngspice>=42' (or install ngspice via condacolab)",
    }


class AnalogGymOTADomain(DomainAdapter):
    """D1-A: Open-source Ngspice CMOS OTA topology+sizing benchmark."""

    def __init__(
        self,
        min_gain_db: float = 40.0,
        min_pm_deg: float = 45.0,
        c_load_pf: float = 5.0,
        vdd_v: float = 1.8,
        pdk_lib_path: str | None = None,
        timeout_s: int = 60,
    ) -> None:
        super().__init__()
        self.min_gain_db = float(min_gain_db)
        self.min_pm_deg = float(min_pm_deg)
        self.c_load_pf = float(c_load_pf)
        self.vdd_v = float(vdd_v)
        self.pdk_lib_path = pdk_lib_path or os.getenv("ANALOGGYM_SKY130_LIB") or None
        self.timeout_s = int(timeout_s)
        self.spec = DomainSpec(
            name="analoggym_ota",
            objective_name="Small-Signal FoM_S = UGBW*C_L/I_DD (MHz*pF/uA)",
            objective_direction="maximize",
            domain_knowledge=(
                "Analog CMOS OTA topology synthesis and sizing evaluated with Ngspice (.op + .ac). "
                "A 5T single-stage OTA faces a severe DC-gain vs bandwidth ceiling under high gain specs "
                f"(>={self.min_gain_db:g} dB). Adding cascode devices raises output resistance R_out (tradeoff: headroom), "
                "adding a second common-source stage raises DC gain multiplicatively and requires Miller "
                f"compensation (C_c, R_z) to preserve phase margin >={self.min_pm_deg:g} deg."
            ),
            diagnostic_description=(
                "DC Gain (dB), UGBW (MHz), Phase Margin (deg), static I_DD (uA), foms, topology ops."
            ),
            operators=tuple(_OTA_OPERATORS.keys()),
        )

    @classmethod
    def check_environment(cls) -> Dict[str, Any]:
        return _check_ngspice_env("analoggym_ota")

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        return _OTA_OPERATORS

    def constraints_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.spec.name,
            "dc_gain_db_min": self.min_gain_db,
            "phase_margin_deg_min": self.min_pm_deg,
            "c_load_pf": self.c_load_pf,
            "vdd_v": self.vdd_v,
        }

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        if diagnostics.get("solver_failed"):
            return {"dc_gain": -1.0, "phase_margin": -1.0, "ugbw": -1.0}
        gain = float(diagnostics.get("dc_gain_db", float("-inf")))
        pm = float(diagnostics.get("phase_margin_deg", float("-inf")))
        ugbw = float(diagnostics.get("ugbw_mhz", 0.0))
        if not (math.isfinite(gain) and math.isfinite(pm) and math.isfinite(ugbw)):
            return {"dc_gain": -1.0, "phase_margin": -1.0, "ugbw": -1.0}
        return {
            "dc_gain": (gain - self.min_gain_db) / max(self.min_gain_db, 10.0),
            "phase_margin": (pm - self.min_pm_deg) / max(self.min_pm_deg, 10.0),
            "ugbw": min(ugbw, 1.0) if ugbw > 0.0 else -0.5,
        }

    def candidate_topologies(self) -> List[Topology]:
        t1 = make_domain_topology(
            name="T1_5T_OTA",
            type_id="ota_5t_base",
            domain_name=self.spec.name,
            param_bounds={
                "W_in_um": (5.0, 200.0),
                "L_in_um": (0.18, 2.0),
                "W_load_um": (5.0, 150.0),
                "L_load_um": (0.18, 2.0),
                "W_tail_um": (10.0, 220.0),
                "I_tail_uA": (40.0, 800.0),
                "V_cm_V": (0.65, 1.25),
            },
            param_units={
                "W_in_um": "um", "L_in_um": "um", "W_load_um": "um", "L_load_um": "um",
                "W_tail_um": "um", "I_tail_uA": "uA", "V_cm_V": "V",
            },
            structure_spec={"parent_type_id": None, "operations": []},
        )
        oracle_ops = [
            {"operator": "add_cascode", **_OTA_OPERATORS["add_cascode"]},
            {"operator": "add_gain_stage", **_OTA_OPERATORS["add_gain_stage"]},
            {"operator": "add_compensation", **_OTA_OPERATORS["add_compensation"]},
        ]
        oracle_bounds = dict(t1.param_bounds)
        oracle_units = dict(t1.param_units)
        for op in oracle_ops:
            for ch in op["parameter_changes"]:
                oracle_bounds[ch["name"]] = tuple(ch["bounds"])
                oracle_units[ch["name"]] = ch["unit"]
        oracle = make_domain_topology(
            name="Oracle_Cascode_TwoStage_Miller",
            type_id="ota_oracle_2s_casc_miller",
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
        return _sample_random_op_sketch(parent, _OTA_OPERATORS, rng)

    def _build_netlist(self, topology: Topology, params: Mapping[str, float]) -> str:
        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        w_in = max(float(params.get("W_in_um", 50.0)), 1.0)
        l_in = max(float(params.get("L_in_um", 0.5)), 0.18)
        w_ld = max(float(params.get("W_load_um", 30.0)), 1.0)
        l_ld = max(float(params.get("L_load_um", 0.5)), 0.18)
        i_tail = max(float(params.get("I_tail_uA", 120.0)), 5.0)
        w_tail = max(float(params.get("W_tail_um", 50.0)), 1.0)
        v_cm = float(np.clip(params.get("V_cm_V", 0.9), 0.4, self.vdd_v - 0.3))
        mirror_ratio = max(float(params.get("mirror_ratio", 1.0)), 1.0) if "add_current_mirror_load" in ops else 1.0

        model_header = (
            f'.lib "{self.pdk_lib_path}" tt\n'
            if self.pdk_lib_path and Path(self.pdk_lib_path).is_file()
            else _BUILTIN_130NM_MODEL
        )
        has_cascode = "add_cascode" in ops
        s1_out = "n_s1c" if has_cascode else "n_s1"
        lines = [
            "* PowerAgent AnalogGym-OTA auto-generated netlist",
            model_header,
            f"VDD vdd 0 DC {self.vdd_v:.4f}",
            f"VINP vip 0 DC {v_cm:.4f} AC 0.5",
            f"VINN vin 0 DC {v_cm:.4f} AC -0.5",
            f"IBIAS vdd n_tail_bias DC {i_tail:.4f}u",
            "MT_REF n_tail_bias n_tail_bias 0 0 nch_130 W=50.000u L=0.500u",
            f"MTAIL ntail n_tail_bias 0 0 nch_130 W={w_tail:.3f}u L=0.500u",
            f"M1 n_mir vip ntail 0 nch_130 W={w_in:.3f}u L={l_in:.3f}u",
            f"M2 n_s1 vin ntail 0 nch_130 W={w_in:.3f}u L={l_in:.3f}u",
            f"M3 n_mir n_mir vdd vdd pch_130 W={w_ld:.3f}u L={l_ld:.3f}u",
            f"M4 {s1_out} n_mir vdd vdd pch_130 W={w_ld * mirror_ratio:.3f}u L={l_ld:.3f}u",
        ]
        if has_cascode:
            wc = max(float(params.get("W_casc_um", 40.0)), 1.0)
            lc = max(float(params.get("L_casc_um", 0.4)), 0.18)
            vb = float(np.clip(params.get("V_bias_casc_V", 1.15), 0.7, self.vdd_v - 0.15))
            lines.extend([
                f"VBCAS vb_cas 0 DC {vb:.4f}",
                f"MC1 n_s1c vb_cas n_s1 0 nch_130 W={wc:.3f}u L={lc:.3f}u",
            ])

        out_node = s1_out
        if "add_gain_stage" in ops:
            w2 = max(float(params.get("W2_um", 100.0)), 1.0)
            l2 = max(float(params.get("L2_um", 0.4)), 0.18)
            i2 = max(float(params.get("I2_uA", 250.0)), 10.0)
            lines.extend([
                f"M5 vout {s1_out} vdd vdd pch_130 W={w2:.3f}u L={l2:.3f}u",
                f"I2S vout 0 DC {i2:.4f}u",
            ])
            out_node = "vout"
            if "add_compensation" in ops:
                cc = max(float(params.get("C_c_pF", 2.0)), 0.1)
                rz = max(float(params.get("R_z_kOhm", 2.0)), 0.01)
                lines.extend([f"RZ {s1_out} n_rz {rz:.4f}k", f"CC n_rz {out_node} {cc:.4f}p"])
        if "add_class_ab_output" in ops:
            wab = max(float(params.get("W_ab_um", 80.0)), 1.0)
            iab = max(float(params.get("I_ab_q_uA", 40.0)), 2.0)
            lines.extend([
                f"MAB vout_ab {out_node} 0 0 nch_130 W={wab:.3f}u L=0.35u",
                f"IABQ vdd vout_ab DC {iab:.4f}u",
            ])
            out_node = "vout_ab"

        lines.extend([
            f"CLOAD {out_node} 0 {self.c_load_pf:.4f}p",
            ".control",
            "op",
            "let idd_tot = -i(VDD)",
            "print idd_tot",
            "ac dec 40 1 1G",
            f"let mag_db = vdb({out_node})",
            f"let ph_deg = cph({out_node}) * 180 / 3.14159265358979",
            "meas ac dc_gain FIND mag_db AT=1",
            "meas ac ugbw WHEN mag_db=0 CROSS=1",
            "meas ac pm_raw FIND ph_deg WHEN mag_db=0 CROSS=1",
            "print dc_gain ugbw pm_raw",
            ".endc",
            ".end",
        ])
        return "\n".join(lines) + "\n"

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        env = self.check_environment()
        if not env["ready"]:
            raise RuntimeError(f"External simulator 'ngspice' is required for {self.spec.name}. Install via: {env['install_hint']}")
        netlist = self._build_netlist(topology, params)
        with tempfile.TemporaryDirectory() as tmpdir:
            sp_path = Path(tmpdir) / "ota.sp"
            sp_path.write_text(netlist, encoding="utf-8")
            try:
                proc = subprocess.run([env["ngspice_path"], "-b", str(sp_path)], capture_output=True, text=True, timeout=self.timeout_s, cwd=tmpdir)
            except subprocess.TimeoutExpired:
                return SimResult(params={k: float(v) for k, v in params.items()}, bv=0.0, rsp=0.0, fom=-1e3, feasible=False, diagnostics={"solver_failed": True, "error": "timeout"})
        stdout = (proc.stdout or "") + "\n" + (proc.stderr or "")
        dc_gain_db = _grab_spice_val(stdout, r"dc_gain\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
        ugbw_hz = _grab_spice_val(stdout, r"ugbw\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
        pm_raw = _grab_spice_val(stdout, r"pm_raw\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
        idd_a = _grab_spice_val(stdout, r"idd_tot\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
        if proc.returncode != 0 or not all(math.isfinite(x) for x in (dc_gain_db, idd_a)):
            return SimResult(params={k: float(v) for k, v in params.items()}, bv=0.0, rsp=0.0, fom=-1e3, feasible=False, diagnostics={"solver_failed": True, "error": "solver_failed", "returncode": proc.returncode})
        ugbw_mhz = (ugbw_hz / 1e6) if math.isfinite(ugbw_hz) and ugbw_hz > 0 else 0.0
        idd_ua = max(abs(idd_a) * 1e6, 1e-3)
        pm_deg = (180.0 + pm_raw) if (math.isfinite(pm_raw) and pm_raw < 0) else (pm_raw if math.isfinite(pm_raw) else 0.0)
        fom_s = (ugbw_mhz * self.c_load_pf) / idd_ua
        feasible = bool(math.isfinite(fom_s) and dc_gain_db >= self.min_gain_db and pm_deg >= self.min_pm_deg and ugbw_mhz > 0.0)
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=float(dc_gain_db),
            rsp=float(idd_ua),
            fom=float(fom_s),
            efield_profile=[round(dc_gain_db, 3), round(ugbw_mhz, 3), round(pm_deg, 3), round(idd_ua, 3)],
            efield_peak=float(pm_deg),
            feasible=feasible,
            diagnostics={
                "dc_gain_db": round(dc_gain_db, 3),
                "ugbw_mhz": round(ugbw_mhz, 4),
                "phase_margin_deg": round(pm_deg, 3),
                "idd_uA": round(idd_ua, 3),
                "fom_s": round(fom_s, 6),
                "topology_ops": [op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])],
            },
        )


class AnalogGymLDODomain(DomainAdapter):
    """D1-B: Open-source Ngspice dual-load LDO regulator synthesis & sizing benchmark."""

    def __init__(
        self,
        min_pm_deg: float = 45.0,
        min_psrr_db: float = 30.0,
        vin_v: float = 1.8,
        vref_v: float = 0.8,
        c_out_nf: float = 100.0,
        pdk_lib_path: str | None = None,
        timeout_s: int = 60,
    ) -> None:
        super().__init__()
        self.min_pm_deg = float(min_pm_deg)
        self.min_psrr_db = float(min_psrr_db)
        self.vin_v = float(vin_v)
        self.vref_v = float(vref_v)
        self.c_out_nf = float(c_out_nf)
        self.pdk_lib_path = pdk_lib_path or os.getenv("ANALOGGYM_SKY130_LIB") or None
        self.timeout_s = int(timeout_s)
        self.spec = DomainSpec(
            name="analoggym_ldo",
            objective_name="PSRR-Power FoM = PSRR_10kHz_dB / log10(1 + Iq_uA)",
            objective_direction="maximize",
            domain_knowledge=(
                "Analog LDO voltage regulator evaluated across light load (1 mA) and full load (50 mA) "
                "in Ngspice. Single-stage error amp + PMOS pass device suffers poor PSRR and load-dependent "
                "pole movement. Adding a cascode error amp boosts loop gain/PSRR, a source-follower buffer "
                "pushes the pass-gate pole higher, dynamic Miller compensation stabilizes both loads, and "
                "adaptive bias lowers light-load quiescent current."
            ),
            diagnostic_description="PM_light (deg), PM_full (deg), PSRR_10kHz (dB), Iq (uA), Vout (V).",
            operators=tuple(_LDO_OPERATORS.keys()),
        )

    @classmethod
    def check_environment(cls) -> Dict[str, Any]:
        return _check_ngspice_env("analoggym_ldo")

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        return _LDO_OPERATORS

    def constraints_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.spec.name,
            "pm_light_deg_min": self.min_pm_deg,
            "pm_full_deg_min": self.min_pm_deg,
            "psrr_10khz_db_min": self.min_psrr_db,
            "vin_v": self.vin_v,
            "vref_v": self.vref_v,
        }

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        if diagnostics.get("solver_failed"):
            return {"pm_light": -1.0, "pm_full": -1.0, "psrr": -1.0}
        pm_l = float(diagnostics.get("pm_light_deg", float("-inf")))
        pm_f = float(diagnostics.get("pm_full_deg", float("-inf")))
        psrr = float(diagnostics.get("psrr_10khz_db", float("-inf")))
        if not (math.isfinite(pm_l) and math.isfinite(pm_f) and math.isfinite(psrr)):
            return {"pm_light": -1.0, "pm_full": -1.0, "psrr": -1.0}
        return {
            "pm_light": (pm_l - self.min_pm_deg) / max(self.min_pm_deg, 10.0),
            "pm_full": (pm_f - self.min_pm_deg) / max(self.min_pm_deg, 10.0),
            "psrr": (psrr - self.min_psrr_db) / max(self.min_psrr_db, 10.0),
        }

    def candidate_topologies(self) -> List[Topology]:
        t1 = make_domain_topology(
            name="T1_Basic_LDO",
            type_id="ldo_basic_base",
            domain_name=self.spec.name,
            param_bounds={
                "W_ea_um": (10.0, 200.0),
                "L_ea_um": (0.18, 2.0),
                "W_pass_um": (400.0, 6000.0),
                "L_pass_um": (0.18, 1.0),
                "I_ea_uA": (10.0, 250.0),
                "R_f1_kOhm": (40.0, 120.0),
                "R_f2_kOhm": (100.0, 220.0),
                "C_esr_Ohm": (0.05, 3.0),
            },
            param_units={
                "W_ea_um": "um", "L_ea_um": "um", "W_pass_um": "um", "L_pass_um": "um",
                "I_ea_uA": "uA", "R_f1_kOhm": "kOhm", "R_f2_kOhm": "kOhm", "C_esr_Ohm": "Ohm",
            },
            structure_spec={"parent_type_id": None, "operations": []},
        )
        oracle_ops = [
            {"operator": "add_dynamic_miller_comp", **_LDO_OPERATORS["add_dynamic_miller_comp"]},
            {"operator": "add_adaptive_bias", **_LDO_OPERATORS["add_adaptive_bias"]},
            {"operator": "add_feedforward_psrr", **_LDO_OPERATORS["add_feedforward_psrr"]},
        ]
        oracle_bounds = dict(t1.param_bounds)
        oracle_units = dict(t1.param_units)
        for op in oracle_ops:
            for ch in op["parameter_changes"]:
                oracle_bounds[ch["name"]] = tuple(ch["bounds"])
                oracle_units[ch["name"]] = ch["unit"]
        oracle = make_domain_topology(
            name="Oracle_Miller_AdaptBias_FF_LDO",
            type_id="ldo_oracle_miller_adapt_ff",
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
        return _sample_random_op_sketch(parent, _LDO_OPERATORS, rng)

    def _run_load_corner(self, topology: Topology, params: Mapping[str, float], r_load_ohm: float, ngspice: str) -> Dict[str, float]:
        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        w_ea = max(float(params.get("W_ea_um", 50.0)), 1.0)
        l_ea = max(float(params.get("L_ea_um", 0.5)), 0.18)
        w_pass = max(float(params.get("W_pass_um", 2000.0)), 50.0)
        l_pass = max(float(params.get("L_pass_um", 0.35)), 0.18)
        i_ea = max(float(params.get("I_ea_uA", 50.0)), 2.0)
        if "add_adaptive_bias" in ops and r_load_ohm > 500.0:
            i_ea *= max(0.25, 1.0 - float(params.get("k_adapt_bias", 0.3)))
        rf1 = max(float(params.get("R_f1_kOhm", 100.0)), 1.0)
        rf2 = max(float(params.get("R_f2_kOhm", 200.0)), 1.0)
        r_esr = max(float(params.get("C_esr_Ohm", 0.5)), 0.01)

        model_header = (
            f'.lib "{self.pdk_lib_path}" tt\n'
            if self.pdk_lib_path and Path(self.pdk_lib_path).is_file()
            else _BUILTIN_130NM_MODEL
        )
        has_cascode_ea = "add_cascode_ea" in ops
        ea_out = "n_eac" if has_cascode_ea else "n_ea"
        lines = [
            "* PowerAgent AnalogGym-LDO netlist",
            model_header,
            f"VDD vdd 0 DC {self.vin_v:.4f} AC 1.0",
            f"VREF vref 0 DC {self.vref_v:.4f}",
            f"IEA ntail 0 DC {i_ea:.4f}u",
            f"M1 nmir vfb ntail 0 nch_130 W={w_ea:.3f}u L={l_ea:.3f}u",
            f"M2 n_ea vref ntail 0 nch_130 W={w_ea:.3f}u L={l_ea:.3f}u",
            f"M3 nmir nmir vdd vdd pch_130 W={w_ea * 0.6:.3f}u L={l_ea:.3f}u",
            f"M4 {ea_out} nmir vdd vdd pch_130 W={w_ea * 0.6:.3f}u L={l_ea:.3f}u",
        ]
        if has_cascode_ea:
            wc = max(float(params.get("W_ea_casc_um", 40.0)), 1.0)
            vc = float(np.clip(params.get("V_ea_casc_V", 1.15), 0.7, self.vin_v - 0.15))
            lines.extend([
                f"VBCAS vbc 0 DC {vc:.4f}",
                f"MCAS n_eac vbc n_ea 0 nch_130 W={wc:.3f}u L=0.35u",
            ])
        gate_node = ea_out
        if "add_buffer_stage" in ops:
            wb = max(float(params.get("W_buf_um", 80.0)), 5.0)
            ib = max(float(params.get("I_buf_uA", 40.0)), 2.0)
            # PMOS source-follower level-shifter raises gate voltage toward VDD-Vsg_p
            # so MPASS operates in saturation instead of being slammed into triode.
            lines.extend([
                f"MBUF 0 {ea_out} ngate vdd pch_130 W={wb:.3f}u L=0.35u",
                f"IBUF vdd ngate DC {ib:.4f}u",
            ])
            gate_node = "ngate"
        lines.extend([
            f"MPASS vout {gate_node} vdd vdd pch_130 W={w_pass:.3f}u L={l_pass:.3f}u",
            f"RF1 vout vfb {rf1:.3f}k",
            f"RF2 vfb 0 {rf2:.3f}k",
            f"RLOAD vout 0 {r_load_ohm:.2f}",
            f"RESR vout ncap {r_esr:.4f}",
            f"COUT ncap 0 {self.c_out_nf:.3f}n",
        ])
        if "add_dynamic_miller_comp" in ops:
            cm = max(float(params.get("C_m_pF", 2.0)), 0.1)
            rm = max(float(params.get("R_m_kOhm", 2.0)), 0.05)
            lines.extend([f"RM {ea_out} nrm {rm:.4f}k", f"CM nrm vout {cm:.4f}p"])
        if "add_feedforward_psrr" in ops:
            cff = max(float(params.get("C_ff_pF", 1.5)), 0.05)
            rff = max(float(params.get("R_ff_kOhm", 1.0)), 0.05)
            lines.extend([f"RFF vdd nrff {rff:.4f}k", f"CFF nrff {gate_node} {cff:.4f}p"])
        lines.extend([
            ".control",
            "op",
            "let iq_a = -i(VDD) - v(vout)/" + f"{r_load_ohm:.2f}",
            "print iq_a",
            "let vout_dc = v(vout)",
            "print vout_dc",
            "ac dec 30 10 100Meg",
            "let psrr_db = -vdb(vout)",
            "let ph_deg = cph(vout) * 180 / 3.14159265358979",
            "meas ac psrr_10k FIND psrr_db AT=10000",
            "meas ac pm_est FIND ph_deg AT=100000",
            "print psrr_10k pm_est",
            ".endc",
            ".end",
        ])
        with tempfile.TemporaryDirectory() as tmpdir:
            sp_path = Path(tmpdir) / "ldo.sp"
            sp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            proc = subprocess.run([ngspice, "-b", str(sp_path)], capture_output=True, text=True, timeout=self.timeout_s, cwd=tmpdir)
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        pm_raw = _grab_spice_val(out, r"pm_est\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
        pm_deg = (180.0 + pm_raw) if (math.isfinite(pm_raw) and pm_raw < 0) else (pm_raw if math.isfinite(pm_raw) else 0.0)
        return {
            "rc": float(proc.returncode),
            "psrr_10k": _grab_spice_val(out, r"psrr_10k\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"),
            "pm_deg": pm_deg,
            "iq_uA": max(abs(_grab_spice_val(out, r"iq_a\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")) * 1e6, 1e-2),
            "vout_v": _grab_spice_val(out, r"vout_dc\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"),
        }

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        env = self.check_environment()
        if not env["ready"]:
            raise RuntimeError(f"External simulator 'ngspice' is required for {self.spec.name}. Install via: {env['install_hint']}")
        try:
            light = self._run_load_corner(topology, params, 1200.0, env["ngspice_path"])
            full = self._run_load_corner(topology, params, 24.0, env["ngspice_path"])
        except subprocess.TimeoutExpired:
            return SimResult(params={k: float(v) for k, v in params.items()}, bv=0.0, rsp=0.0, fom=-1e3, feasible=False, diagnostics={"solver_failed": True, "error": "timeout"})
        if any(c["rc"] != 0 or not math.isfinite(c["psrr_10k"]) for c in (light, full)):
            return SimResult(params={k: float(v) for k, v in params.items()}, bv=0.0, rsp=0.0, fom=-1e3, feasible=False, diagnostics={"solver_failed": True, "error": "solver_failed"})
        worst_pm = min(light["pm_deg"], full["pm_deg"])
        worst_psrr = min(light["psrr_10k"], full["psrr_10k"])
        mean_iq = 0.5 * (light["iq_uA"] + full["iq_uA"])
        fom = worst_psrr / max(math.log10(1.0 + mean_iq), 0.2)
        feasible = bool(math.isfinite(fom) and worst_pm >= self.min_pm_deg and worst_psrr >= self.min_psrr_db)
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=float(worst_psrr),
            rsp=float(mean_iq),
            fom=float(fom),
            efield_profile=[round(light["pm_deg"], 2), round(full["pm_deg"], 2), round(worst_psrr, 2), round(mean_iq, 2)],
            efield_peak=float(worst_pm),
            feasible=feasible,
            diagnostics={
                "pm_light_deg": round(light["pm_deg"], 3),
                "pm_full_deg": round(full["pm_deg"], 3),
                "psrr_10khz_db": round(worst_psrr, 3),
                "iq_uA": round(mean_iq, 3),
                "vout_full_v": round(full["vout_v"], 3) if math.isfinite(full["vout_v"]) else None,
            },
        )


__all__ = ["AnalogGymLDODomain", "AnalogGymOTADomain"]
