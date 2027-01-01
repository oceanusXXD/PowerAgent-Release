"""2B: RoboGrammar-MuJoCo morphology-control co-design adapter (Domain 2 - Robotics open-source benchmark).

References: RoboGrammar (SIGGRAPH Asia 2020), RoboMorph (arXiv:2407.08626).
Simulator: MuJoCo rigid-body physics engine with obstacle-step terrain and closed-loop CPG controller.
Never fabricates metrics when `mujoco` is not installed.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ...simulator.interface import SimResult, Topology
from ..base import DomainAdapter, DomainSpec, make_domain_topology


_OPERATOR_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "add_limb_pair": {
        "name": "rear_limb_pair",
        "settings": {"attach_pos": "rear"},
        "parameter_changes": [
            {"action": "add", "name": "rear_limb_len_m", "bounds": [0.18, 0.55], "unit": "m"},
            {"action": "add", "name": "rear_cpg_amp_rad", "bounds": [0.15, 0.95], "unit": "rad"},
            {"action": "add", "name": "rear_phase_offset_rad", "bounds": [0.0, 6.283], "unit": "rad"},
        ],
    },
    "split_limb_joint": {
        "name": "knee_joint_split",
        "settings": {"segment_ratio": 0.5},
        "parameter_changes": [
            {"action": "add", "name": "knee_kp", "bounds": [15.0, 120.0], "unit": "Nm/rad"},
            {"action": "add", "name": "knee_cpg_amp_rad", "bounds": [0.10, 0.85], "unit": "rad"},
        ],
    },
    "add_torso_segment": {
        "name": "spine_segment",
        "settings": {"joint_axis": "y"},
        "parameter_changes": [
            {"action": "add", "name": "torso_seg_len_m", "bounds": [0.20, 0.60], "unit": "m"},
            {"action": "add", "name": "spine_kp", "bounds": [15.0, 140.0], "unit": "Nm/rad"},
        ],
    },
    "change_joint_type": {
        "name": "hip_stiffness_range",
        "settings": {"mode": "compliant_hinge"},
        "parameter_changes": [
            {"action": "add", "name": "hip_damping", "bounds": [0.5, 10.0], "unit": "Nms/rad"},
        ],
    },
    "add_passive_tail": {
        "name": "balance_tail",
        "settings": {"actuated": False},
        "parameter_changes": [
            {"action": "add", "name": "tail_len_m", "bounds": [0.15, 0.65], "unit": "m"},
            {"action": "add", "name": "tail_stiffness", "bounds": [2.0, 40.0], "unit": "Nm/rad"},
        ],
    },
}


class RoboGrammarMuJoCoDomain(DomainAdapter):
    """Terrain-traversal rigid-body robot morphology + CPG control co-design benchmark via MuJoCo."""

    def __init__(
        self,
        terrain: str = "steps",
        max_torque: float = 60.0,
        max_mass: float = 28.0,
        cot_alpha: float = 0.25,
        sim_seconds: float = 6.0,
        n_perturbations: int = 3,
    ) -> None:
        super().__init__()
        self.terrain = terrain
        self.max_torque = float(max_torque)
        self.max_mass = float(max_mass)
        self.cot_alpha = float(cot_alpha)
        self.sim_seconds = float(sim_seconds)
        self.n_perturbations = int(n_perturbations)
        self.spec = DomainSpec(
            name="robogrammar_ridged_gap" if terrain == "ridged_gap" else "robogrammar_steps",
            objective_name="Energy-Weighted Distance Dist / (1 + alpha*CoT)",
            objective_direction="maximize",
            domain_knowledge=(
                f"Rigid-body robot morphology and CPG control co-design simulated in MuJoCo over {terrain} terrain. "
                "A 2-limb single-torso baseline struggles with pitch/roll instability and torque saturation. "
                "Adding a rear limb pair expands the support polygon, splitting knee joints adds step clearance, "
                "adding a torso spine segment helps gap bridging and terrain compliance, and adding a passive tail damps pitch oscillations."
            ),
            diagnostic_description=(
                "Mean signed distance_m, cot and torque_sat_ratio, worst max_tilt_deg, total_mass_kg."
            ),
            operators=tuple(_OPERATOR_TEMPLATES.keys()),
        )

    @classmethod
    def check_environment(cls) -> Dict[str, Any]:
        has_mj = importlib.util.find_spec("mujoco") is not None
        return {
            "domain": "robogrammar_mujoco",
            "ready": has_mj,
            "has_mujoco": has_mj,
            "install_hint": "pip install mujoco",
        }

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        return _OPERATOR_TEMPLATES

    def constraints_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.spec.name,
            "terrain": self.terrain,
            "cot_alpha": self.cot_alpha,
            "max_torque_Nm": self.max_torque,
            "max_mass_kg": self.max_mass,
            "max_tilt_deg": 60.0,
        }

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        if diagnostics.get("solver_failed"):
            return {"tilt": -1.5, "mass": -1.0}
        tilt = float(diagnostics.get("max_tilt_deg", 180.0))
        mass = float(diagnostics.get("total_mass_kg", self.max_mass + 5.0))
        if not (math.isfinite(tilt) and math.isfinite(mass)):
            return {"tilt": -1.5, "mass": -1.0}
        return {
            "tilt": (60.0 - tilt) / 60.0,
            "mass": (self.max_mass - mass) / max(self.max_mass, 1.0),
        }

    def candidate_topologies(self) -> List[Topology]:
        t1 = make_domain_topology(
            name="T1_2Limb_SingleTorso",
            type_id="robot_2limb_base",
            domain_name=self.spec.name,
            param_bounds={
                "torso_len_m": (0.28, 0.70),
                "torso_radius_m": (0.04, 0.11),
                "limb_len_m": (0.18, 0.55),
                "hip_kp": (15.0, 120.0),
                "cpg_freq_hz": (0.5, 2.8),
                "cpg_amp_rad": (0.15, 0.95),
                "phase_lr_rad": (0.0, 6.283),
                "limb_radius_m": (0.02, 0.06),
            },
            param_units={
                "torso_len_m": "m",
                "torso_radius_m": "m",
                "limb_len_m": "m",
                "hip_kp": "Nm/rad",
                "cpg_freq_hz": "Hz",
                "cpg_amp_rad": "rad",
                "phase_lr_rad": "rad",
                "limb_radius_m": "m",
            },
            structure_spec={"parent_type_id": None, "operations": []},
        )
        if self.terrain == "ridged_gap":
            oracle_ops = [
                {"operator": "add_limb_pair", **_OPERATOR_TEMPLATES["add_limb_pair"]},
                {"operator": "add_torso_segment", **_OPERATOR_TEMPLATES["add_torso_segment"]},
                {"operator": "add_passive_tail", **_OPERATOR_TEMPLATES["add_passive_tail"]},
            ]
            oracle_name = "Oracle_Quadruped_Spine_Tail"
            oracle_tid = "robot_oracle_quad_spine_tail"
        else:
            oracle_ops = [
                {"operator": "add_limb_pair", **_OPERATOR_TEMPLATES["add_limb_pair"]},
                {"operator": "add_torso_segment", **_OPERATOR_TEMPLATES["add_torso_segment"]},
                {"operator": "add_passive_tail", **_OPERATOR_TEMPLATES["add_passive_tail"]},
            ]
            oracle_name = "Oracle_Quadruped_Spine_Tail"
            oracle_tid = "robot_oracle_quad_spine_tail"
        oracle_bounds = dict(t1.param_bounds)
        oracle_units = dict(t1.param_units)
        for op in oracle_ops:
            for ch in op["parameter_changes"]:
                oracle_bounds[ch["name"]] = tuple(ch["bounds"])
                oracle_units[ch["name"]] = ch["unit"]
        oracle = make_domain_topology(
            name=oracle_name,
            type_id=oracle_tid,
            domain_name=self.spec.name,
            param_bounds=oracle_bounds,
            param_units=oracle_units,
            structure_spec={"parent_type_id": t1.type_id, "operations": oracle_ops},
        )
        return [t1, oracle]

    def sample_random_valid_sketch(
        self,
        parent: Topology,
        rng: np.random.Generator,
        explored_signatures: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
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

    def _build_mjcf(self, topology: Topology, params: Mapping[str, float]) -> tuple[str, List[tuple[float, float]]]:
        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        t_len = float(params.get("torso_len_m", 0.45))
        t_rad = float(params.get("torso_radius_m", 0.065))
        l_len = float(params.get("limb_len_m", 0.30))
        l_rad = float(params.get("limb_radius_m", 0.03))
        hip_kp = float(params.get("hip_kp", 50.0))
        hip_damp = float(params.get("hip_damping", 2.0))
        cpg_amp = float(params.get("cpg_amp_rad", 0.5))
        phase_lr = float(params.get("phase_lr_rad", math.pi))

        actuators: List[str] = []
        cpg_meta: List[tuple[float, float]] = []
        bodies: List[str] = []

        def _add_leg(tag: str, x_off: float, side: int, length: float, amp: float, phase: float) -> None:
            y_off = side * (t_rad + l_rad + 0.08)
            if "split_limb_joint" in ops:
                half = length * 0.5
                knee_kp = float(params.get("knee_kp", 45.0))
                knee_amp = float(params.get("knee_cpg_amp_rad", 0.4))
                bodies.append(
                    f"""
      <body name="thigh_{tag}" pos="{x_off:.3f} {y_off:.3f} 0">
        <joint name="hip_{tag}" type="hinge" axis="0 1 0" range="-55 55" damping="{hip_damp:.2f}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-half:.3f}" size="{l_rad:.3f}" density="320" friction="1.2 0.02 0.002"/>
        <body name="shin_{tag}" pos="0 0 {-half:.3f}">
          <joint name="knee_{tag}" type="hinge" axis="0 1 0" range="-60 20" damping="{hip_damp:.2f}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-half:.3f}" size="{l_rad * 0.85:.3f}" density="260" friction="1.2 0.02 0.002"/>
          <geom type="sphere" pos="0 0 {-half:.3f}" size="{l_rad * 1.15:.3f}" density="200" friction="1.4 0.02 0.002"/>
        </body>
      </body>"""
                )
                actuators.append(f'<position name="act_hip_{tag}" joint="hip_{tag}" kp="{hip_kp:.2f}" forcerange="-{self.max_torque:.1f} {self.max_torque:.1f}"/>')
                cpg_meta.append((amp * 0.7, phase))
                actuators.append(f'<position name="act_knee_{tag}" joint="knee_{tag}" kp="{knee_kp:.2f}" forcerange="-{self.max_torque:.1f} {self.max_torque:.1f}"/>')
                cpg_meta.append((knee_amp * 0.5, phase + 0.5 * math.pi))
            else:
                bodies.append(
                    f"""
      <body name="leg_{tag}" pos="{x_off:.3f} {y_off:.3f} 0">
        <joint name="hip_{tag}" type="hinge" axis="0 1 0" range="-55 55" damping="{hip_damp:.2f}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-length:.3f}" size="{l_rad:.3f}" density="320" friction="1.2 0.02 0.002"/>
        <geom type="sphere" pos="0 0 {-length:.3f}" size="{l_rad * 1.1:.3f}" density="200" friction="1.4 0.02 0.002"/>
      </body>"""
                )
                actuators.append(f'<position name="act_hip_{tag}" joint="hip_{tag}" kp="{hip_kp:.2f}" forcerange="-{self.max_torque:.1f} {self.max_torque:.1f}"/>')
                cpg_meta.append((amp * 0.7, phase))

        _add_leg("fl", t_len * 0.4, 1, l_len, cpg_amp, 0.0)
        _add_leg("fr", t_len * 0.4, -1, l_len, cpg_amp, phase_lr)
        if "add_limb_pair" in ops:
            r_len = float(params.get("rear_limb_len_m", 0.30))
            r_amp = float(params.get("rear_cpg_amp_rad", 0.5))
            r_ph = float(params.get("rear_phase_offset_rad", math.pi))
            _add_leg("rl", -t_len * 0.4, 1, r_len, r_amp, r_ph)
            _add_leg("rr", -t_len * 0.4, -1, r_len, r_amp, r_ph + phase_lr)
        if "add_torso_segment" in ops:
            s_len = float(params.get("torso_seg_len_m", 0.30))
            s_kp = float(params.get("spine_kp", 50.0))
            bodies.append(
                f"""
      <body name="spine_ext" pos="{-t_len * 0.55:.3f} 0 0">
        <joint name="spine_j" type="hinge" axis="0 1 0" range="-30 30" damping="1.5"/>
        <geom type="capsule" fromto="0 0 0 {-s_len:.3f} 0 0" size="{t_rad * 0.85:.3f}" density="700"/>
      </body>"""
            )
            actuators.append(f'<position name="act_spine" joint="spine_j" kp="{s_kp:.2f}" forcerange="-{self.max_torque:.1f} {self.max_torque:.1f}"/>')
            cpg_meta.append((0.15, 0.5 * math.pi))
        if "add_passive_tail" in ops:
            tl = float(params.get("tail_len_m", 0.35))
            tk = float(params.get("tail_stiffness", 10.0))
            bodies.append(
                f"""
      <body name="tail" pos="{-t_len * 0.55:.3f} 0 {t_rad * 0.5:.3f}">
        <joint name="tail_j" type="hinge" axis="0 1 0" range="-40 40" stiffness="{tk:.2f}" damping="1.0"/>
        <geom type="capsule" fromto="0 0 0 {-tl:.3f} 0 0.05" size="{t_rad * 0.35:.3f}" density="500"/>
      </body>"""
            )

        obstacles = ""
        if self.terrain == "steps":
            obstacles = "\n".join(
                f'    <geom name="step_{i}" type="box" pos="{1.2 + i * 1.1:.2f} 0 {0.02 + i * 0.015:.3f}" size="0.30 2.0 {0.02 + i * 0.015:.3f}" rgba="0.6 0.6 0.6 1"/>'
                for i in range(6)
            )
        elif self.terrain == "ridged_gap":
            # Alternating low-elevation ridges and recessed gap troughs testing span & pitch balance
            parts = []
            for i in range(6):
                rx = 1.0 + i * 1.35
                rz = 0.035 + 0.012 * (i % 3)
                parts.append(
                    f'    <geom name="ridge_{i}" type="box" pos="{rx:.2f} 0 {rz:.3f}" euler="0 {8 if i % 2 == 0 else -8} 0" size="0.38 2.0 {rz:.3f}" rgba="0.55 0.65 0.72 1"/>'
                )
            obstacles = "\n".join(parts)

        z0 = max(l_len + l_rad * 1.1 + 0.02, 0.25)
        mjcf = f"""
<mujoco model="poweragent_robot">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="20 5 0.1" friction="1.2 0.02 0.002"/>
{obstacles}
    <body name="torso" pos="0 0 {z0:.3f}">
      <freejoint/>
      <geom name="torso_geom" type="capsule" fromto="{-t_len * 0.5:.3f} 0 0 {t_len * 0.5:.3f} 0 0" size="{t_rad:.3f}" density="320"/>
      {''.join(bodies)}
    </body>
  </worldbody>
  <actuator>
    {''.join(actuators)}
  </actuator>
</mujoco>
"""
        return mjcf, cpg_meta

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        env = self.check_environment()
        if not env["ready"]:
            raise RuntimeError(
                f"External package 'mujoco' is required for {self.spec.name}. "
                f"Install via: {env['install_hint']}"
            )
        import mujoco

        mjcf, cpg_meta = self._build_mjcf(topology, params)
        try:
            model = mujoco.MjModel.from_xml_string(mjcf)
        except Exception as exc:
            return SimResult(
                params={k: float(v) for k, v in params.items()},
                bv=0.0,
                rsp=0.0,
                fom=-1e2,
                feasible=False,
                diagnostics={"solver_failed": True, "error": "solver_failed", "detail": str(exc)},
            )
        total_mass = float(np.sum(model.body_mass))
        freq = float(params.get("cpg_freq_hz", 1.2))
        omega = 2.0 * math.pi * freq
        n_steps = int(self.sim_seconds / model.opt.timestep)

        scores, dists, cots, max_tilts, sat_ratios = [], [], [], [], []
        for p_idx in range(self.n_perturbations):
            data = mujoco.MjData(model)
            data.qpos[3:7] = [1.0, 0.01 * (p_idx - 1), 0.015 * (p_idx - 1), 0.0]
            energy = 0.0
            sat_count = 0
            tot_act = max(model.nu * n_steps, 1)
            max_tilt_deg = 0.0
            diverged = False
            for step in range(n_steps):
                t = step * model.opt.timestep
                for j, (amp, phase) in enumerate(cpg_meta[: model.nu]):
                    data.ctrl[j] = amp * math.sin(omega * t + phase)
                mujoco.mj_step(model, data)
                if not np.all(np.isfinite(data.qpos)):
                    diverged = True
                    break
                torques = np.abs(data.actuator_force)
                energy += float(np.sum(torques * np.abs(data.actuator_velocity))) * model.opt.timestep
                sat_count += int(np.sum(torques >= 0.95 * self.max_torque))
                w, x, y, z = data.qpos[3:7]
                pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
                roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
                max_tilt_deg = max(max_tilt_deg, math.degrees(max(abs(pitch), abs(roll))))
            if diverged:
                return SimResult(
                    params={k: float(v) for k, v in params.items()},
                    bv=total_mass,
                    rsp=0.0,
                    fom=-1e2,
                    feasible=False,
                    diagnostics={"solver_failed": True, "error": "diverged"},
                )
            dist = float(data.qpos[0])
            cot = energy / max(total_mass * 9.81 * max(abs(dist), 0.1), 1e-3)
            score = dist / (1.0 + self.cot_alpha * cot)
            scores.append(score)
            dists.append(dist)
            cots.append(cot)
            max_tilts.append(max_tilt_deg)
            sat_ratios.append(sat_count / tot_act)

        mean_score = float(np.mean(scores))
        mean_dist = float(np.mean(dists))
        mean_cot = float(np.mean(cots))
        worst_tilt = float(np.max(max_tilts))
        mean_sat = float(np.mean(sat_ratios))
        feasible = bool(total_mass <= self.max_mass and worst_tilt <= 60.0 and math.isfinite(mean_score))
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=float(mean_dist),
            rsp=float(mean_cot),
            fom=mean_score,
            efield_profile=[round(mean_dist, 3), round(mean_cot, 3), round(worst_tilt, 2), round(mean_sat, 3)],
            efield_peak=worst_tilt,
            feasible=feasible,
            diagnostics={
                "distance_m": round(mean_dist, 3),
                "cot": round(mean_cot, 3),
                "max_tilt_deg": round(worst_tilt, 2),
                "torque_sat_ratio": round(mean_sat, 4),
                "total_mass_kg": round(total_mass, 3),
            },
        )
