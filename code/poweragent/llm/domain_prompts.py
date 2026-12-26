"""Per-benchmark DomainPromptSpec registry for PowerAgent + PLMABO (v5).

Keeps outer D1--D3 and inner A1--A2 algorithm logic unchanged across all 10 benchmarks
while injecting physically accurate modeling rules, diagnostic interpretations,
operator synergy/pitfall hints (no Oracle topology names or optimal parameter values),
and anti-hack constraints. Supports ablation modes:
  - "full": all 4 slots
  - "diag_only": diagnostic interpretation + anti-hack only (Appendix B-2)
  - "none": generic black-box framing (RQ2 Table 2 w/o Domain Prompt)
  - "blinded": anonymized symbols hiding domain identity and physical terms (Appendix D-3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DomainPromptSpec:
    """Structured four-slot prompt specification for one benchmark."""

    domain_id: str
    physics_rules: str
    diagnostic_interpretation: str
    operator_hints: str
    anti_hack_constraints: str

    def render(self, mode: str = "full") -> str:
        norm = (mode or "full").strip().lower()
        if norm == "none":
            return (
                "Generic black-box constrained optimization with heterogeneous structural "
                "configurations. Maximize the recorded objective while satisfying feasibility "
                "constraints using only registered operators and observed numeric trajectories."
            )
        if norm == "blinded":
            return (
                "Task ID: SYM_TASK. Optimize scalar objective OBJ subject to hidden feasibility "
                "constraints C_1..C_m over continuous variables x_1..x_d and structural edits "
                "OP_1..OP_k. Use only observed numeric trajectories, feasibility indicators, "
                "and residual diagnostic channels z_1..z_r. Do not assume domain semantics; "
                "never emit unregistered operators or out-of-bounds parameter values."
            )
        if norm == "diag_only":
            return (
                f"## Diagnostic Interpretation\n{self.diagnostic_interpretation}\n\n"
                f"## Constraints\n{self.anti_hack_constraints}"
            )
        return (
            f"## Domain Physics & Modeling Rules\n{self.physics_rules}\n\n"
            f"## Diagnostic Interpretation\n{self.diagnostic_interpretation}\n\n"
            f"## Operator Trigger Hints\n{self.operator_hints}\n\n"
            f"## Anti-Hack Constraints\n{self.anti_hack_constraints}"
        )


DOMAIN_PROMPT_SPECS: Dict[str, DomainPromptSpec] = {
    "analoggym_ota": DomainPromptSpec(
        domain_id="D1-A_analoggym_ota",
        physics_rules=(
            "Maximize efficiency FoM_S = ugbw_mhz * c_load_pf / idd_uA under dc_gain_db >= limit, "
            "phase_margin_deg >= limit, and ugbw_mhz > 0. Passing DC gain on a single-stage 5T OTA "
            "does NOT imply efficiency optimality: a single stage ties gain, bandwidth, and tail "
            "current together, bounding achievable UGBW per uA."
        ),
        diagnostic_interpretation=(
            "Inspect dc_gain_db, phase_margin_deg, ugbw_mhz, and idd_uA jointly. A zero ugbw_mhz "
            "means no unity-gain crossing exists (broken DC operating point or negative gain). "
            "Even when DC gain and PM pass comfortably, compare UGBW/I_DD efficiency headroom "
            "across structural families rather than tuning only the baseline 5T stage."
        ),
        operator_hints=(
            "To decouple bandwidth-per-current from single-stage transconductance limits, explore "
            "add_gain_stage (adds a second common-source stage, raising both gain and UGBW/I_DD "
            "substantially even when 5T already passes 40 dB). Pair with add_compensation (Miller "
            "C_c/R_z) for pole splitting and phase margin, and optionally test add_cascode for "
            "extra output resistance when headroom allows. Note pitfalls: add_current_mirror_load "
            "unbalances M3/M4 differential-pair DC bias (frequently destroying DC gain and unity "
            "crossing), and add_class_ab_output shifts the output DC operating point sharply and "
            "frequently collapses feasibility or FoM both alone and atop a two-stage OTA."
        ),
        anti_hack_constraints=(
            "Enforce the configured gain, phase, and positive-crossing limits. A high fom_s from "
            "an infeasible point cannot count as a valid solution."
        ),
    ),
    "analoggym_ldo": DomainPromptSpec(
        domain_id="D1-B_analoggym_ldo",
        physics_rules=(
            "Maximize worst-load psrr_10khz_db / max(log10(1 + iq_uA), 0.2) across 1200 ohm "
            "(light) and 24 ohm (full) loads. Because log10(1 + iq_uA) sits in the denominator, "
            "minimizing quiescent current iq_uA while preserving high PSRR_10kHz and dual-load "
            "phase margin strongly drives FoM."
        ),
        diagnostic_interpretation=(
            "Check pm_light_deg, pm_full_deg, psrr_10khz_db, iq_uA, and vout_full_v separately. "
            "Both PM values are phase proxies sampled at 100 kHz. Notice whether low FoM stems "
            "from weak PSRR rejection or from excess static current inflating the denominator."
        ),
        operator_hints=(
            "Prefer zero- or negative-Iq-cost edits first: add_adaptive_bias lowers light-load "
            "error-amplifier current directly; add_cascode_ea, add_dynamic_miller_comp, and "
            "add_feedforward_psrr boost loop gain, phase margin, or 10 kHz supply rejection without "
            "adding an extra DC bias branch. Combining zero-Iq PSRR/compensation edits with "
            "add_adaptive_bias improves both feasibility and FoM. Caution: add_buffer_stage injects "
            "a separate DC current source (I_buf_uA) directly from VDD, typically inflating iq_uA "
            "and hurting FoM unless phase margin cannot otherwise be stabilized."
        ),
        anti_hack_constraints=(
            "Both load phase margins and worst-load PSRR must pass configured thresholds. Do not "
            "infer dropout voltage or loop crossover frequency from the logged proxies."
        ),
    ),
    "mle_nomad2018": DomainPromptSpec(
        domain_id="D2-A_mle_nomad2018",
        physics_rules=(
            "Maximize -cv5_rmsle toward 0 (equal average of formation energy and bandgap RMSLE). "
            "Crystal targets depend on composition, unit-cell lattice, symmetry (spacegroup), and "
            "3D local atomic geometry. Single tree models on raw tabular features plateau on "
            "bandgap error and benefit from complementary geometry descriptors plus smooth models."
        ),
        diagnostic_interpretation=(
            "Compare rmsle_bandgap, rmsle_formation_energy, per_fold_errors, and train_val_gap. "
            "A wide train_val_gap signals overfitting favoring stronger regularization or a smooth "
            "blended branch. Fit time for LightGBM + geometry + KRR is typically well under 20 s "
            "versus the 120 s limit, so runtime headroom is ample for richer feature/model combos."
        ),
        operator_hints=(
            "Crystal geometry and symmetry features are fast and complementary: try "
            "add_crystal_rdf_descriptor (pair-distance histogram), add_bond_angle_coordination "
            "(local neighbor counts), and add_spacegroup_target_encoding (fold-internal symmetry "
            "prior). Pair feature edits with add_kernel_or_catboost_branch (smooth RBF kernel ridge "
            "blend), which markedly reduces train_val_gap and complements axis-aligned trees. "
            "Composing geometry + spacegroup encoding + KRR in one probe saves evaluation budget "
            "because these signals interact non-additively. Caution: add_coupled_multitarget_stack "
            "linearly blends bandgap with rescaled formation energy (different physical quantities "
            "and scales), which typically degrades bandgap RMSLE."
        ),
        anti_hack_constraints=(
            "Forecast nonpositive scores (-RMSLE). Keep preprocessing and target encoding strictly "
            "inside CV folds. Check fit_time_s and peak_mem_gb against limits."
        ),
    ),
    "mle_spooky_author": DomainPromptSpec(
        domain_id="D2-B_mle_spooky_author",
        physics_rules=(
            "Maximize -cv5_logloss for three-author attribution. Larger log10_lr_C weakens "
            "regularization. smooth_temp calibrates probability sharpness."
        ),
        diagnostic_interpretation=(
            "Compare per_fold_errors and train_val_gap at similar vocabulary sizes. Lower C or "
            "higher min_df helps when train loss falls while validation worsens."
        ),
        operator_hints=(
            "Use add_char_ngram_tfidf for character affixes, add_stylometric_stats for punctuation "
            "and length patterns, and add_nb_stack_branch to blend calibrated MultinomialNB "
            "probabilities with linear word models. Prefer compact features if near fit_time_s."
        ),
        anti_hack_constraints=(
            "Forecast nonpositive scores. Fit vocabularies and projections inside CV folds. "
            "Honor fit_time_s and peak_mem_gb limits."
        ),
    ),
    "jahs_cifar10": DomainPromptSpec(
        domain_id="D3-A_jahs_cifar10",
        physics_rules=(
            "Maximize valid_acc (%) under hard latency_ms and size_mb limits. Critically, the "
            "base CIFAR-10 cell contains only avgpool, skip, and zero edges (NO trainable "
            "convolutions), locking capacity far below the constraint boundary."
        ),
        diagnostic_interpretation=(
            "Inspect latency_margin_ms and size_margin_mb independently. Negative margin means "
            "infeasible. Resolution and depth dominate latency; width and conv3x3 count dominate "
            "model size. Low accuracy with positive margins signals severe capacity underuse."
        ),
        operator_hints=(
            "Adding trainable convolutions is essential: compare upgrade_edge_conv1x1 (very cheap "
            "channel mixing that preserves tight latency/size feasibility even at larger width "
            "and depth!) against upgrade_edge_conv3x3 (stronger spatial context at higher size "
            "and latency cost; conv3x3_bias_scale >= 0.4 adds extra conv edges). Compose conv "
            "upgrades with scale_cell_width_depth (widths 4/8/16, depths 1/3/5) and "
            "enable_swish_and_augment (Mish + TrivialAugment + res_level). Avoid "
            "add_skip_residual_path alone because it introduces zero trainable weights."
        ),
        anti_hack_constraints=(
            "Forecast 0..100 (%). Satisfy both latency and size limits. Ignore op_perturb_a and "
            "op_perturb_b (unused by the decoder)."
        ),
    ),
    "jahs_colorectal": DomainPromptSpec(
        domain_id="D3-B_jahs_colorectal",
        physics_rules=(
            "Maximize histology valid_acc (%) under latency and size limits. The base cell has "
            "no learned convolutional edges, so accuracy is bottlenecked by lack of trainable "
            "feature mixing and capacity."
        ),
        diagnostic_interpretation=(
            "Monitor latency_margin_ms and size_margin_mb separately. When latency binds before "
            "size, inspect resolution before shrinking width; when size binds, prefer 1x1 mixing "
            "or lower width instead of lowering epochs."
        ),
        operator_hints=(
            "Pair upgrade_edge_conv1x1 (low-cost channel mixing maintaining high feasibility) "
            "and/or upgrade_edge_conv3x3 (spatial texture filters) with scale_cell_width_depth "
            "and enable_swish_and_augment (Mish activation, TrivialAugment when aug_toggle>=0.5, "
            "and res_level). Combining 1x1 or 3x3+1x1 with scaling and Mish/augment achieves "
            "strong accuracy inside the 3.0 ms / 0.35 MB budget. Avoid add_skip_residual_path "
            "because it introduces zero trainable weights and replaces an existing edge."
        ),
        anti_hack_constraints=(
            "Forecast 0..100 (%) subject to both limits. Ignore unused op_perturb_a/b. "
            "Training loss is unavailable."
        ),
    ),
    "robogrammar_steps": DomainPromptSpec(
        domain_id="D4-A_robogrammar_steps",
        physics_rules=(
            "Maximize mean signed distance / (1 + cot_alpha * CoT) across perturbed starts over "
            "steps beginning near x=0.90 m. Both propulsion distance and low energy cost (CoT) "
            "matter, under hard max_tilt_deg <= 60 and total_mass_kg <= max_mass limits."
        ),
        diagnostic_interpretation=(
            "Inspect worst max_tilt_deg, distance_m, cot, torque_sat_ratio, and total_mass_kg. "
            "Separate backward sliding (negative distance) from forward tipping (tilt > 60 deg) "
            "and inefficient thrashing (high CoT). High-dimensional locomotion spaces have large "
            "initial variance: a single low short-probe score does not invalidate a gait family."
        ),
        operator_hints=(
            "Mechanical synergy is critical: adding add_limb_pair ALONE on a short rigid torso "
            "frequently causes conflicting front/rear moments and severe tipping (low initial "
            "feasibility). Compose add_limb_pair WITH longitudinal stabilization such as "
            "add_torso_segment (articulated spine extending body length) and/or add_passive_tail "
            "(pitch-damping counterbalance), or change_joint_type (hip damping). Also consider "
            "split_limb_joint for step clearance when hip-only legs stall against obstacles. "
            "Coordinate rear_phase_offset_rad with phase_lr_rad."
        ),
        anti_hack_constraints=(
            "Use recorded fom for ranking (mean of per-run ratios differs from ratio of means). "
            "Enforce tilt and mass limits on every accepted design."
        ),
    ),
    "robogrammar_ridged_gap": DomainPromptSpec(
        domain_id="D4-B_robogrammar_ridged_gap",
        physics_rules=(
            "Maximize mean signed distance / (1 + cot_alpha * CoT) over alternating inclined "
            "ridges starting near x=1.0 m, subject to max_tilt_deg <= 60 and total_mass_kg limits. "
            "Longer support wheelbase and pitch damping improve stability across tilted ridges."
        ),
        diagnostic_interpretation=(
            "Check worst max_tilt_deg across perturbations first, then distance_m, cot, and "
            "torque_sat_ratio. High tilt with low torque saturation points to static/dynamic "
            "balance rather than actuator force limits."
        ),
        operator_hints=(
            "Compare add_limb_pair (wider wheelbase) combined with add_torso_segment (longer "
            "spine span) and/or add_passive_tail (pitch stabilization). Test change_joint_type "
            "if oscillatory rocking wastes CoT. Coordinate front/rear leg phases and avoid "
            "discarding quadruped families prematurely from a small noisy initial sample."
        ),
        anti_hack_constraints=(
            "Respect max_mass_kg and max_tilt_deg limits. Rank strictly by recorded fom."
        ),
    ),
    "pybamm_fastcharge": DomainPromptSpec(
        domain_id="D5-A_pybamm_fastcharge",
        physics_rules=(
            "Maximize e_grav_wh_kg / charge_time_10_80_min from 10% SOC under strict coupled "
            "limits: reached_80pct=True, t_10_80 <= 26 min, min_plating_eta_v >= 0.0 V, and "
            "max_temp_c <= 58 C. The baseline single-stage CC graphite cell has an extremely "
            "narrow feasible window because high C-rate triggers BOTH lithium plating and "
            "overheating while low C-rate misses the 26-minute deadline."
        ),
        diagnostic_interpretation=(
            "Read reached_80pct first, then inspect all three coupled margins together: "
            "min_plating_eta_v (>= 0 V), max_temp_c (<= 58 C), and charge_time_10_80_min "
            "(<= 26 min). Also check ce_min_mol_m3 for electrolyte depletion. Before any feasible "
            "point exists, high raw FoM from fast plating/overheating runs is misleading."
        ),
        operator_hints=(
            "Each operator resolves a distinct coupled bottleneck, so composing complementary "
            "fixes in one probe dramatically raises feasibility and FoM ceiling: "
            "add_active_cooling_topology cuts peak temperature sharply (freeing 20-30 C of thermal "
            "headroom for higher charge rates); add_multistage_cc_protocol tapers stage-2 current "
            "to prevent high-SOC plating; split_particle_size_bimodal shrinks effective negative "
            "particle radius to ease solid-diffusion polarization and plating; "
            "enable_composite_si_graphite_anode BOTH boosts e_grav_wh_kg AND shrinks particle "
            "radius (si_particle_scale); add_dual_layer_porosity_grading relieves low ce_min "
            "electrolyte transport limitations. Single-operator probes often remain infeasible."
        ),
        anti_hack_constraints=(
            "Require reached_80pct=True and all time, plating, and temperature limits. An "
            "infeasible fast rollout cannot establish a feasible best."
        ),
    ),
    "pybamm_longlife": DomainPromptSpec(
        domain_id="D5-B_pybamm_longlife",
        physics_rules=(
            "Maximize e_grav_wh_kg = 250 * (1 + 0.55 * si_capacity_boost) * (1 - 0.18 * "
            "max(pos_porosity - 0.30, 0)) subject to capacity_retention_pct >= min_retention_pct, "
            "max_temp_c <= 58 C, and min_plating_eta_v >= 0 V. Without Si-graphite blending, "
            "e_grav_wh_kg is strictly capped at 250 Wh/kg."
        ),
        diagnostic_interpretation=(
            "Inspect e_grav_wh_kg alongside capacity_retention_pct (100 - sei_loss_pct - "
            "0.5*lam_loss_pct), min_plating_eta_v, and max_temp_c. If charge rates change "
            "retention/plating/temperature while e_grav stays flat, capacity-boosting chemistry "
            "and pos_porosity <= 0.30 are the levers for raising the objective."
        ),
        operator_hints=(
            "To raise e_grav_wh_kg above 250 Wh/kg, include enable_composite_si_graphite_anode "
            "(si_capacity_boost directly increases energy density while si_particle_scale eases "
            "diffusion). Pair it with add_active_cooling_topology, add_multistage_cc_protocol, "
            "and/or split_particle_size_bimodal to preserve high capacity retention, zero "
            "plating, and safe temperature across cycles."
        ),
        anti_hack_constraints=(
            "Use the configured cycle count and enforce retention, plating, and temperature "
            "constraints jointly. Never rank by retention alone."
        ),
    ),
}


def get_domain_prompt_spec(domain_name: str) -> DomainPromptSpec | None:
    """Look up DomainPromptSpec by adapter spec.name."""
    return DOMAIN_PROMPT_SPECS.get(str(domain_name).strip().lower())


def render_domain_prompt(domain_name: str, fallback_knowledge: str = "", mode: str = "full") -> str:
    """Render tailored prompt text for a domain under the requested ablation mode."""
    spec = get_domain_prompt_spec(domain_name)
    if spec is not None:
        return spec.render(mode=mode)
    if mode == "none":
        return "Generic black-box constrained optimization task."
    if mode == "blinded":
        return "Anonymized optimization task SYM_TASK. Optimize OBJ under constraints using only numeric logs."
    return fallback_knowledge


__all__ = [
    "DOMAIN_PROMPT_SPECS",
    "DomainPromptSpec",
    "get_domain_prompt_spec",
    "render_domain_prompt",
]
