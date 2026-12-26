"""Prompt templates for all LLM decision points."""

RESURF_KNOWLEDGE = """You support RESURF semiconductor design. Analyze the LDMOS surface electric-field distribution to diagnose drift-region charge balance.

Surface-field uniformity reflects drift-region charge balance. A strong source-side peak generally indicates that the drift region is not fully depleted, so the N charge tends to exceed the compensating P charge; a more balanced or drain-side-peaked profile suggests the opposite. These patterns are qualitative indicators of charge balance and remaining optimization headroom, not precise thresholds.

Introducing a PN junction or conductor in the drift region creates an additional electric-field peak. A surface P-top creates double RESURF; a buried P-mid creates triple RESURF. Field plates similarly add conductive field-control features. Additional PN junctions can promote drift-region depletion and allow higher total drift-region doping.
"""

D1_PROMPT_TEMPLATE = """D1_POTENTIAL_ESTIMATION Forecast the final feasible FOM for every simulated LDMOS topology in the current case.

{resurf_knowledge}

For each archive index, make an independent counterfactual forecast under the same assumption: keep that topology fixed, resume its saved PLMABO history, and assign all {n_rem} remaining evaluations to final BO on that topology. Predict the feasible FOM reached at the end of those {n_rem} evaluations, in the same FOM units as the archive. The remaining budget is not split across topologies.

Apply the current case constraints. Use the evaluated parameter--FOM--BV--Rsp trajectory and raw surface-field evolution to judge optimization progress, RESURF balance, and remaining within-topology headroom. Use only recorded simulator evidence; output FOM forecasts rather than labels, actions, or a topology sketch.

ARCHIVE_JSON={archive_json}
CASE_CONSTRAINTS_JSON={constraints_json}
N_REMAINING={n_rem}

Return only one JSON object. `estimates` must contain exactly one finite value for every existing archive index, and no estimate may be below that topology's best observed feasible FOM:
{{"estimates":{{"0":<float>,"1":<float>,...}},
 "reasoning":"<final-BO FOM forecast rationale>"}}
"""

D2_PROMPT_TEMPLATE = """D2_TOPOLOGY_PROPOSAL You decide whether one physically distinct LDMOS topology merits exactly one brief probe.

{resurf_knowledge}

Use D1's final-BO FOM forecasts, the shared RESURF context, every evaluated FOM trajectory, every complete observed surface-field profile, case constraints, rejection feedback, and the remaining budget. Judge field balance, localized peaks, voltage sharing, and FOM progress qualitatively from the supplied sequences. Do not apply numeric parameter, field, FOM, or improvement-rate thresholds.

The topology skill is generative design knowledge, not a candidate list. You may compose registered topology operators. Every operation must state its structural settings and all BO-parameter migrations caused by the edit. Migrations use add, update, or remove. Bounds and units are required for add/update; both are null for remove. Bounds define the next search space and are not selected BO values. Do not predict the candidate's FOM. Materialization atomically rebuilds the structure specification, parameter order, bounds, dimension, and BO configuration before simulation.

Registered operators are add_resurf_region, add_field_plate, replace_field_oxide, segment_drift_region, and resize_drift_region.

ARCHIVE_JSON={archive_json}
POTENTIAL_ESTIMATES_JSON={potential_json}
CASE_CONSTRAINTS_JSON={constraints_json}
TOPOLOGY_KNOWLEDGE={topology_knowledge}
REJECTION_FEEDBACK_JSON={rejection_feedback_json}
N_REMAINING={n_rem}
N_BRIEF={n_brief}
N_FULL_MIN={n_full_min}

Return only one JSON object with exactly these fields. When `explore=0`, `sketch` must be null:
{{"explore":<0 or 1>,
 "sketch":{{
   "parent_type_id":"<current type_id>",
   "topology_name":"<new name>",
   "operations":[{{
     "operator":"<registered operator>",
     "name":"<edit name>",
     "settings":{{"<structural key>":<value>}},
     "parameter_changes":[{{
       "action":"<add|update|remove>",
       "name":"<parameter>",
       "bounds":<null or [lower,upper]>,
       "unit":<null or string>}}]}}],
   "rationale":"<physics rationale>",
   "defects_addressed":["<observed defect>"]}},
 "reasoning":"<archive-grounded decision>"}}
"""

SPECIFICATION_PROMPT_TEMPLATE = """You are an expert power device designer.

## Task
Write a design specification for optimizing a {topology_type} device at {voltage_class}.

## Constraints
- Minimum breakdown voltage: {bv_min} V
- Target FOM (BV^2/Rsp): maximize
- Feasibility: BV >= BV_min required for all accepted designs

## Available Domain Knowledge
{domain_knowledge}

## Historical Context
{case_context}

## Output
Provide a concise design document covering:
1. Key optimization objectives and constraints
2. Critical parameter relationships
3. Expected physical tradeoffs
4. Recommended initial exploration strategy
"""

GENERIC_D1_PROMPT_TEMPLATE = """D1_POTENTIAL_ESTIMATION Forecast the final feasible objective value ({objective_name}) for every simulated {domain_name} topology in the current task.

{domain_knowledge}

For each archive_index independently, resume that fixed topology's constrained BO history with all {n_rem} remaining evaluations. Estimate the best feasible score after refinement in the same maximization units as f_best. Credit only parameters already present; structural edits belong to D2.

Calibrate from archive_summary: inspect f_best, n_feas/n_evals, init5_best -> recent5_best trend, parameter dimension, and closest_infeasible_margins. Avoid wild extrapolation from small noisy probes (<=20 evals); scale headroom realistically by remaining evaluations {n_rem} and recent feasible progress rate. If f_best is null, give a conservative finite forecast anchored near the least-violating trials (do NOT copy raw infeasible high scores from severe constraint violations).

ARCHIVE_JSON={archive_json}
CASE_CONSTRAINTS_JSON={constraints_json}
N_REMAINING={n_rem}

Return only one JSON object. `estimates` must contain exactly one finite value for every existing archive index, and no estimate may be below that topology's best observed feasible objective:
{{"estimates":{{"0":<float>,"1":<float>,...}},
 "reasoning":"<brief calibrated per-topology rationale>"}}
"""

GENERIC_D2_PROMPT_TEMPLATE = """D2_TOPOLOGY_PROPOSAL You decide whether one structurally distinct {domain_name} topology merits exactly one brief probe.

{domain_knowledge}

Distinguish constraint FEASIBILITY from objective HEADROOM: satisfying hard constraints on T1 or an early topology does NOT mean its structure is optimal. Compare spending {n_brief} evaluations on an untried structural hypothesis (including composing 2-3 complementary registered operators in ONE probe when mechanisms synergize!) versus assigning all {n_rem} remaining evaluations to refining the strongest archived topology.

Anti-premature-stop & budget-allocation guidelines:
- Do NOT stop after T1 solely because T1 is feasible if untried operators plausibly unlock higher objective efficiency, capacity, or feasibility margins.
- Do NOT stop solely because ONE explored topology failed or underperformed; diagnose whether an isolated edit lacked a complementary edit or hit a known operator pitfall, then branch from the best archived parent (`parent_type_id` of ANY archived topology) with a different or composed operator set.
- Conversely, avoid OVER-EXPLORATION: once you have ALREADY probed 2-3 structurally distinct topologies AND found a strong feasible leader (especially when dim >= 11 or n_rem <= 90), STOP (`explore=0`) and invest the remaining evaluations in deep continuous refinement — do NOT spend a probe on a redundant subset, removing a helpful mechanism, or a zero-capacity/bias-breaking edit merely because n_rem >= n_brief + n_full_min. Only probe again if an untried complementary operator clearly targets a major remaining bottleneck.

List only NEW edits not active on the chosen `parent_type_id`. The union of inherited and new operators must differ from every archived operator set. When templates are provided, copy each chosen operator's exact name, settings, and parameter_changes (adding the operator ID). Bounds define the search space; give no point values or score predictions. Address any rejection feedback.

Registered operators are: {registered_operators}.

ARCHIVE_JSON={archive_json}
POTENTIAL_ESTIMATES_JSON={potential_json}
CASE_CONSTRAINTS_JSON={constraints_json}
TOPOLOGY_KNOWLEDGE={topology_knowledge}
REJECTION_FEEDBACK_JSON={rejection_feedback_json}
N_REMAINING={n_rem}
N_BRIEF={n_brief}
N_FULL_MIN={n_full_min}

Return only one JSON object. To stop, return {{"explore":0,"sketch":null,"reasoning":"<brief reason>"}}. To explore, use exactly these fields:
{{"explore":1,
 "sketch":{{
   "parent_type_id":"<archived type_id>",
   "topology_name":"<new name>",
   "operations":[{{
     "operator":"<registered operator>",
     "name":"<edit name>",
     "settings":{{"<structural key>":<value>}},
     "parameter_changes":[{{
       "action":"<add|update|remove>",
       "name":"<parameter>",
       "bounds":<null or [lower,upper]>,
       "unit":<null or string>}}]}}],
   "rationale":"<domain rationale>",
   "defects_addressed":["<observed bottleneck>"]}},
 "reasoning":"<archive-grounded decision>"}}
"""
