---
name: LDMOS Topology Knowledge
description: This skill should be used when an agent must "reason about an LDMOS topology", "propose a physically distinct LDMOS structure", "interpret RESURF, field-plate, or field-oxide choices", or "check whether an LDMOS sketch is structural rather than a BO parameter change".
version: 0.2.0
---

# LDMOS Topology Knowledge

Use this skill as a qualitative design vocabulary for D2 reasoning and
materialization. Treat every entry as knowledge, never as a frozen candidate
pool. Permit combinations across the three axes below and permit structures
outside them when the observed evidence motivates a physically distinct sketch.

## Ground Every Proposal

- Use only simulated FOM, feasibility, BV, specific on-resistance, and complete
  surface-field histories from the current run.
- Identify the observed physical defect that the structural change is intended
  to address. Compare field shapes qualitatively; do not apply a hard-coded
  parameter, field, FOM, or improvement-rate threshold.
- Keep topology variables separate from the continuous BO vector. A new numeric
  setting inside an unchanged structure is not a new topology.
- Return a structural sketch, not a predicted FOM. Require materialization,
  process/simulator validation, and simulation before adding it to the archive.

## Axis 1: Drift-Region RESURF Structure

- **Single RESURF:** use one principal depleted drift-charge region between the
  body/channel side and drain side. This is the baseline vocabulary item.
- **Double RESURF:** introduce a second coupled depletion contribution, commonly
  through an explicitly located compensation or buried region. State the layer
  polarity, placement, extent, and junctions; the label alone is insufficient.
- **Triple RESURF:** introduce three coupled depletion contributions. State the
  complete layer stack and depletion interfaces. A reported example uses a
  P-type buried layer depleted from both sides, but that example is not the only
  permitted construction.
- **Segmented double RESURF:** vary one or more double-RESURF compensation
  regions laterally along the drift path. State segment count, ordering,
  polarity, and interfaces.
- **Segmented triple RESURF:** vary one or more triple-RESURF compensation
  regions laterally. State which of the three depletion contributions is
  segmented and how adjacent segments connect.

Treat the segmented labels as project-level composition vocabulary grounded in
segmented and multiple-resistivity drift-region research, not as universally
standardized device names. Do not infer a layer stack from a label.

## Axis 2: Field Plate

- **No field plate:** include no dedicated conductor extending over the drift
  region beyond the functional gate/contact geometry.
- **Floating polysilicon field plate:** place an electrically floating
  polysilicon conductor above part of the drift region, separated by dielectric
  and coupled capacitively to the device potentials.
- **Grounded metal field plate:** place a metal conductor above the drift region
  and explicitly connect it to the source/ground reference used by the case.
- **Floating metal field plate:** place an electrically isolated metal conductor
  above the drift region so its potential is set by capacitive coupling.

For every plate, declare material, electrical connection or floating status,
lateral span, vertical placement, and intervening dielectric. Treat those facts
as structural; do not assume that any plate type is always superior.

## Axis 3: Field Oxide

- **No field oxide:** use no dedicated thick drift-region isolation oxide beyond
  the gate dielectric required by the baseline device.
- **LOCOS:** use a locally oxidized field region with a gradual bird's-beak-like
  lateral transition into the active silicon.
- **STI:** use an oxide-filled shallow trench with explicit trench sidewalls,
  depth, and placement.
- **Sloped field oxide:** use a tapered or stepped oxide-thickness transition
  over the drift region and state the slope or step sequence qualitatively.

Do not collapse LOCOS, STI, and sloped oxide into a scalar oxide-thickness
change. Materialization must represent their different boundaries and process
constraints.

## Compose a Sketch

Describe, at minimum:

1. the parent topology and the observed defect being addressed;
2. one choice or free-form extension for each relevant axis;
3. the regions, conductors, dielectrics, junctions, and electrical connections
   that change relative to the parent;
4. topology-specific continuous parameter names and legal ranges for later BO,
   without choosing the BO values; and
5. materialization and compatibility checks required before simulation.

A combination such as double RESURF plus a floating-polysilicon field plate plus
STI is valid design language, but it is not pre-approved and has no inherited
performance ranking. Reject incompatible, duplicate, or unmaterializable
combinations and request a replacement without consuming a simulator evaluation.

## Emit Executable Operations

Read `references/topology-operations.md` before emitting D2. Use only its five
registered operators and exact JSON schema. Every operator must contain its
structural `settings` and a complete `parameter_changes` list:

- `add` introduces a topology-specific BO parameter with bounds and unit;
- `update` replaces the bounds and unit of an inherited parameter; and
- `remove` deletes an inherited parameter and uses null bounds and unit.

Apply all structural edits and parameter changes as one transaction. Rebuild
the new topology's parameter order, bounds, dimension, and BO configuration;
never reuse the parent's BO configuration after its parameter structure changes.
Several operators may be placed in one `operations` list and are applied in
order, which is how D2 composes common topology modifications.

## Boundaries

- Never expose an oracle topology, offline reference value, or future result.
- Never attach FOM values, fixed rankings, or guaranteed benefits to a category.
- Never turn these axes or their Cartesian product into the D2 candidate set.
- Never accept a textual label without an explicit physical structure.
- Consult `references/topology-taxonomy.md` for the primary-source basis; do not
  copy reported numerical results into a proposal.
