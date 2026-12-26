---
name: Sentaurus LDMOS Runtime
description: This skill should be used when an agent must "materialize an LDMOS topology in Sentaurus", "prepare a Sentaurus Workbench evaluation", "run SProcess, SDevice, or SVisual", or "map PowerAgent topology operations to a real TCAD project".
version: 0.1.0
---

# Sentaurus LDMOS Runtime

Use the declarative Sentaurus interface as the execution boundary. Keep D1, D2,
D3, A1, A2, the shared evaluation budget, and topology-specific BO state in the
agent layer; keep tool syntax, DOE paths, node submission, and result extraction
inside the Sentaurus backend.

## Prepare an Evaluation

1. Read the current topology's validated `structure_spec`, parameter names,
   bounds, units, and structural signature.
2. Render the ordered SProcess, breakdown SDevice, on-state SDevice, and SVisual
   stages through `poweragent.declarative.sentaurus_ldmos`.
3. Add exactly one complete parameter combination to the Workbench DOE tree.
4. Preprocess and submit only the leaf nodes returned by that DOE operation.
5. Return BV, specific on-resistance, FOM, feasibility, and the complete surface
   electric-field profile through `poweragent_result.json`.

## Preserve Boundaries

- Never let D2 choose continuous values. D2 emits only registered structural
  operations and parameter-space migrations.
- Never treat the topology taxonomy as a frozen candidate list.
- Never report a generated deck as a completed simulation.
- Never fabricate a result when Sentaurus is unavailable or a node fails.
- Count a submitted TCAD evaluation against the shared budget even when it is
  infeasible; reject invalid materializations before submission without
  consuming the budget.

Read `references/runtime-contract.md` before creating a project or interpreting
an evaluation result.
