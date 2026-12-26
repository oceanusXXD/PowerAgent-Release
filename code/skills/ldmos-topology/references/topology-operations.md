# Composable Topology-Operation Tutorial

D2 edits the current topology with an ordered operation list. Each edit carries
both its structural settings and the BO-parameter migration required by that
structure. The materializer applies the whole list atomically and then rebuilds
the topology signature, parameter space, dimension, and BO configuration.

## Exact sketch schema

```json
{
  "parent_type_id": "current topology type_id",
  "topology_name": "descriptive new topology name",
  "operations": [
    {
      "operator": "registered operator",
      "name": "unique edit name",
      "settings": {"structural_key": "structural value"},
      "parameter_changes": [
        {
          "action": "add | update | remove",
          "name": "parameter_name",
          "bounds": [0.0, 1.0],
          "unit": "physical unit"
        }
      ]
    }
  ],
  "rationale": "physics rationale grounded in observed fields and FOM",
  "defects_addressed": ["observed physical defect"]
}
```

For `remove`, set both `bounds` and `unit` to `null`. Bounds define a search
range; they do not select a BO value. Do not change one parameter more than once
inside a sketch.

## 1. Add a double- or triple-RESURF region

Use `add_resurf_region`. State polarity, vertical/lateral placement, material,
extent, and the region forming the new junction. A surface P-top commonly forms
double RESURF; adding a buried P-mid supplies another coupled depletion region.

```json
{
  "operator": "add_resurf_region",
  "name": "p_top",
  "settings": {
    "material": "Silicon",
    "polarity": "p",
    "placement": "surface_above_drift",
    "lateral_extent": "partial_drift",
    "junction_to": "n_drift"
  },
  "parameter_changes": [
    {"action": "add", "name": "p_top_dose_cm2",
     "bounds": [1e11, 5e12], "unit": "cm^-2"},
    {"action": "add", "name": "p_top_length_um",
     "bounds": [0.5, 5.0], "unit": "um"}
  ]
}
```

For triple RESURF, append a second `add_resurf_region` operation named `p_mid`
with `placement: buried_in_drift` and its own dose, depth, and extent parameters.

## 2. Add a field plate

Use `add_field_plate`. State conductor material, source/gate/floating connection,
lateral span, vertical placement, and intervening dielectric. Add plate length
and dielectric thickness parameters when they are to be optimized.

```json
{
  "operator": "add_field_plate",
  "name": "source_field_plate",
  "settings": {
    "material": "metal",
    "connection": "source",
    "placement": "above_drift",
    "dielectric": "SiO2"
  },
  "parameter_changes": [
    {"action": "add", "name": "field_plate_length_um",
     "bounds": [0.5, 4.0], "unit": "um"},
    {"action": "add", "name": "field_plate_oxide_um",
     "bounds": [0.05, 0.8], "unit": "um"}
  ]
}
```

## 3. Replace the field oxide

Use `replace_field_oxide` for LOCOS, STI, or a sloped oxide. State geometry,
material, placement, and interfaces. Remove parameters belonging only to the old
oxide and add the parameters required by the replacement.

```json
{
  "operator": "replace_field_oxide",
  "name": "locos_to_sti",
  "settings": {
    "from": "LOCOS",
    "to": "STI",
    "material": "SiO2",
    "placement": "drift_surface"
  },
  "parameter_changes": [
    {"action": "remove", "name": "locos_length_um",
     "bounds": null, "unit": null},
    {"action": "add", "name": "sti_depth_um",
     "bounds": [0.1, 1.5], "unit": "um"},
    {"action": "add", "name": "sti_width_um",
     "bounds": [0.2, 3.0], "unit": "um"}
  ]
}
```

## 4. Segment the drift region

Use `segment_drift_region`. State segment count, ordering, shared interfaces,
and whether doping polarity or concentration differs by segment. Replace one
global drift parameter with segment-specific parameters when needed.

```json
{
  "operator": "segment_drift_region",
  "name": "two_stage_n_drift",
  "settings": {
    "target": "n_drift",
    "segments": 2,
    "ordering": ["source_side", "drain_side"],
    "interface": "continuous_silicon"
  },
  "parameter_changes": [
    {"action": "remove", "name": "drift_dose_cm2",
     "bounds": null, "unit": null},
    {"action": "add", "name": "drift_dose_source_cm2",
     "bounds": [1e11, 1e13], "unit": "cm^-2"},
    {"action": "add", "name": "drift_dose_drain_cm2",
     "bounds": [1e11, 1e13], "unit": "cm^-2"}
  ]
}
```

## 5. Resize a structural region

Use `resize_drift_region` for a fixed structural geometry change. A fixed drift
length belongs in `settings` and stays outside BO, so `parameter_changes` may be
empty. If geometry is meant to be optimized inside the new topology, add or
update its BO parameter instead of fixing it in settings.

```json
{
  "operator": "resize_drift_region",
  "name": "set_drift_length",
  "settings": {"drift_length_um": 6.2},
  "parameter_changes": []
}
```

## Composition example

To form double RESURF with a source-connected field plate and STI, place three
operations in order: `add_resurf_region`, `add_field_plate`, then
`replace_field_oxide`. Concatenate their nonconflicting parameter migrations.
The materializer produces one topology and one rebuilt BO configuration; it does
not probe the intermediate structures.
