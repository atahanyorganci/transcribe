---
id: REC-L-0001
status: archived
graduated-to: ""
provenance:
  - MLX 0.32 source, mlx/export.cpp (read while designing distribution, 2026-10-01)
  - commit c8dfc41 (model package format 2)
---

# An `.mlxfn` only works with the MLX minor version that wrote it, and MLX does not check

## What happened

While deciding how to distribute exported models, the question was whether a graph exported
with one MLX version keeps working after the app upgrades MLX. Expected: the format is
versioned, and an incompatible file is rejected on import. Actual (MLX 0.32's
`export.cpp`): each primitive's parameters are written positionally, with no field names or
schema, and the MLX version string is written to the header and read back on import but
never compared. A file from another version may fail to deserialize, or deserialize into
different parameters without an error.

## Why

The export format is MLX's internal serialization of its primitives, and primitive
parameters change between releases. The version string is metadata only.

## Rule

A reader uses a graph set only if its MLX version has the same major.minor as the linked
MLX; packages list graph sets per MLX version, and an MLX upgrade adds a graph set.

## Archived

MLX is no longer used, and packages have no `.mlxfn` graphs (branch
`refactor/coreml-only`, [REC-0017](../decisions/REC-0017-coreml-only.md)). Core ML models
don't depend on a runtime library version; their signatures are versioned by
`coreml_version` in the config.

## Graduated (until archived)

`graphs_are_per_device_and_mlx_minor_version` asserted that a package's graph set loaded
with another patch release of the same minor version, was not listed for another minor
version, and was not used for another device. `Package::graph_set` implemented the rule,
and the format 2 package spec stated it.
