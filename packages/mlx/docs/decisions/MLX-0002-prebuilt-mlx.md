---
id: MLX-0002
status: proposed
provenance:
  - commit f294261 (transcribe-mlx build.rs, nix/mlx.nix)
supersedes: []
superseded-by: []
---

# MLX-0002: Link the prebuilt MLX from the `mlx-metal` wheel and compile the vendored mlx-c against it

## Question

`transcribe-mlx` needs MLX's library, headers and Metal kernels, and the `.mlxfn` files it
imports must come from the same MLX version as the Python exporter's
([REC-L-0001](../../../../docs/lessons/REC-L-0001-mlxfn-version.md)). Where does the
crate's MLX come from?

## Options

- **A. Build MLX from source** with CMake in `build.rs`: long builds, and compiling the
  Metal kernels needs Xcode's optional Metal Toolchain component.
- **B. The `mlx-sys` crate,** which bundles mlx-c and builds MLX: the same toolchain need,
  and its MLX version isn't the one the Python side installs.
- **C. The prebuilt `mlx-metal` wheel from PyPI,** packaged by Nix (`nix/mlx.nix`) at the
  version the Python exporter pins, with mlx-c (vendored from `mlx-sys` 0.6.0) compiled by
  `build.rs` against it.

## Decision

C. The Rust side and the exporter run the same MLX build, the wheel ships compiled Metal
kernels, and no Metal toolchain is needed.

## Consequences

- Builds need `MLX_DIR` (`nix develop` sets it); the crate links `libmlx.dylib` and apps
  ship it with `mlx.metallib` next to it.
- Upgrading MLX means bumping `nix/mlx.nix`, `packages/model-mlx/pyproject.toml` and, if
  the C API changed, the vendored mlx-c together, and re-exporting graphs for the new minor
  version ([REC-0002](../../../../docs/decisions/REC-0002-model-package.md)).
- The wheel used is the macOS 26 build.

## Evidence

No measurements: a build decision. Versions at the time: MLX 0.32.3 (wheel and Python
exporter), vendored mlx-c targeting MLX 0.32.2.
