# mlx-c (vendored)

C API for [MLX](https://github.com/ml-explore/mlx), copied from the `mlx-sys` 0.6.0 crate
(`src/mlx-c`, targeting MLX v0.32.2). MIT licensed, see `LICENSE`.

Local patch: `mlx_gather_qmm` in `mlx/c/ops.cpp` passes `std::nullopt` for the
`global_scale` argument that MLX 0.32.3 inserted into `mlx::core::gather_qmm`.

`build.rs` compiles it against the MLX headers and `libmlx.dylib` shipped in the Python
`mlx` wheel (`python/.venv`), so the Rust `engine-mlx` runs exactly the same MLX build as
the Python benchmarks and needs neither CMake nor Xcode's Metal Toolchain component.
