---
id: MLX-L-0001
status: graduated
graduated-to: packages/mlx/tests/mlx.rs (runtime_owns_export_streams)
provenance:
  - commit f294261 (transcribe-mlx runtime module)
---

# MLX streams belong to the thread that created them, and exported graphs name streams by index

## What happened

A graph exported from Python with `mx.export_function` and imported in Rust failed when
called from a thread other than the one that first used MLX: "There is no Stream(gpu, 0) in
current thread". Expected: an imported function runs on the default stream of whichever
thread calls it.

## Why

MLX 0.32 keeps streams per thread, and an `.mlxfn` records the stream indices it was traced
on. A fresh Python process creates the GPU stream first (index 0) and the CPU stream second
(index 1), so every exported graph refers to those indices, and only a thread that owns
streams with those indices can run it. Indices are assigned in creation order, so the first
thread to touch MLX decides them.

## Rule

All MLX work runs on one process-wide thread that claims the default GPU and then CPU
stream before any other MLX use ([MLX-0001](../decisions/MLX-0001-mlx-thread.md)).

## Graduated

`runtime_owns_export_streams` asserts that the MLX thread owns streams 0 (GPU) and 1 (CPU)
and that `runtime::check_export_streams` passes; `run_from_many_threads` runs MLX work from
eight threads through it.
