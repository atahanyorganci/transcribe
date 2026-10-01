---
id: MLX-L-0002
status: graduated
graduated-to: packages/mlx/docs/SPEC.md (Invariants, "Graphs are compiled on the GPU only"); WhisperOptions::compile
provenance:
  - commit 7da6d26 (export-route exploration)
  - commit f294261 (GPU-only compile)
---

# MLX compiles fused CPU kernels by running a C++ compiler on the user's machine

## What happened

`mx.compile` was applied to CPU graphs like GPU graphs. Expected: compilation stays inside
MLX, as it does on the GPU (Metal source compiled by the Metal framework). Actual: for the
CPU, MLX generates C++ source and invokes the system compiler at run time, so a compiled CPU
graph needs a compiler on the machine running it, which end-user Macs without Xcode or the
command-line tools don't have. It wasn't faster either: the best MLX CPU configuration in
the export-route study was the uncompiled one.

## Why

MLX's CPU backend implements `compile` by JIT-building shared libraries from generated
C++; the GPU backend builds Metal kernels through the OS.

## Rule

Distributed apps compile graphs on the GPU only; CPU graphs run uncompiled.

## Graduated

`WhisperOptions::compile` is honoured on the GPU only
([DARWIN-0001](../../../model-darwin/docs/decisions/DARWIN-0001-gpu-only-compile.md)), and
the `transcribe-mlx` spec states the invariant. No test: the failure needs a machine without
a compiler.
