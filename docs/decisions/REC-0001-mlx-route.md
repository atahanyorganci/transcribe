---
id: REC-0001
status: superseded
provenance:
    - commit 7da6d26 (feat: intial exploration; the benchmark harness, removed afterwards)
    - commit f294261 (feat: transcribe-core, transcribe-mlx and transcribe-model-darwin)
    - docs/benchmarks/2026-10-01-whisper-export-routes.md (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0017]
---

# REC-0001: Run models as MLX `.mlxfn` graphs through mlx-c

## Question

Models are developed in Python and must run natively from Rust on macOS behind one trait.
Which export route does that: it decides the exporter, what an app ships, and the speed of
the encoder and of the autoregressive decoder loop.

## Options

- **Burn** (burn-onnx code generation from ONNX).
- **ONNX Runtime** through `ort` (CPU, or Core ML as an execution provider).
- **tract** (pure-Rust ONNX, CPU).
- **libtorch** through a C++ shim: AOTInductor `.pt2` or TorchScript `.pt`, MPS or CPU.
- **MLX**: functions exported from Python (`mx.export_function`) to `.mlxfn`, run through
  MLX's C API (mlx-c).
- **Core ML** `.mlmodelc` through `objc2-core-ml` (CPU, GPU or Neural Engine).
- **ExecuTorch** `.pte` (Core ML or XNNPACK delegate).

## Decision

MLX `.mlxfn` through mlx-c. It has the fastest GPU decoder step (1.38 ms, 936 tokens/s),
end-to-end transcription tied with the fastest route (46.8 ms against libtorch
AOTInductor's 46.0 ms), by far the fastest cold start (76.5 ms against 315 ms for Core ML
and 1,561 ms for AOTInductor), and only `libmlx` and its Metal kernels to ship. The same
MLX code runs in Python, so exports can be checked against the reference implementation
before they ship.

Core ML has the fastest encoder (6.84 ms against 8.04 ms). That matters for encoder-heavy
models and is kept open in [REC-0011](REC-0011-coreml-route.md).

## Consequences

- Apple silicon and macOS only: MLX has no Intel or other-OS backend.
- The Rust side links a prebuilt MLX and the vendored mlx-c
  ([MLX-0002](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/decisions/MLX-0002-prebuilt-mlx.md)), and runs all MLX
  work on one thread ([MLX-0001](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/decisions/MLX-0001-mlx-thread.md)).
- `.mlxfn` files are specific to the MLX minor version and the device
  ([REC-L-0001](../lessons/REC-L-0001-mlxfn-version.md)), which shapes the package format
  ([REC-0002](REC-0002-model-package.md)). The Python exporter pins the MLX version the
  Rust side links.
- Graphs are compiled on the GPU only
  ([DARWIN-0001](../../packages/model-darwin/docs/decisions/DARWIN-0001-gpu-only-compile.md)).

## Evidence

Whisper tiny.en exported through every route and run from Rust behind one trait.

- **Machine:** Apple M3 Max (10P+4E CPU), 36 GB, on AC power.
- **Versions:** burn 0.21.0, torch 2.14.0, mlx 0.32.3, onnxruntime 1.30.0 (Python) and 1.28
  (bundled by `ort` 2.0.0-rc.13), ExecuTorch 1.4.1.
- **Protocol:** a fresh process per configuration, shuffled order; 2 warm-up and up to 20
  timed iterations (at most 5 s) per workload; float32, batch 1. Values are medians (ms).
- **Workloads:** decode = 128 greedy tokens; transcribe = the JFK clip end to end; cold =
  weight load + first encoder + first decoder step of the best transcribe configuration.

Fastest valid configuration of each route per device class:

| Route                                      | Device  | Encoder ms | Decoder step ms | Decode tok/s | Transcribe ms | Cold ms  | Best transcribe config |
| ------------------------------------------ | ------- | ---------- | --------------- | ------------ | ------------- | -------- | ---------------------- |
| Burn (burn-onnx codegen)                   | gpu/ane | 21.3       | 5.22            | 232          | 174           | 9,796    | `metal-autotune`       |
| ONNX → ONNX Runtime (`ort`)                | gpu/ane | 8.28       | 2.46            | 384          | 84.9          | 13,529   | `coreml-gpu`           |
| PyTorch AOTInductor `.pt2` → libtorch shim | gpu/ane | 8.68       | 1.34            | 807          | 46.0          | 1,561    | `mps`                  |
| TorchScript `.pt` → libtorch shim          | gpu/ane | 10.0       | 4.25            | 241          | 122           | 3,340    | `mps`                  |
| **MLX `.mlxfn` → mlx-c**                   | gpu/ane | 8.04       | **1.38**        | **936**      | 46.8          | **76.5** | `gpu-compiled`         |
| Core ML `.mlmodelc` → objc2-core-ml        | gpu/ane | **6.84**   | 2.54            | 354          | 80.5          | 315      | `gpu-fp32`             |
| ExecuTorch `.pte` → `executorch`           | gpu/ane | 8.55       | 2.93            | 329          | 86.3          | 366      | `coreml`               |
| _Python: PyTorch_                          | gpu/ane | 8.60       | 1.42            | 786          | 51.0          | 2,957    | `aoti/mps`             |
| _Python: MLX_                              | gpu/ane | 8.01       | 1.38            | 946          | 43.5          | 319      | `compile/gpu`          |
| Burn (burn-onnx codegen)                   | cpu     | 455        | 12.7            | 78.1         | 1,407         | 721      | `flex-amx`             |
| ONNX → ONNX Runtime (`ort`)                | cpu     | 74.0       | 3.56            | 273          | 171           | 207      | `cpu`                  |
| ONNX → tract                               | cpu     | 166        | 9.92            | 99.0         | 423           | 272      | `cpu`                  |
| PyTorch AOTInductor `.pt2` → libtorch shim | cpu     | 30.3       | 2.36            | 421          | 92.4          | 1,646    | `cpu`                  |
| TorchScript `.pt` → libtorch shim          | cpu     | 26.5       | 2.68            | 362          | 104           | 256      | `cpu`                  |
| MLX `.mlxfn` → mlx-c                       | cpu     | 85.4       | 6.62            | 149          | 292           | 172      | `cpu`                  |
| Core ML `.mlmodelc` → objc2-core-ml        | cpu     | 31.6       | 2.31            | 403          | 95.7          | 200      | `cpu-fp32`             |
| ExecuTorch `.pte` → `executorch`           | cpu     | 80.8       | 19.6            | 51.4         | 579           | 306      | `xnnpack`              |
| _Python: PyTorch_                          | cpu     | 28.4       | 2.90            | 336          | 106           | 317      | `eager/cpu`            |

Invalid run: Core ML on the Neural Engine in float16 (`rust/coreml/ane-fp16`) failed the
correctness gate.
