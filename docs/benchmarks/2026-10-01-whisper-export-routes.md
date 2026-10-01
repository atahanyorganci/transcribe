# Whisper tiny.en export routes on macOS (decision record)

Whisper tiny.en was exported through every route available on macOS (Burn/ONNX, ONNX
Runtime, tract, libtorch AOTInductor/TorchScript, MLX, Core ML, ExecuTorch) and run from
Rust behind one trait. MLX `.mlxfn` exports driven through mlx-c were chosen: fastest
GPU decoding, ~80 ms cold start, and only `libmlx` + its Metal kernels to ship.

The benchmark harness (`packages/model`: Burn, every engine, Python exporters and
benchmarks) was removed in the clean-sheet restructure; it is in commit `7da6d26`
("feat: intial exploration"). Session `20261001-015107`.

- **Machine**: Apple M3 Max (10P+4E CPU), 36 GB, macOS 27.0 (26A428); Now drawing from 'AC Power'; powermode 2
- **Versions**: burn 0.21.0, burn-onnx 0.21.0, torch 2.14.0, mlx 0.32.3, onnxruntime 1.30.0; channel = "nightly-2026-09-23"
  (Python side; the Rust `ort` 2.0.0-rc.13 bundles ONNX Runtime 1.28, ExecuTorch is 1.4.1)
- **Protocol**: 1 round(s) × fresh process per config, shuffled order; 2 warm-up + ≤20 timed iterations (≤5.0 s) per workload; f32, batch 1; git `474fe70-dirty`
- **Values**: median of per-round medians (ms); p10–p90 are medians of per-round percentiles; `× torch` = PyTorch eager on the same device class ÷ this config (>1 is faster).

## Summary: best configuration per route

Fastest valid configuration of each route per device class (GPU/ANE vs CPU), per workload. Decode = 128 greedy tokens (tokens/s); transcribe = JFK clip end to end; cold = weights load + first encoder + first decoder step of the transcribe-best configuration (fresh caches).

| Route | Device | Encoder ms | Decoder step ms | Decode tok/s | Transcribe ms | Cold ms | Best transcribe config |
|---|---|---|---|---|---|---|---|
| Burn (burn-onnx codegen) | gpu/ane | 21.3 | 5.22 | 232 | 174 | 9,796 | `metal-autotune` |
| ONNX → ONNX Runtime (`ort`) | gpu/ane | 8.28 | 2.46 | 384 | 84.9 | 13,529 | `coreml-gpu` |
| PyTorch AOTInductor `.pt2` → libtorch shim | gpu/ane | 8.68 | 1.34 | 807 | 46.0 | 1,561 | `mps` |
| TorchScript `.pt` → libtorch shim | gpu/ane | 10.0 | 4.25 | 241 | 122 | 3,340 | `mps` |
| MLX `.mlxfn` → mlx-c | gpu/ane | 8.04 | 1.38 | 936 | 46.8 | 76.5 | `gpu-compiled` |
| Core ML `.mlmodelc` → objc2-core-ml | gpu/ane | 6.84 | 2.54 | 354 | 80.5 | 315 | `gpu-fp32` |
| ExecuTorch `.pte` → `executorch` | gpu/ane | 8.55 | 2.93 | 329 | 86.3 | 366 | `coreml` |
| *Python: PyTorch* | gpu/ane | 8.60 | 1.42 | 786 | 51.0 | 2,957 | `aoti/mps` |
| *Python: MLX* | gpu/ane | 8.01 | 1.38 | 946 | 43.5 | 319 | `compile/gpu` |
| Burn (burn-onnx codegen) | cpu | 455 | 12.7 | 78.1 | 1,407 | 721 | `flex-amx` |
| ONNX → ONNX Runtime (`ort`) | cpu | 74.0 | 3.56 | 273 | 171 | 207 | `cpu` |
| ONNX → tract | cpu | 166 | 9.92 | 99.0 | 423 | 272 | `cpu` |
| PyTorch AOTInductor `.pt2` → libtorch shim | cpu | 30.3 | 2.36 | 421 | 92.4 | 1,646 | `cpu` |
| TorchScript `.pt` → libtorch shim | cpu | 26.5 | 2.68 | 362 | 104 | 256 | `cpu` |
| MLX `.mlxfn` → mlx-c | cpu | 85.4 | 6.62 | 149 | 292 | 172 | `cpu` |
| Core ML `.mlmodelc` → objc2-core-ml | cpu | 31.6 | 2.31 | 403 | 95.7 | 200 | `cpu-fp32` |
| ExecuTorch `.pte` → `executorch` | cpu | 80.8 | 19.6 | 51.4 | 579 | 306 | `xnnpack` |
| *Python: PyTorch* | cpu | 28.4 | 2.90 | 336 | 106 | 317 | `eager/cpu` |

## Invalid or failed runs

- `rust/coreml/ane-fp16` round 0: failed the correctness gate
