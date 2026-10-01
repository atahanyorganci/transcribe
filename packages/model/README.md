# model

OpenAI Whisper (`tiny.en`) developed in Python, exported through every route available on
macOS, and run from Rust behind one trait ([`Engine`](src/engine.rs)): Burn (ONNX imported
at build time), ONNX Runtime, tract, libtorch (AOTInductor / TorchScript), MLX, Core ML and
ExecuTorch. Every engine is verified against PyTorch and benchmarked with the same harness.

## Export routes

`Engine` exposes the two exported graphs (encoder, one decoder step) plus a few primitives
(`token`, `argmax`, `read_token`, `sync`, ...) with associated types, so each runtime keeps
data where it wants (host memory, Metal buffers, lazy graphs). Greedy decoding and the
benchmark protocol ([`harness`](src/harness.rs)) are written once, generically.

| Route | Python exporter | Artifact | Rust binding (feature) | Native dependency |
| --- | --- | --- | --- | --- |
| Burn | `export_onnx.py` | `.onnx` → Rust code at build time | `burn` / `burn-onnx` (backend features) | none (CubeCL CPU: prebuilt LLVM) |
| ONNX Runtime | `export_onnx.py` | `.onnx` | `ort` 2.0-rc.13 (`engine-ort`) | ONNX Runtime 1.28 (static) + Dawn dylib for WebGPU |
| tract | `export_onnx.py` | `.onnx` | `tract-onnx` 0.23 (`engine-tract`) | none, CPU only |
| AOTInductor | `export_torch.py` | `.pt2` per device | C++ shim [`cpp/torch_shim.cpp`](cpp/torch_shim.cpp) (`engine-torch`) | libtorch 2.14 dylibs from the torch wheel |
| TorchScript | `export_torch.py` | `.pt` per device | same shim (`engine-torch`) | libtorch 2.14 |
| MLX | `export_mlx.py` | `.mlxfn` per device | vendored mlx-c + hand-written FFI (`engine-mlx`) | `libmlx.dylib` + `mlx.metallib` from the mlx wheel |
| Core ML | `export_coreml.py` | `.mlmodelc` (fp32, fp16) | `objc2-core-ml` 0.3 (`engine-coreml`) | system framework |
| ExecuTorch | `export_executorch.py` | `.pte` per delegate | `executorch` 0.12 (`engine-executorch`) | ExecuTorch 1.4.1 static libs ([`scripts/build-executorch.sh`](scripts/build-executorch.sh)) |

Route-specific notes:

- **ONNX Runtime**: `ort`'s default `copy-dylibs` assumes cargo's old build-dir layout, so
  it is off and `build.rs` adds an rpath to the Dawn dylib instead. The CoreML EP cannot run
  ONNX's `Attention` op (the graph splits into CoreML/CPU partitions), so CoreML and WebGPU
  use the decomposed-attention export. fp32 models with `CPUAndNeuralEngine` run on the CPU.
- **libtorch**: `tch` only loads TorchScript and pins libtorch 2.13, so a 200-line C++20
  shim over the venv's libtorch 2.14 loads both `.pt2` (via `AOTIModelPackageLoader`) and
  `.pt`. Shipping it means shipping libtorch (~350 MB of dylibs).
- **MLX**: `mlx-rs`/`mlx-sys` build MLX from source, which needs Xcode 26's optional *Metal
  Toolchain* component. Instead the mlx-c sources that `mlx-sys` 0.6 pins are vendored
  ([`third_party/mlx-c`](third_party/mlx-c), one-line patch for MLX 0.32.3) and compiled
  against the wheel's headers and `libmlx.dylib`, so Rust runs the exact MLX build Python
  uses. `mlx-compiled` wraps each imported function in `mlx_compile`.
- **Core ML**: coremltools 9.0 is only tested up to torch 2.7 and fails on torch 2.14's
  `torch.jit.trace` graphs; converting the `torch.export` program works. fp16 restricted to
  CPU + Neural Engine changes the greedy transcript and is reported as invalid.
- **ExecuTorch**: outputs live in the method's planned memory (valid until the next call),
  so the engine copies the KV cache out every step. It is a separate binary because its
  static XNNPACK/KleidiAI would clash with ONNX Runtime's in one link.

## Pipeline

```
openai-whisper checkpoint (f32)
  └─ python/whisper_static.py   static-shape graphs sharing the checkpoint's weights
       ├─ Encoder       mel [1,80,3000] → cross K/V [4,1,1500,384]
       └─ DecoderStep   one token + preallocated 448-slot self-attention KV cache
  ├─ python/make_fixtures.py    jfk.flac → mel + reference outputs/tokens/transcript
  └─ python/export_onnx.py      → artifacts/onnx/<model>/{encoder,decoder_step}.onnx
                                  (ONNX Runtime parity-checked)
build.rs (burn-onnx ModelGen)   → Rust code + Burnpack weights in $OUT_DIR/model/
src/whisper.rs                  encode / step / greedy transcription on any backend
src/bin/verify.rs               checks a backend against the fixtures
```

Design choices, and why:

- **One source of truth.** PyTorch benchmarks, the ONNX export and (next) MLX all use the
  same checkpoint and the same static graphs, so every framework does identical arithmetic.
  The static graphs match stock openai-whisper to 1.8e-5 (encoder) / 8.8e-5 (logits).
- **Static shapes everywhere.** The decoder updates a fixed 448-slot cache with a positional
  `Where` and masks attention additively, so no shape depends on the decoding step. That is
  what compilers (Inductor/AOTI, Burn fusion/autotune) want, and it avoids the dynamic
  `Slice`/`ScatterND` patterns in other Whisper exports.
- **Native attention.** Exported as SDPA at opset 23, which emits ONNX `Attention` nodes
  that burn-onnx lowers to `burn::tensor::module::attention`. `--attention manual --opset 20`
  produces a decomposed-attention variant for ablations.
- **int32 indices** (tokens, offset): Burn's default int type; see known issues.

## Usage

Everything Rust runs inside `nix develop`; Python uses the uv project in `python/`.

```sh
cd packages/model/python
uv run make_fixtures.py               # artifacts/fixtures/tiny.en/jfk.{safetensors,json}
uv run export_onnx.py                 # artifacts/onnx/tiny.en/*.onnx (default: sdpa, opset 23)
uv run export_onnx.py --attention manual --opset 20 --out ../artifacts/onnx/tiny.en-manual-attn
uv run export_torch.py                # artifacts/torch/{aoti,torchscript}/tiny.en/{cpu,mps}/
uv run export_mlx.py                  # artifacts/mlx/tiny.en/{gpu,cpu}/*.mlxfn
uv run export_coreml.py               # artifacts/coreml/tiny.en/{fp32,fp16}/*.mlmodelc
uv run export_executorch.py           # artifacts/executorch/tiny.en/{xnnpack,coreml,mps,portable}/

cd ../../..
packages/model/scripts/build-executorch.sh   # C++ ExecuTorch 1.4.1 (only for engine-executorch)
packages/model/scripts/variants.sh build     # every build configuration, see below
target/variants/engines/profiling/bench --engine mlx:gpu-compiled,coreml:all,aoti:mps
target/variants/fused/profiling/bench --engine burn:metal
cargo run --profile profiling -p model --features metal --bin verify -- --backend flex,metal
```

Use `--profile profiling` (or `release`) for anything timing-related: generic Burn code is
monomorphized into this crate, so a dev build runs backend kernels unoptimized (NdArray
took ~6 minutes in dev vs. seconds optimized).

Build-time knobs (`build.rs`): `WHISPER_MODEL`, `WHISPER_ONNX_DIR` (import another export
variant), `BURN_ONNX_DEV=1` (dump IR next to the generated code), `BURN_ONNX_SIMPLIFY=0`.

## Benchmarks

Every engine runs the same four workloads through the same protocol
([`src/harness.rs`](src/harness.rs) for Rust engines, `python/bench_common.py` for the
Python references):

| Workload | What is timed |
| --- | --- |
| `encoder` | mel `[1,80,3000]` → cross K/V |
| `decoder_step` | one decoder step, chaining the KV cache like a real loop |
| `decode` | prompt + 128 greedy tokens, argmax fed back on the device, one sync at the end |
| `transcribe` | encoder + greedy decoding of the JFK clip until EOT, one host sync per token |

Each iteration ends with an explicit device sync (`Backend::sync`, `torch.mps.synchronize`,
`mx.eval`). Before timing, every run must pass a correctness gate (encoder max|Δ| ≤ 1e-2
and the exact reference transcript) or its numbers are excluded. Cold start (weight load,
first encoder call, first decoder step) is reported separately.

`run_bench.py` benchmarks every Rust engine configuration (`rust/...`) plus Python
references (`py/...`: PyTorch eager as the baseline, AOTInductor and MLX to measure binding
overhead). `bench_torch.py`, `bench_mlx.py` and `bench_ort.py` also cover the Python-only
modes (`torch.compile`, TorchScript, ...).

```sh
cd packages/model/python
uv run run_bench.py                      # builds Rust variants via nix, 1 round of everything
uv run run_bench.py --filter 'rust/(mlx|coreml)' --rounds 3 --skip-build
uv run bench_torch.py --device mps --mode compile   # a single configuration
uv run report.py ../artifacts/results/<stamp>       # regenerate summary.md
```

`run_bench.py` runs each configuration in a fresh process in shuffled order per round,
clears the CubeCL autotune / TorchInductor / CoreML caches at the start (round 0 = fresh
cold start), records machine state (power source, power mode, thermal) and versions, and
writes `artifacts/results/<stamp>/{results.jsonl,meta.json,summary.md,logs/}`.

## Backends

Cargo features select backends; `scripts/variants.sh` builds each configuration into its own
`target/variants/<name>` because features are additive (`metal` turns every wgpu device into
MSL, `fusion` wraps every CubeCL backend).

| Variant         | Backend (Burn name)          | Features             | verify |
| --------------- | ---------------------------- | -------------------- | ------ |
| `eager`         | `flex`                       | –                    | ✅      |
|                 | `ndarray`                    | –                    | ✅      |
|                 | `cpu` (CubeCL/MLIR)          | –                    | ✅      |
|                 | `metal` (`cubecl<wgpu<msl>>`)| –                    | ✅      |
| `autotune`      | `cpu`, `metal`               | autotune             | ✅      |
| `fused`         | `cpu`, `metal`               | fusion, autotune     | ✅      |
| `blas`          | `flex`, `ndarray`            | flex-amx, accelerate | ✅      |
| `wgsl`          | `wgpu` (`cubecl<wgpu<wgsl>>`)| –                    | ❌ wrong matmul |
| `wgsl-autotune` | `wgpu`                       | autotune             | ✅      |
| `wgsl-fused`    | `wgpu`                       | fusion, autotune     | ✅      |

✅ = encoder max|Δ| ≤ 1e-2 and logits max|Δ| ≤ 5e-2 vs PyTorch (observed ≤ 1.1e-4), zero
teacher-forced argmax mismatches, and an identical free-running greedy transcript.

## Known issues (Burn 0.21 / burn-onnx 0.21) and workarounds

| Issue | Workaround |
| --- | --- |
| burn-onnx: `GatherND` codegen (from `pos_emb[offset]`) leaves the output rank un-inferable | export `index_select` (→ `Gather`) |
| burn-onnx: SDPA coalescing misses post-scaled attention when the exporter fuses head-split and Kᵀ transposes into `perm=[0,2,3,1]` | export SDPA at opset 23 (native `Attention`) |
| burn-onnx: generated code uses `alloc::` paths | `extern crate alloc;` in `lib.rs` |
| burn-ndarray: `mask_where` does not broadcast the mask | full-shape cache-write mask in the export |
| burn-cpu + fusion: fused kernels with int64 fail to compile in MLIR (`arith.muli` type mismatch) and yield garbage | int32 indices |
| burn-wgpu (WGSL, autotune off): batched matmul with large K (≥1024) and N=64 is wrong; MSL is fine | enable `autotune`; repro in `examples/op_parity.rs` |
| tracel-llvm (used by burn-cpu) links Homebrew's zstd by absolute path | `nix/shell.nix` sets `DYLD_FALLBACK_LIBRARY_PATH` (restored in scripts, as SIP strips it) |
