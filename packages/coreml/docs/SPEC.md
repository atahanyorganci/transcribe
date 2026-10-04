# `transcribe-coreml` - Safe Rust bindings to Core ML

Runs compiled Core ML models from Rust over the `objc2-core-ml` bindings: loading a
`.mlmodelc` (or one function of a multifunction model) for chosen compute units,
predictions from named multi-arrays, and stateful predictions with readable and writable
state buffers. It covers what running exported models needs
([REC-0017](../../../docs/decisions/REC-0017-coreml-only.md)). The crate is empty on
targets other than macOS.

## API

- **`Model`:** `Model::load(path, &ModelOptions { compute_units, function })` loads a
  compiled model directory; `inputs()`, `outputs()`, `states()` describe it (`Feature`:
  name, data type, shape); `predict(&[(name, &MultiArray)]) -> Outputs`;
  `predict_into(inputs, outputs)` writes the named outputs into the caller's arrays
  (`outputBackings`, [COREML-0001](decisions/COREML-0001-output-backings.md));
  `new_state()` and `predict_with_state(inputs, &mut State)` for stateful models.
- **`ComputeUnits`:** `CpuOnly`, `CpuAndGpu`, `CpuAndNeuralEngine`, `All` (`MLComputeUnits`);
  short names `cpu`, `gpu`, `ane`, `all` (`name`, `parse`), as in package manifests.
- **`Outputs`:** `get(name) -> MultiArray`, `names()`. Output arrays are Core ML's: possibly
  strided and backed by memory the Neural Engine or GPU wrote.
- **`MultiArray`:** an `MLMultiArray` of `Float16`, `Float32`, `Float64` or `Int32`
  (`DataType`). `zeros`, `from_slice::<T: Element>` (C-contiguous); `shape`, `strides`,
  `data_type`; `write` and `to_vec::<T>` (row-major, any strides; `T` must be the data
  type); `write_padded` (a prefix of the elements, the rest zeroed, in one pass: inputs
  padded in place); `to_f32` (any data type) and `read_f32_into(&mut Vec<f32>)` (the same
  into a reused buffer; contiguous float16 converts with Accelerate's vImage); `copy_to` (same shape, converting data type and strides,
  `transferToMultiArray`); `copy_into_region` (into the leading region of a larger array of
  the same data type).
- **`F16`:** IEEE half-precision bits with round-to-nearest-even conversions from and to
  `f32`; `f16_to_f32(&[F16], &mut [f32])` converts slices with vImage (exact). The crate
  links Accelerate.
- **`State`:** a stateful model's buffers. `write`, `copy_from`, `copy_region_from`,
  `read_f32`, `buffer_shape` by state name, between predictions; unknown names are errors
  (Core ML would raise an Objective-C exception).
- **`compiled_models(dir)`:** the `.mlmodelc` directories in a directory.
- **`compute_plan(path, &ModelOptions)`:** where Core ML plans to run each operation of an
  ML program (`MLComputePlan`, macOS 14.4) for the options' function and compute units:
  `PlannedOperation { operator, device: Option<Device>, cost: Option<f64> }` in program
  order, nested blocks included; `Device` is `Cpu`, `Gpu` or `NeuralEngine`. A plan is
  Core ML's intention for the device, not a measurement.

Invariants:
- Every fallible call returns `Result<_, Error>`; Core ML's `NSError`s become
  `Error::CoreMl { context, message }`.
- `Model`, `MultiArray` and `Outputs` are `Send` but not `Sync`: Core ML has no thread
  affinity, but concurrent predictions on one model aren't documented as safe, so callers
  serialize them (models take `&mut` access through their owners). `State` is `Send + Sync`
  (Core ML marks `MLState` so) and is used through `&mut`.
- Calls run in an autorelease pool, so threads without a run loop don't accumulate
  Objective-C temporaries.
- Buffers are accessed only through Core ML's `get(Mutable)BytesWithHandler` and
  `getMultiArrayForStateNamed:handler:` blocks (IOSurface-backed outputs stay coherent);
  no pointer escapes a handler.
- Models need the OS's Core ML: stateful and multifunction models need macOS 15. The first
  load of a model for the Neural Engine compiles it (seconds), cached per executable in a
  cache of limited size ([REC-L-0004](../../../docs/lessons/REC-L-0004-ane-compile-cache.md)).

## Tests

`cargo test -p transcribe-coreml` loads two fixture models
(`tests/fixtures/make_fixtures.py`, a few KB): a stateful accumulator on every compute unit,
and a multifunction model.

## Examples

`examples/calls.rs` times predictions of compiled models on zero inputs (`--units`,
`--function`, `--calls`, `--idle`, `--backings` for `predict_into`, `--interleave` to call
the models in turn as a pipeline does): load time, median and 90th percentile per call, for
comparing variants of small models whose per-call latency dominates.
