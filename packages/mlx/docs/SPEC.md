# `transcribe-mlx` - Safe Rust bindings to MLX

Runs MLX from Rust through MLX's C API, mlx-c (vendored in `vendor/mlx-c`, MIT), compiled
against a prebuilt MLX ([MLX-0002](decisions/MLX-0002-prebuilt-mlx.md)). It covers what
running exported models needs: arrays, a few operations, evaluation, imported and compiled
functions, safetensors, memory statistics and the MLX thread. The crate is empty on targets
other than macOS.

## Services

### The MLX thread (`runtime`)

MLX 0.32 binds streams to the thread that created them, and a graph exported to `.mlxfn`
refers to the streams it was traced on by index
([MLX-L-0001](lessons/MLX-L-0001-stream-threads.md)). The crate runs all MLX work on one
process-wide thread that claims the default streams in the order Python does (GPU `0`,
CPU `1`) ([MLX-0001](decisions/MLX-0001-mlx-thread.md)).

- **`runtime::run(f)`:** runs `f` on the MLX thread and returns its result; calls are
  serialized, panics propagate to the caller, and calls from the MLX thread run directly.
- **`runtime::Confined<T>`:** a value created, used (`with`) and dropped on the MLX thread,
  behind a `Send + Sync` handle. Models keep their arrays and functions in one.
- **`runtime::check_export_streams()`:** fails if the MLX thread didn't get streams `0`/`1`,
  which happens when another thread used MLX first.
- **`runtime::limit_command_buffers(megabytes)`** (unsafe: writes the environment): sets
  `MLX_MAX_MB_PER_BUFFER` before MLX starts, and fails afterwards. Smaller command buffers
  release temporaries sooner ([MLX-L-0003](lessons/MLX-L-0003-command-buffers.md));
  `RECOMMENDED_MAX_MB_PER_BUFFER` is 10.

Invariant for users: do all MLX work through `runtime`, or at least make sure no other
thread creates MLX streams before it starts. `Array`, `Function` and `Stream` are not
`Send`.

## API

- **`Array`, `Dtype`, `Element`:** lazy, reference-counted tensors; host data in
  (`from_slice`, `scalar`, `zeros`) and out (`item`, `to_vec`, which evaluate). `Dtype` has
  NumPy names (`name`, `from_name`).
- **`ops`:** `add`, `multiply`, `matmul`, `argmax`, `astype`, `reshape`, `contiguous`,
  `softmax`, `slice`, each on an explicit `Stream`.
- **`Device`, `Stream`:** GPU or CPU, the default stream of each, `synchronize`.
- **`eval`, `async_eval`:** compute lazy graphs (blocking, or scheduled).
- **Functions:**
  - `ImportedFunction::load(path)`: an `.mlxfn` from `mx.export_function`/`mx.exporter`;
    `call` (positional), `call_kwargs` (positional and keyword), `bind(kwargs)` (a `Function`
    of the positional arguments with keyword arguments such as weights bound once);
  - `Function`: a Rust closure, a bound or imported function; `compile` (fused kernels),
    `export`;
  - `export_function_kwargs`: export a closure with keyword arguments, as Python does.
- **`load_safetensors`, `save_safetensors`:** named arrays and string metadata. Loaded
  arrays are lazy and read on first evaluation.
- **`memory`:** `active`, `peak`, `cache`, `reset_peak`, `clear_cache`, `set_cache_limit`
  (process-wide).
- **`version()`, `metal_is_available()`.**

Invariants:
- Every fallible call returns `Result<_, Error>`. MLX's default of printing the error and
  calling `exit(-1)` is replaced; closure errors and panics come back as errors.
- Graphs are compiled on the GPU only in distributed apps: MLX compiles fused CPU kernels
  by running a C++ compiler on the user's machine
  ([MLX-L-0002](lessons/MLX-L-0002-cpu-compile.md)).
- `.mlxfn` files only work with the MLX minor version that wrote them
  ([REC-L-0001](../../../docs/lessons/REC-L-0001-mlxfn-version.md)); `version()` lets
  callers check.

## Build

`MLX_DIR` must point at an MLX install with `include/` and `lib/libmlx.dylib`
(`nix develop` provides the `mlx-metal` wheel's). The crate links `libmlx.dylib`
(`links = "mlx"`) and exposes `DEP_MLX_LIB_DIR`, so dependents' tests and examples can set
an rpath. `mlx.metallib` must sit next to `libmlx.dylib` at run time.
