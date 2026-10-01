---
id: MLX-0001
status: proposed
provenance:
  - commit f294261 (transcribe-mlx runtime module)
supersedes: []
superseded-by: []
---

# MLX-0001: Run all MLX work on one process-wide thread that owns the export streams

## Question

MLX 0.32 binds streams to the thread that created them, and a graph imported from `.mlxfn`
refers to the stream indices it was traced on: GPU `0` and CPU `1` in a fresh Python
process ([MLX-L-0001](../lessons/MLX-L-0001-stream-threads.md)). Rust applications call
models from any thread, often several. How does the crate make imported graphs runnable
from any caller?

## Options

- **A. Leave it to callers:** document that every model must be created and used on one
  thread that claimed the streams first. Every app re-implements the same thread.
- **B. One MLX thread in the crate:** a process-wide thread claims the default GPU and CPU
  streams in Python's order when it starts; `runtime::run` sends work to it, and
  `Confined<T>` keeps values (arrays, functions, models) on it behind `Send + Sync` handles.
- **C. Re-create the streams per thread:** not possible, because the indices are fixed at
  export time and MLX assigns them in creation order.

## Decision

B.

## Consequences

- All MLX work in a process is serialized on one thread: two models don't run on the GPU
  at the same time. Each call crosses a channel; Whisper sends one request per window, not
  per token.
- `Array`, `Function` and `Stream` are not `Send`; models wrap their MLX state in
  `Confined`.
- No other thread may create MLX streams before the MLX thread starts;
  `runtime::check_export_streams` reports when that happened.
- Settings MLX reads once at start (such as `MLX_MAX_MB_PER_BUFFER`) must be set before the
  thread's first MLX call (`runtime::limit_command_buffers`).

## Evidence

No timings: the decision is forced by MLX's threading model. An imported graph called from a
thread that doesn't own its streams fails with "There is no Stream(gpu, 0) in current
thread". The tests `runtime_owns_export_streams`, `run_from_many_threads` and
`confined_values_are_used_from_any_thread` hold the invariants.
