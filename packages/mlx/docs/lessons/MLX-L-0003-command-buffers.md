---
id: MLX-L-0003
status: active
graduated-to: ""
provenance:
  - commit 4259170 (runtime::limit_command_buffers)
  - PLAN-whisper-large-gpu.md, W4 (deleted in this branch; at commit 4c2e49b)
---

# MLX frees a buffer only when the command buffer that used it completes, so large command buffers keep temporaries alive

## What happened

The Whisper large-v3/turbo encoder peaked 0.5–0.7 GiB above the weights, about the same for
both models, and the peak didn't drop when the buffer cache was cleared or capped.
Expected: temporaries are freed as soon as the operation that consumes them is done, so the
peak is a few layers' activations (~100–200 MiB). Suspected first: attention writing out
the 1500 × 1500 score matrix; it doesn't (+4 MiB). Actual cause: MLX batches operations into
Metal command buffers and returns their buffers only when the whole command buffer
completes. With the default size, several encoder layers' temporaries were alive at once.
`MLX_MAX_MB_PER_BUFFER=10` lowered the turbo-f16 encoder peak from +503 to +191 MiB at the
same speed.

## Why

GPU work is asynchronous: a buffer can't be reused until the GPU has finished every command
that reads it, and MLX tracks completion per command buffer, not per operation. MLX reads
the command-buffer limits (`MLX_MAX_MB_PER_BUFFER`, `MLX_MAX_OPS_PER_BUFFER`) once, from the
environment, when it starts.

## Rule

Apps set `MLX_MAX_MB_PER_BUFFER` (10 MB) before MLX starts, with
`transcribe_mlx::runtime::limit_command_buffers` at the start of `main`
([DARWIN-0002](../../../model-darwin/docs/decisions/DARWIN-0002-memory-defaults.md)).

## Why it is not a test yet

The effect is a memory peak that depends on the model, the machine and the MLX version; an
assertion on it would be flaky. A benchmark check (`bench` failing when an encoder peak
exceeds a per-package bound) would encode it: [#18](https://github.com/atahanyorganci/transcribe/issues/18).
