---
id: MLX-L-0004
status: graduated
graduated-to: packages/mlx/tests/mlx.rs (memory_statistics)
provenance:
  - commit f6408b8 (memory statistics)
  - commit 4259170 (the flaky test fixed)
---

# MLX memory statistics move after `eval` returns, and `zeros` doesn't allocate

## What happened

The first `memory_statistics` test allocated a 4 MiB array and asserted that the peak grew
by 4 MiB over the active memory measured before. It failed twice, differently:

- With `Array::zeros(&[1024, 1024])` the peak didn't grow at all.
- With real data it still failed about one run in six (`peak >= before + 4 MiB` was
  false), and never when run alone.

## Why

- `zeros` is a broadcast of a scalar: MLX stores one element and a shape, not 4 MiB.
- Buffers from earlier GPU work are released asynchronously, when their command buffers
  complete ([MLX-L-0003](MLX-L-0003-command-buffers.md)), which can happen after `eval`
  returns. A baseline taken before an allocation includes memory that is freed during it.

## Rule

Memory tests and measurements use arrays with real data, compare values taken at the same
moment (peak against active, not against an earlier baseline), and synchronize the stream
before measuring a phase (`Stream::synchronize`, as `WhisperOptions::track_memory` does).

## Graduated

`memory_statistics` allocates real data and asserts `active >= 4 MiB` and
`peak >= active`; it passed 15 runs in a row. Whisper's memory tracking synchronizes the
stream before each window.
