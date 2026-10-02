---
id: DARWIN-0002
status: superseded
provenance:
  - commit 4259170 (cache_limit, release_memory, runtime::limit_command_buffers)
  - PLAN-whisper-large-gpu.md, W4 (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0017]
---

# DARWIN-0002: Cap MLX's buffer cache at 128 MiB when loading a Whisper, and make the command-buffer limit an opt-in call

## Question

After a large-v3 transcription MLX kept 0.6–1.2 GiB of freed buffers for reuse, and while
encoding it held several layers' temporaries until their command buffer completed
([MLX-L-0003](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0003-command-buffers.md)). Both settings are
process-wide. What should `Whisper` do by default?

## Options

Buffer cache:

- **Leave MLX's default** (up to its memory limit).
- **Cap it** (512 MiB, 128 MiB, 0) when a model loads.
- **Release after every transcription** (`clear_cache`), or only when the app asks.

Command buffers (`MLX_MAX_MB_PER_BUFFER`, read once when MLX starts):

- **Set it inside the library:** needs an environment write before the MLX thread starts,
  which is unsound while other threads may read the environment.
- **An opt-in call** for the start of `main`.
- **Document it only.**

## Decision

- `WhisperOptions::cache_limit`, default `Some(128 MiB)`, set process-wide when a model
  loads; `None` leaves MLX's setting alone.
- `Whisper::release_memory()` returns the cache when the app asks (e.g. on going idle); it
  is not called after every transcription.
- `transcribe_mlx::runtime::limit_command_buffers(10)`: an unsafe opt-in call for the start
  of `main`; the examples call it.

## Consequences

- Loading a Whisper changes a process-wide MLX setting.
- Apps that don't call `limit_command_buffers` keep the higher encoder peak.
- A cache limit of 0 is never the default: it slows decoding by about 24 %.

## Evidence

Buffer cache limit, one encoder window and 30 decoder steps, Apple M4 (10-core GPU), 16 GB,
graph version 1:

| Package | Cache limit | Decoder step | Cache held afterwards |
|---|---|---|---|
| large-v3-turbo-q8 | default | 4.2 ms | 723 MiB |
| large-v3-turbo-q8 | 512 MiB | 4.6 ms | 509 MiB |
| large-v3-turbo-q8 | 128 MiB | 4.1 ms | 127 MiB |
| large-v3-turbo-q8 | 0 | 5.2 ms | 0 |
| large-v3-q8 | default | 23.0 ms | 1,040 MiB |
| large-v3-q8 | 512 MiB | 23.1 ms | 503 MiB |
| large-v3-q8 | 128 MiB | 23.2 ms | 119 MiB |
| large-v3-q8 | 0 | 28.5 ms | 0 |

Encoder time was the same at every limit (724–735 ms turbo, 811–815 ms large-v3).

Command-buffer size, encoder peak above the weights, same machine:

| Package | Setting | Encoder peak | Encoder time |
|---|---|---|---|
| large-v3-turbo-f16 | MLX default | +503 MiB | 692 ms |
| large-v3-turbo-f16 | `MLX_MAX_MB_PER_BUFFER=50` | +521 MiB | 686 ms |
| large-v3-turbo-f16 | `MLX_MAX_MB_PER_BUFFER=10` | +191 MiB | 686 ms |
| large-v3-turbo-f16 | `MLX_MAX_OPS_PER_BUFFER=10` | +503 MiB | 685 ms |
| large-v3-turbo-f16 | `MLX_MAX_OPS_PER_BUFFER=2` | +169 MiB | 684 ms |
| large-v3-q8 | MLX default | +623 MiB | decoder 18.0 ms/step |
| large-v3-q8 | `MLX_MAX_MB_PER_BUFFER=10` | +473 MiB | decoder 18.0 ms/step |

Together with graph version 2 ([REC-0008](../../../../docs/decisions/REC-0008-whisper-graphs-v2.md)),
the Rust benchmark's encoder peak above the weights fell from +781 to +473 MiB for
large-v3-q8 and from +668 to +175 MiB for turbo-q8, and the cache held afterwards from 1,189
and 740 MiB to 128 MiB.
