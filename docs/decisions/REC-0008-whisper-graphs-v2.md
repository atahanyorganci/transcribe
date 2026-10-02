---
id: REC-0008
status: superseded
provenance:
  - commit 25d47a2 (transcribe-profile, per-phase memory in the benchmark)
  - commit 4259170 (perf: faster Whisper decoding and lower memory on the GPU, graph version 2)
  - PLAN-whisper-large-gpu.md, sections 2–4 (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0017]
---

# REC-0008: Whisper graph version 2: per-layer caches updated in place, one decoder call per prompt, fused projections

## Question

large-v3-q8 decoded at 24 ms per token on the M4, where the bytes it reads allow about
12 ms. The decoder graph signature (version 1) itself caused part of it, and changing a
signature forces every package to be re-exported. Which signature changes are worth one
re-export?

## Options

Per problem found by profiling one decoder step (large-v3 shapes):

- **Self-attention cache:** version 1 rewrote the stacked `[L, 1, 448, D]` cache every step
  (`where` + `stack`); version 2 passes one cache per layer for keys and for values and
  writes the new position with `slice_update`, which MLX does in place when the caller hands
  over its reference.
- **Prompt:** one decoder call per prompt token (3–4 calls) plus a separate language
  detection step on its own cache, or one call for the whole prompt (a 4-token trace,
  padded) whose `<|startoftranscript|>` logits also give the language and the no-speech
  probability.
- **Projections:** separate query, key and value matrix products, or fused `attn.qkv`
  (`[3D, D]`) and decoder `cross_attn.kv` (`[2D, D]`), with `addmm` for biases.
- **Kernel overhead** (~600 small kernels per large-v3 step): left for later.

## Decision

All three changes, as graph version 2 (`graph_version` in `config.json`); readers reject
other versions.

## Consequences

- Every package was re-exported; older packages fail to load with a message to re-export.
- Callers must give up their cache references for the in-place update (the Rust decoder
  moves them into the call).
- The decoder is traced for 1 and 4 tokens, for each encoder length
  ([REC-0009](REC-0009-short-windows.md)), so graph sets grew to 0.3–2.6 MiB.
- The encoder got 3–8 % slower for quantized and turbo packages with fused projections
  (table below); not investigated yet ([#14](https://github.com/atahanyorganci/transcribe/issues/14)).
- Not reached: ≤ 15 ms per token for large-v3-q8 and ≤ 3 ms for turbo-q8; about 5 ms of a
  large-v3 step is small-kernel overhead ([#13](https://github.com/atahanyorganci/transcribe/issues/13)). The large-v3 peak above the
  weights is 473 MiB against a 350 MiB target ([#15](https://github.com/atahanyorganci/transcribe/issues/15)).

## Evidence

Parts of one decoder step, random weights of large-v3 shapes (32 layers), float16, Apple M4
(10-core GPU), 16 GB:

| Part | ms |
|---|---|
| Linear layers (92 GB/s; ceiling measured at ~95 GB/s) | 15.95 |
| Logits (`x @ E.T`) | 1.66 |
| Cross-attention over 1,500 frames | 2.15 |
| Self-attention over 448 slots | 0.74 |
| **Cache update, version 1** (`where` + `stack`, rewrites 70 MiB) | **5.14** |
| **Cache update, version 2** (`slice_update`, per-layer caches) | **1.24** |

With 8-bit weights the two cache updates took 5.20 ms and 0.58 ms. A version 2 step's
transient memory is +47 MiB, against a full copy of the caches (70 MiB) before.

Whole packages before and after, `examples/bench.rs`, compiled GPU graphs, same machine,
fastest of two runs (JFK is 11 s; the long clip 62 s):

| Package | Decoder ms/token | Encoder ms/window | JFK s | Long clip s |
|---|---|---|---|---|
| large-v3 (fp32) | 63.8 → 52.7 | 983 → 986 | 3.17 → 2.68 | 16.7 → 14.4 |
| large-v3-f16 | 33.0 → 27.1 | 769 → 763 | 1.84 → 1.67 | 9.4 → 8.1 |
| large-v3-q8 | 24.0 → 18.7 | 810 → 832 | 1.59 → 1.42 | 7.6 → 6.6 |
| large-v3-q4 | 19.3 → 14.6 | 807 → 858 | 1.44 → 1.33 | 6.6 → 5.8 |
| turbo (fp32) | 10.6 → 9.9 | 873 → 895 | 1.19 → 1.17 | 4.9 → 4.8 |
| turbo-f16 | 5.7 → 5.0 | 686 → 718 | 0.85 → 0.84 | 3.3 → 3.3 |
| turbo-q8 | 4.0 → 3.5 | 721 → 776 | 0.84 → 0.88 | 3.0 → 3.1 |
| turbo-q4 | 3.2 → 2.7 | 719 → 774 | 0.81 → 0.85 | 2.9 → 2.9 |

Exactness was unchanged: large-v3 and turbo in float32 still matched PyTorch token for
token, without and with timestamps.
