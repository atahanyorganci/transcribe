---
id: REC-0017
status: proposed
provenance:
  - branch refactor/coreml-only, commits 9dfcfef, 90faef0 (coverage gate fixes), 478d261 (rename), f751f4b (Python), 468bc14 (Rust and Nix), 8ea7b0d (format 3)
  - REC-0011 evidence (Core ML against MLX, Apple M4)
  - REC-0016 (short windows only for large-v3 and large-v3-turbo, found by the coverage gate)
supersedes: [REC-0001, REC-0004, REC-0006, REC-0007, REC-0008, REC-0011, REC-0013, REC-0014, DARWIN-0001, DARWIN-0002]
superseded-by: []
---

# REC-0017: Core ML is the only runtime: every model is exported to Core ML, and MLX is removed from the exporters, the crates and the package format

## Question

[REC-0011](REC-0011-coreml-route.md) added Core ML packages next to MLX packages (option D),
and on an Apple M4 Core ML won where it was measured: Parakeet 1.5–2.5× faster, Whisper
large-v3 as fast as MLX q8, both with about 5× less energy per transcription and smaller
packages with 6-bit palettes. Keeping both runtimes costs every architecture four
implementations (MLX model, PyTorch port, two Python twins), two package kinds, a vendored
mlx-c built against a prebuilt MLX, `libmlx.dylib` and its Metal kernels in every app
bundle, and graphs tied to one MLX minor version. Can Core ML carry the whole model set
([REC-0010](REC-0010-model-set.md)) alone, so that MLX can go?

## Options

- **A. Keep both runtimes** (REC-0011 option D): MLX remains the fallback for models the
  Neural Engine runs badly, and for Whisper's faster 4-bit decoder step (MLX q4 13.9 ms
  against 20.7 ms per token for large-v3).
- **B. Core ML only, after a coverage gate:** export every checkpoint of the model set to
  Core ML with the default compression; the Rust decoder must reproduce every package's
  references, and its word error rate must stay at the reference implementation's on
  LibriSpeech-20 and, for multilingual models, FLEURS de / fr / es. Then delete MLX.
- **C. MLX only:** drop Core ML, giving back its energy and speed advantages (REC-0011
  evidence).

## Decision

B. Every checkpoint passed the gate except multilingual Whisper `tiny` (6.80 % WER at 6-bit
against the reference's 5.60 %; int8 and float16 reach 5.60 %), which the user dropped
from the model set as a proof-of-concept size; `tiny.en` stays as the Whisper test package.
The gate also showed that models below large-v3 decode short windows again and again, on
MLX as on Core ML, which [REC-0016](REC-0016-short-window-models.md) fixes by giving the
short lengths to large-v3 and large-v3-turbo only. Nothing left in the model set needs MLX;
the slower Whisper decoder step is the price, paid back in energy.

What the superseded records leave standing, in Core ML terms:

- [REC-0001](REC-0001-mlx-route.md): Apple silicon and macOS only; models are converted
  ahead of time in Python and run natively from Rust behind one trait, now through
  `transcribe-coreml` over `objc2-core-ml` (REC-0011).
- [REC-0004](REC-0004-reference-chain.md), the reference chain: the exporter checks its
  PyTorch port against the reference implementation (openai-whisper, NVIDIA NeMo) closely,
  and the converted package by word error rate (Core ML computes in float16); a Python
  twin writes `reference.json` with the package's models on their compute units; the Rust
  tests reproduce it token for token ([export.md](../../packages/models/docs/spec/export.md)).
  Accuracy is measured with `transcribe-eval`
  ([MODELS-0001](../../packages/models/docs/decisions/MODELS-0001-eval-method.md)).
- [REC-0006](REC-0006-quantization.md) and [REC-0014](REC-0014-parakeet-precisions.md),
  the precisions: replaced by Core ML weight compression, 6-bit k-means palettes by
  default, int8 and float16 as `-int8` and `-fp16` packages (REC-0011 evidence).
- [REC-0007](REC-0007-timestamp-sampler.md), the sampler graph: Whisper's rules run on the
  host in float64 ([whisper-decoding.md](../../packages/model-darwin/docs/spec/whisper-decoding.md)).
- [REC-0008](REC-0008-whisper-graphs-v2.md), graph version 2: replaced by the Core ML
  signatures, `coreml_version` 1 ([whisper-package.md](../spec/whisper-package.md)).
- [REC-0013](REC-0013-parakeet-graphs.md), the Parakeet graphs: the encoder stays
  length-masked and bucketed (15 and 30 s); the greedy loop runs on the host, one decoder
  call per step; chunks cut at quiet points
  ([parakeet-decoding.md](../../packages/model-darwin/docs/spec/parakeet-decoding.md)).
- [DARWIN-0001](../../packages/model-darwin/docs/decisions/DARWIN-0001-gpu-only-compile.md)
  and [DARWIN-0002](../../packages/model-darwin/docs/decisions/DARWIN-0002-memory-defaults.md):
  MLX compilation and buffer caches no longer exist, and nothing replaces them.

## Consequences

- Deleted: the `transcribe-mlx` crate (with the vendored mlx-c), `nix/mlx.nix`, the MLX
  models and exporters in `transcribe-models` (renamed from `transcribe-model-mlx`), the
  `mlx` dependency, the MLX backends and their options (`device`, `compile`,
  `cache_limit`, `track_memory`), MLX packages, and `spikes/coreml-parakeet`.
- The package format loses its MLX parts:
  [REC-0018](REC-0018-package-format-3.md) (format 3, names without `-coreml`).
- Model set: Whisper `tiny.en`, `base(.en)`, `small(.en)`, `medium(.en)`,
  `large-v3-turbo`, `large-v3`; Parakeet TDT 0.6B v2 and v3. REC-0010's Whisper `tiny` is
  not exported.
- Every model's first load on a machine compiles it for the Neural Engine, 19–67 s for
  the large ones ([REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)); apps load in
  the background. Packages need macOS 15.
- Apps ship no runtime library: Core ML is part of the OS.
- Lessons about MLX are archived: [REC-L-0001](../lessons/REC-L-0001-mlxfn-version.md),
  [REC-L-0002](../lessons/REC-L-0002-fused-rounding.md),
  [MODELS-L-0001](../../packages/models/docs/lessons/MODELS-L-0001-kwargs-limit.md).
- The records of `transcribe-mlx` are deleted with it; they remain readable at the last
  commit that had them (index below). The prefix `MLX` is retired.

## Evidence

**Coverage gate** (6-bit packages; WER in %; LibriSpeech-20 with timestamps; Core ML on an
Apple M4, 16-core Neural Engine; the reference is openai-whisper or NeMo in float32 on the
same audio):

| Checkpoint | LibriSpeech-20: 30 s windows | short windows | reference | FLEURS de / fr / es (reference) |
|---|---|---|---|---|
| Whisper tiny | **6.80** (int8, fp16: 5.60) | 70.8 | 5.60 | — |
| Whisper tiny.en | 3.00 | 3.20 | 3.40 | — |
| Whisper base | 3.80 | 3.40 | 3.00 | 21.3 / 42.9 / 16.8 (20.9 / 42.9 / 17.2) |
| Whisper base.en | 2.40 | 15.0 | 2.40 | — |
| Whisper small | 2.20 | 2.20 | 2.20 | 12.3 / 23.0 / 7.4 (10.9 / 21.8 / 7.4) |
| Whisper small.en | 1.20 | 1.20 | 0.80 | — |
| Whisper medium | 1.20 | 34.6 | 1.60 | 7.6 / 13.1 / 5.9 (6.6 / 13.1 / 6.3) |
| Whisper medium.en | 1.20 | 38.0 | 1.20 | — |
| Whisper large-v3-turbo | 1.20 | 0.60 | 0.80 | 3.8 / 10.3 / 5.1 (2.8 / 10.3 / 5.1) |
| Whisper large-v3 | 1.40 | 0.80 | 1.80 | 3.8 / 11.1 / 4.3 (4.7 / 10.7 / 4.3) |
| Parakeet TDT v2 | 1.60 | — | 1.40 | — |
| Parakeet TDT v3 | 1.00 | — | 1.80 | 5.7 / 9.9 / 5.5 (5.2 / 10.3 / 5.9) |

Short windows on MLX loop as well (LibriSpeech-20): tiny float32 105.4 %, medium float16
32.2 %. Every package's Rust tests reproduced its references token for token.

**Core ML against MLX** (from REC-0011; Apple M4, 10-core GPU, 16-core Neural Engine,
16 GB, macOS 27.0.1, AC power; 6-bit Core ML packages against MLX q8):

| | Parakeet TDT v3, Core ML | MLX q8 | Whisper large-v3, Core ML | MLX q8 |
|---|---|---|---|---|
| Package size | 475 MiB | 656 MiB | 1,111 MiB | 1,576 MiB |
| JFK (11 s) | 47 ms | 115 ms | RTF 0.078 | 0.090 |
| 62 s clip | 484 ms | 736 ms | RTF 0.090 | 0.095 |
| Energy per transcription, JFK | 0.35 J | 1.98 J | 3.1 J | 15.8 J |
| Decoder ms per token | 0.57 | 0.41 | 20.7 | 18.2 (q4: 13.9) |

(Parakeet's times and energy were measured with the float16 encoder, before 6-bit became
the default.)

**Lines changed** from `main` (152116769) to this branch, docs included: 25,067 deleted
(16,481 of them the vendored mlx-c, 402 the spike) and 2,374 added.

**Records deleted with `transcribe-mlx`**, at commit
[152116769](https://github.com/atahanyorganci/transcribe/tree/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs):

| Record | Title |
|---|---|
| [MLX-0001](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/decisions/MLX-0001-mlx-thread.md) | Run all MLX work on one process-wide thread that owns the export streams |
| [MLX-0002](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/decisions/MLX-0002-prebuilt-mlx.md) | Link the prebuilt MLX from the `mlx-metal` wheel and compile the vendored mlx-c against it |
| [MLX-L-0001](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0001-stream-threads.md) | MLX streams belong to the thread that created them, and exported graphs name streams by index |
| [MLX-L-0002](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0002-cpu-compile.md) | MLX compiles fused CPU kernels by running a C++ compiler on the user's machine |
| [MLX-L-0003](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0003-command-buffers.md) | MLX frees a buffer only when the command buffer that used it completes, so large command buffers keep temporaries alive |
| [MLX-L-0004](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0004-async-release.md) | MLX memory statistics move after `eval` returns, and `zeros` doesn't allocate |
| [MLX-L-0005](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0005-quantized-cpu.md) | MLX's quantized matrix products on the CPU are about 40× slower than float ones for encoder-sized inputs |
