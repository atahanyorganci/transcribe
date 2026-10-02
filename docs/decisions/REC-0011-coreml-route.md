---
id: REC-0011
status: superseded
provenance:
  - PLAN-fluid-voice-models.md §4.4 (deleted in this branch; at commit 4c2e49b)
  - PLAN-whisper-large-gpu.md §7 (deleted in this branch; at commit 4c2e49b)
  - REC-0001 evidence (export-route benchmark)
  - spikes/coreml-parakeet (issue #8): Parakeet TDT v3, Core ML Neural Engine vs MLX GPU (deleted in branch refactor/coreml-only; at commit 1521167)
  - branch feat/coreml (commits 1f7e824, ed39837, 2828937, 1311010): transcribe-coreml, Core ML Parakeet v3 and Whisper large-v3
supersedes: []
superseded-by: [REC-0017]
---

# REC-0011: Should encoders and transducers run on Core ML and the Neural Engine instead of MLX on the GPU?

## Question

[REC-0001](REC-0001-mlx-route.md) chose MLX for its decoder speed, cold start and small
footprint, but Core ML had the fastest encoder. On the M4, the Whisper encoder already runs
near the GPU's compute ceiling, so GPU-side work can't make it much faster. Transducers
(Parakeet, Nemotron) spend almost all their time in the encoder, and FluidVoice runs every
non-Whisper model on Core ML with the Neural Engine. Which runtime should run encoders, and
should a `transcribe-coreml` crate exist?

## Options

- **A. MLX only:** one runtime, one export path, the GPU for everything.
- **B. Hybrid:** encoders on Core ML (Neural Engine), decoders and decode loops on MLX. Two
  runtimes in one model; encoder output handed from Core ML to MLX.
- **C. Core ML for whole models** where the decode loop is small (transducers), as
  FluidVoice does; MLX for Whisper.
- **D. Core ML packages for whole models of every architecture, next to MLX packages:** the
  package says which runtime runs it; Whisper's decoder becomes a stateful Core ML model.

How Rust calls Core ML (asked on 2026-10-01): the `objc2-core-ml` bindings in a crate of our
own; a Swift shim over FluidAudio (Xcode's toolchain at build time, decoding logic outside
our tests); `coreml-rs` (small, unmaintained since mid-2025); ONNX Runtime's Core ML
provider (13.5 s cold start, no control over Neural Engine placement in the export-route
study). Whose conversion: FluidAudio's Core ML files (15 s windows, not verifiable against
our reference chain) or our own from PyTorch.

## Decision

**D**, implemented for Parakeet TDT v3 and Whisper large-v3 (the user chose the
`objc2-core-ml` route and asked for both models): Core ML packages
([REC-0015](REC-0015-coreml-packages.md)) run whole models on the Neural Engine through
`transcribe-coreml` (safe wrappers over `objc2-core-ml`), converted by us from PyTorch
ports verified against the references, with decode loops and Whisper's sampling rules in
Rust. MLX packages stay; `Whisper` and `Parakeet` pick the runtime from the package.

The spike's case held with our own conversion (evidence below, Apple M4): at equal word
error rate, Core ML transcribes Parakeet 1.5–2.5× faster than MLX q8 with 4.8–5.7× less
energy, and Whisper large-v3 as fast as MLX q8 (faster than f16) with 4.5–5× less energy,
in 813 MiB of process footprint instead of 2.1 GiB. Option B (Core ML encoders, MLX
decoding) would keep MLX's faster Whisper decoder steps (q8 18.2 ms, q4 13.9 ms against
23.6 ms), but the decoder then runs on the GPU and takes most of the energy back; the
decoder-heavy Whisper loop on the Neural Engine is what makes the energy difference.

Pending the user's review: proposed, not accepted.

## Consequences

- Two runtimes, two exporters, two Python twins. Every architecture change lands in the MLX
  model, the PyTorch port and both decoders; the Rust tests reproduce both twins' references
  token for token.
- Core ML runs in float16 on the Neural Engine, so its transcripts aren't the reference's
  token for token. Its gate is word error rate against the reference
  ([export.md](../../packages/models/docs/spec/export.md)), and its accuracy
  is measured with `transcribe-eval` like quantized packages.
- First loads compile for the Neural Engine: 19 s (Parakeet) and 55 s (Whisper large-v3) on
  an M4, cached per executable in a size-limited cache, so switching between large models
  recompiles ([REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)). Apps load in the
  background.
- Core ML packages need macOS 15 (states, multifunction models).
- Neural Engine memory isn't charged to the process: footprints don't compare memory across
  runtimes, and the OS's compiled-model cache adds disk use outside the package.
- Parakeet's chunking now cuts at quiet points for both runtimes
  ([DARWIN-L-0002](../../packages/model-darwin/docs/lessons/DARWIN-L-0002-parakeet-window-edges.md)).
- Weights are compressed at export (`--compression pal6|int8|fp16`; evidence below). The
  default, chosen by the user on 2026-10-01, is 6-bit k-means palettes for both
  architectures, as FluidVoice ships them: they cut Parakeet to 475 MiB and Whisper
  large-v3 to 1,111 MiB at unchanged word error rate, and make Whisper's decoder step 12 %
  faster. `-int8` and `-fp16` packages remain available.
- Follow-ups: Core ML exports of the other sizes (turbo, Parakeet v2), and a Whisper
  decoder step below MLX q4's (4-bit weights the Neural Engine compiles), are not done.

## Evidence

Export-route study, Whisper tiny.en, float32, Apple M3 Max (10P+4E CPU), 36 GB:

| Route | Encoder ms | Decoder step ms | Transcribe ms | Cold ms |
|---|---|---|---|---|
| MLX `.mlxfn`, GPU compiled | 8.04 | 1.38 | 46.8 | 76.5 |
| Core ML `.mlmodelc`, GPU float32 | 6.84 | 2.54 | 80.5 | 315 |
| Core ML, Neural Engine float16 | failed the correctness gate | | | |

Whisper large-v3 encoder on MLX, Apple M4 (10-core GPU), 16 GB, random weights of the real
shapes, float16:

| Measure | Value |
|---|---|
| Matrix-product ceiling measured on this GPU (4096³) | 3.6 TFLOPS |
| Encoder window achieved | 2.7 TFLOPS (75 % of the ceiling), 822 ms |
| Share of turbo-q8's 11 s transcription spent encoding, 30 s windows | 86 % (721 of 841 ms) |
| After short windows ([REC-0009](REC-0009-short-windows.md)) | 574 ms per window (mean) |

The M4's Neural Engine is rated at about 38 TOPS by Apple; that is a specification, not a
measurement here. FluidVoice loads its Parakeet, Nemotron and Cohere models with
`.cpuAndNeuralEngine` (evidence of [REC-0010](REC-0010-model-set.md)).

Parakeet TDT 0.6B encoder on MLX (appended 2026-10-01, [REC-0013](REC-0013-parakeet-graphs.md)),
Apple M4 (10-core GPU), 16 GB: 6.3–7.5 ms per second of audio for the 8-bit v3 package
(188 ms for a 30 s bucket, 847 ms for 120 s), 7.3–8.8 ms per second in float32; 8-bit is not
faster than float16 (the encoder is compute-bound). The encoder is about 80 % of a
transcription (62 s clip, v3 q8: 0.74 s in total).

Spike, 2026-10-01 ([spikes/coreml-parakeet](https://github.com/atahanyorganci/transcribe/tree/152116769ad9842e1757dc4cabb0f49331e54065/spikes/coreml-parakeet)):
FluidAudio's Core ML conversion of Parakeet TDT v3 (float16, 6-bit palettized encoder, 437 MB;
FluidAudio `09c23cc`, its default compute units) against `parakeet-tdt-0.6b-v3-*` on MLX,
Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, AC power:

| | Core ML, Neural Engine | MLX q8 (GPU) | MLX f16 (GPU) |
|---|---|---|---|
| WER, LibriSpeech-20 (NeMo float32: 1.80 %) | 1.20 % (5/20 identical to NeMo) | 1.80 % | 1.80 % |
| JFK (11 s), fastest of 5 | 47 ms | 114 ms | 113 ms |
| 62 s clip, fastest of 5 | 307 ms | 742 ms | 705 ms |
| Features + encoder, 15 s | 27.2 ms | 94.7 ms | 93.2 ms |
| One decoding step | 0.54 ms (Python) | 0.33 ms | 0.33 ms |
| Load, cached / first in a process | 0.07–0.09 s / 12.3–12.6 s | 1.13 s | 1.38 s |
| Energy per transcription, JFK / 62 s | 0.32 J / 2.21 J | 2.03 J / 18.03 J | — |
| Mean power, 62 s loop (idle 0.90 W) | 7.15 W (ANE 2.41, CPU 4.68) | 24.24 W (GPU 20.00) | — |

The same Core ML encoder on the GPU took 83.6 ms and on the CPU 99.0 ms for 15 s (11 % and
−6 % against MLX f16). The first Neural Engine load per executable compiles for 12–13 s
([REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)).


### Implementation (branch feat/coreml), 2026-10-01

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, MLX 0.32.3, AC power.
Core ML packages exported by `transcribe-export --coreml` (coremltools 9.0); speed and
memory from the Rust `bench` example (fastest of 3 runs after a warm-up, one package per
process); energy from `transcribe-power` (`powermetrics` during a 35–40 s loop); WER from
`transcribe-eval` (Python twins).

**Parakeet TDT 0.6B v3** (Core ML: float32 front end on the CPU, float16 encoder of 15 and
30 s and one-step decoder on the Neural Engine):

| | Core ML | MLX q8 (GPU) | MLX f16 (GPU) |
|---|---|---|---|
| Package size | 1,204 MiB | 656 MiB | 1,200 MiB |
| WER, LibriSpeech-20 (NeMo float32: 1.80 %) | 1.80 % | 1.80 % | 1.80 % |
| WER, FLEURS de / fr / es (10 utterances each) | 4.74 / 10.32 / 5.08 % | 5.21 / 10.32 / 5.86 % | — |
| JFK (11 s) | 47 ms (RTF 0.0043) | 115 ms (0.0106) | 0.0104 |
| 62 s clip | 484 ms (0.0078) | 736 ms (0.0119) | 0.0113 |
| Decoder ms per token | 0.57 | 0.41 | 0.41 |
| Load, cached / first | 0.39 s / 19.4 s | 1.21 s | 1.40 s |
| Process footprint after load / peak | 38 / 51 MiB (Neural Engine memory not charged) | 905 / 1,256 MiB | 1,452 / 1,813 MiB |
| Energy per transcription, JFK / 62 s | 0.35 J / 2.95 J | 1.98 J / 14.25 J | — |
| Mean power, JFK loop | 7.4 W (CPU 4.0, ANE 3.4) | 16.8 W (GPU 15.6) | — |

**Whisper large-v3** (Core ML: float32 front end on the CPU, float16 encoder of 10/20/30 s
writing cross keys/values, stateful decoder with int8 weights, both on the Neural Engine;
sampling on the host):

| | Core ML | MLX f16 | MLX q8 | MLX q4 |
|---|---|---|---|---|
| Package size | 2,188 MiB | 2,948 MiB | 1,576 MiB | 844 MiB |
| WER, LibriSpeech-20, 30 s / short windows | 1.80 / 0.80 % | 1.80 / 0.80 % | 1.80 / 0.80 % | 1.40 / 1.00 % |
| WER, FLEURS de / fr / es, 30 s windows | 4.74 / 10.71 / 4.30 % | — | 4.74 / 10.71 / 4.30 % | — |
| JFK (11 s), RTF | 0.0894 | 0.1066 | 0.0895 | 0.0787 |
| 62 s clip, RTF | 0.1036 | 0.1221 | 0.0949 | 0.0801 |
| Encoder ms per window (20 and 30 s windows) | 404 | 561 | 605 | 603 |
| Decoder ms per token | 23.6 | 26.5 | 18.2 | 13.9 |
| Load, cached / first | 1.5–2.3 s / 55 s | 3.3 s | 2.7 s | 2.3 s |
| Process footprint after load / peak | 813 / 823 MiB | 3,421 / 3,661 MiB | 2,078 / 2,295 MiB | 1,354 / 1,562 MiB |
| Energy per transcription, JFK / 62 s | 3.12 J / 17.9 J | — | 15.8 J / 79.6 J | — |
| Mean power, JFK loop | 3.2 W (ANE 2.3, CPU 0.8) | — | 16.0 W (GPU 14.7) | — |

Options measured and not taken (same machine):

| Option | Result |
|---|---|
| Parakeet encoder of 15 s only (FluidAudio's choice) | 62 s clip in 370 ms and 2.50 J, but FLEURS es WER 10.94 %: a 15 s chunk of a 23 s utterance switched to English |
| Parakeet encoder of 60 s | 297 ms per window on the Neural Engine (15 s: 26.6 ms, 30 s: 100 ms) |
| Parakeet decoder, 8 steps unrolled per call (as the MLX graph) | 4.4 ms per call on the Neural Engine (0.56 ms per step), 7.9 ms on the GPU; one step per call takes 0.38 ms from Rust |
| Parakeet joint over all 188 frames per call | 1.08 ms per call; decoding takes 1.1–1.25 steps per token, so no fewer calls |
| Parakeet decoder step in float32 on the CPU | 0.81 ms (Python), against 0.44 ms in float16 on the Neural Engine |
| Whisper decoder in float16 | 34.5 ms per step on the Neural Engine, 33.0 ms on Core ML's GPU |
| Whisper decoder, int8, on Core ML's GPU | 47 ms per step |
| Whisper decoder, 4-bit uniform palettes per 16 output channels | 17.6 ms per step, but large-v3 transcribes JFK as "andSSSS…" |
| Whisper decoder, 4-bit k-means palettes | 17.7 ms per step; the palettization alone takes 8 minutes |
| Whisper decoder, int4 per block of 32 | fails to compile for the Neural Engine (error −14); 21.4 ms on the GPU |

### Weight compression, 2026-10-01

Same machine and methods. `--compression` applies to Whisper's encoder and decoder and to
Parakeet's encoder (its 33 MB decoder step stays float16): `int8` is linear symmetric per
output channel, `pal6` 6-bit k-means palettes per tensor (coremltools' kmeans1d, as
FluidAudio's Parakeet encoder: 64-entry tables, 437 MB). Package names below are those of
the measurement; with 6-bit as the default, `pal6` packages are now `<model>-coreml` and
int8 ones `<model>-coreml-int8` (the tables above had a float16 Whisper encoder and int8
decoder, and a float16 Parakeet encoder).

Parakeet TDT v3 (encoder compression):

| | float16 | int8 | pal6 |
|---|---|---|---|
| Package size | 1,204 MiB | 622 MiB | 475 MiB |
| WER, LibriSpeech-20 | 1.80 % | 1.60 % | 1.00 % |
| WER, FLEURS de / fr / es | 4.74 / 10.32 / 5.08 % | 5.21 / 9.92 / 4.69 % | 5.69 / 9.92 / 5.47 % |
| Encoder, 15 s (Python) | 27.0 ms | 26.9 ms | 25.9 ms |
| Encoder output vs float32 PyTorch, mean relative error (JFK) | 0.027 | 0.038 | 0.161 |
| Export time | 78 s | 106 s | 173 s |

Whisper large-v3 (encoder and decoder compression):

| | int8 | pal6 | before: float16 encoder, int8 decoder | MLX q8 |
|---|---|---|---|---|
| Package size | 1,480 MiB | 1,111 MiB | 2,188 MiB | 1,576 MiB |
| WER, LibriSpeech-20, 30 s / short windows | 1.80 / 0.80 % | 1.40 / 0.80 % | 1.80 / 0.80 % | 1.80 / 0.80 % |
| WER, FLEURS de / fr / es, 30 s windows | 4.74 / 10.71 / 4.30 % | 3.79 / 11.11 / 4.30 % | 4.74 / 10.71 / 4.30 % | 4.74 / 10.71 / 4.30 % |
| Encoder ms per window (20 and 30 s) | 349 | 338 | 404 | 605 |
| Decoder ms per token | 23.6 | 20.7 | 23.6 | 18.2 |
| RTF, JFK / 62 s | 0.085 / 0.101 | 0.078 / 0.090 | 0.089 / 0.104 | 0.090 / 0.095 |
| Load, cached / first | 1.3 s / 44 s | 1.3 s / 67 s | 1.5–2.3 s / 55 s | 2.7 s |
| Export time | 222 s | 385 s | — | — |

Compression options measured and not taken (Parakeet encoder, 15 s, Neural Engine):

| Option | Size | Encoder | Mean relative error |
|---|---|---|---|
| 4-bit k-means palettes per tensor | 284 MiB | 25.8 ms | 0.625 |
| 6-bit palettes with per-channel scales | 478 MiB | 382 ms (14× slower, [MODELS-L-0004](../../packages/models/docs/lessons/MODELS-L-0004-palette-channel-scale.md)) | 0.092 |
