---
id: REC-0011
status: open
provenance:
  - PLAN-fluid-voice-models.md §4.4 (deleted in this branch; at commit 4c2e49b)
  - PLAN-whisper-large-gpu.md §7 (deleted in this branch; at commit 4c2e49b)
  - REC-0001 evidence (export-route benchmark)
  - spikes/coreml-parakeet (issue #8): Parakeet TDT v3, Core ML Neural Engine vs MLX GPU
supersedes: []
superseded-by: []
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

## Decision

Open, for review. The spike (#8,
[spikes/coreml-parakeet](../../spikes/coreml-parakeet/README.md)) measured FluidVoice's
Parakeet TDT v3 on the Neural Engine against our MLX packages (evidence below): the Neural
Engine encoder is 3.4× faster, transcription 2.4× faster, and energy per transcription 6–8×
lower, at equal word error rate within the noise of 20 utterances. For encoder-heavy models
this favors option C (Core ML for whole transducer models) or B (Core ML encoders with the
decode loop on MLX; MLX's decoding step was 1.6× faster, but decoding is a small share of the
time). Whisper's decoder-heavy loop was not re-measured; on the GPU, MLX was ahead there
(REC-0001).

## Consequences

To be written when decided. Known costs of B and C: a second runtime and exporter
(`objc2-core-ml` worked in the export-route study), Core ML's first-load compilation for
the Neural Engine (seconds, cached by the OS), and a correctness gate for float16 on the
Neural Engine, which failed for Whisper tiny.en in the export-route study.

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

Spike, 2026-10-01 ([spikes/coreml-parakeet](../../spikes/coreml-parakeet/README.md)):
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

