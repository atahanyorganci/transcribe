---
id: REC-0030
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03 (spikes/native-decoder, examples/plan, examples/profile, examples/bench)
  - packages/coreml/docs/lessons/COREML-L-0001-cpu-weights.md
supersedes: []
superseded-by: []
---

# REC-0030: Transducer decoder steps run natively with int8 weights that fit the CPU's L2 cache, instead of in Core ML

## Question

Parakeet TDT, Nemotron and the realtime EOU model decode with one decoder step per symbol:
the prediction network (embedding, LSTM) on the last token and the joint on one encoder
frame. Core ML runs that step on the CPU whatever compute units it is given, and the step is
the second-largest cost of a dictation clip after the encoder. Compressing its weights in
the Core ML model doesn't help (COREML-L-0001). Should the step leave Core ML?

## Metric

**Decoder time per dictation clip** (ms; decoder calls × ms per call), toward the time to
final text of the `dictation` set (LibriSpeech-20 as WAVs) after 1 s idle. Constraint:
transcripts and word error rate as the float32 graph's.

## Evidence: the bottleneck

Apple M4 (10-core GPU, 16-core Neural Engine, P-cluster L2 16 MB), 16 GB, macOS 27.0.1.

- **Share.** Profile of a dictation clip, back to back (`examples/profile`, phase 2 of this
  branch): Parakeet TDT v3 39 ms = encoder 22.6 (58 %) + decoder 14.3 (37 %, 51.5 calls ×
  278 µs); Nemotron 70 ms with the decoder 35.7 (51 %, 66 × 540 µs); EOU 18.1 ms with the
  decoder 3.25 (18 %). After 1 s idle (`examples/bench`): decoder ms per call v3 0.320,
  v2 0.194, Nemotron 0.560, EOU 0.082, at 1.05–1.14 calls per token.
- **Placement.** `examples/plan` puts every operation of these decoders on the CPU although
  the manifests allow the Neural Engine: Parakeet v3 45 of 45, Nemotron 46 of 46, EOU 31 of
  31. The exporter keeps the step float16 for that reason
  ([parakeet.py](../../packages/models/src/transcribe_models/parakeet.py), `convert_models`).
- **Bytes.** A step reads the LSTM layers, the joint's prediction projection and output
  layer, and one embedding row (the joint's encoder projection is in the encoder,
  `parakeet.Encoder`):

  | Package | LSTM | joint | float16 per step | int8 per step |
  |---|---|---|---|---|
  | Parakeet TDT v3 | 2 × 640 | 640 → 8,198 | 24.4 MB | 12.3 MB |
  | Parakeet TDT v2 | 2 × 640 | 640 → 1,030 | 15.2 MB | 7.7 MB |
  | Nemotron 3.5 | 2 × 640 | 640 → 13,088 | 30.7 MB | 15.4 MB |
  | Realtime EOU | 1 × 640 | 640 → 1,027 | 8.7 MB | 4.4 MB |

- **Why Core ML can't be made faster.** COREML-L-0001: Core ML's CPU runtime expands
  compressed weights at load, so int8 and 6-bit models run as float16 (0.393 and 0.405 ms
  per call against 0.406), and each half of the step alone (10–13 MB) runs twice as fast as
  the two in turn, which cost exactly the fused step: the step is bound by its float16
  weights not fitting the 16 MB L2.
- **Wasted work.** [model.rs](../../packages/model-darwin/src/parakeet/model.rs) (`decode`)
  calls the fused step for every frame; after a blank the label and the LSTM state are
  unchanged, so the prediction network recomputes the same output (1,076 steps for 948
  tokens on the dictation set and JFK).

## Evidence: proof of concept

[spikes/native-decoder](../../spikes/native-decoder/README.md): the step in Rust with
per-row int8 weights, activations quantized per vector, NEON dot products (`vdotq_s32`),
vForce `tanh` for the gates, and the prediction network once per emitted token; weights read
from the compiled Core ML decoder. On the package's own encoder output for JFK and the 20
dictation clips, interleaved with the package's Core ML decoder (`predict_into`, as the crate
runs it) and a float32 step through Accelerate, fastest of 5 per clip, summed:

| Package | Core ML | int8 | float32, Accelerate |
|---|---|---|---|
| Parakeet TDT v3 | 335.2 ms (311 µs/step) | 149.5 ms (139 µs/step) | 699.6 ms (650 µs/step) |
| Parakeet TDT v2 | 151.3 ms (136 µs/step) | 90.2 ms (81 µs/step) | 437.2 ms (392 µs/step) |

Agreement over the 21 clips against the float32 step (`same`: tokens, frames and durations):

| Package | Core ML | int8 | int8, duration logits in float32 |
|---|---|---|---|
| Parakeet TDT v3 | 21/21 same | 7/21 same, 0 token edits | 19/21 same, 0 token edits |
| Parakeet TDT v2 | 14/21 same, 4 edits in 998 | 8/21 same, 2 edits | 19/21 same, 2 edits |

Word error rate on LibriSpeech-20 (500 words): v3 1.40 % for float32, Core ML and int8; v2
1.40 % for float32 and Core ML, 1.60 % for int8 (one word).

The int8 step makes v3's decoding 2.2× faster and v2's 1.7×; float32 weights, natively, are
2.1–2.9× slower than Core ML. The gain is the bytes, as COREML-L-0001 predicts. With the
five duration logits in float32 (5 × 640 weights on the unquantized joint input) the int8 step
is closer to float32 than Core ML's own float16 step. Projected on a v3 dictation clip
after idle: 51.5 calls × 0.320 ms = 16.5 ms of decoding becomes ~7.4 ms, ~9 ms of the 39 ms
median.

## Options

- **A. Core ML's step (today).**
- **B. Native, float32 weights (Accelerate):** measured 2.1–2.9× slower.
- **C. Native, float16 weights (NEON):** the same bytes as Core ML's; not measured, no gain
  expected (COREML-L-0001).
- **D. Native, int8 weights, int8 activations:** 2.2× (v3); durations move by a frame on 14
  of 21 clips.
- **E. D with the duration logits in float32:** the same speed; 19 of 21 clips identical to
  float32 (v3).
- **F. E on more than one core:** not measured; the step is ~140 µs, so waking threads
  costs a visible share.

Where the int8 weights come from:

- **i. Read from the compiled Core ML decoder** (the spike: constant names in `model.mil`,
  blob offsets in `weights/weight.bin`): no format change, but it depends on coremltools'
  naming and the compiled layout.
- **ii. A weights file in the package** written by the exporter (quantized there), with the
  manifest listing it and `coreml_version` bumped for the transducer packages.

## Decision

**E with ii**, for every transducer package (`coreml_version` 3): the exporter quantizes
NeMo's float32 prediction network and joint into `weights/decoder.safetensors` (the
manifest's new optional `weights`, kind `transducer-int8`), with TDT's duration rows in
float32; the packages carry no Core ML decoder. The step is specified to the bit
([native-decoder.md](../spec/native-decoder.md)): integer dot products summed exactly,
float32 operations in a fixed order without fused multiply-adds, `exp` written out by its
constants' bits (no platform `exp` or `tanh`, which differ by an ulp), rounding ties to
even. The Rust decoder (NEON dot products) and the Python twin (`native_decoder`, float64
products, exact for these sums) compute the same bits, so the references hold token for
token. Readers keep running versions 1 and 2 with their Core ML decoders.

## Consequences

- The transducer packages are re-exported (Parakeet TDT v3, v2, Nemotron 3.5, Parakeet
  realtime EOU); the CLI downloads and verifies `weights` like the other files.
- The decoder step is host code in two languages; a change to either must change both and
  the spec, and the reference tests catch a difference.
- Nemotron's joint runs once per frame (Core ML scanned 8 frames per call, reading the
  weights once): its decoder is a third faster per token, not twice. A blocked joint
  (several frames per pass over the weights) is the next step. EOU's float16 step already
  fit the L2 cache: no gain, no loss.
- The packages are 17–24 MB smaller (the int8 weights are half the float16 decoder).

## Evidence: implementation

Apple M4 (10-core GPU, 16-core Neural Engine, P-cluster L2 16 MB), 16 GB, macOS 27.0.1.

Rust against the Python twin: every re-exported package's Rust tests reproduce its
`reference.json` (written by the twin with the native step) token for token: Parakeet v3
and v2 (JFK and the 62 s clip, with and without timestamps), Nemotron and EOU (cases and
streams, utterance ends included).

Profile of a Parakeet TDT v3 dictation clip, back to back (`examples/profile`): decoder
14.3 ms (51.5 Core ML calls × 278 µs, before) → 7.0 ms (51.4 joints × 60.5 µs and 46.5
prediction-network runs × 84 µs); the clip 39 → 28.3 ms, the encoder now 72 % of it.

`examples/bench`, JFK and the dictation set after 1 s idle, the same binary, `main`'s
packages against the re-exported ones (Nemotron and EOU differ only in the decoder;
Parakeet's `main` packages are version 1, with 15 and 30 s lengths):

| Package | Decoder ms per call | Calls per token | Dictation median (p90) | JFK |
|---|---|---|---|---|
| Nemotron 3.5 | 0.564 → 0.140 | 1.05 → 2.87 | 74 (113) → 56 (82) ms | 80 → 74 ms |
| Parakeet realtime EOU | 0.096 → 0.031 | 1.08 → 3.51 | 24 (33) → 23 (38) ms | 26 → 26 ms |
| Parakeet TDT v3 | 0.329 → 0.186 | 1.14 → 1.13 | 56 (67) → 39 (56) ms | 54 → 47 ms |
| Parakeet TDT v2 | 0.202 → 0.112 | 1.12 → 1.12 | 50 (61) → 31 (55) ms | 51 → 44 ms |

The native step's calls are joints, one per frame looked at; Nemotron's Core ML calls
scanned 8 frames.

Word error rate (`transcribe-eval`), re-exported against `main`'s package the same day:

| Package | LibriSpeech-20 | FLEURS de | fr | es | ja (CER) |
|---|---|---|---|---|---|
| Parakeet TDT v3 | 1.40 % | 5.69 / 5.69 % | 9.13 / 9.13 % | 5.08 / 5.86 % | |
| Parakeet TDT v2 | 1.60 / 1.60 % | | | | |
| Nemotron 3.5 | 2.20 / 2.00 % | 12.32 / 12.32 % | 15.48 / 15.48 % | 8.59 / 9.38 % | 10.82 / 10.61 % |
| Parakeet realtime EOU | 2.00 / 2.00 % | | | | |

The exporters' checks against NeMo: JFK and the 62 s clip at 0.0–0.7 % WER for all four;
Nemotron's and EOU's streams at every context 0.0 %.

Weights files: Parakeet v3 17.6 MB (the Core ML decoder 35.0 MB), v2 8.4 (16.6), Nemotron
23.9 (47.5), EOU 5.1 (10.0).
