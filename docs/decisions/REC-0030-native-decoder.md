---
id: REC-0030
status: open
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

Open. The spike points at **E with ii**: a native int8 step with float32 duration logits,
its weights quantized by the exporter into the package. Accepting it needs the parts the
spike skipped: the Python twin's step in numpy so `reference.json` keeps holding the Rust
decoder token for token (integer dot products are exact; the float steps, scales and `tanh`
must be specified so both sides round alike, or the references accept near-ties); word error
rates on LibriSpeech-20 and FLEURS within the noise of float32's; and Nemotron and EOU
measured (Nemotron's 15.4 MB is at the L2's size; EOU's float16 step already fits it).

## Consequences

- The transducer packages' format changes (a weights file, a version); readers keep running
  the Core ML decoder of older packages, as they run version 1.
- The decoder's numerics become host code twice (Rust, numpy) instead of one Core ML graph
  both sides run: the reference chain of
  [parakeet-package.md](../spec/parakeet-package.md) and
  [parakeet-decoding.md](../../packages/model-darwin/docs/spec/parakeet-decoding.md) needs a
  rule for it.
- A step runs on one core for ~7 ms per clip instead of Core ML's BNNS workers for ~16 ms;
  energy not measured.
- The weights stay resident in the process (12.3 MB int8 plus the embedding) instead of in
  Core ML's model.
