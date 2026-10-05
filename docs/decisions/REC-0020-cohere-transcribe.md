---
id: REC-0020
status: proposed
provenance:
  - branch feat/cohere (issue #6)
  - CohereLabs/cohere-transcribe-03-2026 (model card, transformers 5.18 implementation)
  - REC-0010 (model set), REC-0017 (Core ML only), REC-0019 (Nemotron offline)
supersedes: []
superseded-by: []
---

# REC-0020: Run Cohere Transcribe on the Neural Engine with the encoder in four segment models and a stateful decoder, and default to English

## Question

Cohere Transcribe ([REC-0010](REC-0010-model-set.md)) is a 2B-parameter encoder-decoder: a
48-layer FastConformer of width 1,280 (1.9B parameters) and an 8-layer Transformer decoder
that writes text after a 10-token prompt naming the language. It has no language detection
and no timestamps. Where should the encoder run (FluidAudio recommends the GPU), how should a
model of this size be converted on a 16 GB machine within the 10-minute export budget, and
what does a request without a language mean?

## Options

- **Encoder placement:** the Neural Engine, the GPU, or segments split between them.
- **Encoder packaging:** one model, or segments of layers chained by the host.
- **Decoder:** stateful (caches in Core ML states, as Whisper's) with the prompt token by
  token, or a prompt block in one call (a separate stateless model, because stateful
  functions can't share a multifunction model, MODELS-L-0006).
- **No language:** an error, or a default.

## Decision

- **The Neural Engine for every model, the encoder in four segments of 12 layers.** One
  48-layer model ran slower on the Neural Engine than four segments, and each segment
  compiles on its own. On the GPU the encoder was slower and its timings erratic (first runs
  of 19–126 s, JFK at RTF 0.23–0.52). The Neural Engine first computed the encoder's length
  masks wrong (chained length stages collapsed, so padded frames leaked into attention and
  convolutions, and one LibriSpeech utterance looped); with each stage's length computed in
  one expression
  ([MODELS-L-0007](../../packages/models/docs/lessons/MODELS-L-0007-ane-chained-floor.md)) it
  matches transformers' WER.
- **Stateful decoder, prompt token by token,** as Whisper's; a prompt block would save about
  50 ms per chunk at the cost of a second copy of the decoder's weights (follow-up, with
  batched chunk decoding).
- **Buckets of 10, 20 and 35 s**; audio over 30 s is chunked exactly as the reference's
  feature extractor does (35 s chunks cut at the quietest 0.1 s of their last 5 s).
- **6-bit palettes** for the encoder and the decoder (1,490 MiB).
- **No language means English** (the user's choice): the model card says it performs best
  in one pre-specified language and has no detection.
- **Export from the bfloat16 checkpoint,** casting only the tensors of the model being
  converted (the float32 reference alone takes 8.3 GB); the reference runs in a child
  process during verification.

The 10 and 20 s buckets are superseded by [REC-0032](REC-0032-one-length.md) (2026-10-05): packages have the 35 s length only; the rest of this decision stands.

## Consequences

- `transcribe-export cohere transcribe-03-2026` writes `cohere-transcribe-03-2026` in 8
  minutes (the gated checkpoint needs a Hugging Face login and accepted terms);
  `transcribe_model_darwin::Cohere` and `AnyModel` load it
  ([cohere-package.md](../spec/cohere-package.md),
  [cohere-decoding.md](../../packages/model-darwin/docs/spec/cohere-decoding.md)).
- The first load compiles five Neural Engine models (109 s on an M4,
  [REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)); apps load it in the background.
- The package is not in the default test set (1.5 GB); `TRANSCRIBE_TEST_MODELS=cohere-*`
  runs its tests.
- Decoding is three quarters of a long transcription: a prompt block and batched decoding
  of chunks are the next steps.

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, coremltools 9.0,
transformers 5.18.

**Encoder placement, one 35 s window, float16 weights:**

| Model | Neural Engine | GPU |
|---|---|---|
| One segment of 12 layers (with the subsampling) | 91 ms (first load 8.3 s) | 135 ms |
| All 48 layers in one model (the machine swapping) | 652 ms (first load 28.6 s) | 533 ms (64 s) |

**The length-mask bug** (6-bit package, Python twin):

| | LibriSpeech-20 WER |
|---|---|
| Neural Engine, chained length stages | 5.00 % (one utterance loops; 23 insertions) |
| Encoder segments 1–3 on the GPU | 0.80 % (encode 35 s: 504–586 ms, erratic) |
| Neural Engine, one expression per stage | 0.80 % (encode 35 s: 288 ms) |
| transformers float32 | 0.80 % |

Per 12-layer segment with float32-exact inputs, before the fix: relative error 4.3e-3,
0.49, 0.97, 0.35 on the Neural Engine against 1.4e-3, 1.5e-3, 1.4e-3, 8.8e-4 on the GPU.
After: 6.8e-3 for segment 1.

**Accuracy, package against transformers float32** (WER %; CER for ja):

| Set | Package | transformers |
|---|---|---|
| LibriSpeech-20 | 0.80 | 0.80 |
| 62 s clip | 0.70 | 0.70 |
| FLEURS de | 3.79 | 3.79 |
| FLEURS fr | 9.52 | 10.71 |
| FLEURS es | 2.73 | 2.34 |
| FLEURS ja (CER) | 2.60 | 3.25 |

The float32 port matches transformers: features 3.4e-4, encoder 9.6e-7 (relative), JFK
tokens equal.

**Speed and energy** (Rust `bench`, first load in the process; `transcribe-power`, 30 s
loops, idle 0.30 W):

| Package | Size | Encoder ms per window | Decoder ms per token | RTF JFK / 62 s | J per transcription JFK / 62 s |
|---|---|---|---|---|---|
| Cohere Transcribe | 1,490 MiB | 220 | 5.42 | 0.024 / 0.027 | 1.17 / 5.97 |
| Whisper large-v3 (REC-0017) | 1,111 MiB | 335 | 20.6 | 0.078 / 0.090 | 3.1 / — |

**Export:** 8 min 5 s (conversion 342 s: 12 encoder functions, 6-bit k-means 33 s per
segment; then the reference checks in a child process and the references).
