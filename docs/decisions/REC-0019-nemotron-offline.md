---
id: REC-0019
status: proposed
provenance:
  - branch feat/nemotron (issue #25)
  - nvidia/nemotron-3.5-asr-streaming-0.6b (model card, NeMo checkpoint config, transformers 5.18 docs)
  - REC-0010 (model set), REC-0017 (Core ML only), REC-0018 (package format 3)
supersedes: []
superseded-by: []
---

# REC-0019: Run Nemotron 3.5 ASR offline as a cache-carrying windowed encoder on the Neural Engine, with the 1.12 s lookahead and block greedy decoding

## Question

Nemotron 3.5 ASR ([REC-0010](REC-0010-model-set.md)'s "Nemotron offline") is a cache-aware
streaming FastConformer with an RNN-T decoder and a language prompt. Its attention is
limited (56 frames of left context, chunks of a chosen lookahead) and its convolutions are
causal. How should offline transcription run it on Core ML: which lookahead, how to cover
audio of any length in the fixed shapes the Neural Engine needs, and how to keep the RNN-T
loop, which visits every frame, from dominating the time?

## Options

- **Encoding long audio:**
  - **A. Whole-utterance buckets** (as Parakeet): fixed lengths up to 30 s, chunks with
    overlaps merged by words; attention cost grows with the bucket, and merging changes
    words at the cuts.
  - **B. Windows that carry the caches:** encode N frames at a time and pass each layer's
    attention input (56 frames) and convolution input (8 frames) to the next window. With
    bounded context, the frames equal the whole utterance's, for any length.
- **Where the caches live:** Core ML states (no copies) or encoder inputs and outputs
  (3 MB per window).
- **Lookahead:** 0, 3, 6 or 13 frames (80 ms to 1.12 s chunks); offline there is no
  latency to save.
- **Decoder:** one RNN-T step per call (prediction network and the joint on one frame), or
  the joint over a block of K frames per call.

## Decision

- **B, windows of 98, 196 or 392 frames** (7.84 to 31.36 s; the smallest that holds the
  rest, else the largest). NeMo's own cache-aware streaming equals its offline encoding
  (relative difference 6.6e-6 on the 62 s clip), and the port's windows reproduce NeMo's
  offline tokens and frames exactly in float32. One function per size of a multifunction
  encoder; the first window has 16 virtual mel frames that stand for the causal padding, so
  every window has the same input shape.
- **Caches as inputs and outputs.** A multifunction model with states doesn't load
  ([MODELS-L-0006](../../packages/models/docs/lessons/MODELS-L-0006-stateful-multifunction.md));
  3 MB of float16 per window of up to 31 s costs nothing measurable.
- **Lookahead 13 (1.12 s)**: at least as accurate as the smaller ones offline (Evidence), as
  NVIDIA's FLEURS table also shows.
- **Block decoding, K = 8.** Between emissions the prediction network's output doesn't
  change, so one call scans up to 8 frames for the next non-blank token: the greedy loop's
  tokens with about one call per token instead of one per frame. 1.6–1.9× faster end to end.
- **Language:** the prompt is a one-hot input; `None` uses the model's `auto` prompt, and
  the tags it emits after each sentence give the detected language and are dropped from the
  text. Bare codes missing from NeMo's dictionary (`ja`, `zh`, `vi`) map to their first
  locale.
- **License notices:** OpenMDW-1.1 requires a copy of the license with the weights, so
  packages gain an optional `notices` list of files (format 3 readers ignore unknown fields;
  this crate verifies them with the other files).

The offline windows of 98, 196 and 392 frames are superseded by [REC-0032](REC-0032-one-length.md) (2026-10-05): packages have one window, one chunk of the offline context, for files and streams; the rest of this decision stands.

## Consequences

- `transcribe-export nemotron 3.5-asr-0.6b` writes `nemotron-3.5-asr-0.6b` (502 MiB);
  `transcribe_model_darwin::Nemotron` and `AnyModel` load it
  ([nemotron-package.md](../spec/nemotron-package.md),
  [nemotron-decoding.md](../../packages/model-darwin/docs/spec/nemotron-decoding.md)).
- Long audio needs no chunk merging and keeps NeMo's whole-utterance tokens (up to float16
  differences); memory stays at one window.
- The encoder function with N = 14 frames would be the streaming encoder (#5); the streaming
  API is still open ([REC-0012](REC-0012-streaming-api.md)).
- The package joins the default test set (its tests take 46 s, mostly the first Neural
  Engine compile).
- The reference is NeMo 3.0.0 ([MODELS-0002](../../packages/models/docs/decisions/MODELS-0002-nemo-reference.md));
  its `transcribe` leaves the encoder in training mode
  ([MODELS-L-0005](../../packages/models/docs/lessons/MODELS-L-0005-nemo-transcribe-train.md)).

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, coremltools 9.0, NeMo
3.0.0.

**Lookahead, NeMo offline** (WER %; LibriSpeech-20 / FLEURS de / FLEURS fr, 10 utterances
each; language given / `auto`, tags dropped):

| Lookahead | LibriSpeech-20 | FLEURS de | FLEURS fr |
|---|---|---|---|
| 13 (1.12 s) | 2.00 / 2.00 | 10.90 / 11.37 | 14.68 / 15.08 |
| 6 (0.56 s) | 2.00 / 2.00 | 11.85 / 13.27 | 15.87 / 15.87 |
| 3 (0.32 s, the checkpoint's default) | 2.60 / 2.60 | 9.95 / 13.27 | 14.68 / 14.68 |

**Exactness, float32 PyTorch port in windows against NeMo offline:** encoder output
relative difference 1.3e-5 (JFK, one window of 196) and 2.4e-5 (62 s clip, two windows of
392); tokens and frames equal on both. Window plans add up to NeMo's encoded length for 11
lengths from 160 samples to 62 s.

**Accuracy, package (6-bit encoder, block decoding) against NeMo float32 offline** (WER %;
CER for ja; language given / `auto`):

| Set | Package | NeMo |
|---|---|---|
| LibriSpeech-20 | 2.20 | 2.00 |
| FLEURS de | 12.32 / 12.32 | 10.90 / 11.37 |
| FLEURS fr | 15.87 / 16.27 | 14.68 / 15.08 |
| FLEURS es | 8.20 / 8.98 | 8.20 / 8.98 |
| FLEURS ja (CER) | 11.91 / 12.34 | 10.39 / 10.82 |
| 62 s clip, long-form | 2.11 | 2.11 |

With one decoder step per call (before block decoding) the package scored 2.00, 11.85,
15.48, 8.20 and 12.34 % on the language-given rows: block decoding changes a word or two in
float16, within the sets' noise.

**Speed, Rust `bench`** (first load in the process, one package per process):

| Package | Size | Load (first) | Encoder ms per window | Decoder ms per token | RTF JFK (11 s) | RTF 62 s |
|---|---|---|---|---|---|---|
| Nemotron, one step per call | 502 MiB | 46 s | 86.5 | 1.43 | 0.0108 | 0.0127 |
| Nemotron, K = 8 | 502 MiB | 45 s | 87.1 | 0.65 | 0.0058 | 0.0079 |
| Parakeet TDT v3 | 475 MiB | 27 s | 73.9 | 0.61 | 0.0044 | 0.0073 |

**Energy, `transcribe-power`** (30 s loops; idle 0.30 W):

| Package | JFK | 62 s clip |
|---|---|---|
| Nemotron (K = 8) | 64 ms, 0.36 J (CPU 3.1 W, ANE 2.5 W) | 487 ms, 2.32 J |
| Parakeet TDT v3 | 46 ms, 0.31 J | 448 ms, 2.54 J |

**Export:** 4 min 22 s (conversion 166 s, then the checks against NeMo and the references).
