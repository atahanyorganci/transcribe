---
id: REC-0013
status: superseded
provenance:
  - commit 0f800bf (Parakeet TDT model, exporter and decoder)
  - commit 6e537e9 (Parakeet TDT transcriber)
  - commit 1d553fc (nine audio buckets)
  - commit bd9f227 (decoding tested against NeMo's label looping)
  - issue #4
supersedes: []
superseded-by: [REC-0017]
---

# REC-0013: Run Parakeet TDT as length-masked, bucketed encoder graphs and an on-device greedy decoder, with long audio in chunks merged by words

## Question

Parakeet TDT ([REC-0010](REC-0010-model-set.md)) has an encoder over the whole utterance,
of any length, and a transducer decoder that steps through encoder frames one decision at a
time: which frame comes next depends on the previous step's duration. MLX graphs have static
shapes and no control flow. How do the graphs and the decoding loop look so that results
equal NVIDIA NeMo's and decoding stays on the GPU?

## Options

Encoder input length:

- **Shapeless export:** one trace for every length. Shape-dependent steps (STFT framing,
  subsampling lengths, relative positions) are fixed at trace time. Not tried.
- **Buckets, padding unmasked:** traces for a few lengths; padding changes the feature
  normalization, the convolutions at the end and attention, so results differ from NeMo.
- **Buckets, padding masked like NeMo's padded batches:** the graph takes the valid length,
  masks pre-emphasis, normalizes over valid frames only, masks every subsampling stage
  (NeMo 3.0's `MaskedConvSequential`) and masks attention keys and the convolution module.

Decoding loop:

- **One graph call per step,** the host reading token and duration before the next call:
  a GPU round trip per step.
- **The prediction network and joint on the host CPU.**
- **Several steps per call, unrolled in the graph,** with the loop state (frame, last
  label, LSTM state, emission count) kept on the device and the next call scheduled before
  the previous one is read.

Long audio:

- **One trace for any length:** attention memory grows with the square of the length.
- **NeMo's local attention:** a different model configuration than the one the checkpoints
  were evaluated with.
- **Chunks of the largest bucket with overlap,** merged by words.

## Decision

- Masked buckets: 5, 10, 15, 20, 30, 45, 60, 90 and 120 s (padding at most 2× below 10 s,
  1.5× above). Buckets up to 30 s are warmed up at load.
- 8 greedy steps per decoder call, as NeMo's label looping (batch 1) in sequential form.
- Chunks of 120 s overlapping by 15 s; each chunk keeps the words whose first token starts
  between the middles of its overlaps.
- Graphs and rules are specified in [parakeet-package.md](../spec/parakeet-package.md) and
  [parakeet-decoding.md](../../packages/model-darwin/docs/spec/parakeet-decoding.md).

## Consequences

- Up to 120 s, results equal NeMo's batch-1 greedy decoding (float32); beyond, chunk cuts
  may change punctuation or capitalization next to the cut, and no NeMo comparison exists.
- Each bucket adds an encoder and a decoder trace: graph sets are 3.4–4.1 MiB.
- The decoder reads up to 7 wasted steps per chunk (after the last frame).
- Not measured: other unroll counts than 8, and the one-step-per-call alternative. A
  decoder step costs about 0.4 ms (float32) and is a small part of the time (table below);
  revisit if streaming needs lower latency.
- The prediction network's weights are read every step, emitted token or not; recomputing
  it for unchanged inputs gives identical values.

## Evidence

**Equal to NeMo** (NeMo 3.0.0, float32, CPU; ours float32 on the GPU, compiled):

| Check | parakeet-tdt-0.6b-v2 | parakeet-tdt-0.6b-v3 |
|---|---|---|
| Encoder output, JFK padded from 11 s to its bucket, max diff / max | 2.7e-6 | 4.1e-6 |
| JFK and the 62 s clip: tokens, frames, durations, text | equal | equal |
| LibriSpeech test-clean, 20 utterances: identical hypotheses | 20 / 20 | 20 / 20 |
| 62 s clip with timestamps: segments, median boundary difference | 11 / 11, 0.00 s | 10 / 10, 0.00 s |

Unpadded and padded-to-20 s inputs gave the same encoder output (4.6e-6 of the largest
value against NeMo in both cases). The on-device steps (1, 3 and 8 per call) equal a literal
translation of NeMo's `tdt_label_looping` on 120 random tiny models, with `max_symbols` 1, 2
and 10 and emissions without advancing.

**Encoder time per bucket and first-call cost**, Apple M4 (10-core GPU), 16 GB:

| Bucket | v2 float32 encoder | v3 q8 encoder | v3 q8 first call |
|---|---|---|---|
| 5 s | 47 ms | 38 ms | 73 ms |
| 10 s | 78 ms | 66 ms | 77 ms |
| 20 s | 151 ms | 126 ms | 139 ms |
| 30 s | 220 ms | 188 ms | 204 ms |
| 60 s | 464 ms | 390 ms | 408 ms |
| 120 s | 1,050 ms | 847 ms | 871 ms |

A decoder call of 8 steps took 3.1–3.3 ms (float32) and 3.2–3.7 ms (q8) at every bucket. On
the 62 s clip (v2 float32, one 120 s chunk, before the 90 s bucket) decoding took 45 calls.

**Chunk merging**, the 62 s clip in 30 s chunks against the whole clip (v2 float32): merging
tokens by their own start time split a word at a cut ("B" + "elly"); merging by words left
these differences only: `Bertie,` → `Bertie`, `any` → `Any`, `nearer` → `nearer,`, `words` →
`words,`, `himself.` → `himself,`.
