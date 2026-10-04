---
id: MODELS-0003
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03 (spikes/encoder-layout, examples/plan --operators, examples/calls, examples/profile)
supersedes: []
superseded-by: []
---

# MODELS-0003: Conformer encoders keep the exporter's layout, and pick the form of their relative-position scores per encoder length

## Question

The encoder is the largest share of most transcriptions and runs entirely on the Neural
Engine. Apple's guidance for transformers on the Neural Engine is a channels-first layout
(`[B, C, 1, S]`, 1×1 convolutions, attention split per head); our exporters write the
PyTorch layout. Is the encoder bound by its layout, its weights or its arithmetic, and which
graph rewrite helps at the lengths dictation uses?

## Metric

**Encoder ms per window at each encoder length** on the Neural Engine (5, 10, 15 and 30 s),
toward the time to final text of a dictation clip. Constraint: the exporter's verification
against PyTorch float32 passes and transcripts don't change.

## Evidence: the bottleneck

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1.

- **Share.** Profiles of a dictation clip, back to back (`examples/profile`): the encoder is
  58 % of Parakeet TDT v3, 47 % of Nemotron, 76 % of the realtime EOU model, 54 % of Whisper
  large-v3-turbo.
- **Placement.** `examples/plan`: all of Parakeet's encoder on the Neural Engine but 3–6
  casts; among the operations Core ML estimates (55 % of the cost at 5 s), `linear` is 82 %,
  transposes and reshapes 4 %; turbo's encoder: `linear` 77 %, transposes and reshapes 11 %
  (`--operators`, added for this record).
- **Scaling** (`examples/calls`, the package encoders): Parakeet v3 7.6, 14.3, 25.8 and
  86.6 ms at 63, 126, 188 and 376 frames (5, 10, 15, 30 s), so 3.4× for 2× from 15 to 30 s;
  turbo 83, 226, 466 ms at 10, 20, 30 s. The exporter's comment
  ([parakeet.py](../../src/transcribe_models/parakeet.py)) already caps chunks at 30 s for
  this.
- **Attention's shift.** The relative-position scores are aligned by NeMo's `rel_shift`, a
  pad, reshape, slice, reshape and slice of `[heads, T, 2T − 1]` scores in every layer
  (`parakeet.Encoder._attention`; the same in
  [nemotron.py](../../src/transcribe_models/nemotron.py) for Nemotron and EOU and in
  [cohere.py](../../src/transcribe_models/cohere.py)).

## Evidence: proof of concept

[spikes/encoder-layout](../../../../spikes/encoder-layout/README.md): four of Parakeet's
conformer layers (the checkpoint's shapes, random weights) as Core ML models on the Neural
Engine, ms per call (median of 60, two runs within 1 %).

What bounds the layers (`current` is the exporter's own `_layer` code; `linears` only the
matrix products and residual additions):

| Frames | current, float16 | current, 6-bit | current, 4-bit | current, int8 | Apple's layout, float16 | linears, float16 | linears, 6-bit | linears, 4-bit |
|---|---|---|---|---|---|---|---|---|
| 63 (5 s) | 3.30 | 1.54 | 1.34 | 1.92 | 3.80 | 3.04 | 1.26 | 0.91 |
| 126 (10 s) | 3.73 | 2.57 | 2.57 | 2.57 | 4.65 | 3.04 | 1.51 | 1.52 |
| 376 (30 s) | 16.6 | 14.3 | 14.3 | 14.9 | 36.9 | 6.91 | 4.57 | 4.46 |

- **5 s: weight streaming.** The matrix products take the same time at 63 and 126 frames in
  float16 (3.04 ms, 200 MB of weights at ~66 GB/s); 6-bit palettes make the layers 2.1×
  faster, 4-bit 13 % more.
- **10 s: the rest of the layer.** All compressions tie at 2.57 ms; the products need 1.51.
- **30 s: attention.** 14.3 ms against 4.6 for the products.
- **Apple's layout is slower,** by 15 %, 25 % and 122 %, at equal results (5e-6 in float32;
  on the Neural Engine both 1.0–1.2e-2 from float32).

Where the rest goes (6-bit, one part removed):

| Frames | full | no relative-position term | no `rel_shift` | no attention | no convolution module |
|---|---|---|---|---|---|
| 126 | 2.56 | 2.24 | 2.29 | 1.74 | 2.27 |
| 376 | 14.35 | 8.05 | 8.88 | 4.96 | 13.35 |

`rel_shift` alone is 38 % of the layers at 30 s and 11 % at 10 s. Exact replacements (6-bit):

| Frames | `rel_shift` | one 1-D slice | gather | rotation | no shift (bound) |
|---|---|---|---|---|---|
| 63 | 1.54 | 1.54 | | 1.92 | 1.54 |
| 126 | 2.57 | **2.41** | 2.77 | 3.16 | 2.29 |
| 188 | **4.44** | 8.55 | | 5.30 | 4.08 |
| 376 | 14.31 | 26.18 | 41.7 | **11.74** | 8.88 |

The **slice** takes element (i, j) at flat index T − 1 + i (2T − 2) + j of the row-major
`[T, 2T − 1]` scores: one slice and one reshape instead of a pad, two reshapes and two
slices; equal to `rel_shift` bit for bit. The **rotation** removes the shift: the positions
are sinusoidal, so with `u = (q + pos_bias_v) W_pos` per head (columns even, then odd), the
term is `a cos(jω)ᵀ + b sin(jω)ᵀ` with `a = u_even sin(iω) + u_odd cos(iω)` and `b = u_odd
sin(iω) − u_even cos(iω)`, one matrix product with a constant; it differs from `rel_shift`
by 8.8e-7 to 1.0e-6 in float32 (four layers) and costs 16 % more arithmetic, which shows at
short lengths. Six times the four layers is the package's encoder within 21 % (9.2, 15.4,
26.6, 85.9 ms against 7.6, 14.3, 25.8, 86.6).

## Options

- **A. Keep the graphs (today).**
- **B. Apple's channels-first layout:** 15–122 % slower; rejected.
- **C. The relative-position scores' form per encoder length:** the slice at 10 s (−6 % of
  the layers), `rel_shift` at 15 s, the rotation at 30 s (−18 %); each function is exported
  for one length, so the exporter can choose.
- **D. 4-bit palettes for the shortest length's encoder:** −13 % at 5 s, nothing at 10 s
  and longer; the 5 s function would need its own weights (the functions now share theirs);
  accuracy unmeasured (6-bit palettes already erase EOU's end-of-utterance token,
  MODELS-L-0008; per-channel palette scales run 14× slower, MODELS-L-0004).
- **E. Different attention** (windowed, linear): changes the model's output; out of scope.

## Decision

**A's layout with C, in Parakeet TDT's exporter** (`parakeet.rel_position_form`): one 1-D
slice up to 160 frames (the 5 and 10 s lengths), NeMo's `rel_shift` below 300 (15 s), the
rotation from 300 (30 s). The forms are equal in real arithmetic; the exporter now checks
the float32 port against NeMo at every encoder length, so each form is checked. Not B
(slower), not D (4-bit palettes change the weights for 13 % at 5 s only; an accuracy
question of its own), not E.

Not yet in the other conformer exporters: Nemotron's and EOU's cache-aware windows attend
t queries to L cached positions (`nemotron.Encoder._attention`), whose forms need their own
timing per window; Cohere's encoder needs the gated checkpoint re-exported, and its
positional encoding checked for the rotation. Both stay open.

## Consequences

- Parakeet's 30 s encoder (long audio, chunked in 30 s) is 18 % faster and the 10 s one 8 %;
  dictation's 5 s length is unchanged (bound by the weights' bytes).
- A form is picked by the encoder length at export; a new length needs its timing.
- Dictation lengths (5–10 s) are near what the graph allows. Whisper's encoder (absolute
  positions, `scaled_dot_product_attention`, superlinear from 20 to 30 s) isn't covered.
- `examples/plan --operators` gives Core ML's per-operator estimate; at 5 s it agrees with
  the spike (matrix products 82 % of the layers), but it can't attribute time to
  `rel_shift`'s reshapes at longer lengths: the ablation measures that.

## Evidence: implementation

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. Parakeet TDT v3's
encoder per call (`examples/calls`, median of 40, two runs within 0.5 %; the previous forms
from `main`'s package and, for 5 and 10 s, the version 2 package the same day):

| Length (frames) | Form | Before | After |
|---|---|---|---|
| 5 s (63) | slice | 7.61 ms | 7.62 ms |
| 10 s (126) | slice | 14.33 ms | 13.15 ms |
| 15 s (188) | `rel_shift` | 25.84 ms | 25.84 ms |
| 30 s (376) | rotation | 86.57 ms | 70.66 ms |

The export's checks (v3 / v2): the float32 port against NeMo at 5, 10, 15 and 30 s within
2.4e-6 / 1.2e-6, 2.1e-6 / 1.5e-5, 6.2e-6 / 5.9e-6, 1.0e-5 / 3.8e-6 of the largest value; the
Core ML encoder's largest difference from NeMo as `main`'s package's (6-bit palettes in
float16: 0.65 at 4.5 s of JFK for both, 0.41 at 11 s), its mean lower at 4.5 and 9.5 s
(0.16 against 0.20). Transcripts: JFK 0.0 %, the 62 s clip 0.7 % / 0.0 % from NeMo's; WER
in REC-0030's evidence (the same packages).
