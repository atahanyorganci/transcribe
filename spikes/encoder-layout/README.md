# Spike: where a conformer encoder's Neural Engine time goes, and graph rewrites

Evidence for [MODELS-0003](../../packages/models/docs/decisions/MODELS-0003-encoder-attention.md).
The encoder is the largest share of most transcriptions. The spike times Parakeet's
conformer layers (the checkpoint's shapes, random weights) on the Neural Engine in several
forms, to find what bounds them at each encoder length and what rewrites help.

## Files

- `layers.py`: `<out dir> [--layers 4] [--frames 63 126 376] [--compress pal6 pal4 int8]`.
  Per frame count, `current` (the exporter's own `parakeet.Encoder._layer`, `[1, T, C]`),
  `ane` (the same layers in the layout of Apple's "Deploying Transformers on the Apple Neural
  Engine": `[1, C, 1, T]`, 1×1 convolutions, layer norm over channels, attention per head with
  einsum), `linears` (only the layers' matrix products and residual additions: a floor), and
  with `--compress` `current` and `linears` with 6-bit or 4-bit k-means palettes (the
  exporter's `KMeansPalettes`) or int8. Checks `ane` against `current` in PyTorch float32 and
  both on the Neural Engine against PyTorch (each Core ML check in its own process:
  coremltools 9 crashes loading a model in the converting process, on strided inputs, and
  after a few large predictions).
- `ablate.py`: `<out dir> [--frames 126 376]`, 6-bit: `full`; `no-rel-pos` (scores without
  the relative-position term); `no-shift` (the term without NeMo's `rel_shift`); `no-attention`;
  `no-conv`; and exact replacements of `rel_shift`: `shift-slice` (one 1-D slice of the
  flattened scores from T − 1, reshaped to `[T, 2T − 2]`, the first T columns),
  `shift-gather` (a gather with constant indices), `rotation` (no shift: the sinusoidal
  positions split by sin/cos of the sum, so the term is one matrix product with a constant
  `[cos(jω) | sin(jω)]`). Asserts both shifts equal `rel_shift`; prints the rotation's float32
  difference.

```sh
.venv/bin/python spikes/encoder-layout/layers.py /tmp/encoder-layout --compress pal6 pal4 int8
(cd spikes/encoder-layout && ../../.venv/bin/python ablate.py /tmp/encoder-layout --frames 63 126 188 376)
target/release/examples/calls --units ane --calls 60 /tmp/encoder-layout/current-pal6_126.mlmodelc
```

Frame counts are the encoder's for 5, 10, 15 and 30 s (63, 126, 188, 376).

## Results (2026-10-03)

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. Four layers, ms per call
on the Neural Engine (`examples/calls`, median of 60; two runs within 1 %, fastest shown).

Layouts and weights:

| Frames | current, float16 | 6-bit | 4-bit | int8 | `ane` layout, float16 | `linears` float16 | `linears` 6-bit | `linears` 4-bit | `linears` int8 |
|---|---|---|---|---|---|---|---|---|---|
| 63 | 3.30 | 1.54 | 1.34 | 1.92 | 3.80 | 3.04 | 1.26 | 0.91 | 1.62 |
| 126 | 3.73 | 2.57 | 2.57 | 2.57 | 4.65 | 3.04 | 1.51 | 1.52 | 1.63 |
| 376 | 16.6 | 14.3 | 14.3 | 14.9 | 36.9 | 6.91 | 4.57 | 4.46 | 5.08 |

Numerics: `ane` equals `current` within 5.1e-6 in float32; on the Neural Engine both are
within 1.0–1.2e-2 of PyTorch float32 (relative to the largest output).

Ablation, 6-bit:

| Frames | full | no relative-position term | no `rel_shift` | no attention | no convolution module |
|---|---|---|---|---|---|
| 126 | 2.56 | 2.24 | 2.29 | 1.74 | 2.27 |
| 376 | 14.35 | 8.05 | 8.88 | 4.96 | 13.35 |

Replacements of `rel_shift`, 6-bit:

| Frames | `rel_shift` (today) | `shift-slice` | `shift-gather` | `rotation` | no shift (bound) |
|---|---|---|---|---|---|
| 63 | 1.54 | 1.54 | | 1.92 | 1.54 |
| 126 | 2.57 | 2.41 | 2.77 | 3.16 | 2.29 |
| 188 | 4.44 | 8.55 | | 5.30 | 4.08 |
| 376 | 14.31 | 26.18 | 41.7 | 11.74 | 8.88 |

`rotation` differs from `rel_shift` by 8.8e-7 to 1.0e-6 (relative, four layers, PyTorch float32).

The package's encoder (24 layers and subsampling, 6-bit) for comparison: 7.6, 14.3, 25.8 and
86.6 ms at 63, 126, 188 and 376 frames; six times the four-layer `current` 6-bit: 9.2, 15.4,
26.6 and 85.9 ms.
