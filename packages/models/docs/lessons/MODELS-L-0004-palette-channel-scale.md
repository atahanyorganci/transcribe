---
id: MODELS-L-0004
status: active
graduated-to: "packages/models/docs/spec/export.md (Conversion: compression)"
provenance:
  - branch feat/coreml, weight compression of the Core ML exports (2026-10-01)
---

# Palettized weights with per-channel scales run 14× slower on the Neural Engine

## What happened

The Parakeet TDT v3 encoder (15 s, float16, Apple M4) was palettized to 6 bits per tensor
with coremltools 9.0, with and without `enable_per_channel_scale=True`. The scales divide
each output channel by its largest magnitude before clustering, which should only make the
palettes more accurate, at a small cost in size. It did halve the error (mean relative
error against float32 PyTorch 0.161 → 0.092, 426 → 478 MiB), but the encoder took 382 ms
on the Neural Engine instead of 25.9 ms (float16: 27.0 ms; int8 per channel: 26.9 ms).

## Why

Not documented, and not investigated further (the compute plan wasn't inspected). The
scales add a second decompression step on top of each lookup table, which the Neural Engine
evidently doesn't handle the way it handles plain palettes.

## Rule

Core ML exports use palettes without per-channel scales; for more accuracy at 6–8 bits use
int8 per channel instead (`--compression int8`).

## Why it is not a test yet

Measuring it needs a conversion and the Neural Engine; the rule is a line of the export
spec, and the exporter has no option to enable the scales.

---

_Renumbered from `MODEL-MLX-L-0004` when `transcribe-model-mlx` (`packages/model-mlx`) was renamed
`transcribe-models` (`packages/models`), 2026-10-01._
