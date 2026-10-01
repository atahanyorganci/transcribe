---
id: REC-L-0002
status: graduated
graduated-to: packages/model-darwin/tests/whisper.rs (reproduces_reference_transcripts, per-device cases)
provenance:
  - commit 3d789bf (the failing comparison)
  - commit b049b73 (per-device references)
---

# Compiled and uncompiled MLX graphs round differently, and the difference flips greedy near-ties

## What happened

`reference.json` was written by the Python decoder running the exported graphs uncompiled;
Rust ran the same graphs compiled on the GPU. Expected: identical transcripts, since both
run the same graphs on the same MLX build. Actual: `whisper-base-q4` on the GPU omitted one
comma (token 11) in segment 2 of the long clip; every float32, float16 and 8-bit case, and
every CPU case, matched.

## Why

`mx.compile` fuses elementwise operations into one kernel, which changes the order and
precision of intermediate arithmetic. The logits differ in the last bits; where the top two
tokens are nearly tied, greedy decoding picks the other one, and the transcripts diverge
from there. 4-bit weights make near-ties more frequent.

## Rule

Reference transcripts are produced the way the code under test runs the graphs: compiled
on the GPU, uncompiled on the CPU, one set of cases per device.

## Graduated

The exporter writes per-device cases (`transcribe_model_mlx.export.whisper.reference_cases`,
with `load_graphs(compile=…)`), and `reproduces_reference_transcripts` checks each device
against its own cases, token for token, for every tested package. Specified in
[whisper-export.md](../../packages/model-mlx/docs/spec/whisper-export.md#referencejson).
