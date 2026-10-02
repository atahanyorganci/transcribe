---
id: REC-L-0002
status: archived
graduated-to: ""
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

## Archived

MLX graphs are no longer used (branch `refactor/coreml-only`,
[REC-0017](../decisions/REC-0017-coreml-only.md)). The rule's general form still holds and
is how Core ML references are made: the Python twin runs the package's models on the
compute units the package records, as the Rust tests do
([export.md](../../packages/models/docs/spec/export.md#verification)).

## Graduated (until archived)

The exporter wrote per-device cases (`transcribe_models.export.whisper.reference_cases`,
with `load_graphs(compile=…)`), and `reproduces_reference_transcripts` checked each device
against its own cases, token for token, for every tested package.
