---
id: MODELS-L-0008
status: graduated
graduated-to: "packages/models/src/transcribe_models/reference/nemotron.py (Checkpoint.compression: int8 for realtime-eou-120m); packages/models/src/transcribe_models/nemotron.py (verify: the long-form clip's first utterance against NeMo's)"
provenance:
  - branch feat/streaming (issue #5), 2026-10-02
  - REC-0021 (cache-aware streams)
---

# 6-bit palettes keep Parakeet realtime EOU's words but erase its end-of-utterance token; int8 keeps both

## What happened

Parakeet realtime EOU (`nvidia/parakeet_realtime_eou_120m-v1`) was exported with the
default 6-bit palettes, like every other encoder. Its words were right (0.7 % WER on the
62 s clip), but it emitted no `<EOU>` on the clip, where the float32 port emits five, and
the exporter's check of the first utterance against NeMo failed (294 % WER: the
"utterance" ran to the end of the clip).

`<EOU>` frames on the 62 s clip (offline windows, Apple M4):

| Encoder | Compute units | `<EOU>` at encoder frames |
|---|---|---|
| float32 PyTorch port | CPU | 176, 300, 370, 630, 773 |
| float16 (`fp16`) | Neural Engine | 176, 300, 370, 630, 773 |
| int8 per channel (`int8`) | Neural Engine | 176, 300, 370, 630, 773 |
| 6-bit palettes (`pal6`) | Neural Engine | none |
| 6-bit palettes (`pal6`) | CPU | 300 |

JFK's single `<EOU>` (frame 138, the end of the clip) survived every compression.

## Why

`<EOU>` competes with blank at the frames after an utterance, where silence makes both
likely; the margin is small, and the palettes' error (64 values per tensor) is enough to
tip it to blank. Words are decided by large margins and survive. The float16 Neural Engine
and the CPU disagree on the palettized model too, which says the decision sits at the
edge.

## Rule

A model's special decisions (end of utterance, language tags, timestamps) are checked
against the float32 reference with the package's compression, not only its WER. Parakeet
realtime EOU defaults to int8 (132 MiB; float16 is 248 MiB).

## Graduated

`reference.nemotron.CHECKPOINTS["realtime-eou-120m"].compression` is `int8`, so the package
without a suffix is int8. The exporter's `verify` compares the package's first segment of
the 62 s clip with NeMo's text up to its first `<EOU>`, which fails when the package misses
that `<EOU>`.
