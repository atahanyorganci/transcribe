---
id: REC-0012
status: open
provenance:
  - PLAN-fluid-voice-models.md §2 and §4.3 (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: []
---

# REC-0012: How does `transcribe-core` expose streaming transcription?

## Question

`Transcriber` takes a whole buffer and returns a final transcript. Dictation needs partial
text while the user speaks, and the streaming models in [REC-0010](REC-0010-model-set.md)
consume audio in small chunks (Parakeet Flash 160 ms, Nemotron 320 ms) and detect the end of
an utterance. What API does `transcribe-core` offer for that, and how do offline models
(Whisper) fit into it?

## Options

- **A. A session object:** `start()` returns a session that accepts audio chunks and yields
  partial and final segments and end-of-utterance events; `finish()` flushes. Streaming
  models implement it natively; offline models implement it by re-transcribing a growing
  buffer.
- **B. Callbacks:** the model calls back with partial results; the caller pushes audio.
- **C. Two passes, as FluidVoice:** keep `Transcriber` offline and add a fast
  `transcribe_streaming` (live preview) and a best-quality `transcribe_final` (with
  vocabulary rescoring) on the full buffer.

## Decision

Open. To decide before Parakeet Flash or Nemotron streaming is implemented
([#5](https://github.com/atahanyorganci/transcribe/issues/5)).

## Consequences

To be written when decided. Whatever the choice, `transcribe-core` stays free of runtime
dependencies, and Whisper keeps its offline path.

## Evidence

No measurements yet. FluidVoice's `TranscriptionProvider` protocol (evidence of
[REC-0010](REC-0010-model-set.md)) has `transcribeStreaming` (fast pass for the live preview)
and `transcribeFinal` (best quality, e.g. vocabulary rescoring when recording stops) on
16 kHz mono samples, plus word timings and whole-file transcription. Its streaming models
take fixed chunks: Parakeet Flash 160 ms (320 ms and 1,280 ms variants exist), Nemotron
streaming 320 ms; FluidVoice picks Nemotron's chunk boundaries itself, searching ±2 s for a
quiet point.
