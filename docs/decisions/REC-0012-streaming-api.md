---
id: REC-0012
status: proposed
provenance:
  - user decisions, 2026-10-02 (option A; tentative text as segments; end of utterance from the models)
  - branch feat/streaming
  - PLAN-fluid-voice-models.md §2 and §4.3 (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: []
---

# REC-0012: Stream as a pull-based session that commits final segments, natively for streaming models and by re-transcription for offline ones

## Question

How does `transcribe-core` expose streaming transcription? `Transcriber` takes a whole buffer and returns a final transcript. Dictation needs partial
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

**A**, as a pull-based session in `transcribe-core`:

- `StreamingTranscriber::stream(&mut self, &StreamOptions)` returns a stream that borrows the
  model mutably (a model holds device state, so one stream at a time is a real constraint
  and the borrow enforces it).
- `TranscriptionStream::push(audio)` appends audio of any length and returns a
  `StreamUpdate`: segments that became final (`committed`, never repeated or revised), the
  segments after them that may still change (`tentative`, which replace the previous
  update's), `end_of_utterance`, and the language once known. `finish()` decodes the rest
  and returns the whole transcript.
- `StreamOptions` is the usual `TranscribeOptions` plus a `latency` target; each model picks
  the closest it supports.
- Offline models stream through a generic adapter, `Retranscribe`, which re-transcribes the
  audio after the last commit at most once per latency interval and commits the segments
  that two consecutive passes agree on (LocalAgreement-2, as whisper_streaming).
- Streaming models (cache-aware RNN-T: Nemotron 3.5, Parakeet realtime EOU) implement it
  natively: their tokens are never revised, so tentative segments only grow.
- End of utterance comes from models that detect it (Parakeet realtime EOU); there is no
  silence-based endpointing.
- Option C (a fast preview and a best-quality final pass) is app code: a stream for the
  preview, then `Transcriber::transcribe` on the whole recording.

Callbacks (B) were not taken: a pull API keeps `transcribe-core` free of runtime
dependencies, and apps can forward updates to callbacks or channels themselves.

## Consequences

- `transcribe-core` gains the traits and the adapter (no new dependencies); every model of
  `transcribe-model-darwin` streams, natively or through the adapter.
- Apps call `push` from a worker thread fed by the audio callback; `push` runs the model.
- Native streams are checked against the offline transcription of the same model and
  lookahead; the adapter against a scripted model.
- `ModelInfo` doesn't say how a model streams; the latency a stream achieves is the
  model's (documented per model).

## Evidence

No measurements yet. FluidVoice's `TranscriptionProvider` protocol (evidence of
[REC-0010](REC-0010-model-set.md)) has `transcribeStreaming` (fast pass for the live preview)
and `transcribeFinal` (best quality, e.g. vocabulary rescoring when recording stops) on
16 kHz mono samples, plus word timings and whole-file transcription. Its streaming models
take fixed chunks: Parakeet Flash 160 ms (320 ms and 1,280 ms variants exist), Nemotron
streaming 320 ms; FluidVoice picks Nemotron's chunk boundaries itself, searching ±2 s for a
quiet point.
