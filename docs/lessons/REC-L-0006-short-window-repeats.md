---
id: REC-L-0006
status: active
graduated-to: ""
provenance:
  - branch perf/investigation, 2026-10-03 (5 and 15 s Whisper windows, REC-0028)
  - REC-0016, REC-0017 (the coverage gate's short-window numbers)
---

# Whisper large-v3 and large-v3-turbo repeat text past the end of short windows: the coverage gate's LibriSpeech-20 number no longer holds, and FLEURS was never gated in short windows

## What happened

Adding 5 and 15 s encoder lengths to Whisper large-v3-turbo (REC-0028) raised its word
error rate in short windows to 7.40 % on LibriSpeech-20 (with timestamps) and 196 % on
FLEURS de, all insertions. Checking the packages on `main` (10, 20 and 30 s), measured the
same day with `transcribe-eval --short-windows`:

| Package, short windows | LibriSpeech-20 (timestamps) | FLEURS de | fr | es |
|---|---|---|---|---|
| large-v3-turbo, `main` (REC-0017: 0.60 % on LibriSpeech-20) | 3.60 % (14 ins.) | 120.85 % (250 ins.) | 38.49 % | 57.81 % |
| large-v3-turbo, + 5 and 15 s | 7.40 % (33 ins.) | 195.73 % | 38.09 % | 56.25 % |
| large-v3, `main` (REC-0017: 0.80 %) | 25.40 % (124 ins.) | 4.74 % | — | — |
| both, 30 s windows | 1.20 % / 1.40 % | 3.79 % / 3.79 % | 10.32 % | 5.08 % |

The Rust decoder does the same with default options (short windows on, timestamps on):
on the dictation clips large-v3 repeated text on 4 of 20 clips and turbo on 1, e.g. a
4.62 s clip transcribed as its sentence twice, the second time as a segment from 4.62 to
26.68 s.

## Why

Partly known: in a window shorter than 30 s the model still predicts timestamps up to 30 s,
so it times text in the window's padding, past the audio; offline decoding keeps those
segments (re-transcription streams clip passes to their audio, `transcribe-core`). Why
LibriSpeech-20 passed at 0.60 % and 0.80 % in REC-0017 and doesn't now is not
established.

## Rule

New encoder lengths, and any change to short-window decoding, are gated on FLEURS de / fr /
es in short windows as well as LibriSpeech-20, and segments starting at or after the end of
the audio are suspect.

## Why it is not a test yet

The fix (clip segments to the audio, or suppress timestamps past the window, or a
temperature fallback, issue #9) changes decoding in both decoders and their references;
it's a decision for its own branch. Until then short windows trade accuracy for speed on
large-v3 and large-v3-turbo.
