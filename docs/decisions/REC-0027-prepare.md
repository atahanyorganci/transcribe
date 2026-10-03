---
id: REC-0027
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03
  - lesson REC-L-0005 (idle clocks)
supersedes: []
superseded-by: []
---

# REC-0027: `Transcriber::prepare(duration)` lets an app wake the model's Neural Engine functions while the user speaks

## Question

After the machine idles, the first Neural Engine call of a compiled function takes up to
3.6× as long as back to back: Parakeet TDT v3's 15 s encoder 26 ms back to back, 42 ms
after 1 s, 68 ms after 15 s and 84–93 ms after 30 s or more
([REC-L-0005](../lessons/REC-L-0005-idle-clocks.md)). A dictation app's transcription
almost always follows a long idle: the recording itself, and the pause before it. The
models can't avoid it on their own: by the time `transcribe` is called the audio is there
and the user is waiting. Should the API let an app wake the model earlier?

## Options

- **A. Nothing:** the first transcription after a pause is slow.
- **B. Keep the model warm:** run every function periodically while loaded. Costs energy
  all the time, also when nobody dictates.
- **C. `prepare(duration)` on `Transcriber`:** a hint, which the app calls when recording
  starts and as the recording grows, with the duration recorded so far; the model runs the
  functions a transcription of that length would use on silence. A default
  implementation does nothing, so other implementations aren't affected.
- **D. `prepare()` without a duration:** wake a fixed function (the smallest). Measured:
  functions wake one by one, so waking the 10 s Whisper encoder barely helped a 20 s one.

## Decision

**C.** `Transcriber::prepare(&mut self, duration)` with a no-op default; every
`transcribe-model-darwin` model implements it by running the front end and encoder of the
input length `duration` maps to on silence plus one decoder step (Nemotron: an offline
transcription of silence of that length). `bench --idle S --prepare P` measures it.

## Consequences

- Apps call it at the start of a recording and every few seconds after (the effect fades
  over about 10 s: prepared 2 s before a transcription, Parakeet's encoder took 43 ms; 8 s
  before, 58 ms; 15 s before, as unprepared). Each call costs one encoder call (Parakeet
  ~40–120 ms of Neural Engine time, Whisper large-v3-turbo up to ~0.5 s for 30 s) while
  the user speaks.
- Re-transcription streams (`Retranscribe`) need no calls: their passes run every second
  of new audio on the growing recording.
- A prepare runs the decoder, so it overwrites decoder state (Whisper's and Cohere's
  cross-attention, the first self-attention position); transcriptions start from their
  own encoder output and offset 0, so transcripts don't change (test
  `tests/prepare.rs`, every architecture).

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. JFK (11 s).

Per-function waking (Whisper large-v3-turbo, JFK in the 20 s encoder, 40 s idle, one run,
boost on):

| Before the transcription | Encoder | Total |
|---|---|---|
| nothing | 291 ms | 423 ms |
| 1 s of silence (10 s encoder) 2 s before | 265 ms | 391 ms |
| 11 s of silence (20 s encoder) 2 s before | 233 ms | 361 ms |
| back to back | 227 ms | 347 ms |

How long it lasts (Parakeet TDT v3, 40 s idle, no boost, prepared with 1 s of silence):

| Prepared | Encoder | Total |
|---|---|---|
| never (30–120 s idle) | 92–95 ms | 136–153 ms |
| 2 s before | 43 ms | 105 ms |
| 8 s before | 59 ms | 120 ms |
| 15 s before | 81 ms | 143 ms |

`bench --idle 30 [--prepare 2]`, fastest of 2, boost on:

| Package | Unprepared | Prepared 2 s before |
|---|---|---|
| parakeet-tdt-0.6b-v3 | 90 ms (encoder 63) | 72 ms (encoder 40) |
| whisper-large-v3-turbo | 413 ms (encoder 280) | 371 ms (encoder 242) |
