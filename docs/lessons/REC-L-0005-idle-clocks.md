---
id: REC-L-0005
status: active
graduated-to: ""
provenance:
  - branch perf/investigation, 2026-10-03 (examples/bench --idle; the idle experiment)
---

# A transcription after the machine idled runs 2–3× slower than back to back: the CPU clocks down within 0.1 s and the Neural Engine within 1–30 s

## What happened

`examples/bench` times the fastest of several transcriptions run back to back. On an
Apple M4 it put Parakeet TDT v3 at 47 ms for JFK (11 s). A dictation app transcribes after
the model sat idle while the user spoke; the same package, transcribing JFK after a pause,
took twice to three times as long, and every stage slowed:

| Idle before | Total | Front end (CPU) | Encoder (Neural Engine) | Decoder, 47 calls (CPU) |
|---|---|---|---|---|
| none | 47 ms | 1.2 | 26 | 19 |
| 0.1 s | 65 ms | 1.9 | 36 | 27 |
| 0.3 s | 100 ms | 8.6 | 40 | 50 |
| 1 s | 100–102 ms | 10–11 | 41–42 | 45–51 |
| 10 s | 100 ms | 12 | 45 | 43 |
| 30 s | 147 ms | 11 | 93 | 43 |
| 60–120 s | 136–153 ms | 10–11 | 93–95 | 32–49 |

The transcription right after the slow one is still slower than back to back (60–62 ms):
the clocks take several transcriptions to rise. The Neural Engine alone (the 15 s encoder
function on zeros, `transcribe-coreml`'s `calls` example) takes 26 ms back to back, 42 ms
after 1 s, 68 ms after 15 s and 84 ms after 40 s. On the dictation clips (LibriSpeech-20,
2–29 s) with 1 s of idle before each, the median clip took 94 ms instead of 46 (Parakeet
v3), 119 instead of 64 (Nemotron), 164 instead of 56 (Whisper tiny.en) and 280 instead of
202 (Whisper large-v3-turbo).

## Why

Dynamic voltage and frequency scaling. The CPU's clocks fall within a tenth of a second of
idling and take tens of milliseconds of load to rise: busy-spinning the CPU for 100 ms
before the transcription brought the front end and decoder back to 1.5 and 20 ms (20 ms
of spinning didn't), and thread QoS (user-interactive or utility) changed nothing. The
Neural Engine has its own, slower states: a dummy prediction 2 s before the transcription
brought the encoder from 93 to 43 ms after 40 s of idle, 8 s before to 58 ms, and 15 s
before not at all. Neural Engine memory is not released while idle (the used function's
468 MiB stayed), so it isn't a reload.

## Rule

Dictation latency is measured after an idle pause (`bench --idle 1`, and JFK after 30 s for
the cold case), not back to back; back-to-back numbers are the floor, not what a user
sees. Work on the CPU between Neural Engine calls costs 2–5× its back-to-back time.

## Why it is not a test yet

Clock states are system behavior a test can't control. `bench --idle` measures it.
