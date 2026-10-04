---
id: DARWIN-0003
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03
  - lesson REC-L-0005 (idle clocks)
supersedes: []
superseded-by: []
---

# DARWIN-0003: Keep one CPU core busy while transcribing, from shortly before the encoder ends, by default

## Question

A dictation app transcribes after the model sat idle while the user spoke. By then the CPU
has clocked down ([REC-L-0005](../../../../docs/lessons/REC-L-0005-idle-clocks.md)), and
every model has CPU work between Neural Engine calls: the transducers' decoders run on the
CPU (Core ML plans them there), the front ends are float32 CPU models, and Whisper and
Cohere sample on the host and run their decoders' embedding gathers on the CPU. After 1 s of
idle that work ran 2–5× slower than back to back, and transcriptions took twice as long.
Thread QoS (user-interactive) didn't change it. The user's priority is speed over energy.
How should the models get the CPU's speed back?

## Options

- **A. Nothing:** accept 2× slower transcriptions after idle.
- **B. Busy core for the whole transcription:** a helper thread spins from the start of
  `transcribe` until it returns.
- **C. Busy core from shortly before the encoder ends:** as B, but the helper waits until
  80 ms before the encoder call is expected to end (its fastest time so far for that
  input length), since the CPU has nothing to do while the Neural Engine encodes and
  20 ms of load don't raise the clocks while 100 ms do.
- **D. Make the CPU work small:** native kernels for the front end and decoder steps
  (open; the last resort), or moving them to the Neural Engine (Core ML keeps small
  graphs on the CPU, measured below).

## Decision

**C, on by default** (`boost` in `ParakeetOptions`, `WhisperOptions`, `NemotronOptions`,
`CohereOptions` and `LoadOptions`, `true` by default; `bench --no-boost` turns it off).
It gives B's speed at less energy where encoders are long (Whisper), and costs nothing to
apps that turn it off. Models whose decoder runs on the Neural Engine (Whisper, Cohere)
skip the boost once their fastest decoder step is known to take more than 8 ms (Whisper
large-v3, ~15.7 ms): with so little CPU work between long calls it bought 0.4 % for 46 %
more energy (added 2026-10-03). A native front end or decoder (D) would shrink the CPU work further
and remains open.

## Consequences

- A transcription spawns one thread; Nemotron streams spawn one per push that encodes a
  window. A busy core draws about 2 W, so a dictation clip costs 0.1–0.4 J more (back to
  back, where the core is busy throughout: Parakeet v3 +30 %, Whisper tiny.en +46 %,
  large-v3-turbo +38 %).
- Encoder times are tracked per input length; the first transcription after loading spins
  from the start (warm-up calls are slow and aren't counted).
- Back-to-back benchmarks don't change: the clocks are already up there.

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, AC power. Dictation
clips (LibriSpeech-20, 2–29 s, median 8.7 s), `bench --idle 1` (1 s idle before every
run, fastest of 2); energy from `transcribe-power` on the same clips back to back.

| Package | Median (p90) without | B: whole transcription | C: from 80 ms before the encoder ends | J per clip without / C |
|---|---|---|---|---|
| parakeet-tdt-0.6b-v3 | 97 (120) ms | 72 (82) ms | 71 (95) ms | 0.358 / 0.466 |
| nemotron-3.5-asr-0.6b | 110 (170) ms | 87 (130) ms | — | — |
| whisper-tiny.en | 149 (221) ms | 83 (107) ms | 82 (106) ms | 0.234 / 0.341 |
| whisper-large-v3-turbo | 284 (452) ms | 217 (428) ms | 217 (431) ms | 1.125 / 1.548 (B: 1.701) |
| cohere-transcribe-03-2026 | 285 (451) ms (baseline run) | — | 249 (425) ms | — |

Per stage, Parakeet v3 on the dictation clips after 1 s idle: decoder 0.87 ms per call
without, 0.45–0.47 ms with (0.41 back to back); front end and encoder unchanged (the front
end runs before the clocks rise). JFK (11 s) after 30 s of idle: 147 ms without, 100 ms with
B (encoder 93 → 68 ms: Core ML's CPU side of the call speeds up too).

Option D, Neural Engine placement of Parakeet v3's decoder step (`examples/calls`, per call,
back to back): the package's step 0.41 ms on CPU-and-Neural-Engine units and 0.40 ms on the
CPU, and every variant ran on the CPU on both (Core ML's plan puts it there): without the
embedding gather 0.41 ms, logits out instead of argmax 0.35 ms, int8 or 6-bit weights no
faster.

Long decoder steps (added 2026-10-03; Whisper with in-place caches, REC-0029; dictation
clips after 1 s idle, median; energy per clip back to back):

| Package | Boost | No boost | Boost skipped above 8 ms steps |
|---|---|---|---|
| whisper-large-v3 (15.7 ms steps) | 770 ms, 4.63 J | 773 ms | 782 ms, 2.68 J |
| whisper-large-v3-turbo (2.8 ms steps) | 186 ms, 1.57 J | 195 ms | 183 ms, 1.56 J (boosted) |
