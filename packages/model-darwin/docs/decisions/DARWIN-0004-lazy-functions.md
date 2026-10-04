---
id: DARWIN-0004
status: open
provenance:
  - branch perf/investigation, 2026-10-03 (spikes/lazy-functions, examples/bench)
  - docs/decisions/REC-0027-prepare.md, docs/decisions/REC-0028-dictation-buckets.md
supersedes: []
superseded-by: []
---

# DARWIN-0004: Models compile every encoder length at load but keep one loaded, and load the others when `prepare` or a transcription needs them

## Question

Parakeet, Whisper and Cohere load and warm every function of their multifunction models
(one per encoder length) when they load. REC-0028 gave Parakeet four lengths for dictation
speed, and its Neural Engine memory at load went from 984 to 1,871 MiB; Cohere's is
4,844 MiB. Core ML unloads idle functions after ~10 s, so the memory is a peak, but a peak
of 2–5 GB pushes other apps out on an 8 GB Mac. Can models load lengths when they need them,
without making dictation slower?

## Metric

**Peak Neural Engine memory** of the process (`ri_lifetime_max_neural_footprint`), from
load through the first transcriptions; with **load time** and **time to final text** of a
transcription at a length not used yet, with and without `prepare` (REC-0027), as
constraints.

## Evidence: the bottleneck

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1.

- **Eager loading.** [parakeet/model.rs](../../src/parakeet/model.rs) (`Model::load`)
  loads the front end and encoder of every `audio_buckets` length and, with `warmup` (the
  default), transcribes silence at each; [whisper/model.rs](../../src/whisper/model.rs) and
  [cohere/model.rs](../../src/cohere/model.rs) do the same (Cohere: four encoder segments
  and a prompt function per length). Nemotron already loads streaming functions on first
  use ([nemotron/model.rs](../../src/nemotron/model.rs), `Model::function`).
- **Peaks** (`examples/bench`, Neural Engine memory after load): Parakeet TDT v3 and v2
  1,871 MiB (984 with two lengths before REC-0028); Cohere 4,844 MiB; Whisper large-v3
  2,470 MiB. Parakeet falls to 468 MiB after ~10 s of one length.
- **One copy per function.** Loading Parakeet v3's encoder functions one by one
  (`spikes/lazy-functions`): 426, 868, 1,326, 1,812 MiB after the loads (1,871 after a
  prediction each), though the package stores the 466 MB of weights once. Cohere's
  `encoder_0`: 337, 701, 1,097 MiB for its three lengths; dictation clips use one length,
  so 6 of Cohere's 16 Neural Engine programs (4 segments, the prompt and the decoder, ~1.6 GB).
- **Core ML unloads, and reloading is cheap.** After 15 s calling only the 5 s function,
  memory was back to 436 MiB; the other functions' next calls cost 28–48 ms more than warm
  ones. Dropping a model frees its memory within 0.5 s.

## Evidence: proof of concept

`spikes/lazy-functions --prime` on Parakeet v3's encoder, warm compile cache: each length
loaded, predicted once and dropped (so Core ML has compiled it); the 5 s length loaded and
kept; then each other length loaded when requested:

| | Eager (today) | Prime, keep one, load on request |
|---|---|---|
| load (all lengths compiled and warmed) | ~0.9 s (bench) | 1.01 s |
| peak Neural Engine memory during load | 1,871 MiB | 516 MiB |
| resident after load | 1,871 MiB, falling to ~440 after ~15 s | 436 MiB |
| first transcription at a new length: load and first prediction | — | 10 s: 169 ms, 15 s: 235 ms, 30 s: 303 ms (warm: 14, 26, 87 ms) |
| peak with one more length loaded | — | 887–951 MiB |

Loading a function costs 70–200 ms with the compile cache warm, and 7.5–15 s when Core ML
must compile it: in a new executable (an app update) or after the cache evicted it. The
spike saw the eviction: compiling Cohere's `encoder_0` from the same executable evicted
Parakeet's 30 s function, whose next load took 15.5 s (lesson REC-L-0004).

## Options

- **A. Eager (today):** every length loaded and warmed; peak = all lengths.
- **B. Load on first use:** peak = lengths used; a new length's first transcription pays
  the load (70–300 ms), or a compile (seconds) if the cache lost it.
- **C. Prime, keep one, load on `prepare` or first use:** at load, each length is loaded,
  warmed and dropped in turn (the compile happens at load time, as today), and one is kept;
  `prepare(duration)` loads the length a recording is heading for while the user speaks; a
  transcription loads it if `prepare` didn't. Peak: two lengths.
- **D. Drop idle lengths host-side:** Core ML already unloads idle functions' Neural Engine
  memory; only the peak needs fixing.
- **E. Fewer lengths:** gives back REC-0028's speed.

## Decision

Open. The spike points at **C**: the load-time peak falls 3.6× for Parakeet (1,871 →
516 MiB) at the same load time and steady state, and apps that call `prepare` when recording
starts, as REC-0027 asks, hide the 170–300 ms. Which length to keep (the shortest, or the
last used) and whether to drop a requested length after use are open; so is a transcription
without `prepare` at a length whose compile was evicted (C pays seconds there, as A pays them
at load). Measure before accepting: `bench` peak memory and dictation latency with and
without `prepare`, on Parakeet, Whisper and Cohere.

## Consequences

- `prepare` changes from waking a loaded function to loading it; its spec and REC-0027's
  "a hint" stay true, but the hint matters more.
- A model's functions become optional state behind its lock (Nemotron's `functions` map is
  the pattern).
- `bench` reports the Neural Engine memory at load and the process peak separately already;
  the first-use latency at each length needs a mode.
