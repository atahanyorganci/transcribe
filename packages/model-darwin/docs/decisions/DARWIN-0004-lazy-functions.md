---
id: DARWIN-0004
status: superseded
provenance:
  - branch perf/investigation, 2026-10-03 (spikes/lazy-functions, examples/bench)
  - docs/decisions/REC-0027-prepare.md, docs/decisions/REC-0028-dictation-buckets.md
supersedes: []
superseded-by: [DARWIN-0005]
---

# DARWIN-0004: Models compile every input length at load but keep one loaded, and load the others when `prepare` or a transcription needs them, if their functions fit Core ML's compile cache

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

**C, where the package's Neural Engine functions fit Core ML's compile cache.** With
`warmup`, Parakeet, Whisper and Cohere run every length once, longest first, and drop all
but the shortest; a transcription or `prepare` loads a dropped length again and keeps it.
The condition: the compile cache holds ~3 GB of programs per executable (REC-L-0004), and a
dropped length that has left it compiles again when needed. Cohere Transcribe (16 Neural
Engine programs, 4.5 GiB) did: its first transcription at a dropped length took 46 s. So a
model drops lengths only if its Neural Engine models' files times their functions come to
at most 3 GiB (`common::lengths_on_demand`): Parakeet v3 1.8 GiB, Whisper large-v3 2.1 GiB
(2.7 GiB with REC-0031's prompt model), turbo 1.5 GiB (1.6); Cohere keeps every length (A). Lengths a transcription loaded stay loaded
(D isn't needed: Core ML frees idle functions' Neural Engine memory, and reloading a dropped
function costs 0.2–0.9 s against 28–48 ms for Core ML's own reload).

## Consequences

- `prepare` loads the length a recording is heading for; apps that call it when recording
  starts, as REC-0027 asks, hide the load. Without it, the first transcription at a new
  length pays it (Parakeet 0.2–0.3 s, Whisper large-v3 up to 0.9 s).
- The memory falls at load and while one length is in use; a workload that uses every
  length within seconds (the dictation set back to back) still reaches the eager peak.
- An app that loads several large packages in one session can evict a model's compiled
  lengths; their next load compiles (seconds), now during a transcription instead of during
  the load.
- `bench` reports the slowest warm-up transcription ("first run ms"), where a load shows.

## Evidence: implementation

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. `examples/bench`,
JFK and the dictation set after 1 s idle, the eager binary (before this decision) against
this one, each after a warming run of its own:

| Package | Neural Engine MiB after load | Peak (whole run) | Load | Slowest first run | Dictation median |
|---|---|---|---|---|---|
| Parakeet TDT v3 | 1,871 → 436 | 1,871 / 1,871 | 0.89 s | 297 ms | 51 → 55 ms |
| Whisper large-v3-turbo | 1,810 → 608 | 1,810 / 1,810 | 1.07 → 1.08 s | 810 ms | 193 → 192 ms |
| Whisper large-v3 | 2,470 → 1,135 | 2,470 / 2,470 | 1.28 → 1.29 s | 2,095 ms | 801 → 800 ms |
| Cohere Transcribe (keeps every length) | 4,844 | 4,844 / 4,844 | | 583 ms | 148 → 151 ms |

The peaks are the same because the dictation set uses every length within seconds. The
first runs are the warm-up transcriptions (the eager binary doesn't report them; its
loads don't happen during transcriptions); large-v3's 2,095 ms is the 29 s clip's first
transcription with the 30 s encoder's load. Cohere's 46 s first run came from the first
version of this change, which dropped Cohere's lengths too. Loads that compiled (the
eager Parakeet run's 23.7 s, Cohere's 100–166 s) came from running several large packages
through one executable, which evicts its compile cache (REC-L-0004).
