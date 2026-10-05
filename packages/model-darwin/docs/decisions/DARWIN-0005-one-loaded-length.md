---
id: DARWIN-0005
status: proposed
provenance:
  - branch perf/investigation, 2026-10-05 (examples/bench --cold, --loaded-lengths; footprint of a running large-v3)
  - packages/model-darwin/docs/decisions/DARWIN-0004-lazy-functions.md
supersedes: [DARWIN-0004]
superseded-by: []
---

# DARWIN-0005: A model keeps one input length loaded; a transcription or `prepare` at another length replaces it

## Question

DARWIN-0004 loaded input lengths when needed and kept them: memory after loading fell, but
a burst of clips at different lengths (the dictation set back to back) still loaded every
length, and peaks rose to Parakeet v3 2.0 GB and Whisper large-v3 4.1 GB (process and
Neural Engine memory). Each loaded length holds its own Neural Engine copy of the weights
and its own output buffers. The peak is what an 8 GB Mac pays. How many lengths may a model
keep?

## Metric

**Peak memory** of the process (physical footprint plus Neural Engine memory) over the
dictation set and JFK; with the **time to final text** when clips arrive at changing
lengths, with and without `prepare` (REC-0027), as the constraint.

## Evidence: the bottleneck

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1.

- Neural Engine memory per loaded length: Parakeet v3 426–486 MiB (DARWIN-0004's spike).
- Process memory per loaded length: `footprint` of large-v3 transcribing the dictation set
  in a loop: 980 MB, 906 MB of it IOSurfaces: the 30 s encoder's cross-attention output
  buffers (2 × 117 MiB), the 20 s encoder's (2 × 78), the 10 s encoder's and the prompt
  model's inputs (4 × 39), the decoder's cross-attention state (2 × 117) and caches
  (2 × 20). Core ML keeps a loaded function's output buffers allocated.
- DARWIN-0004 on the dictation set (`examples/bench`, 1 s idle): Neural Engine peak
  Parakeet v3 1,918 MiB, turbo 1,924, large-v3 3,045.

## Options

- **A. DARWIN-0004:** lengths load when needed and stay loaded.
- **B. At most N lengths loaded,** the least recently used dropped first (before the next
  one loads); N = 1 by default (`loaded_lengths`).
- **C. One length per package** (FluidVoice's approach): see REC-0032, which takes it for
  Cohere, Nemotron and Parakeet realtime EOU; for Parakeet and Whisper it gives back their
  short lengths' speed (REC-0028, REC-0016).

## Decision

**B, N = 1, for Parakeet and Whisper** (and any package with several lengths whose Neural
Engine functions fit Core ML's compile cache, `common::lengths_on_demand`; others keep every
length, as before). The warm-up still runs every length once, so that the compile cache
holds them; then only the shortest stays. A switch costs a load from the compile cache
(Parakeet ~170 ms) unless `prepare` loaded the length while the user spoke.

## Consequences

- Apps should call `prepare(duration)` when recording starts and as it grows (REC-0027): it
  now loads the length the recording is heading for. Without it, a clip at another length
  than the last pays the load: Parakeet v3's dictation median 28 → 186–192 ms with clips of
  changing lengths.
- `loaded_lengths` trades memory for switches: 4 keeps all of Parakeet's lengths (A's peak).
- `bench --cold` times each clip's first transcription in order, where switches show;
  `--loaded-lengths N` sets the option.

## Evidence: implementation

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. `examples/bench`, JFK
and the dictation set after 1 s idle, after a warming run:

| Package | Neural Engine peak (A → B) | Process peak (B) | Peak total (A → B) | Dictation median (B, warm) |
|---|---|---|---|---|
| Parakeet TDT v3 | 1,918 → 563 MiB | 101 MiB | 2,019 → 664 MiB | 28 ms |
| Whisper large-v3-turbo | 1,924 → 882 MiB | 158 MiB | 2,084 → 1,040 MiB | 182 ms |
| Whisper large-v3 | 3,045 → 1,870 MiB | 857 MiB | 4,060 → 2,727 MiB | 779 ms |

Clips in order, each one's first transcription (`--cold`, 1 s idle), dictation median (JFK):

| Package | 1 length, no `prepare` | 1 length, `prepare` 0.5 s before | 4 lengths |
|---|---|---|---|
| Parakeet TDT v3 | 186–192 ms (203–221) | 28 ms (39) | 28 ms (43) |
| Whisper large-v3-turbo | 214 ms (428) | 183 ms (345) | 183 ms (336) |

large-v3's remaining 1,870 MiB of Neural Engine memory is the decoder (576 MiB), the
prompt model (575 MiB, REC-0031) and one encoder length.
