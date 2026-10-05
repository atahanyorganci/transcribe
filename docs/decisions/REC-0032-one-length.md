---
id: REC-0032
status: proposed
provenance:
  - branch perf/investigation, 2026-10-05 (examples/bench, transcribe-eval)
  - FluidAudio (Apache-2.0) at main, 2026-10-05: ASRConstants.maxModelSamples (Parakeet 15 s), CohereAsrConfig (35 s), ParakeetModelVariant (one chunk size per model); FluidVoice (GPL-3.0, read only) uses one model of each
supersedes: []
superseded-by: []
---

# REC-0032: Cohere Transcribe, Nemotron and Parakeet realtime EOU packages have one input length

## Question

Every input length of a package is a function with its own Neural Engine copy of the
weights. Cohere Transcribe had 16 Neural Engine programs (four encoder segments and a prompt
function for each of 10, 20 and 35 s, and the decoder): 4.8 GB of Neural Engine memory, and
4.45 GiB of programs, more than Core ML's compile cache keeps (REC-L-0004), so it couldn't
drop lengths (DARWIN-0005) and its loads recompiled. Nemotron had seven (offline windows of
98, 196 and 392 frames, and a window per stream context of 80, 320, 560 ms and 1.12 s),
Parakeet realtime EOU four. FluidVoice runs every speech model with one input shape
(FluidAudio: Parakeet 15 s, Cohere 35 s; Nemotron and EOU one chunk size per downloadable
model, e.g. Nemotron 560, 1,120 or 2,240 ms). Should these packages have one length?

## Metric

**Peak memory** (process and Neural Engine) of a transcription session, with dictation
latency and word error rate as constraints.

## Options

- **A. Several lengths** (REC-0019's offline windows and REC-0021's stream contexts,
  REC-0020's 10, 20 and 35 s).
- **B. One length per package, as FluidVoice:** Cohere 35 s (shorter clips padded, the
  reference's 35 s chunking for longer audio); Nemotron and EOU one window of one chunk of
  the offline attention context (Nemotron 1.12 s, EOU 160 ms), which encodes files window
  after window (the caches carried: NeMo's offline encoding with that context) and streams.
- **C. Several lengths, one loaded at a time** (DARWIN-0005): not for Cohere, whose
  programs don't fit the compile cache.
- **D. One file window and one stream window** for Nemotron and EOU: two copies, file speed
  kept (not taken; see Consequences).

## Decision

**B for Cohere Transcribe, Nemotron and Parakeet realtime EOU** (the owner's choice:
FluidVoice's approach for these models). It supersedes the length choices of REC-0019 (offline
windows), REC-0020 (10 and 20 s) and REC-0021 (one stream function per context); the rest of
those decisions stands. Parakeet and Whisper keep their lengths, one loaded at a time
(DARWIN-0005). Readers still run packages with several lengths.

## Consequences

- Memory falls by 60–77 % (evidence). Nemotron streams have one latency, 1.12 s (lower
  latencies would be separate packages, as FluidVoice's variants).
- File transcription is slower: Cohere encodes every clip at 35 s; Nemotron and EOU encode
  files in many small windows (EOU's 160 ms windows: 63 encoder calls for 10 s of audio).
  EOU's and Nemotron's live streams are unchanged (one window per push).
- Accuracy moves within a few points: Nemotron's float16 encoder drifts through many more
  windows (the float32 port still equals NeMo token for token); Cohere's padding to 35 s
  changes some French clips.
- D would restore file speed at about twice B's memory (still under half of A's) if file
  transcription with these models matters.

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. `examples/bench`, JFK
and the dictation set after 1 s idle, `main`'s package (A) against B, the same binary,
after a warming run each:

| Package | Neural Engine MiB | Process peak MiB | Dictation median (p90) | JFK |
|---|---|---|---|---|
| Nemotron 3.5 | 1,481 → 434 | 129 → 100 | 68 (103) → 85 (152) ms | 64 → 107 ms |
| Parakeet realtime EOU | 451 → 104 | 79 → 48 | 19 (29) → 123 (201) ms | 30 → 160 ms |
| Cohere Transcribe | 4,558 → 1,834 | 204 → 215 | 238 (414) → 377 (452) ms | 271 → 371 ms |

(With A's lengths and this branch's other changes, the dictation medians were Nemotron
56–61 ms and Cohere 136–138 ms.) Encoder ms per window: Nemotron 37.6 (A) → 8.1 (B, 1.12 s
windows), EOU 18.4 → 2.2 (160 ms windows), Cohere 73.7 → 288.2 (35 s).

Word error rate (`transcribe-eval`, the same day, A → B):

| Package | LibriSpeech-20 | FLEURS de | fr | es | ja (CER) |
|---|---|---|---|---|---|
| Nemotron 3.5 | 2.00 → 2.40 % | 12.32 → 12.32 % | 15.48 → 17.06 % | 9.38 → 9.38 % | 10.61 → 11.47 % |
| Cohere Transcribe | 0.80 → 0.80 % | 4.26 → 3.79 % | 9.13 → 11.11 % | 2.73 → 2.73 % | 2.81 → 2.81 % |
| Parakeet realtime EOU | 2.00 → 2.00 % | | | | |

The exports' checks: the float32 ports equal NeMo's tokens and frames with the one window
(Nemotron JFK and the 62 s clip, its stream at 1.12 s; EOU likewise); the packages'
transcripts from NeMo's: Nemotron JFK 0.0 %, the 62 s clip 1.4 % (A: 0.0 %), EOU 0.0 %;
Cohere JFK and the 62 s clip 0.0 % from the reference. Package sizes: Nemotron 492 → 449
MiB, EOU 127 → 109 MiB, Cohere 1,586 → 1,550 MiB.
