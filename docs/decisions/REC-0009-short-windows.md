---
id: REC-0009
status: superseded
provenance:
  - commit 4c2e49b (perf: short encoder windows for Whisper)
  - PLAN-whisper-large-gpu.md, W5 (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0016]
---

# REC-0009: Encode audio shorter than 30 s at 10 or 20 s, by default

## Question

Whisper pads every window to 30 s, so the encoder costs the same (~0.6–0.8 s for large-v3 and
turbo on the M4) for a 3 s dictation as for 30 s of speech, and it already runs near the
GPU's compute ceiling. For turbo-q8 it was 86 % of the time on an 11 s clip. Should short
audio be encoded at a shorter length, given that Whisper was trained on 30 s inputs?

## Options

- **A. Always 30 s,** as openai-whisper does.
- **B. Encoder traces for 10, 20 and 30 s;** a window uses the shortest that holds it and the
  first `n / 320` positional embeddings, as whisper.cpp's `audio_ctx`. On by default.
- **C. Option B, off by default.**
- **D. Run the encoder on the Neural Engine** instead ([REC-0011](REC-0011-coreml-route.md)).

## Decision

B, as `WhisperOptions::short_windows` (Rust) and `short_windows` (Python decoder), both on
by default. Encoder lengths are listed in `config.json` (`audio_buckets`).

This needs a human review before it is accepted: the evidence is 20 English read-speech
utterances and one long clip, and the risk is behavior the model wasn't trained for.

## Consequences

- Not measured: noisy or non-speech audio (hallucinations are the known failure of short
  contexts), other languages, translation. A regression there means turning the default
  off or raising the shortest length. Evaluation sets for these: [#17](https://github.com/atahanyorganci/transcribe/issues/17).
- Loading takes ~1.5 s longer, because every encoder length is warmed up.
- Clips just over 10 s (JFK, 11 s) use the 20 s length; a 15 s length would help them
  ([#12](https://github.com/atahanyorganci/transcribe/issues/12)).
- Each encoder length adds decoder traces to the graph set.
- `reference.json` has cases for both modes, and the Rust tests check both.

## Evidence

Accuracy, LibriSpeech test-clean `librispeech-20` (20 seeded utterances, 2–29 s), WER
against the same package with 30 s windows:

| Package | 30 s | Short windows | Difference [95 % interval] |
|---|---|---|---|
| large-v3-q8 | 1.80 % | 0.80 % | −1.00 pp [−2.67, +0.00] |
| large-v3-q4 | 1.40 % | 1.00 % | −0.40 pp [−1.38, +0.00] |
| large-v3-f16 | 1.80 % | 0.80 % | −1.00 pp [−2.67, +0.00] |
| large-v3-turbo-q8 | 1.20 % | 0.80 % | −0.40 pp [−1.24, +0.00] |

The deletions the 30 s windows had disappeared (large-v3-q8: 4 → 0).

Long clip (62 s, three windows) with timestamps:

| Package | WER, 30 s / short | Segments | Median boundary difference |
|---|---|---|---|
| large-v3-turbo-q8 | 0.70 % / 0.70 % | 12 / 12 | 0.00 s |
| large-v3-q8 | 0.70 % / 0.70 % | 11 / 11 | 0.00 s |

Speed, `examples/bench.rs`, Apple M4 (10-core GPU), 16 GB, before → after (both with graph
version 2 and the command-buffer limit):

| Package | JFK (11 s) | Long clip (62 s) | Encoder ms/window (mean over both clips) | Load s |
|---|---|---|---|---|
| large-v3-q8 | 1.41 → 0.98 s | 6.5 → 5.9 s | 816 → 605 | 1.00 → 2.67 |
| large-v3-f16 | 1.63 → 1.17 s | 8.1 → 7.5 s | 762 → 561 | 1.03 → 3.20 |
| large-v3-turbo-q8 | 0.86 → 0.61 s | 3.1 → 2.5 s | 773 → 574 | 1.17 → 1.92 |
| large-v3-turbo-f16 | 0.83 → 0.59 s | 3.1 → 2.7 s | 682 → 507 | 1.14 → 2.16 |
