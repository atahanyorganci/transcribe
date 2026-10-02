---
id: REC-0016
status: proposed
provenance:
  - branch refactor/coreml-only, Phase 0 (Core ML coverage of the model set), 2026-10-01
  - REC-0009 (short windows by default)
supersedes: [REC-0009]
superseded-by: []
---

# REC-0016: Short encoder windows only for Whisper large-v3 and large-v3-turbo

## Question

[REC-0009](REC-0009-short-windows.md) encodes windows shorter than 30 s at 10 or 20 s (the
first `n / 320` positional embeddings, like whisper.cpp's `audio_ctx`), on by default for
every Whisper package. Its evidence covered only large-v3 and large-v3-turbo. Checking every
size on Core ML showed that smaller models, given a short window, often don't end the
transcript: they decode the same audio again until the token limit. Which models keep the
short windows?

## Options

- **A. Keep them for every model** (REC-0009), and catch repetition afterwards, as
  `whisper.transcribe` does: decode again with sampling temperature when the text compresses
  too well (issue #9). A second decode whenever it triggers.
- **B. Only for the models measured to tolerate them** (large-v3, large-v3-turbo): the
  exporter writes the 10 and 20 s encoder lengths for those checkpoints only; every other
  package has 30 s alone, so `short_windows` can't shorten its windows.
- **C. Off by default** for every model.

## Decision

B. Short windows are a 1.4–2.3× speedup at no word-error cost on the two large models, and a
correctness bug on the others, in both runtimes (the MLX packages loop the same way). The
exporter decides per checkpoint (`coreml.whisper.SHORT_WINDOW_CHECKPOINTS`), so packages of
the other models also lose two encoder functions (smaller, faster to compile on first
load). `WhisperOptions::short_windows` stays, on by default, and only acts where the package
has the short lengths.

## Consequences

- Whisper Core ML packages other than large-v3 and large-v3-turbo have `audio_buckets` of
  30 s only; their `reference.json` has no short-window cases.
- Adding a checkpoint to `SHORT_WINDOW_CHECKPOINTS` needs its LibriSpeech-20 word error rate
  in short windows against 30 s windows.
- Issue #9 (temperature fallback) would also catch these loops and could make short windows
  safe for smaller models later.

## Evidence

LibriSpeech-20 word error rate, Apple M4, Core ML 6-bit packages (whisper-tiny: also MLX
float32), short windows on and off, against openai-whisper float32 in 30 s windows:

| Model | 30 s windows | Short windows | Reference | Insertions in short windows |
|---|---|---|---|---|
| tiny | 6.80 % | 70.80 % | 5.60 % | 331 |
| tiny (MLX float32) | 5.60 % | 105.40 % | 5.60 % | 503 |
| tiny.en | 3.00 % | 3.20 % | 3.40 % | 2 |
| base | 3.80 % | 3.40 % | 3.00 % | 1 |
| base.en | 2.40 % | 15.00 % | 2.40 % | 63 |
| small | 2.20 % | 2.20 % | 2.20 % | 1 |
| small.en | 1.20 % | 1.20 % | 0.80 % | 1 |
| medium | 1.20 % | 34.60 % | 1.60 % | 169 |
| medium (MLX float16) | 1.60 % | 32.20 % | 1.60 % | 156 |
| medium.en | 1.20 % | 38.00 % | 1.20 % | 185 |
| large-v3-turbo | 1.20 % | 0.60 % | 0.80 % | 1 |
| large-v3 | 1.40 % | 0.80 % | 1.80 % | 1 |

The loops are whole repetitions of the utterance (e.g. "Don't worry, sizzle deer, it'll all
come right pretty soon." five times and more for a 3.9 s clip). Some models pass on these 20
utterances (tiny.en, base, small, small.en) but belong to the same failing family; with no
mechanism to catch the loops, only the two large models keep the short lengths.

Speed (LibriSpeech-20, real-time factor of the Core ML Python decoder): large-v3-turbo
0.067 → 0.029 (2.3×), large-v3 0.138 → 0.096 (1.4×).
