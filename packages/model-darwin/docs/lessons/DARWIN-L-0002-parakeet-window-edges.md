---
id: DARWIN-L-0002
status: graduated
graduated-to: "packages/model-darwin/docs/spec/parakeet-decoding.md#chunks; parakeet::tests::chunks_cover_the_audio_and_cut_in_the_overlaps (and the Python test_chunks)"
provenance:
  - branch feat/coreml, commits ed39837 and 1311010
---

# Parakeet transcribes a window that starts or ends inside a word badly: nothing, or another language

## What happened

- **Start.** Parakeet TDT v3 in 15 s chunks of the 62 s LibriSpeech clip (chunks planned
  every 11.25 s) lost a whole sentence: the chunk from 11.25 s, which starts inside the word
  "Stuff", decoded to no tokens at all. NVIDIA NeMo did the same on that audio: empty for
  windows starting at 11.25 or 11.50 s, the full sentence from 11.00 s.
- **End.** A 23 s Spanish FLEURS utterance in 15 s chunks switched to English mid-sentence
  ("…dinosaurios has an eje very desarrollado…"). Decoding the first 13.00 or 13.16 s (a
  pause) gave Spanish; 14, 14.5, 15 and 16 s (inside words) gave English or mixed text. The
  same chunk gave the same text on MLX and on Core ML.

## Why

The model was trained on whole utterances; an encoder window cut inside speech is out of
distribution, and the effect isn't local to the cut (attention spans the whole window).

## Rule

Chunks start and end at quiet points (the least energy among 25 ms windows near the
planned cut), and Core ML packages encode up to 30 s in one window rather than 15 s, so
utterances of up to 30 s aren't cut at all.

## Graduated

The spec's chunk rules and the unit tests in Rust and Python, which check that cuts land
on silent stretches and that both decoders choose the same samples.
