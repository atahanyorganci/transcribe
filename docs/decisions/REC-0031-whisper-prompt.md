---
id: REC-0031
status: open
provenance:
  - branch perf/investigation, 2026-10-03 (spikes/whisper-prompt, spikes/lazy-functions, examples/calls)
  - docs/decisions/REC-0029-decoder-caches.md (Cohere's prompt model)
supersedes: []
superseded-by: []
---

# REC-0031: Whisper decodes a window's prompt in one call of a stateless prompt model, as Cohere does

## Question

Every Whisper window starts with a prompt the decoder runs token by token:
`<|startoftranscript|>`, then the language and the task on multilingual models
(`<|notimestamps|>` too without timestamps). Each token is one Neural Engine call of a full
decoder step, 15.7 ms on large-v3. REC-0029 gave Cohere a stateless prompt model and kept
Whisper token by token ("two or three of ~35 steps"). Is it worth it for Whisper?

## Metric

**Decoder calls per window** and **time to final text** of a dictation clip, chiefly on
large-v3, whose steps are long. Constraint: transcripts unchanged.

## Evidence: the bottleneck

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1.

- **Prompt steps.** [whisper/model.rs](../../packages/model-darwin/src/whisper/model.rs)
  (`Model::decode`) steps `<|startoftranscript|>` (its logits pick the language when none is
  given and give the no-speech probability), then the rest of
  [whisper/mod.rs](../../packages/model-darwin/src/whisper/mod.rs) `prompt()` one call each.
  Multilingual with timestamps: 3 calls per window; without: 4; English-only: 1 or 2.
  Nothing conditions on previous text, so prompts never grow.
- **Share.** Large-v3, a dictation clip back to back (REC-0029): 811 ms = decoder steps 656 ms
  (81 %, 15.7 ms each) + encoder 147 ms + hand-over 4.1 + sampling 2.7; the prompt's 3 calls
  are 47 ms of it. Dictation median after 1 s idle: large-v3 770 ms, large-v3-turbo 184 ms
  (2.8 ms steps; the prompt 8.4 ms). Calls per sampled token: 1.08–1.09 on the multilingual
  sizes (`examples/bench`).
- **Why not one stateful call.** A multifunction model whose functions have states doesn't
  load ([MODELS-L-0006](../../packages/models/docs/lessons/MODELS-L-0006-stateful-multifunction.md)),
  so the decoder can't gain a block-input function beside its step; Cohere's prompt model is
  a separate stateless model and the host writes its keys and values into the decoder's
  caches ([cohere-package.md](../spec/cohere-package.md)).

## Evidence: proof of concept

[spikes/whisper-prompt](../../spikes/whisper-prompt/README.md): a stateless model of the
decoder over the 3 prompt tokens, `(tokens [1, 3], cross_k, cross_v) -> (logits [3, vocab],
k, v [layers, 3, d])`, taking the encoder's outputs as they are, 6-bit with the decoder's
palettes; checked on a 9.5 s dictation clip (10 s encoder length) against the package
decoder token by token, its keys and values written into a fresh decoder state:

| | large-v3-turbo | large-v3 |
|---|---|---|
| logits at the 3 prompt positions, max difference / max | 1.7e-3, 6.0e-3, 5.5e-3 | 4.1e-4, 1.1e-3, 1.9e-3 |
| argmax at each prompt position | same | same |
| no-speech probability | 0.000000 / 0.000000 | 0.001782 / 0.001782 |
| greedy tokens after the prompt | identical (42) | identical (38) |
| decoder step | 2.80 ms | 15.68 ms |
| prompt model, one call | 2.36 ms | 13.68 ms |
| prompt per window: 3 calls → 1 | 8.40 → 2.36 ms (−6.0) | 47.0 → 13.7 ms (−33.4) |
| share of the dictation median | −3.3 % | −4.3 % |
| prompt model on disk (6-bit) | 114 MB (decoder 114 MB) | 575 MB (decoder 576 MB) |
| Neural Engine memory, per loaded encoder length | 114 MiB | 575 MiB |

Times: `examples/calls`, median, two runs agreeing within 0.1 ms. Memory:
`spikes/lazy-functions`.

## Options

- **A. Token by token (today).**
- **B. A stateless prompt model per encoder length** (Cohere's), all prompt tokens in one
  call when the language is known; with detection, the `<|startoftranscript|>` step first,
  then a model over the remaining tokens (one call saved instead of two).
- **C. B with a guessed language:** the block's first position doesn't see the later
  tokens, so its logits are the `<|startoftranscript|>` logits; detect from them and run the
  block again only if the guess (the app's language, the previous window's) was wrong.
- **D. The prompt inside the encoder model:** no extra model, but the encoder would carry
  the decoder's weights and need the language before encoding.

## Decision

Open. B (or C) holds the transcripts and saves 33 ms per large-v3 window, but it buys 4 % of
large-v3's time with 52 % more package (575 MB) and 575 MiB more Neural Engine memory per
loaded length, because the prompt model can't share the decoder's weights; turbo's case is
cheaper (114 MB) for 3 %. Before deciding: whether one multifunction model can hold the
stateful decoder and the stateless prompt functions, which would store the weights once on
disk (MODELS-L-0006 saw models whose functions all had states fail to load; one stateful
function among stateless ones is untested; the Neural Engine copy remains either way); and
the lazy loading of DARWIN-0004, which keeps only one length's prompt function loaded.

## Consequences

- With B, Whisper packages gain a `prompt` model (or functions) per encoder length and a
  config field for the prompt length, a `coreml_version` bump, and the Python twin a prompt
  hook, as Cohere's (REC-0029).
- English-only sizes gain nothing with timestamps (a one-token prompt).
- A 30 s window's prompt model takes 30 s of cross-attention keys and values as inputs
  (large-v3 245 MB); the spike measured the 10 s length only.
