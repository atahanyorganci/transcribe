---
id: REC-0031
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03 (spikes/whisper-prompt, spikes/lazy-functions, examples/calls)
  - docs/decisions/REC-0029-decoder-caches.md (Cohere's prompt model)
supersedes: []
superseded-by: []
---

# REC-0031: Multilingual Whisper packages but large-v3 decode a window's prompt in one call of a stateless prompt model for the shortest encoder length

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

**C, with B's model for the shortest encoder length only** (`coreml_version` 3, multilingual
packages): a stateless `prompt` model, one function for `prompt_samples` (10 s for
large-v3 and large-v3-turbo, 30 s for the others), takes the window's encoder outputs as
they are and returns the logits of the three prompt positions and their keys and values,
which the host writes into the decoder's caches; the prompt model has the decoder's 6-bit
palettes. Detecting the language, the block assumes English and runs again if the
`<|startoftranscript|>` logits of its first position pick another language. Windows at
other lengths, and English-only packages, prompt token by token.

**Not for large-v3** (2026-10-05, the owner's choice after DARWIN-0005 and REC-0032 cut
the other peaks): its prompt model held the decoder's 575 MB on the Neural Engine a second
time, plus 78 MiB of input buffers, for 2 % of its time (`NO_PROMPT_CHECKPOINTS`).

One length because each function holds its own copy of the decoder's weights on the Neural
Engine (large-v3: 575 MiB), and three would put large-v3 past the compile cache's 3 GB
(DARWIN-0004: it would keep every length loaded). Not one function over all 1,500 audio
positions: it was built first and measured, and the padded inputs (2 × 123 MB for large-v3)
made the call 34.8 ms against the three steps' 47, plus the copy into them; a stateful
model's two buffers can't be passed to another model without copies either (Core ML's lock
on a state's buffers isn't recursive: lending the second inside the first aborts).

## Consequences

- Multilingual Whisper packages but large-v3 gain a `prompt` model and `prompt_tokens`,
  `prompt_samples` in the config (`coreml_version` 3; readers still run versions 1 and 2):
  small and large-v3-turbo are re-exported, large-v3 too without it; base and medium stay
  version 1 until they are.
- Dictation clips at the shortest length save two decoder steps per window; 20 and 30 s
  windows (long audio) don't.
- The prompt model adds the decoder's weights once more to the package and to the Neural
  Engine memory while loaded.
- A transcript can change where the block's float16 graph and the steps' differ at a near
  tie.

## Evidence: implementation

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1. The re-exported
packages against themselves without the prompt model (the same files, `prompt_tokens`
removed from the config), so only the prompt differs.

Profile of a dictation clip, back to back (`examples/profile`): the prompt call 15.5 ms on
large-v3 and 2.5 ms on large-v3-turbo, against three steps of 15.7 and 2.8 ms; it runs for
the 14 of 20 clips encoded at 10 s (0.7 calls per clip). large-v3 per clip 813 → 794 ms.

`examples/bench`, JFK and the dictation set after 1 s idle:

| Package | Total (21 clips) | Dictation median | Calls per token | Neural Engine MiB (after load / peak) |
|---|---|---|---|---|
| whisper-small (30 s prompt) | 4,628 → 4,581 ms | 224 → 222 ms | 1.09 → 1.03 | 286 → 388 / 286 → 388 |
| whisper-large-v3-turbo | 5,027 → 4,939 ms | 188 → 180 ms | 1.09 → 1.05 | 608 → 721 / 1,810 → 1,924 |
| whisper-large-v3 | 17,123 → 16,737 ms | 792 → 779 ms | 1.08 → 1.04 | 1,135 → 1,710 / 2,470 → 3,045 |

The first design, one function over all 1,500 positions with padded host arrays as inputs,
measured large-v3's prompt call at 34.8 ms and the hand-over 3.7 ms longer (the copies):
17,030 → 17,031 ms, no gain.

Transcripts: every re-exported package's `reference.json` equals `main`'s (version 1)
except where a new case was added (the first 8 s of JFK with short windows, which the
prompt model decodes); the Rust decoders reproduce them. Word error rate with and without
the prompt model (`transcribe-eval`): large-v3-turbo FLEURS de / fr / es, language
detected, 3.79 / 10.32 / 5.08 % both (short windows: the same, REC-L-0006's repetitions
included); large-v3 LibriSpeech-20 1.40 % both (short windows 0.80 % both).

Package sizes: small 275 MiB, large-v3-turbo 697 MiB, large-v3 1,685 MiB (the prompt model
adds the decoder's size: 114 MB for turbo, 575 MB for large-v3).

large-v3 without its prompt model (2026-10-05; the re-exported package without the prompt
model against the one with it, one length loaded, DARWIN-0005; `examples/bench`, JFK and
the dictation set after 1 s idle):

| | With the prompt model | Without |
|---|---|---|
| Neural Engine MiB (after load / peak) | 1,710 / 1,870 | 1,135 / 1,296 |
| Process peak MiB | 857 | 778 |
| Peak total MiB | 2,727 | 2,074 |
| Whole set | 16,499 ms | 16,966 ms (+2.8 %) |
| Dictation median (p90) | 779 (1,121) ms | 781 (1,162) ms |
| Package | 1,685 MiB | 1,110 MiB |

The package's references equal `main`'s, as before (the new 8 s case decodes token by
token now).
