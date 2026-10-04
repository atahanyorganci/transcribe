---
id: REC-0029
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03 (examples/profile, examples/calls, Instruments)
supersedes: []
superseded-by: []
---

# REC-0029: Stateful decoders write each token's keys and values in place, Whisper's caches hold the positions a window can use, and Cohere decodes its prompt in one call

## Question

Profiling every step of a transcription (`examples/profile`) put host-side copies under 1 %
of every model's time; the rest is Core ML predictions, and for Whisper and Cohere most of
it is decoder steps on the Neural Engine (Whisper large-v3-turbo 3.2 ms per step, 45 % of a
dictation clip; Cohere 4.7 ms, 75 %). Instruments' Neural Engine intervals showed the step
is hardware time (turbo: 2.97 of 3.2 ms), so the cost is in the graph. The graph wrote the
step's keys and values by blending the whole self-attention cache with a one-hot mask,
`cache · (1 − write) + k · write`, rewriting every position of every layer each step
(turbo: 18 MB of traffic per step, large-v3 147 MB), and attended over all `n_text_ctx`
(448) positions while a window uses at most 228 (a 4-token prompt and `max_tokens`, 224).
Can a step do less?

## Options

- **A. Keep the masked blend** over 448 positions.
- **B. Shorter caches:** 256 positions (the window's limit, rounded up).
- **C. In-place writes:** `cache[layer, offset] = k`, a `slice_update` with a dynamic
  offset on the state.
- **D. B and C.**
- **E. A prompt block** (Cohere's 10-token prompt, 10 decoder calls per chunk): a stateless
  `prompt` model, one function per input length, takes the encoder's cross-attention keys
  and values as inputs and returns the prompt's self-attention keys and values and the
  last logits; the host writes the rows into the decoder's caches. Not one stateful model
  with a block input: two stateful functions can't share a state (MODELS-L-0006).

## Decision

**D** for Whisper (`coreml_version` 2, `decoder_positions` 256 in the config; readers still
run version 1 packages, whose caches have `n_text_ctx` positions). The logits are the
same as A's (30 steps on random cross-attention states, bit for bit) and every re-exported
package's references equal the previous ones byte for byte, so transcripts don't change.
Cohere's decoder takes C (its reference decodes up to 1,024 positions, so the caches keep
them) and E (`coreml_version` 2, `prompt_tokens` 10). Whisper's prompt (3–4 tokens) stays
token by token: E would save two or three of ~35 steps.

## Consequences

- Whisper packages re-exported (tiny.en, base.en, small, large-v3-turbo, large-v3; the
  other sizes still run as version 1): decoder steps 13–18 % faster, and 31 MB less
  process memory for large-v3's caches.
- Cohere re-exported: steps 41 % faster, one prompt call instead of ten; its references
  equal the previous ones byte for byte. The prompt functions add 96 MiB to the package
  and 286 MiB of Neural Engine memory while loaded.
- A window can't decode past 256 positions; `max_tokens_per_segment` is limited to the
  positions left after the prompt, as it was to `n_text_ctx`.
- The exporter asserts the caches hold the longest prompt and `max_tokens`.

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1.

Whisper large-v3-turbo decoder step, per call on zeros (`examples/calls`, median of 150,
back to back, two runs):

| Variant | ms per step |
|---|---|
| package (A, 448 positions) | 3.221 / 3.228 |
| A, re-converted | 3.226 / 3.223 |
| B (256, masked blend) | 2.950 / 2.954 |
| C (448, in place) | 2.858 / 2.857 |
| D (256, in place) | 2.799 / 2.800 |

Re-exported packages against `main`'s, same binary, dictation clips back to back (`bench`,
fastest of 2):

| Package | Decoder ms per call | Median clip |
|---|---|---|
| whisper-tiny.en | 0.834 → 0.713 | 45 → 41 ms |
| whisper-base.en | 1.381 → 1.145 | 77 → 70 ms |
| whisper-small | 3.981 → 3.261 | 236 → 211 ms |
| whisper-large-v3-turbo | 3.198 → 2.787 | 191 → 177 ms |
| whisper-large-v3 | 19.112 → 15.669 | 861 → 752 ms |

Profile of a dictation clip before (back to back; `examples/profile`): turbo 254 ms =
encoder 137 (54 %) + decoder steps 113 (45 %, 35 calls) + sampling 2.3 + the cross-attention
hand-over 0.4 + front end 0.7; the Neural Engine's interval for a step 2.97 ms (Instruments,
Core AI template).

Cohere Transcribe against `main`'s package, same binary, dictation clips back to back
(`bench`, fastest of 2, two interleaved runs):

| | Decoder ms per call | Calls per token | JFK | Median clip | Neural Engine MiB |
|---|---|---|---|---|---|
| `main` (version 1) | 4.713 / 4.732 | 1.31 | 262 / 263 ms | 229 / 230 ms | 4,558 |
| C and E (version 2) | 2.778 / 2.760 | 1.03 | 168 / 167 ms | 127 / 126 ms | 4,844 |

Profile of a clip with C and E: 160 ms = four encoder segments 64 ms + 33 decoder steps
92 ms + the prompt call 2.1 ms + front end 1.0 ms. Word error rate (`transcribe-eval`):
LibriSpeech-20 0.80 %, FLEURS de 4.26 %, fr 9.13 %, es 2.73 %, ja (CER) 2.81 %;
`main`'s package the same day: de 4.26 %, ja 2.81 % (REC-0020 recorded 3.79 % and 2.60 %).

Whisper large-v3 after D, profile of a dictation clip (back to back): 811 ms = decoder steps
656 ms (81 %, 15.7 ms each) + encoder 147 ms + the cross-attention hand-over to the decoder's
state 4.1 ms + sampling 2.7 ms + front end 0.7 ms.
