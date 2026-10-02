---
id: REC-0007
status: superseded
provenance:
  - commit 3d789bf (feat: Whisper timestamps and long-form decoding)
  - commit 495a5ad (transcribe-eval --timestamps)
  - PLAN-whisper-parity.md, phase D (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0017]
---

# REC-0007: Apply Whisper's token rules on the device, in an exported sampler graph

## Question

Segment timestamps need `ApplyTimestampRules`, which decides what may follow from the tokens
sampled so far (timestamps in pairs, never decreasing, a forced timestamp when timestamps
are jointly likelier than any text token). The decoder schedules each step before reading
the previous token back, so host and GPU overlap. Where do these rules run without losing
that overlap?

## Options

- **A. On the host:** read every step's logits (52k floats) back and apply the rules in
  Rust. Simple; the overlap is lost. Estimated 10–25 % slower on the GPU; not measured.
- **B. On the device:** the rules as MLX operations in an exported `sampler` graph, with
  their state (tokens sampled, last two tokens, last timestamp) kept as small device
  arrays; the host only reads the chosen token.
- **C. No timestamps:** fixed 30 s windows, as before.

## Decision

B, with C kept as `TranscribeOptions { timestamps: false }`. The sampler also applies
`SuppressTokens`/`SuppressBlank` (through a bias) and returns the token's log-probability,
which the silence check needs.

## Consequences

- Every Whisper package has a `sampler` graph
  ([whisper-package.md](../spec/whisper-package.md)); it uses no weights.
- The rules exist twice, as MLX operations and in openai-whisper. A test holds them equal,
  and a rule change (e.g. temperature sampling for a fallback) must keep it passing.
- Decoding with timestamps follows `whisper.transcribe` (greedy) in both decoders
  ([whisper-decoding.md](../../packages/model-darwin/docs/spec/whisper-decoding.md)).
- Open: option A was never measured, so the overlap's value is an estimate.

## Evidence

- **Equal to openai-whisper:** on random logits over a Whisper-shaped vocabulary, 300
  sequences of up to 12 steps (more than 1,000 steps), with and without timestamps,
  `sample` chose the same token as `SuppressTokens`, `SuppressBlank`,
  `ApplyTimestampRules` and `GreedyDecoder`, with the log-probability within 1e-4.
- **Exact on real models:** timestamped greedy decoding of JFK matched
  `whisper.decode(without_timestamps=False)` token for token for all 10 float32
  checkpoints, and transcribed it at 0 % WER against PyTorch for every float16, 8-bit and
  4-bit package.
- **Long-form against `whisper.transcribe`** (temperature 0, no conditioning on previous
  text), 4-minute LibriSpeech clip:

  | Model | WER, ours | WER, openai-whisper | Segments, ours / OpenAI | Median boundary difference |
  |---|---|---|---|---|
  | tiny.en | 2.37 % | 2.37 % | 52 / 52 | not measured (the run's baseline was openai/tiny) |
  | tiny | 5.84 % | 5.68 % | 54 / 54 | 0.00 s |

  The remaining difference comes from normalizing the spectrogram per window instead of per
  file.
- **62 s clip with timestamps, large models** (against our own 30 s encoder):
  large-v3-turbo-q8 0.70 % WER, 12 segments; large-v3-q8 0.70 %, 11 segments.
