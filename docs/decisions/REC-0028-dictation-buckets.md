---
id: REC-0028
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03
  - REC-0016 (short windows only for large-v3 and large-v3-turbo)
supersedes: []
superseded-by: []
---

# REC-0028: Parakeet encodes dictation at 5 and 10 s and its decoder step returns logits; Whisper keeps its lengths

## Question

Packages encode audio zero-padded to the shortest input length they have (Parakeet 15 or
30 s; Whisper large-v3 and large-v3-turbo 10, 20 or 30 s; Cohere 10, 20 or 35 s). On the
Neural Engine an encoder's time grows faster than its input: Parakeet TDT v3 26 ms for 15 s
and 87 ms for 30 s; Whisper large-v3-turbo 83, 224 and 467 ms for 10, 20 and 30 s. Dictation
clips are short (LibriSpeech-20, our dictation set: 2–29 s, median 8.7 s; 5 of 20 at most
5 s), so they pay for the padding: JFK (11 s) is encoded as 20 s by Whisper. Each length
is a function of a multifunction model, which costs no disk (weights are shared), but each
loaded function holds its own copy of the weights in Neural Engine memory (Parakeet ~440
MiB, Whisper large-v3-turbo ~470 MiB), and a first load compiles every function. Which
lengths should packages have? And Core ML runs Parakeet's small decoder step on the CPU,
where it takes 0.41 ms per call, a large share of a short transcription: can it be cheaper?

## Options

- **A. Keep the lengths.**
- **B. Add short lengths for dictation:** 5 and 10 s for Parakeet (with 15 and 30 s);
  5 and 15 s for Whisper large-v3 and large-v3-turbo (with 10, 20 and 30 s).
- **C. One length per few seconds** (e.g. every 2.5 s): the least padding, but a weight
  copy and a compile per length.
- **D. Flexible input shapes** instead of functions: Core ML doesn't run ranges on the
  Neural Engine.

For Parakeet's decoder step (`examples/calls`, per call on the CPU):

- **E. Keep** the token and duration chosen in the graph (`reduce_argmax`).
- **F. Return the joint's logits** (float16) and choose on the host.
- **G. Smaller weights** (int8, 6-bit palettes), or no embedding gather in the graph.

## Decision

**B for Parakeet, A for Whisper, and F.** Short lengths cut Parakeet's dictation latency by
a third without changing accuracy beyond float16 noise. Whisper large-v3-turbo with 5 and
15 s windows repeated text past the audio more often than with its 10 and 20 s ones, which
already do (lesson [REC-L-0006](../lessons/REC-L-0006-short-window-repeats.md)), so Whisper
keeps 10, 20 and 30 s until short-window decoding is fixed. For Parakeet, C's further gains are small against the memory and compile
time of each length. Unused functions don't stay resident: Core ML releases a function's
Neural Engine memory about 10 s after its last use, so the extra memory is held after
loading (warm-up runs every length) and while several lengths are in use. F saves 15 % of
a decoder call; G saved nothing (Core ML expands weights for the CPU, and the gather costs
nothing measurable despite the compute plan's estimate).

Parakeet packages are `coreml_version` 2 (the decoder's outputs changed).

## Consequences

- Re-exported packages: `parakeet-tdt-0.6b-v3` (and v2 when re-exported) with 5, 10, 15
  and 30 s. Whisper large-v3-turbo's JFK (11 s) still pays for a 20 s window.
- First loads compile more functions (Parakeet v3: 69 s instead of 27 s on an M4).
- Neural Engine memory right after loading: Parakeet v3 1,871 MiB instead of 984; 468 MiB
  once only one length has been used for ~10 s.
- The Python twin and the Rust decoder choose Parakeet's token and duration from float16
  logits (first highest), as the graph did.

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, AC power.

Encoder per call on zeros, back to back (`examples/calls`):

| Package | 5 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|
| parakeet-tdt-0.6b-v3 | — | — | 25.7 ms | — | 86.5 ms |
| whisper-large-v3-turbo | — | 83.0 ms | — | 223.9 ms | 466.7 ms |

Parakeet TDT v3's decoder step (back to back, CPU, `examples/calls`):

| Variant | ms per call |
|---|---|
| package (argmax in the graph) | 0.415 |
| logits out (F) | 0.350 |
| logits out, float16 state | 0.357 |
| argmax, float16 state | 0.404 |
| embedding row as input (no gather) | 0.412 |
| no gather, int8 weights / 6-bit palettes | 0.393 / 0.405 |

**Parakeet TDT v3** (dictation clips, `bench`, fastest of 2; boost on, DARWIN-0003):

| | Back to back, median (p90) | After 1 s idle, median (p90) | JFK after 30 s idle, prepared 2 s before |
|---|---|---|---|
| 15/30 s, argmax in graph | 46 (62) ms (no boost) | 71 (95) ms | 72 ms |
| 5/10/15/30 s, logits (B, F) | 32 (57) ms | 44 (75) ms | 67 ms |

Word error rate, Parakeet TDT v3 with 6-bit weights (`transcribe-eval`; before: REC-0017;
NeMo float32 in brackets): LibriSpeech-20 1.00 % → 1.40 % (1.80 %); FLEURS de 5.7 % →
5.69 % (5.2 %), fr 9.9 % → 9.13 % (10.3 %), es 5.5 % → 5.86 % (5.9 %). The exporter's
checks: JFK equals NeMo, the 62 s clip 0.7 % WER against NeMo.

**Whisper large-v3-turbo with 5, 10, 15, 20 and 30 s** (rejected; `transcribe-eval
--short-windows`, word error rate in short windows; `main`'s package with 10, 20 and 30 s in
brackets): LibriSpeech-20 with timestamps 7.40 % (3.60 %); FLEURS de 195.73 % (120.85 %),
fr 38.09 % (38.49 %), es 56.25 % (57.81 %); 30 s windows 1.20 %, 3.79 / 10.32 / 5.08 %
either way. With 15 s added but not 5 s, FLEURS de 132.23 %; with 5 s but not 15 s,
184.36 %. JFK and its timestamps still equal openai-whisper's.

Whisper large-v3-turbo's decoder step with the self-attention mask and position (one-hot)
as inputs, leaving only the token embedding's gather on the CPU: 3.24 ms per call against
the package's 3.23 ms back to back, 10.9 against 11.1 ms after 1 s idle.
