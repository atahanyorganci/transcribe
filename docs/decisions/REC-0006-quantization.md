---
id: REC-0006
status: superseded
provenance:
  - commit 8f8f50a (float16/bfloat16 and quantized Whisper packages)
  - commit 4259170 (quantized exports default to GPU graphs only)
  - PLAN-whisper-parity.md, phase C (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0017]
---

# REC-0006: Ship Whisper in float16, 8-bit (default) and 4-bit (small and larger), with GPU graphs only for quantized packages

## Question

float32 packages are 4–5× larger than FluidVoice's 8-bit files (large-v3: 5.9 GiB against
1.55 GiB) and slower to decode. Which precisions are shipped, which is the default, and
which devices get graphs?

## Options

- **float32 only:** exact against PyTorch, largest and slowest.
- **float16 / bfloat16:** half the size; the log-mel front end stays float32.
- **8-bit affine (group 64):** linear layers and the token embedding quantized.
- **4-bit affine (group 64):** a quarter of float16.
- **Graphs for both devices** in every package, or **GPU only** for quantized packages.

## Decision

- Ship float16, 8-bit (the default for every size) and 4-bit for `small` and larger. 4-bit
  `tiny` and `base` lose too much accuracy.
- float32 is exported for the exactness checks against PyTorch
  ([REC-0004](REC-0004-reference-chain.md)), not shipped.
- Quantized packages have GPU graphs only; a CPU fallback uses a float16 or float32 package.

## Consequences

- Quantized packages need a GPU, which every Apple silicon Mac has.
- Every new size or quantization setting needs a `transcribe-eval` run against its float32
  (or float16) package before it ships.
- 8-bit sizes are close to FluidVoice's Q8_0 files: 830 MiB against 845 MiB for turbo,
  1.6 GiB against 1.55 GiB for large-v3.

## Evidence

WER change against each size's float32 package, LibriSpeech test-clean, 200 seeded
utterances (large-v3: the first 20 of them), greedy, fixed 30 s windows:

| Size | fp32 WER | f16 | q8 | q4 | q8 size |
|---|---|---|---|---|---|
| tiny | 7.75 % | +0.00 pp | −0.16 | **+5.52** | 41 MiB |
| base | 4.45 % | +0.05 | +0.08 | **+1.10** | 77 MiB |
| small | 3.58 % | −0.03 | +0.00 | +0.05 | 251 MiB |
| medium | 2.83 % | +0.00 | +0.03 | −0.10 | 782 MiB |
| large-v3-turbo | 2.04 % | +0.05 | +0.08 | +0.18 | 830 MiB |
| large-v3 (20 utterances) | 0.65 % | +0.00 | +0.00 | +0.22 | 1.6 GiB |

Intervals (95 %, bootstrap): tiny q4 +5.52 [+4.07, +7.28]; base q4 +1.10 [+0.54, +1.77];
turbo q4 +0.18 [−0.03, +0.40]; turbo q8 +0.08 [+0.00, +0.21].

Every exported 8-bit and 4-bit package also transcribed JFK exactly like PyTorch float32
(0 % WER), with and without timestamps.

Speed of one large-v3 encoder window and decoder step by device, Apple M4 (10-core GPU),
16 GB, before graph version 2:

| Package | GPU encoder | GPU decoder step | CPU encoder | CPU decoder step |
|---|---|---|---|---|
| large-v3 (fp32) | 1.02 s | 58 ms | 3.64 s | 197 ms |
| large-v3-f16 | 0.87 s | 32 ms | 4.10 s | 243 ms |
| large-v3-q8 | 0.84 s | 21 ms | **160.77 s** | 228 ms |

Decoder ms per token on the GPU after graph version 2 and short windows, same machine:
turbo f16 4.89, q8 3.31, q4 2.47; large-v3 f16 26.49, q8 18.17, q4 13.96.
