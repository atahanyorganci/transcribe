---
id: MODELS-L-0007
status: graduated
graduated-to: "packages/models/src/transcribe_models/cohere.py (_stage_length; verify: Core ML encoder against the port)"
provenance:
  - branch feat/cohere (issue #6), 2026-10-02
---

# The Neural Engine can drop all but the first of chained `floor((n - 1) / 2) + 1` length stages, so a length mask keeps padded frames

## What happened

Cohere Transcribe's encoder (length-masked FastConformer, 48 layers, in four 12-layer
segments) looped on one LibriSpeech-20 utterance on the Neural Engine ("… is there a sign in
that will you are the second will …", WER 5.00 % against the reference's 0.80 %). The same
models on the GPU were right. Bisecting: not the weight compression (float16 and int8
decoders looped too), not the decoder (a float32 PyTorch decoder looped on the Core ML
encoder's output); per segment with float32-exact inputs the Neural Engine erred by 0.49,
0.97 and 0.35 (relative) in segments 1–3 against 1.5e-3 on the GPU; within a layer, the
convolution module (the depthwise step) and attention; at the last valid frames. The
padded frame after the valid ones wasn't masked. A minimal model reproduced it: a linear
layer and GLU, then a mask from `n` through three `floor((n - 1) / 2) + 1` stages; on the
Neural Engine the computed length was 500 (one stage) instead of 125 (three), so nothing was
masked. Without the linear layer (a graph Core ML runs on the CPU), the length was right.
Parakeet's and Nemotron's encoders compute their lengths the same way and were not affected
(their boundary frames err like the rest).

## Why

Not documented. The Neural Engine compiler evidently folds or drops repeated scalar stages
of the same form in some graphs.

## Rule

Compute a length after k stride-2 stages in one expression from the input length,
`ceil(n / 2^k) = floor((n + 2^k - 1) / 2^k)`, not as a chain of identical stages. Compare a
Core ML encoder's output with the port's at the last valid frames.

## Graduated

`cohere._stage_length` computes every stage's length from the mel length; the exporter's
verification compares the Core ML encoder's cross keys with the float32 port's, on average
and at the last frame, and fails if the last frame is off.
