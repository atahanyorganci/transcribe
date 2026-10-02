---
id: MODELS-L-0003
status: active
graduated-to: "packages/models/src/transcribe_models/coreml/whisper.py (_attention)"
provenance:
  - branch feat/coreml, commit 2828937 (Whisper on Core ML)
---

# The Neural Engine fails to compile a masked `scaled_dot_product_attention` that reads a model state; write attention out

## What happened

A stateful Whisper decoder step (self-attention caches as `MLState`, coremltools 9.0, macOS
15 target) converted fine and ran on the CPU and GPU, but loading it with
`.cpuAndNeuralEngine` failed: "Failed to build the model execution plan … error code: -14".
Bisecting with a one-layer decoder on Whisper tiny: the state alone, a matmul reading it, and
attention written out (matmul, add mask, softmax, matmul) all compiled for the Neural
Engine; `F.scaled_dot_product_attention` without a mask compiled; with `attn_mask` it
failed. With attention written out, the 32-layer large-v3 decoder compiled and ran on the
Neural Engine (1,899 of 1,913 operations; 34.5 ms per step in float16, 22.0 ms with int8
weights, Apple M4).

## Why

Not documented. coremltools lowers a masked SDPA to the iOS 18 `scaled_dot_product_attention`
operation, which the Neural Engine compiler evidently rejects when its keys or values come
from a state.

## Rule

Core ML exports write attention out (`coreml.whisper._attention`) instead of calling
`scaled_dot_product_attention` with a mask.

## Why it is not a test yet

It needs a conversion and a Neural Engine compile, which the Python test suite doesn't do;
the exporter's verification loads the decoder on the Neural Engine and would fail with
error −14.

---

_Renumbered from `MODEL-MLX-L-0003` when `transcribe-model-mlx` (`packages/model-mlx`) was renamed
`transcribe-models` (`packages/models`), 2026-10-01._
