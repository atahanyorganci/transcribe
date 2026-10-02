---
id: MODELS-L-0006
status: active
graduated-to: ""
provenance:
  - branch feat/nemotron (issue #25), 2026-10-02
---

# A multifunction Core ML model whose functions have states doesn't load: keep caches as inputs and outputs

## What happened

The Nemotron encoder was first converted with its attention and convolution caches as
`MLState`s (`ct.StateType`, as the Whisper decoder's caches), one stateful function per
window size, combined with `ct.utils.save_multifunction` (coremltools 9.0, macOS 15 target).
Combining and compiling worked, and the compiled `model.mil` had the three functions with
their states, but loading failed on macOS 27.0.1 on every compute unit: without a function
name, "This MLModel doesn't support the multi-function description syntax"; with one,
"`MLModelConfiguration`'s `.functionName` property must be `nil` unless the model type is ML
Program". A two-function toy model with one state hung on load instead. Single-function
stateful models (the Whisper decoder) and multifunction models without states (every
Parakeet and Whisper encoder) load.

## Why

Not documented. The combined model's description lists the states per function, which Core
ML's loader evidently doesn't accept for multifunction models.

## Rule

Don't combine stateful functions into one model. Where several shapes must share weights,
pass the state as inputs and outputs (float16), or use one function.

## Why it is not a test yet

It needs a conversion and a load of a real model, which the Python test suite doesn't do;
the Nemotron exporter's verification loads every encoder function and would fail.
