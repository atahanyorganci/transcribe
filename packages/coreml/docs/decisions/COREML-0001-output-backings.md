---
id: COREML-0001
status: proposed
provenance:
  - branch perf/investigation, 2026-10-03
supersedes: []
superseded-by: []
---

# COREML-0001: Small per-step models write their outputs into the caller's arrays; no optimization hints

## Question

The transducers' decoder steps run 40–200 times per dictation clip on the CPU (Core ML plans
them there), 0.35–0.6 ms each. Every call builds an input provider and Core ML allocates
new output arrays. FluidAudio reuses output arrays through
`MLPredictionOptions.outputBackings` and has measured `MLOptimizationHints`
(`reshapeFrequency = infrequent`, `specializationStrategy = fastPrediction`) as 26 % slower
on its static-shape encoder. What should `transcribe-coreml` offer?

## Options

- **A. `predict` only.**
- **B. `Model::predict_into(inputs, outputs)`:** outputs written into the caller's arrays
  (`outputBackings`).
- **C. `ModelOptions` with the optimization hints.**

## Decision

**B.** It saves 8 % of a Parakeet decoder step; Parakeet and Nemotron use it, ping-ponging
their LSTM state between two pairs of arrays. Not C: no faster on our models, and loading
took three times as long.

## Consequences

- Callers own the output arrays: shapes and data types must match, and an output array must
  not be an input of the same call.

## Evidence

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1; `examples/calls`, median
of 500 calls (decoder) or 40 (encoders), back to back, two runs each:

| Model | `predict` | `predict_into` | hints |
|---|---|---|---|
| Parakeet TDT v3 decoder step (CPU) | 0.366 / 0.373 ms | 0.336 / 0.348 ms | 0.376 / 0.378 ms |
| Parakeet TDT v3 encoder, 5 s | 7.69 ms | — | 7.47 ms (load 16.3 s vs 13.8 s, first) |
| Parakeet TDT v3 encoder, 15 s | 25.92 ms | — | 25.83 ms (load 38.8 s vs 12.4 s, first) |

On the dictation clips after 1 s idle (`bench --idle 1`, two interleaved runs each), the
decoder took 0.342–0.374 ms per call with B and 0.371–0.382 ms without; Nemotron's
0.562 ms against 0.645 ms.
