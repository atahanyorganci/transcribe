---
id: REC-L-0004
status: active
graduated-to: ""
provenance:
  - spikes/coreml-parakeet (issue #8), 2026-10-01
---

# Core ML caches the Neural Engine compilation per executable, so every app pays the first-load compile once

## What happened

FluidAudio's Parakeet TDT v3 encoder (437 MB) was loaded with `.cpuAndNeuralEngine` from the
same directory by three programs on one Apple M4: FluidAudio's CLI, the spike's Swift
harness and a Python process (coremltools). Expected: Core ML compiles the model for the
Neural Engine on the first load on the machine and later loads hit the cache, whichever
program loads it. Actual: each program's first load took 12.3–12.9 s (CLI 12.9 s for the whole
run, harness 12.6 s, Python 12.3 s); later loads by the same program took 0.07–0.15 s. The GPU
and CPU compute units took 4.5 s and 1.4 s on a first load in Python.

## Why

Not documented as such. The cache entry is evidently keyed by the loading executable as well
as the model, so another program's compilation isn't reused.

## Rule

Load times for Core ML on the Neural Engine are measured as the first load of the shipping
executable (once per install, and again after OS updates that clear the cache), not after a
test tool has warmed the same model; an app that uses it compiles at first launch behind a
progress indicator.

## Why it is not a test yet

No Core ML code ships in this repository yet ([REC-0011](../decisions/REC-0011-coreml-route.md)
is open). A Core ML runtime would graduate it with a load-time measurement in its benchmark
that reports first and cached loads separately.
