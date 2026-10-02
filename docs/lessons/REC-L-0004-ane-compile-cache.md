---
id: REC-L-0004
status: active
graduated-to: ""
provenance:
  - spikes/coreml-parakeet (issue #8), 2026-10-01 (deleted in branch refactor/coreml-only; at commit 1521167)
  - branch feat/coreml (Core ML runtime), 2026-10-01: eviction measurements
---

# Core ML caches Neural Engine compilations per executable, in a cache of limited size: the first-load compile recurs after other large models

## What happened

FluidAudio's Parakeet TDT v3 encoder (437 MB) was loaded with `.cpuAndNeuralEngine` from the
same directory by three programs on one Apple M4: FluidAudio's CLI, the spike's Swift
harness and a Python process (coremltools). Expected: Core ML compiles the model for the
Neural Engine on the first load on the machine and later loads hit the cache, whichever
program loads it. Actual: each program's first load took 12.3–12.9 s (CLI 12.9 s for the whole
run, harness 12.6 s, Python 12.3 s); later loads by the same program took 0.07–0.15 s. The GPU
and CPU compute units took 4.5 s and 1.4 s on a first load in Python.

With our own packages (Apple M4, 16 GB), alternating loads by the Rust `bench` example and a
Python process:

| Step | Program and package | Load |
|---|---|---|
| 1 | bench, Parakeet v3 Core ML (cached) | 0.15 s |
| 2 | Python, the same package | 8.62 s |
| 3 | Python, Whisper large-v3 Core ML | 29.3 s |
| 4 | bench, Parakeet v3 Core ML | 10.6 s |
| 5 | bench, Whisper large-v3 Core ML | 16.1 s |
| 6 | Python, Parakeet v3 Core ML | 10.4 s |

Step 2 shows another executable doesn't reuse the entry; steps 4–6 show that a program loses
its own entries once others have compiled about 3 GB of models (Parakeet's encoder 1.1 GB,
Whisper's encoder 1.2 GB and decoder 0.9 GB). Loaded back to back by one program, both
packages stayed cached (0.16 s and 1.50 s).

## Why

Not documented. The cache entry is evidently keyed by the loading executable as well as the
model, and the cache is size-limited and shared, evicting older entries.

## Rule

Load times for Core ML on the Neural Engine are measured as the first load of the shipping
executable (once per install, again after OS updates that clear the cache, and again after
other large models pushed it out), not after a test tool has warmed the same model. An app
loads Core ML models in the background behind a progress indicator, and an app that switches
between several large Core ML models expects to recompile.

## Why it is not a test yet

The cache is system state shared with every other program; a test can't control it. The
`bench` example reports load times, so a regression shows up there.
