---
id: DARWIN-0001
status: superseded
provenance:
  - commit f294261 (WhisperOptions::compile is honoured on the GPU only)
  - REC-0001 evidence (export-route benchmark)
supersedes: []
superseded-by: [REC-0017]
---

# DARWIN-0001: Compile graphs on the GPU only

## Question

`mx.compile` fuses elementwise kernels. On the GPU it uses Metal; on the CPU MLX generates
C++ and runs a compiler on the user's machine
([MLX-L-0002](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0002-cpu-compile.md)), which end-user Macs
may not have. On which devices does `Whisper` compile its graphs?

## Options

- **Compile on both devices.**
- **Compile on the GPU only;** run CPU graphs uncompiled.
- **Never compile.**

## Decision

GPU only: `WhisperOptions::compile` (default `true`) is ignored on the CPU.

## Consequences

- Distributed apps need no compiler or Xcode at run time.
- The CPU path is uncompiled, and with weights bound as keyword arguments it passes the
  weight list on every call ([REC-0002](../../../../docs/decisions/REC-0002-model-package.md)
  evidence: 289 → 298 ms for tiny on JFK).

## Evidence

Export-route study, Whisper tiny.en, Apple M3 Max (10P+4E CPU), 36 GB: the best MLX CPU
configuration was the uncompiled one (`cpu`: encoder 85.4 ms, decoder step 6.62 ms,
transcription 292 ms); the best GPU configuration was compiled (`gpu-compiled`: 46.8 ms).

Compiled against uncompiled decoder steps on the GPU, Whisper medium, Apple M4 (10-core GPU),
16 GB:

| Package | Uncompiled | Compiled |
|---|---|---|
| medium (fp32) | 31.8 ms | 31.3 ms |
| medium-q8 | 13.2 ms | 11.9 ms |
