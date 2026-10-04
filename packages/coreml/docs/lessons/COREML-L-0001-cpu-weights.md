---
id: COREML-L-0001
status: active
graduated-to: ""
provenance:
  - branch perf/investigation, 2026-10-03 (examples/calls --interleave, transcribe-trace)
---

# Compressed weights don't make a Core ML CPU model faster: the CPU runtime expands them, and a small model's call is bound by DRAM bandwidth on the expanded weights

## What happened

Core ML plans every transducer decoder step on the CPU (Parakeet TDT, Nemotron, Parakeet
realtime EOU; `examples/plan`), even when the Neural Engine is allowed. Parakeet TDT v3's
step (an LSTM of 2 × 640 and the joint, 12.2 M weights) takes ~0.33 ms per call on an Apple
M4 and is a third of a dictation clip. Expected: int8 or 6-bit weights, a third or half of
the bytes, would make it faster. Measured (`examples/calls`, back to back):

| Variant | ms per call |
|---|---|
| float16 weights | 0.406 |
| int8 weights | 0.393 |
| 6-bit palettes | 0.405 |
| prediction network alone / joint alone | 0.11 / 0.07 |
| the two called in turn (`--interleave`) | 0.20 + 0.13 |

Each half alone is twice as fast as when the two run in turn; in turn they cost exactly the
fused step. Instruments shows the time in BNNS kernels spread over `dispatch_apply`
workers.

## Why

Core ML's CPU runtime (BNNS graphs under E5) decompresses weights when the model loads, so
every call reads the float16 weights: 24 MB for the step, more than the P-cluster's 16 MB L2
cache, at ~75 GB/s from DRAM. A half alone (10–13 MB) stays in L2 across calls and runs
twice as fast.

## Rule

A small model Core ML runs on the CPU is as fast as its expanded weights' bytes allow:
don't compress it for speed, and don't split it unless the parts are called alone. Making
it faster means fewer bytes per call in a runtime that reads them compressed (a native
int8 kernel whose weights fit the L2 cache), or the Neural Engine, where Core ML won't put
it.

## Why it is not a test yet

It is the runtime's behavior on one machine class; `examples/calls --interleave` measures
it.
