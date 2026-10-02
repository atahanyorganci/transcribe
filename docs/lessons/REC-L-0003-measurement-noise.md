---
id: REC-L-0003
status: active
graduated-to: ""
provenance:
  - PLAN-whisper-large-gpu.md §1 (deleted in this branch; at commit 4c2e49b)
  - commit c0cf3a1 (feat(model-darwin): bench prints the machine class)
---

# GPU timings are only comparable with their machine class and an otherwise idle GPU

## What happened

Two wrong conclusions in one day:

- A decoder step was judged "5× slower than the hardware allows" by dividing the bytes it
  reads by an M3 Max's ~400 GB/s, the machine of an earlier benchmark. The development
  machine is an M4 with 120 GB/s, where MLX reaches ~95 GB/s; the step was at ~65 % of
  that, not 20 %.
- A Whisper medium decoder step measured 94 ms while an evaluation job shared the GPU, and
  31.8 ms on an idle GPU. macOS's animated wallpaper and its video decoder also used the GPU
  during measurements.

## Why

Apple silicon GPUs differ several-fold in bandwidth and compute between chips of the same
generation, and the GPU is shared by every process with no isolation. A number without its
machine is comparable to nothing, and a number taken next to other GPU work measures both.

## Rule

Every timing table names the machine class (chip, GPU cores, Neural Engine cores, memory).
Ceilings are measured on the machine (the MLX-era `transcribe-profile` did this for the
GPU), not looked up. Benchmarks run with nothing else on the GPU or the Neural Engine and
report the faster of at least two runs.

## Why it is not a test yet

GPU contention can't be detected reliably from user space, so a benchmark can't refuse to
run. Partly encoded: `examples/bench.rs` prints the machine class on its first line, and the
`decision-record` skill requires the machine class on every timing table.
