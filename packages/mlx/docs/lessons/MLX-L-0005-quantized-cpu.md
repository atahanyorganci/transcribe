---
id: MLX-L-0005
status: graduated
graduated-to: packages/model-mlx/src/transcribe_model_mlx/cli.py (quantized exports default to GPU graphs); packages/model-mlx/docs/SPEC.md (transcribe-export)
provenance:
  - commit 4259170 (quantized exports default to GPU graphs only)
---

# MLX's quantized matrix products on the CPU are about 40× slower than float ones for encoder-sized inputs

## What happened

Rewriting the reference transcripts of `whisper-large-v3-q8` took 344 s, against 25 s for
`whisper-medium` in float32, almost all of it on the CPU graphs. Timing one large-v3 encoder
window on the CPU: float32 3.64 s, float16 4.10 s, 8-bit **160.77 s**. The 8-bit decoder step
on the CPU was normal (228 ms against 197 ms for float32), and on the GPU 8-bit is the
fastest (0.84 s encoder). Measured on an Apple M4, 16 GB, MLX 0.32.3. Expected: quantized
CPU kernels about as fast as float ones, as on the GPU.

## Why

Not investigated in MLX's source. The decoder multiplies one row at a time and is fine; the
encoder multiplies 1,500 rows at a time, so the slow path is the CPU's quantized
matrix-matrix product.

## Rule

Quantized packages have GPU graphs only; a CPU fallback uses a float16 or float32 package
([REC-0006](../../../../docs/decisions/REC-0006-quantization.md)).

## Graduated

`transcribe-export whisper --bits …` exports GPU graphs unless `--device` says otherwise, and
the `transcribe-model-mlx` spec documents the default. No test: it would have to time a
CPU encoder window.
