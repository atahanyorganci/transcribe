---
id: REC-0014
status: superseded
provenance:
  - user request, 2026-10-01: "Parakeet TDT v2 and v3 models in MLX exclusively on GPU"
  - commit 0f800bf (exporter precisions)
  - issue #4
supersedes: []
superseded-by: [REC-0017]
---

# REC-0014: Ship Parakeet TDT in float16, 8-bit (default) and 4-bit, with GPU graphs only

## Question

Which precisions of Parakeet TDT v2 and v3 are shipped, which is the default, and which
devices get graphs?

## Options

- **float32:** equal to NeMo, 2.4 GiB.
- **float16:** half the size.
- **8-bit or 4-bit affine (group 64) encoder linear layers,** the prediction network and
  joint in float16.
- **CPU graphs** in addition to GPU graphs, or **GPU only**.

## Decision

- Ship float16, 8-bit (the default) and 4-bit for both models; float32 is exported for the
  exactness checks against NeMo ([REC-0013](REC-0013-parakeet-graphs.md)), not shipped.
- GPU graphs only: requested for this implementation, and MLX's quantized CPU kernels are
  about 40× slower on encoder-shaped inputs
  ([MLX-L-0005](https://github.com/atahanyorganci/transcribe/blob/152116769ad9842e1757dc4cabb0f49331e54065/packages/mlx/docs/lessons/MLX-L-0005-quantized-cpu.md)).

## Consequences

- Parakeet needs a GPU (every Apple silicon Mac has one); `AnyModel` refuses the CPU for it.
- 8-bit isn't faster than float16 (the encoder is compute-bound); it is half the size.
- 20 utterances can't resolve differences below about 1 pp
  ([REC-0005](REC-0005-test-budget.md)); 4-bit's ±0.20 pp is within that.
- 8-bit packages are larger than FluidVoice's Core ML files (v3: 653 MiB against 461 MiB;
  v2: 635 against 443).

## Evidence

WER on LibriSpeech test-clean, 20 seeded utterances, against NeMo float32 on the same audio:

| Package | v2 WER | Δ vs NeMo [95 % CI] | v3 WER | Δ vs NeMo [95 % CI] |
|---|---|---|---|---|
| NeMo float32 | 1.40 % | — | 1.80 % | — |
| float32 | 1.40 % | +0.00 pp | 1.80 % | +0.00 pp |
| f16 | 1.40 % | +0.00 pp | 1.80 % | +0.00 pp |
| q8 | 1.40 % | +0.00 pp | 1.80 % | +0.00 pp |
| q4 | 1.60 % | +0.20 pp [+0.00, +0.64] | 1.60 % | −0.20 pp [−0.66, +0.00] |

Every f16, q8 and q4 export also transcribed JFK and the 62 s clip at 0 % WER against NeMo;
q8 on the 62 s clip with timestamps had NeMo's WER and segments (median boundary difference
0.00 s).

`examples/bench.rs`, Apple M4 (10-core GPU), 16 GB, MLX 0.32.3, fastest of two runs (JFK
11 s; long clip 62 s; encoder ms per chunk averaged over both clips):

| Package | Size MiB | Load s | Encoder peak above weights | Decoder peak | Encoder ms | Decoder ms/token | JFK s | Long clip s |
|---|---|---|---|---|---|---|---|---|
| v2 float32 | 2,360 | 6.81 (cold) | +661 MiB | +28 | 435 | 0.47 | 0.14 | 0.90 |
| v2 f16 | 1,182 | 3.23 | +358 | +15 | 338 | 0.28 | 0.11 | 0.67 |
| v2 q8 | 639 | 1.14 | +358 | +15 | 357 | 0.28 | 0.11 | 0.71 |
| v2 q4 | 349 | 1.00 | +372 | +12 | 357 | 0.29 | 0.11 | 0.71 |
| v3 float32 | 2,395 | 2.04 | +661 | +28 | 434 | 0.72 | 0.15 | 0.96 |
| v3 f16 | 1,200 | 1.33 | +357 | +14 | 338 | 0.42 | 0.11 | 0.70 |
| v3 q8 | 656 | 1.14 | +358 | +15 | 357 | 0.41 | 0.12 | 0.74 |
| v3 q4 | 366 | 1.01 | +372 | +12 | 358 | 0.41 | 0.12 | 0.74 |
| *whisper-large-v3-turbo-q8* | 829 | 1.92 | +176 | +70 | 536 | 3.30 | 0.57 | 2.41 |
