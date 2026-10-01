# Spike: Parakeet TDT v3 on Core ML (Neural Engine) vs MLX (GPU)

Issue #8, evidence for [REC-0011](../../docs/decisions/REC-0011-coreml-route.md). Compares
FluidVoice's default model as FluidVoice runs it — FluidAudio's Core ML conversion
(`FluidInference/parakeet-tdt-0.6b-v3-coreml` at `7dd20fe`: `Preprocessor`, `Encoder`,
`Decoder`, `JointDecision`; encoder float16 with 6-bit palettized weights, 437 MB) through
FluidAudio `09c23cc` with its default compute units (preprocessor on the CPU, the rest
`.cpuAndNeuralEngine`) — with our MLX packages on the GPU (`parakeet-tdt-0.6b-v3-*`, REC-0013).

## Files

- `Package.swift`, `Sources/ParakeetCoreMLBench/Bench.swift`: loads FluidAudio's models once,
  then per file one warm-up and N timed transcriptions (fastest counts, as
  `examples/bench.rs`); `--loop SECONDS` for power measurements. Build outside the Nix shell
  (it overrides the SDK): `env -u DEVELOPER_DIR -u SDKROOT swift build -c release`.
- `components.py`: encoder and decoding step per Core ML compute unit against MLX, on 15 s of
  audio (FluidAudio's window). `uv run --with coremltools==9.0 python spikes/coreml-parakeet/components.py <coreml-dir> models/parakeet-tdt-0.6b-v3-f16 models/parakeet-tdt-0.6b-v3-q8`
- `power.py`: power and energy per transcription with `powermetrics` (needs passwordless
  `sudo`), against `examples/bench.rs --loop`.

Model download: `huggingface_hub.snapshot_download("FluidInference/parakeet-tdt-0.6b-v3-coreml",
revision="7dd20fe6b1797d35f5e3307e8b1732d9a178edfe", allow_patterns=[…the four .mlmodelc,
*.json])`.

## Results (2026-10-01)

Apple M4 (10-core GPU, 16-core Neural Engine), 16 GB, macOS 27.0.1, on AC power; MLX 0.32.3,
coremltools 9.0. JFK is 11 s; the long clip 62 s (LibriSpeech, one chapter).

**Accuracy**, LibriSpeech test-clean, 20 seeded utterances (2 longer than 15 s):

| | WER | Δ vs NeMo float32 [95 % CI] | transcripts identical to NeMo |
|---|---|---|---|
| NeMo float32 (reference) | 1.80 % | — | — |
| Core ML, Neural Engine (FluidAudio) | 1.20 % | −0.60 pp [−1.58, +0.25] | 5 / 20 |
| MLX q8 (GPU) | 1.80 % | +0.00 pp | — (float32: 20 / 20) |

Core ML's differences are mostly punctuation and capitalization (a dropped final period in
several) and a few spellings; within the noise of 20 utterances.

**End to end**, fastest of 5 after a warm-up:

| | load | JFK | 62 s clip |
|---|---|---|---|
| Core ML, Neural Engine (FluidAudio, Swift) | 0.07–0.09 s (12.6 s on the first load) | **47 ms** | **307 ms** |
| MLX f16 (GPU, Rust) | 1.38 s | 113 ms | 705 ms |
| MLX q8 (GPU, Rust) | 1.13 s | 114 ms | 742 ms |

**Components**, 15 s of audio, median after warm-up (Python; Core ML steps include two
`predict` calls):

| | features + encoder | one decoding step | load in this process |
|---|---|---|---|
| Core ML, Neural Engine | **27.2 ms** (1.2 preprocessor on the CPU + 26.0) | 0.54 ms | 12.3 s |
| Core ML, GPU | 83.6 ms | 0.50 ms | 4.5 s |
| Core ML, CPU | 99.0 ms | 0.50 ms | 1.4 s |
| Core ML, all units | 27.2 ms | 0.60 ms | 14.1 s |
| MLX f16 (GPU) | 93.2 ms | **0.33 ms** | 0.83 s |
| MLX q8 (GPU) | 94.7 ms | **0.33 ms** | 0.61 s |

**Power**, sustained transcription for 40 s, 25 one-second `powermetrics` samples; idle 0.90 W
(CPU 0.84, GPU 0.06, ANE 0.00):

| | ms per transcription | CPU W | GPU W | ANE W | total W | J per transcription | J above idle |
|---|---|---|---|---|---|---|---|
| Core ML, Neural Engine, JFK | 48 | 3.72 | 0.06 | 2.89 | 6.67 | **0.32** | 0.28 |
| MLX q8 (GPU), JFK | 115 | 1.65 | 15.95 | 0.00 | 17.60 | 2.03 | 1.93 |
| Core ML, Neural Engine, 62 s | 310 | 4.68 | 0.06 | 2.41 | 7.15 | **2.21** | 1.93 |
| MLX q8 (GPU), 62 s | 744 | 1.56 | 20.00 | 0.00 | 24.24 | 18.03 | 17.36 |

## Reading

- The whole difference is the encoder on the Neural Engine: 3.4× faster than MLX's GPU
  encoder. Core ML's own GPU encoder is only 11 % faster than MLX's (as in the 2026-10-01
  Whisper study, 15 %); decoding steps are 1.6× faster in MLX.
- End to end the Neural Engine is 2.4× faster and uses 6–8× less energy per transcription.
- Weight precision isn't the reason: MLX f16 and q8 encoders take the same time (compute-bound).
- The Neural Engine compilation (12.3–12.6 s for this model) is cached per executable: the
  CLI, the harness and Python each paid it on their first load
  ([REC-L-0004](../../docs/lessons/REC-L-0004-ane-compile-cache.md)).
- Not measured: memory (the Neural Engine's memory isn't in the process's footprint),
  our own Core ML conversion (FluidAudio's is not NeMo-exact), other Macs.
