# Core ML export

How `transcribe-export <architecture> --coreml` (`transcribe_model_mlx.coreml`) turns a
checkpoint into a [Core ML package](../../../../docs/spec/model-package.md#core-ml-packages).
Why Core ML, and why our own conversion: [REC-0011](../../../../docs/decisions/REC-0011-coreml-route.md);
the package contract: [parakeet-package.md](../../../../docs/spec/parakeet-package.md#core-ml-packages),
[whisper-package.md](../../../../docs/spec/whisper-package.md#core-ml-packages).

## Conversion

- **Source:** PyTorch modules that mirror the MLX models (`models.<arch>`) and read the
  reference checkpoint's tensors: openai-whisper's own modules for Whisper's encoder, ports
  for the rest. NeMo's modules don't convert (coremltools fails on their shape arithmetic),
  so Parakeet is ported whole.
- **Tracing:** `torch.export` (static shapes) for stateless models, `torch.jit.trace` for
  the stateful Whisper decoder (coremltools converts states from TorchScript buffers).
  Dimensions are Python constants, not tensor shapes, so traces carry no shape arithmetic.
- **coremltools 9.0**, ML programs, `minimum_deployment_target` macOS 15. One function per
  input length (`audio_<samples>`), combined into a multifunction model that stores shared
  weights once.
- **Precision and compute units:**

  | Model | Compute precision | Weights | Units |
  |---|---|---|---|
  | Front ends (log-mel) | float32 | — | `cpu` (1 ms per 15 s) |
  | Encoders | float16 | `--compression` (default 6-bit palettes) | `ane` |
  | Parakeet decoder step | float16 | float16 | `ane` (0.44 ms from Python; the CPU in float32 takes 0.81 ms) |
  | Whisper decoder | float16 | `--compression` (default 6-bit palettes) | `ane` |

- **Compression** (`--compression`, `coreml.package.compress`) of Whisper's encoder and
  decoder and of Parakeet's encoder; weights below 2,048 values (norms, biases) stay
  float16. The default is `pal6`, which has no package name suffix
  ([REC-0011](../../../../docs/decisions/REC-0011-coreml-route.md)):

  | Name | Weights | Suffix |
  |---|---|---|
  | `pal6` (default) | 6-bit palettes: per tensor, 64 float16 values from k-means, 6-bit indices | none |
  | `int8` | int8, linear symmetric, one scale per output channel | `-int8` |
  | `fp16` | float16 | `-fp16` |

  The k-means is coremltools' own (kmeans1d over the tensor's distinct float16 values,
  deterministic), called through a custom `lut_function` that caches results by tensor
  contents (`KMeansPalettes`): coremltools can't palettize a multifunction model, and
  per-tensor k-means doesn't use its worker processes, so each length's function is
  compressed separately and the cache clusters the shared weights once. Identical compressed
  weights are then stored once in the multifunction model. Per-channel scales (more
  accurate palettes) are not used: they made the Parakeet encoder 14× slower on the Neural
  Engine ([MODEL-MLX-L-0004](../lessons/MODEL-MLX-L-0004-palette-channel-scale.md)).

- **Attention** is written out (matmul, softmax): the Neural Engine fails to compile
  `scaled_dot_product_attention` with a mask that reads a model state
  ([MODEL-MLX-L-0003](../lessons/MODEL-MLX-L-0003-ane-sdpa-state.md)). Masks add −10000.
- **States** (Whisper decoder) are float16 buffers; the self-attention caches are written
  by blending at `offset`, which compiles for the Neural Engine.

## Verification

1. The PyTorch modules against the reference in float32: Parakeet's features within 2e-3
   and encoder output within 1e-3 of its largest value (NeMo); Whisper's log-mel within
   1e-3 and cross keys within 1e-4 (openai-whisper, computed in a child process).
2. The package, run by the Python twin on its recorded compute units, against the
   reference's transcripts by word error rate (at most 10 %; the Neural Engine computes in
   float16, so token-for-token equality isn't expected): JFK, and for Parakeet the
   long-form clip.
3. `reference.json`: the twin's transcripts, which the Rust decoder reproduces token for
   token.

Every export finishes within 10 minutes on an M4 (Parakeet v3: 173 s 6-bit, 106 s int8,
78 s float16; Whisper large-v3: 385 s 6-bit, 222 s int8; verification included). The first load of a package's Neural Engine models
compiles them (10–55 s), [REC-L-0004](../../../../docs/lessons/REC-L-0004-ane-compile-cache.md).
