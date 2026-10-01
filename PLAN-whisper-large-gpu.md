# Plan: large-v3 and large-v3-turbo on the GPU (speed and memory)

Scope:
- **Packages:** `whisper-large-v3` and `whisper-large-v3-turbo`, in f16, q8 and q4 (fp32 is
  measured but won't ship).
- **Device:** MLX on the GPU, through `transcribe-model-darwin`.
- **Machine:** this repository's dev machine, an **Apple M4** (10-core GPU, 16 GiB, 120 GB/s
  memory bandwidth). The M3 Max in `docs/benchmarks/2026-10-01-*` is a different machine,
  so don't compare those numbers directly.
- **Time limit:** every benchmark and test run must finish within 10 minutes.

## Status (implemented)

Results on the M4 GPU, `examples/bench.rs`, two runs, the faster counting. JFK is 11 s; the
long clip is 62 s, three windows. "Peak" is the higher of the encoder and decoder peaks
above the weights.

| Package | JFK | 62 s clip | Decoder ms/token | Peak above weights | Buffer cache afterwards |
|---|---|---|---|---|---|
| large-v3-q8 | 1.59 → **0.98 s** | 7.6 → **5.9 s** | 24.0 → 18.2 | 780 → **473 MiB** | 1189 → 128 MiB |
| large-v3-q4 | 1.44 → 0.87 s | 6.6 → 5.0 s | 19.3 → 14.0 | 843 → 473 | → 129 |
| large-v3-f16 | 1.84 → 1.17 s | 9.4 → 7.6 s | 33.0 → 26.5 | 623 → 473 | 783 → 129 |
| turbo-q8 | 0.84 → **0.61 s** | 3.0 → **2.5 s** | 4.0 → 3.3 | 668 → **175 MiB** | 740 → 130 |
| turbo-q4 | 0.81 → 0.57 s | 2.9 → 2.3 s | 3.2 → 2.5 | 748 → 177 | → 128 |
| turbo-f16 | 0.85 → 0.59 s | 3.3 → 2.7 s | 5.7 → 4.9 | 510 → 191 | → 128 |

- **W0:** `transcribe-profile`, and memory by phase in `bench` (`WhisperOptions::track_memory`).
- **W1:** per-layer caches updated in place with `slice_update` (MLX reuses the memory): a
  step's transient memory fell from a full cache copy (70 MiB) to +47 MiB, and the step
  takes 4.6 ms less.
- **W2:** the prompt is decoded in one 4-token call, and language detection and the
  no-speech probability come from it.
- **W3:** fused `attn.qkv` and `cross_attn.kv`, and `addmm` for biases. Quantized
  matrix–vector products already reach ~91 GB/s, so S2 was kernel overhead, not slow
  quantized kernels.
- **W4:**
  - **Encoder spike:** the cause is MLX's command buffers, not attention. Attention over
    1500 × 1500 doesn't write out the score matrix (+4 MiB), but buffers are released only
    when their command buffer completes. `runtime::limit_command_buffers(10)` lowers the
    encoder peak by ~300 MiB at the same speed.
  - **Buffer cache:** `cache_limit` (128 MiB) bounds it with no speed cost (a limit of 0
    costs 24 %), and `Whisper::release_memory()` returns it.
  - **M2:** not real. The extra cross K/V memory was Python holding references until
    garbage collection.
- **W5:** 10/20/30 s encoder lengths, with short windows on by default.
  - **Accuracy, 20 utterances:** WER changes −1.00 pp (large-v3-q8, f16), −0.40 pp
    (large-v3-q4, turbo-q8). The 30 s window's deletions disappear.
  - **Long clip with timestamps:** same WER, and boundaries within 0.00 s.
  - **Speed:** the Python decoder's real-time factor halves on short clips.
  - **Cost:** warming up three encoder lengths adds ~1.5 s to loading.
- **W6:** quantized exports are GPU-only by default. fp32 is still exported for exactness
  checks against PyTorch, but not shipped.

**Not reached:**
- **Decoder:** ≤ 15 ms per token for large-v3-q8 (18.2; q4 manages 14.0) and ≤ 3 ms for
  turbo-q8 (3.3). About 5 ms per large-v3 step is overhead from ~600 small kernels.
- **large-v3 peak:** ≤ 350 MiB (473, of which 234 MiB is the cross K/V the decoder needs).
- **JFK:** 0.98 s for large-v3-q8 and 0.61 s for turbo-q8 against the "with W5" targets
  of 0.7 and 0.45 s. JFK is 11 s, so it is encoded at 20 s; a 15 s length would help clips
  just over 10 s.

## 1. What this machine can do

Measured with MLX 0.32.3 (random weights, real shapes, GPU idle apart from the desktop):

| Kernel | Achieved | Share of the hardware |
|---|---|---|
| Matrix–vector, one 839 MB weight (fp32 or f16) | **95 GB/s** | ~80 % of 120 GB/s |
| The same weight split into 32 matrices | 95 GB/s | no per-kernel penalty |
| Matrix multiply 4096³ | 3.1 TFLOPS fp32, **3.6 TFLOPS f16** | ~80 % |
| `[1500, 1280] @ W.T` (encoder shape) | 2.8–3.4 TFLOPS | `W.T` view ≈ contiguous |
| Same with q8 weights | 2.8–3.2 TFLOPS | quantization saves no compute |

From these, the best possible times are:
- **Decoder step:** bytes read ÷ 95 GB/s.
- **Encoder window:** FLOPs ÷ ~3.4 TFLOPS. One large-v3 encoder window, including the
  cross-attention K/V projections, is ≈ 2.6 TFLOP. That makes ≈ 0.75 s the limit, the same
  for turbo (it has the same encoder) and the same for every precision.

## 2. Baseline

Rust, `examples/bench.rs`, GPU, compiled graphs:

| Package | Weights MiB | Peak MiB | Encoder ms/window | Decoder ms/token | JFK 11 s | Long 62 s |
|---|---|---|---|---|---|---|
| large-v3 (fp32) | 5889 | 7135 | 983 | 63.8 | 3.17 s | 16.7 s |
| large-v3-f16 | 2945 | 3568 | 769 | 33.0 | 1.84 s | 9.4 s |
| large-v3-q8 | 1585 | 2366 | 810 | 24.0 | 1.59 s | 7.6 s |
| large-v3-q4 | 854 | 1697 | 807 | 19.3 | 1.44 s | 6.6 s |
| turbo (fp32) | 3087 | 4090 | 873 | 10.6 | 1.19 s | 4.9 s |
| turbo-f16 | 1543 | 2054 | 686 | 5.7 | 0.85 s | 3.3 s |
| turbo-q8 | 833 | 1502 | 721 | 4.0 | 0.84 s | 3.0 s |
| turbo-q4 | 452 | 1200 | 719 | 3.2 | 0.81 s | 2.9 s |

**Decoder step, large-v3, by part (32 layers):**

| Part | fp32 | f16 |
|---|---|---|
| Linear layers (weights at 95 GB/s) | 31.0 ms | 16.6 ms |
| Logits (`x @ E.T`, 52k × 1280) | 3.0 ms | 1.6 ms |
| Cross-attention over 1500 frames | 4.5 ms | 1.9 ms |
| **Self-attention cache rewrite** (`where` + `stack`) | **9.3 ms** | **4.8 ms** |
| Self-attention over 448 slots (16 slots: 0.3 ms) | 0.5 ms | 0.5 ms |
| Sum of parts | 48 ms | 25 ms |
| Measured step | 58–64 ms | 33 ms |

The remaining 10–15 ms (fp32) or ~8 ms (f16) is the many small kernels: layer norms,
GELU, residual adds and masks.

**Encoder window, large-v3, by part (32 layers):**

| Part | fp32 | f16 |
|---|---|---|
| Attention blocks | 374 ms | 301 ms |
| … of which `sdpa` over 1500 × 1500 | 145 ms | 121 ms |
| MLP blocks | 557 ms | 420 ms |
| Cross K/V projections (64 matrix multiplies) | 107 ms | 88 ms |

**Memory above the weights, by phase** (Python decoder, compiled, 11 s of audio):

| Package | Encoder peak | Kept after the encoder (cross K/V) | Decode peak | MLX buffer cache afterwards |
|---|---|---|---|---|
| large-v3-q8 | +712 MiB | +352 | +129 | 841 MiB |
| turbo-q8 | +521 | +81 | +77 | 581 |
| large-v3-f16 | +623 | +352 | +125 | 783 |

Expected cross K/V sizes in f16: 246 MiB for large-v3 and 31 MiB for turbo.

## 3. Problems found

**Speed**

1. **S1: the decoder rewrites the whole self-attention cache every step.** Each layer does
   `where(write, new, cache[i])` and the results are `stack`ed into a fresh
   `[32, 1, 448, 1280]` array. That is 147 MB (fp32) or 73 MB (f16) of extra traffic per
   step: 15–20 % of a large-v3 f16/q8 step and ~11 % of turbo's.
2. **S2: the quantized decoder doesn't use the bandwidth it saves.** A q8 large-v3 step reads
   ≈ 1.15 GB (0.85 GB of weights plus f16 cross K/V), so it should take ≈ 12 ms. It takes
   24 ms; f16 reads 2.4 GB in 33 ms. Possible causes:
   - quantized matrix–vector efficiency at batch 1 and group size 64;
   - dequantizing on the embedding lookup;
   - more small kernels per layer.
3. **S3: four prompt steps, plus an extra step for language detection.** Every window decodes
   `<|startoftranscript|>`, the language, the task and (without timestamps)
   `<|notimestamps|>` one token at a time. Language detection repeats the first step on its
   own empty cache. That is 3–5 avoidable decoder steps per window: ~100 ms for large-v3-q8,
   ~15 ms for turbo-q8.
4. **S4: the encoder is at the hardware limit, but always encodes 30 s.** Its matrix
   multiplies already run at ~3 TFLOPS, and f16 vs q8 makes no difference. Every window
   costs ≈ 0.75 s even for a 3 s dictation, because Whisper pads its input to 30 s. For
   turbo-q8 the encoder is 86 % of the JFK time (721 of 841 ms). Encoding less audio is the
   only way to make it faster on the GPU.
5. **S5: small-kernel overhead.** About 8–15 ms per large-v3 step is outside the big
   kernels. Fusing Q/K/V into one matrix multiply and keeping elementwise ops inside
   compiled regions reduces the kernel count.

**Memory**

6. **M1: the encoder has a 0.5–0.7 GiB transient peak**, about the same for large-v3 and
   turbo, so it scales with the encoder rather than the decoder. Suspects:
   - `sdpa` over 1500 × 1500 writing out the full attention matrix, 90–180 MB per layer,
     with the softmax copy on top;
   - the 64 per-layer cross K/V results being alive at the same time as their stacked copy
     (≈ +246 MiB for large-v3 f16).
7. **M2: cross K/V stays larger than expected:** +352 MiB against 246 MiB for large-v3, and
   +81 against 31 for turbo.
8. **M3: two copies of the self-attention cache during decoding** (old and new), plus a third
   while the next step is scheduled ahead: +73–147 MiB for large-v3. S1's fix removes this.
9. **M4: MLX's allocator keeps 0.6–0.8 GiB of freed buffers after a transcription.** An app
   would stay at weights + ~0.8 GiB while idle.
10. **M5: fp32 large models don't fit comfortably.** large-v3 fp32 peaks at 7.1 GiB on a
    16 GiB machine and is the slowest variant, and fp32 makes no difference to accuracy.

## 4. Work

Order:
- **W0 first**, so every later step can be measured.
- **W1–W4:** independent decoder and memory fixes.
- **W5:** needs an accuracy decision.
- **W6:** packaging.

Each item ends with the bench and accuracy checks in §5.

### W0: Measurement (½ day)
- **`examples/bench.rs`:**
  - a `--phases` flag that reports MLX active and peak memory after loading, after the
    encoder, during decoding, and as buffer cache afterwards;
  - wall time per phase.
- **Profiling script:** move `/tmp/anatomy.py` into `transcribe_model_mlx/profile.py` as
  `transcribe-profile whisper --dims large-v3|turbo --dtype …`. It times each part with
  random weights (no package needed) and prints achieved GB/s and TFLOPS against the
  ceilings in §1.
- **Noise:** macOS's animated wallpaper and video decoder were using the GPU during these
  measurements. Benchmark with a static wallpaper and nothing else running, and take 3 runs.

### W1: Update the self-attention cache in place (S1, M3; 1 day)
- **Decoder graph:** replace `where` + `stack` with one `slice_update` per layer at `offset`
  into the stacked `[L, 1, 448, D]` cache (`DynamicSliceUpdate`, which can be exported).
  The input cache is then updated in place whenever the caller holds no other reference to
  it (MLX reuses the input's memory):
  - **Rust:** the cache is already moved into `step`; check that scheduling the next step
    early doesn't keep the previous cache alive.
  - **Python:** release the cache before calling.
- **Check:** large-v3 f16 step −4–5 ms; decode peak −73 MiB; references unchanged (the same
  values are written).
- **Expected:**

  | Package | Decoder ms/token |
  |---|---|
  | large-v3-q8 | 24 → ~19 |
  | turbo-q8 | 4.0 → ~3.4 |

### W2: Prompt in one pass and language detection reuse (S3; ½–1 day)
- **Language detection:** take it from the logits of the first prompt step (the same
  `<|startoftranscript|>` step), as the no-speech probability already is. This needs the
  decoder graph to return the logits at position 0, which a prefill graph does.
- **`prefill` graph:** up to 4 prompt tokens in one call, with a `count` input that masks
  the unused positions. It returns the logits at every position and the cache. It replaces
  the 3–4 single-token steps per window.
- **Check:** identical tokens (the same arithmetic per position); `Stats.decode` falls by
  3–5 steps per window.

### W3: Quantized decoder efficiency (S2, S5; 1–2 days)
- **Measure:** batch-1 quantized matrix–vector throughput on M4 for q8 and q4, group sizes
  32/64/128, square (1280²) and MLP (1280 × 5120) shapes. Compare the GB/s with f16.
- **Logits:** embedding lookup (dequantize the gathered row) vs. keeping a separate f16
  output projection. That trades 70 MB of q8 for 133 MB of f16, and spends memory to save
  time only if the quantized projection is the slow part.
- **Q/K/V:** fuse into one `[3D, D]` matrix multiply per layer, and the cross-attention
  query with it where possible. Re-export: the weights are concatenated at export time.
- **Target:** large-v3-q8 ≤ 15 ms/token, turbo-q8 ≤ 3 ms/token. Group sizes must keep the
  WER change ≤ 0.3 pp on `librispeech-20`.

### W4: Encoder and allocator memory (M1, M2, M4; 1 day)
- **Find the transient peak:** measure the peak of `sdpa(1500 × 1500)` alone in f16.
  - If it writes out the attention matrix: check when MLX 0.32 uses its fused attention
    kernel (head dim 64, dtype, mask) and meet those conditions. Otherwise split the queries
    into chunks, e.g. 4 × 375 rows.
- **Cross K/V:** compute all of them in one matrix multiply against weights concatenated at
  export (`[L·2·D, D]`), and return them in a layout the decoder can slice without copying.
  That is one GEMM instead of 64, and no per-layer arrays alongside a stacked copy. Explain
  the +100 MiB found in M2.
- **Allocator:** `WhisperOptions::cache_limit` (wrapping `mlx_set_cache_limit`) plus
  `Whisper::release_memory()` (wrapping `mlx_clear_cache`). By default, release after every
  `transcribe` call. Measure what that costs per window.
- **Targets (peak above the weights):**

  | Package | Now | Target |
  |---|---|---|
  | large-v3-q8 | 780 MiB | ≤ 350 MiB |
  | turbo-q8 | 670 MiB | ≤ 300 MiB |

  Idle memory after a transcription should be ≈ the weights.

### W5: Encode less than 30 s for short audio (S4; 2 days; accuracy decision)
- **Approach:** export encoders for 10, 20 and 30 s (`encoder@1000`, `encoder@2000`,
  `encoder` in the graph set). Each uses the first `n` positional embeddings. The decoder's
  cross-attention reads K/V of matching length (bucketed), like whisper.cpp's `audio_ctx`.
  Windows shorter than a bucket use it, padded to the bucket.
- **Risk:** Whisper was trained on 30 s inputs, and shorter contexts are known to cause
  repeated or hallucinated text and timestamp drift.
  - Accept a bucket only if WER on `librispeech-20` changes by ≤ 0.3 pp. Clips there are
    3–35 s, so every bucket gets used.
  - Also require the long-clip segment boundaries to stay within 0.1 s of the 30 s
    encoder's.
- **Expected:** a 10 s bucket cuts encoder time ~3×, so turbo-q8 on JFK goes 0.84 → ~0.45 s.

### W6: What ships (½ day)
- Stop exporting fp32 for large-v3 and turbo (M5). Ship f16 (reference quality), q8
  (default) and q4. WER changes on 200 utterances, turbo: f16 +0.05, q8 +0.08, q4 +0.18 pp.
- GPU-only graphs for quantized packages: quantized encoders take 161 s per window on the CPU.

## 5. Checks per item

- **Speed and memory:** `bench --phases` on the 8 packages, JFK and the 62 s clip, 3 runs;
  about 3 min.
- **Exactness:** `TRANSCRIBE_TEST_MODELS='whisper-large-v3*'` on the GPU must reproduce the
  references.
  - W1 and W4 must not change tokens.
  - W2 and W3 may change quantized results through rounding; regenerate the references with
    `transcribe-export references`.
- **Accuracy:** for W3 and W5, `transcribe-eval … --set librispeech-20 --baseline <f16 package>`
  (WER change ≤ 0.3 pp), and `--set librispeech-long --timestamps` for W5.
- **Time:** every one of these runs must finish in under 10 minutes.

## 6. Targets (M4, GPU)

| Metric | large-v3-q8 now | target | turbo-q8 now | target |
|---|---|---|---|---|
| Decoder ms/token | 24.0 | ≤ 15 | 4.0 | ≤ 3 |
| Encoder ms per 30 s window | 810 | ≤ 800 (at the hardware limit) | 721 | ≤ 720 |
| Encoder ms for a ≤ 10 s clip (W5) | 810 | ≤ 350 | 721 | ≤ 300 |
| Peak above the weights | 780 MiB | ≤ 350 MiB | 670 MiB | ≤ 300 MiB |
| Idle memory after a transcription | +841 MiB | ≈ 0 | +581 MiB | ≈ 0 |
| JFK (11 s), end to end | 1.59 s | ≤ 1.1 s (≤ 0.7 s with W5) | 0.84 s | ≤ 0.75 s (≤ 0.45 s with W5) |
| 62 s clip, end to end | 7.6 s | ≤ 5.5 s | 3.0 s | ≤ 2.6 s |

## 7. Beyond MLX on the GPU (not in this plan)

The encoder is bound by GPU compute (~3.5 TFLOPS on the M4). The M4's Neural Engine is
rated at about 38 TOPS, and that is why FluidVoice runs its encoders through Core ML.
Moving the Whisper encoder to the Neural Engine and keeping the decoder on MLX would beat
any GPU-side encoder optimization here. That is `PLAN-fluid-voice-models.md` §4.4.
