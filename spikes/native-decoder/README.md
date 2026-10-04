# Spike: a native int8 decoder step for Parakeet TDT

Evidence for [REC-0030](../../docs/decisions/REC-0030-native-decoder.md). Core ML runs the
transducer decoder step (prediction network and joint) on the CPU, where it reads ~24 MB of
float16 weights per call, more than the performance cluster's 16 MB L2 cache
([COREML-L-0001](../../packages/coreml/docs/lessons/COREML-L-0001-cpu-weights.md)). The
spike runs the same step natively with int8 weights (12.3 MB) and compares it with the
package's Core ML decoder on the package's own encoder output.

## Files

- `src/main.rs` (`native-decoder-spike`): reads the decoder's float16 weights from the
  compiled Core ML model (`model.mil` constant names and `weights/weight.bin` blob offsets),
  runs the package's front end and encoder on each clip, then greedy TDT decoding three
  ways, interleaved, fastest of N runs per clip:
  - **Core ML**: the package's decoder, one call per step with `predict_into`, as
    `packages/model-darwin/src/parakeet/model.rs` runs it;
  - **int8**: per-row symmetric int8 weights; activations quantized per vector at every
    product; NEON dot products (`vdotq_s32`, 4 rows × 2 accumulators); the LSTM
    nonlinearities with vForce `vvtanhf` (σ(x) = (1 + tanh(x / 2)) / 2); the prediction
    network runs once per emitted token (a blank leaves its input, so its output, unchanged);
    `--exact-durations` computes the duration logits (the joint's last rows) in float32 from
    the unquantized joint input;
  - **float32**: the same step with float32 weights through Accelerate's `cblas_sgemv`.

  Prints per clip the steps, tokens, the three decoding times, and whether the token
  sequences agree (`same`; `timing` when only a token's frame or duration differs; else the
  token edits). `--dump FILE` writes every clip's token ids.
- `wer.py`: word error rates of a `--dump` on the `dictation` set (LibriSpeech-20), scored as
  `transcribe-eval` scores packages.

Only Parakeet TDT packages with `coreml_version` 2 (the decoder returns logits). Build and
run outside the workspace (not a member):

```sh
cd spikes/native-decoder && cargo build --release && cd ../..
spikes/native-decoder/target/release/native-decoder-spike models/parakeet-tdt-0.6b-v3 \
    testdata/jfk.wav testdata/dictation --runs 5 --exact-durations --dump /tmp/v3.json
.venv/bin/python spikes/native-decoder/wer.py models/parakeet-tdt-0.6b-v3 /tmp/v3.json
```

## Results (2026-10-03)

Apple M4 (10-core GPU, 16-core Neural Engine, P-cluster L2 16 MB), 16 GB, macOS 27.0.1.
JFK and the 20 dictation clips (21 clips), the package's encoder output, fastest of 5
interleaved runs per clip, summed:

| Package | Weights read per step | Core ML | int8 (prediction network / joint) | float32 (Accelerate) |
|---|---|---|---|---|
| Parakeet TDT v3 | 24.4 MB float16; int8 12.3 MB | 335.2 ms (311 µs/step) | 149.5 ms (139 µs/step; 76.0 / 60.7) | 699.6 ms (650 µs/step) |
| Parakeet TDT v2 | 15.2 MB float16; int8 7.7 MB | 151.3 ms (136 µs/step) | 90.2 ms (81 µs/step; 78.6 / 9.5) | 437.2 ms (392 µs/step) |

v3: 1,076 steps, 948 tokens; v2: 1,116 steps, 998 tokens. With all-int8 duration logits the
times are the same (v3 146.4 ms against Core ML's 317.1 in that run; v2 89.1 against 151.2).

Agreement on the 21 clips (token edits / tokens; `same` = identical tokens, frames and
durations):

| Package | Core ML vs float32 | int8 vs float32 | int8, float32 durations, vs float32 |
|---|---|---|---|
| Parakeet TDT v3 | 21/21 same | 7/21 same, 0 edits (durations ±1 frame) | 19/21 same, 0 edits |
| Parakeet TDT v2 | 14/21 same, 4 edits (0.40 %) | 8/21 same, 2 edits (0.20 %) | 19/21 same, 2 edits (0.20 %) |

Word error rate, LibriSpeech-20 (500 words):

| Package | float32 | Core ML | int8 | int8, float32 durations |
|---|---|---|---|---|
| Parakeet TDT v3 | 1.40 % | 1.40 % | 1.40 % | 1.40 % |
| Parakeet TDT v2 | 1.40 % | 1.40 % | 1.60 % | 1.60 % |

- The int8 step is 2.2× (v3) and 1.7× (v2) faster than Core ML's. Float32 weights, natively,
  are 2.1× (v3) and 2.9× (v2) slower than Core ML's float16: the speed is the weights' bytes,
  not Core ML's call overhead.
- Scalar `expf`/`tanhf` for the gates made the prediction network 96 µs per call; vForce
  77 µs.
- Not measured: Nemotron and the realtime EOU model (their encoders are cache-aware and
  streamed; the spike drives Parakeet's offline encoder only), more than one thread, NEON
  float16 weights.
