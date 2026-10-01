# Plan: Whisper parity with FluidVoice

FluidVoice ships six multilingual OpenAI Whisper checkpoints as 8-bit GGUF files and decodes
with segment timestamps (see `PLAN-fluid-voice-models.md` §1–2):

| FluidVoice model | Checkpoint | Q8_0 download |
|---|---|---|
| Whisper Tiny | `tiny` | 43.9 MiB |
| Whisper Base | `base` | ~81 MiB |
| Whisper Small | `small` | ~257 MiB |
| Whisper Medium | `medium` | ~793 MiB |
| Whisper Large Turbo | `large-v3-turbo` | 845 MiB |
| Whisper Large | `large-v3` | 1.55 GiB |

## Status (2026-10-01)

Phases A–D are implemented. Results are below; the optional D5 items 2–4 and the clean
speed benchmark are open.

**A. Every size.** All 10 fp32 checkpoints export and match PyTorch token for token,
without and with timestamps: `tiny`, `base`, `small` and `medium` (each also `.en`),
`large-v3-turbo` and `large-v3`. There were no near-ties. The largest relative encoder error
is 5.3e-4 (turbo); the limit is 1e-3. One bug was fixed: Python calls take at most 1024
keyword arguments, and large-v3 has more weights. `large-v1/v2` are not exported.

**B. Evaluation.** `transcribe-eval` on LibriSpeech-200, greedy, fp32:

| Model | WER, ours | WER, openai-whisper |
|---|---|---|
| tiny | 7.75 % | 7.75 % |
| base | 4.45 % | 4.45 % |
| small | 3.58 % | 3.58 % |

**C. Quantization.** WER change against each size's fp32 package (LibriSpeech-200; large-v3
on the first 20 utterances only):

| Size | fp32 WER | f16 | q8 | q4 | q8 size |
|---|---|---|---|---|---|
| tiny | 7.75 % | +0.00 pp | −0.16 | **+5.52** | 41 MiB |
| base | 4.45 % | +0.05 | +0.08 | **+1.10** | 77 MiB |
| small | 3.58 % | −0.03 | +0.00 | +0.05 | 251 MiB |
| medium | 2.83 % | +0.00 | +0.03 | −0.10 | 782 MiB |
| large-v3-turbo | 2.04 % | +0.05 | +0.08 | +0.18 | 830 MiB |
| large-v3 (20 utt.) | 0.65 % | +0.00 | +0.00 | +0.22 | 1.6 GiB |

- Every size meets the f16 limit (≤ 0.1 pp) and the q8 limit (≤ 0.3 pp).
- q4 is not usable for `tiny`/`base`, and is within noise from `small` up.
- **Defaults:** q8 for every size (FluidVoice ships Q8_0: 845 MiB turbo, 1.55 GiB
  large-v3); q4 is an option for `small` and larger.

**D. Timestamps.**
- **Sampler:** `sample` equals openai-whisper's logit filters and `GreedyDecoder` (token
  and log-probability) on more than 1000 random steps.
- **Window decoding:** timestamped decoding of the reference clip matches PyTorch token for
  token at every size and precision.
- **Rust:** reproduces every reference case on GPU and CPU, including 54 timestamped
  segments of the 4-minute clip.
- **Long-form vs `whisper.transcribe`** on the 4-minute clip:

  | Model | WER, ours | WER, OpenAI | Segments | Median boundary difference |
  |---|---|---|---|---|
  | tiny.en | 2.37 % | 2.37 % | 52 / 52 | — |
  | tiny | 5.84 % | 5.68 % | 54 / 54 | 0.00 s |

  Larger sizes were not run, for time.
- **D5:** item 1 (no-speech skip) is done. Items 2–4 are open.

**Open:**
- **Speed and memory:** see [`PLAN-whisper-large-gpu.md`](PLAN-whisper-large-gpu.md). The
  earlier "5× below the hardware" estimate assumed an M3 Max. The dev machine is an M4
  (120 GB/s), where decoding reaches ~65 % of the bandwidth MLX achieves and the encoder is
  at its compute limit. That plan has the measured problems and the work.
- **Reference flake at 4 bits:** `whisper-base-q4` on the GPU omits one comma, in segment 2
  of the long clip, that the Python reference has. Rust compiles GPU graphs (fused
  kernels), while the Python decoder that writes `reference.json` runs them uncompiled, so
  near-ties can flip. Every fp32/f16/q8 case and every CPU case matches. Fix: write the
  references with compiled graphs for the GPU, or keep per-device references.
- Long-form comparison for `base` and larger.
- `large-v3` quantization on all 200 utterances.

---

We had exported and tested only `tiny` and `tiny.en` (fp32, greedy, no timestamps, fixed
30 s windows). Matching FluidVoice takes four phases, in this order:

| Phase | Result | Depends on | Size |
|---|---|---|---|
| A. Every size | All checkpoints exported, verified and benchmarked in fp32 | none | S |
| B. Evaluation harness | Word error rate (WER) and real-time factor for any package | A | M |
| C. Quantization | fp16, 8-bit and 4-bit packages close to fp32 accuracy | B | M |
| D. Timestamps | Segment timestamps and long audio cut at segment boundaries | A (D4 needs B) | L |

Phase D can start right after A, in parallel with B and C. Its exact-match checks run on
fp32 packages.

---

## Phase A: export and verify every size (fp32)

Goal: `transcribe-export whisper <name>` works for every OpenAI checkpoint, and the Rust tests
reproduce each reference transcript token for token.

### A1. Make the exporter's checks scale with model size
`export/whisper.py::verify` asserts `enc_err < 5e-2`, an absolute bound on the cross-attention
keys. Larger models produce larger activations, so a correct export could fail this check.
- Replace it with a relative error, `max|Δ| / max|ref| < 1e-3`, and print both numbers.
- Keep the exact token match against `whisper.decode` in fp32. If a size fails only on
  tokens, record the first differing step and its logit margin. Allow a mismatch only when
  the top two logits are within 1e-3, and log it as a near-tie, not a bug.

### A2. Export the checkpoints
- **Order:** `base`, `small`, `medium`, `large-v3-turbo`, `large-v3`, then `.en` and
  `large-v1/v2` for completeness.
- **What each size exercises:**
  - `large-v3-turbo`: 128 mel bins, 100 languages (`yue`), special tokens shifted by one, and
    4 decoder layers. This one export covers most of the size-dependent code.
  - `large-v3`: 32 decoder layers, and weights large enough to be split across files (fp32
    is about 6.2 GB, so 4 files of at most 2 GB).
- **Memory:** a large-v3 export holds the PyTorch and MLX copies at once, about 13 GB. That
  fits in 36 GB. Export one checkpoint per process if memory becomes a problem.
- **Speed:** the PyTorch reference decode runs on the CPU, which is slow but only happens
  once.

### A3. Rust tests for big models
- The tests load every package in `models/`, so `large-v3` would make each `cargo test` load
  6 GB.
- Add a `TRANSCRIBE_TEST_MODELS` environment variable: a comma-separated list of package
  names or globs, defaulting to `whisper-tiny*`. Set it to `*` to test everything.
- Report the packages that were skipped.

### A4. Benchmark every size
- **Script:** `docs/benchmarks/<date>-whisper-sizes.md`, written by a script
  (`transcribe-bench` or `examples/bench.rs`).
- **Columns:** package size, peak memory, cold load, warm load, encoder ms per window,
  decoder ms per token, and real-time factor on the JFK clip and on a 2-minute clip, for
  GPU and CPU.
- **Optional baseline:** run whisper.cpp from nixpkgs with `ggml-*-q8_0.bin` on the same
  clips. It uses the same ggml engine as FluidVoice's transcribe.cpp.

**Done when:** every listed checkpoint exports with checks passing,
`TRANSCRIBE_TEST_MODELS='*' cargo test` passes on GPU and CPU, and the benchmark table is
committed. Record any per-size fixes in `PLAN-fluid-voice-models.md` §4.5.

---

## Phase B: evaluation harness

Goal: one command reports WER and real-time factor for any package, so quantization and
long-form decoding can be judged by accuracy rather than exact token matches. This is phase
1's "word-error-rate harness" in the main plan.

### B1. Datasets, downloaded to `testdata/` (gitignored)
- **LibriSpeech `test-clean`:** English, read speech, 2,620 utterances, with references.
  - Default run: a fixed subset of 200 utterances chosen by seeded sampling.
  - `--full` runs everything.
- **Long-form clip:** `testdata/librispeech-long.wav`, made by joining one chapter's
  utterances (about 3–5 minutes, with references). Phase D uses it.
- **Optional multilingual set:** FLEURS, about 50 utterances per language for de, fr, es,
  ja and tr, to check language detection and accuracy outside English.

### B2. `transcribe_model_mlx.eval` and the `transcribe-eval` CLI
```
transcribe-eval models/whisper-small models/whisper-small-q8 --set librispeech-200 [--device gpu]
```
- **Runs packages:** loads a package with `package.load_graphs`, and decodes with the
  Python copy of the Rust decoder (`greedy`, later the timestamp decoder). The Rust decoder
  is held to this copy token for token by the `reference.json` tests.
- **Text normalization:** `whisper.normalizers.EnglishTextNormalizer` for English and
  `BasicTextNormalizer` for other languages.
- **WER library:** `jiwer` (Apache-2.0), as a dev dependency.
- **Output:**
  - a table on the terminal: WER, substitutions/deletions/insertions, real-time factor,
    tokens/s;
  - a JSON report in `docs/benchmarks/eval/` with per-utterance hypotheses, so runs can be
    compared.
- **Comparison:** `--baseline <package>` reports each package's WER change against the
  baseline, with a bootstrap 95 % confidence interval.

### B3. Tests
- A unit test of the WER computation and text normalization on fixed strings.
- A smoke test on 3 utterances of whisper-tiny, skipped when the dataset is missing.

**Done when:** `transcribe-eval --reference` runs `openai-whisper` itself (PyTorch, greedy, same
utterances and normalizer). On LibriSpeech-200, our fp32 packages of `tiny`, `base` and `small`
must be within 0.1 pp of it. OpenAI's published WERs use beam search with temperature
fallback, so they are only a sanity check.

---

## Phase C: quantization

Goal: packages in fp16, 8-bit and 4-bit, chosen at export time, with sizes like FluidVoice's
and no meaningful loss in accuracy.

Already checked: graphs using quantized matrix multiplies and quantized embedding lookups
(`mx.quantized_matmul`, `mx.dequantize` on gathered rows) export and import with the weights
passed as keyword arguments.

### C1. Model (`models/whisper.py`)
- **Compute dtype:** add a `dtype` (float32/float16/bfloat16).
  - The log-mel front end stays float32: power values overflow float16.
  - The front end's output is cast to `dtype`.
  - Logits are cast back to float32 in the graph, so the host-side bias add and
    `to_vec::<f32>` stay as they are.
- **Quantized linears:** `_linear(p, prefix, x)` uses `quantized_matmul` when
  `p[prefix + ".scales"]` exists, and a plain matrix multiply otherwise.
- **Quantized token embedding:**
  - lookup: `dequantize(w[tok], scales[tok], biases[tok])`;
  - output projection: `quantized_matmul(x, w, scales, biases, transpose=True)`.
- **Never quantized:** conv kernels (`conv1` has n_mels input channels, which is not a
  multiple of the group size), layer norms, biases, positional embeddings, mel filters.

### C2. Exporter (`export/whisper.py`, CLI)
- **Flags:** `--dtype {float32,float16,bfloat16}` (default float16 when quantizing, float32
  otherwise), `--bits {4,8}`, `--group-size {32,64,128}` (default 64), and
  `--keep-embedding` to leave the token embedding unquantized.
- **Quantizing:** `mx.quantize(w, group_size, bits, mode="affine")` turns `<name>.weight`
  into `<name>.weight` (packed uint32), `<name>.scales` and `<name>.biases`, the layout
  `mlx.nn.QuantizedLinear` uses. Every Whisper width (384, 512, 768, 1024, 1280) is a
  multiple of 64.
- **Package names:** `whisper-<name>` (fp32), `whisper-<name>-f16`, `whisper-<name>-q8`,
  `whisper-<name>-q4`.
- **Manifest:**
  - `weights.dtype` becomes the declared compute dtype (the writer takes it explicitly
    instead of inferring one dtype from all float tensors, since mel filters stay fp32);
  - `weights.quantization` = `{bits, group_size, mode: "affine"}`.
  - Update `docs/model-format.md` to match.
- **Whisper config:** add `"dtype": "<compute dtype>"` so the Rust side creates its caches in
  that dtype.

### C3. Checks
- **Accuracy:** an exact token match with PyTorch fp32 can no longer be expected.
  - The exporter compares the quantized package's JFK transcript with the fp32 MLX package's
    and prints the WER.
  - Release thresholds come from `transcribe-eval --baseline whisper-<name>` on
    LibriSpeech-200:
    - fp16: WER change ≤ 0.1 pp;
    - q8: ≤ 0.3 pp;
    - q4: reported only (expected to hurt `tiny`/`base`; may be fine for `large-v3-turbo`).
- **Rust regression:** `reference.json` now records the transcript the exported graphs
  produce in Python (the copy of the Rust decoder). Rust runs the same graphs on the same MLX
  build, so it must still match token for token.

### C4. Rust (`transcribe-model-darwin`)
- Parse dtype names (`"float16"` → `Dtype::F16`, etc.) in `transcribe-mlx`.
- `Model::empty_cache` uses `config.dtype` (default float32 for old fp32 packages). Cross
  K/V already come from the encoder graph in the right dtype.
- No other changes: logits are float32, and the weights are opaque arrays bound to the
  graphs.

### C5. Benchmark and pick defaults
- **Estimated q8 sizes** (about 1.06 bytes per parameter, i.e. 8 bits plus scales and
  biases):

  | Checkpoint | q8 | FluidVoice Q8_0 |
  |---|---|---|
  | `large-v3-turbo` | ~0.86 GB | 845 MiB |
  | `large-v3` | ~1.65 GB | 1.55 GiB |

- **Measure:** size, memory, decode speed (quantized matrix multiplies cut memory traffic,
  which limits decoding) and WER for each checkpoint in f16/q8/q4.
- **Choose the shipped default per size.** Expected: q8 for `medium` and up, f16 or q8 for
  smaller sizes.

**Done when:** f16/q8/q4 packages of every Phase A size pass the WER thresholds, Rust
reproduces their references, and the defaults are written down.

---

## Phase D: timestamps and long-form decoding

Goal: real segment start and end times, and long audio cut at segment boundaries instead of
every 30 s. This matches `whisper.transcribe` with greedy decoding and is what FluidVoice
asks of transcribe.cpp (`timestamps: .segment`).

### D1. Timestamp rules as an exported `sampler` graph
OpenAI's `ApplyTimestampRules` decides each next token from the tokens produced so far:
- `<|notimestamps|>` is always suppressed.
- Timestamps come in pairs:
  - after a single timestamp, the next token must be a timestamp or EOT;
  - after two timestamps in a row (or a single timestamp as the first token), the next
    token must be text or EOT.
- Timestamps never go backwards: tokens below the last timestamp are suppressed, and below
  last+1 unless the last token closed a segment.
- At the first step only timestamps are allowed, and none later than
  `max_initial_timestamp` = 1.0 s (index 50).
- If the probabilities of all timestamp tokens added together (logsumexp of log-softmax)
  exceed the best text token's, a timestamp is forced.

Today greedy decoding runs on the GPU and the next step is scheduled before the current
token is read back (`async_eval`). Checking these rules on the CPU would mean reading every
step's logits back first, which removes that overlap.

Plan: write the rules as MLX operations in `models/whisper.py`:
```
sample(logits[1,1,V] f32, suppress[V] f32, step[1] i32, last[1] i32, penultimate[1] i32, last_ts[1] i32)
  -> (token[1,1] i32, last, penultimate, last_ts)
```
- The state is a few small arrays that stay on the GPU. The graph is exported per device
  like the encoder and decoder. With timestamps off it reduces to today's bias add and
  argmax.
- **Testing:** check `sample` against `ApplyTimestampRules.apply` and `SuppressTokens`/
  `SuppressBlank` on thousands of random logits and token histories. Include edge cases:
  first step, after a pair, EOT, and the last allowed timestamp. Token IDs come from
  `config.json` (`timestamp_begin`, `eot`, `no_timestamps`), so the shifted IDs of
  large-v3 are covered.
- **Fallback if this gets awkward in MLX:** check the rules on the CPU, read the logits back
  each step, and lose the overlap (expected cost 10–25 % on the GPU). Decide after
  measuring.

### D2. Timestamps within one window
- **Python:** `greedy(..., timestamps=True)` builds the prompt
  `[sot, lang, task]` (no `<|notimestamps|>`) and applies `sample`. For every Phase A size,
  check it token for token against `whisper.decode(without_timestamps=False)` on JFK. Store
  the result in `reference.json` (a `timestamps` section with tokens and segments).
- **Splitting tokens into segments:** split where two timestamps appear in a row. Each
  segment's start and end are
  `window_offset + (token - timestamp_begin) × 0.02 s`. The text excludes timestamp tokens.

### D3. Long audio (the seek loop)
Port the seek logic of `whisper.transcribe` with greedy decoding:
- Encode the 30 s window starting at `seek`, padding with zeros at the end of the audio.
- If the window ends with a single timestamp, the segment is complete: advance by the whole
  window.
- Otherwise advance to the last complete segment's end timestamp, and re-decode the
  unfinished speech in the next window.
- If the window has no timestamp pairs, use the last timestamp, or the whole window if
  there are none.

Known difference from OpenAI's `whisper.transcribe`: it computes the mel spectrogram once
over the whole file, so its normalization clamp uses the file's maximum. Our encoder
computes it per window. Transcripts will differ slightly on some windows, so D4 checks WER
and segment times instead of exact tokens. Passing the clamp value to the encoder as an
input would remove the difference if it matters.

### D4. Rust (`transcribe-core`, `transcribe-model-darwin`)
- **`transcribe-core`:** add `TranscribeOptions::timestamps: bool`, default `true`. When
  false, keep today's behaviour (`<|notimestamps|>`, fixed windows).
- **`Whisper::transcribe`:** run the seek loop. Each `Segment` gets its real start, end,
  text and tokens.
- **Overlap:** keep scheduling the next step before reading the current token, using the
  `sample` graph from D1.
- **Tests:**
  - the `timestamps` section of `reference.json` token for token;
  - on `librispeech-long.wav`: segments are monotonic and non-overlapping, they cover the
    speech, and the WER is within 0.5 pp of `whisper.transcribe` (temperature 0,
    `condition_on_previous_text=False`);
  - median boundary difference from OpenAI's segment times ≤ 0.1 s;
  - add the old fixed-window test (JFK repeated 4×, 44 s) back in timestamp mode.

### D5. Optional follow-ups, in order of value
1. **No-speech check:** add `no_speech_prob` (softmax at `<|nospeech|>` on the first
   decoder step), and skip the window above 0.6 when the text is weak, as OpenAI does.
2. **Conditioning on the previous window:** a `<|startofprev|>` prompt with up to 223
   previous tokens. Fed one token at a time that costs up to 0.3 s per window, so add a
   `decoder_prefill` graph that handles the whole prompt in one call (fixed maximum length,
   with a mask).
3. **Temperature fallback:** retry the window when the compression ratio is above 2.4 or
   the average log-probability is below −1.0. This needs sampling instead of argmax, a
   seed, and cost per retry.
4. **Word timestamps:** cross-attention alignment heads plus dynamic time warping. Larger
   work; only needed for word-level features.

**Done when:** timestamped transcripts match OpenAI's on JFK for every size and pass the
long-form WER and boundary checks; `Segment` times are real in Rust; GPU speed in timestamp
mode is within 10 % of the current greedy loop.

---

## Changes by package

| Package | A | B | C | D |
|---|---|---|---|---|
| `transcribe-model-mlx` | `verify` tolerance, benchmark script | `eval/`, `transcribe-eval`, datasets | dtype/quantized model, CLI flags, writer `dtype` | `sample` graph, timestamp `greedy`, seek loop, reference format |
| `transcribe-model-darwin` | `TRANSCRIBE_TEST_MODELS` | none | cache dtype from config | seek loop, `sample` graph, segments |
| `transcribe-mlx` | none | none | dtype names | possibly more ops if the fallback is used |
| `transcribe-core` | none | none | none | `TranscribeOptions::timestamps` |
| docs | sizes benchmark | eval reports | `model-format.md` quantization | Whisper section of `model-format.md` (graphs, reference) |

## Risks

- **Numerics at large sizes (A):** exact token matches with PyTorch may fail on near-ties.
  Mitigation: compare by relative error, flag near-ties, and fall back to WER checks.
- **4-bit accuracy (C):** can hurt small models badly. Ship it only where `transcribe-eval`
  says it's fine.
- **Timestamp rules on the GPU (D1):** the conditional rules may be awkward as MLX
  operations. The CPU fallback costs some speed but is simple.
- **Long-form differences (D3):** per-window mel normalization and window-edge padding
  differ from OpenAI. Judge by WER and boundaries, not exact tokens.
- **Package-format changes:** `weights.dtype` changes meaning and Whisper's config gains
  `dtype`. Both are additive: old fp32 packages keep loading, because the cache dtype
  defaults to float32.
