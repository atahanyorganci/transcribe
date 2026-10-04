# Export

How `transcribe-export whisper|parakeet|nemotron|cohere` turns a checkpoint into a
[model package](../../../../docs/spec/model-package.md) and checks it. The package
contracts: [whisper-package.md](../../../../docs/spec/whisper-package.md),
[parakeet-package.md](../../../../docs/spec/parakeet-package.md),
[nemotron-package.md](../../../../docs/spec/nemotron-package.md),
[cohere-package.md](../../../../docs/spec/cohere-package.md).

## Checkpoints and references

- **Whisper:** OpenAI's checkpoints by name (`tiny.en`, `base`, … `large-v3-turbo`,
  `large-v3`), loaded by openai-whisper (the `whisper` extra) in float32 on the CPU. The
  same model is the reference (`reference.whisper`).
- **Parakeet TDT:** `tdt-0.6b-v2` (English) and `tdt-0.6b-v3` (25 European languages), the
  `.nemo` files of `nvidia/parakeet-tdt-0.6b-v2` / `-v3` on Hugging Face (CC-BY-4.0),
  downloaded to `~/.cache/transcribe/parakeet/` and loaded by NVIDIA NeMo (the `parakeet`
  extra) in float32 on the CPU, the reference
  ([MODELS-0002](../decisions/MODELS-0002-nemo-reference.md), `reference.parakeet`).
  Durations and `max_symbols` come from the checkpoint's decoding configuration, the
  vocabulary from its `tokenizer.vocab` (SentencePiece pieces in id order), languages from
  the model cards, and the punctuation characters from the vocabulary as NeMo's
  `extract_punctuation_from_vocab` finds them.
- **Cache-aware RNN-T** (`transcribe-export nemotron`, `reference.nemotron.CHECKPOINTS`;
  [REC-0019](../../../../docs/decisions/REC-0019-nemotron-offline.md),
  [REC-0021](../../../../docs/decisions/REC-0021-cache-aware-streams.md)): the `.nemo` file,
  downloaded to `~/.cache/transcribe/nemotron/` and loaded by NeMo in float32 on the CPU
  with dither off and the offline attention context (`reference.nemotron.load`; another
  with `set_context`). The vocabulary comes from its `tokenizer.model`, the prompt
  dictionary from its config (plus bare codes for locales without one), language tags,
  `<EOU>` and `<EOB>` from the vocabulary; the package ships the license texts
  (`transcribe_models/licenses/`) and notices the license requires.
  - `3.5-asr-0.6b`: `nvidia/nemotron-3.5-asr-streaming-0.6b` (OpenMDW-1.1): offline
    `[56, 13]`, streams with right contexts 0, 3, 6, 13 (default 3).
  - `realtime-eou-120m`: `nvidia/parakeet_realtime_eou_120m-v1` (NVIDIA Open Model
    License; `LICENSE` and the attribution `NOTICE`): `[70, 1]` offline and streamed; no
    prompt.
- **Cohere Transcribe:** `transcribe-03-2026`, the bfloat16 safetensors of
  `CohereLabs/cohere-transcribe-03-2026` (Apache-2.0, gated with automatic approval),
  loaded by transformers: in bfloat16 for conversion (only the converted model's tensors are
  cast to float32), in float32 with dither off as the reference, in a child process
  (`reference.cohere`, [REC-0020](../../../../docs/decisions/REC-0020-cohere-transcribe.md)).
  The vocabulary is the tokenizer's pieces in id order; prompts, special tokens and
  end-of-text come from the processor.
- **License terms** (`package.Terms`, each exporter's `terms`): every package gets
  `LICENSE`, the license text copied from its publisher (`transcribe_models/licenses/`:
  OpenAI's MIT for Whisper, CC BY 4.0, OpenMDW-1.1, the NVIDIA Open Model License,
  Apache-2.0), and `NOTICE`: the attribution the license asks for ("NVIDIA Parakeet TDT
  0.6B v2/v3"; NVIDIA's "Licensed by NVIDIA Corporation under the NVIDIA Open Model
  License" for Parakeet realtime EOU), the source, and the changes: ported to PyTorch,
  converted to Core ML with the coremltools version, float16, and each model's
  compression ([REC-0022](../../../../docs/decisions/REC-0022-hugging-face.md)).

## Conversion

- **Source:** PyTorch modules that read the reference checkpoint's tensors:
  openai-whisper's own modules for Whisper's encoder and decoder blocks (attention in the
  decoder written out), ports for Parakeet (`parakeet.Frontend`, `Encoder`, whose
  relative-position scores take a form per encoder length,
  [MODELS-0003](../decisions/MODELS-0003-encoder-attention.md)) and the cache-aware models
  (`nemotron.Frontend`, `Encoder` for one window with an attention context, its caches in
  and out and an optional prompt; `Decoder`, the float32 step the checks against NeMo run)
  and Cohere (`cohere.Frontend`, `Encoder` for a segment of layers, the stateful `Decoder`).
  The transducers' decoder steps aren't converted: `native_decoder.write_decoder` quantizes
  NeMo's prediction network and joint into `weights/decoder.safetensors`, which the runtimes
  run natively ([native-decoder.md](../../../../docs/spec/native-decoder.md),
  [REC-0030](../../../../docs/decisions/REC-0030-native-decoder.md)).
  NeMo's modules don't convert: coremltools fails on their shape arithmetic.
- **Tracing:** `torch.export` (static shapes) for stateless models, `torch.jit.trace` for
  the stateful Whisper decoder (coremltools converts states from TorchScript buffers).
  Dimensions are Python constants, not tensor shapes, so traces carry no shape arithmetic.
- **coremltools 9.0**, ML programs, `minimum_deployment_target` macOS 15. One function per
  input length (`audio_<samples>`), combined into a multifunction model that stores shared
  weights once on disk (each loaded function holds its own copy in Neural Engine memory).
  Whisper has 10, 20 and 30 s functions for large-v3 and large-v3-turbo and 30 s for the
  other checkpoints ([REC-0016](../../../../docs/decisions/REC-0016-short-window-models.md));
  Parakeet 5, 10, 15 and 30 s ([REC-0028](../../../../docs/decisions/REC-0028-dictation-buckets.md));
  the cache-aware models windows of 98, 196 and 392 encoder frames with the offline chunk and one window of one chunk per stream context
  (`window_<N>_chunk_<C>`); Cohere 10, 20 and 35 s, with the encoder in four segment models
  of 12 layers. Functions of a multifunction model have no states
  ([MODELS-L-0006](../lessons/MODELS-L-0006-stateful-multifunction.md)): Nemotron's encoder
  takes its caches as inputs and returns them.
- **Precision and compute units:**

  | Model | Compute precision | Weights | Units |
  |---|---|---|---|
  | Front ends (log-mel) | float32 | — | `cpu` (1 ms per 15 s) |
  | Encoders | float16 | `--compression` (default 6-bit palettes) | `ane` |
  | Transducer decoder steps (Parakeet, cache-aware RNN-T) | — | int8 per row, the duration rows float32 (`weights.decoder`) | the runtime's CPU, natively |
  | Cohere decoder (stateful) | float16 | `--compression` | `ane` |
  | Whisper decoder | float16 | `--compression` (default 6-bit palettes) | `ane` |
  | Whisper prompt model (multilingual) | float16 | as the decoder (its palettes) | `ane` |

- **Compression** (`--compression`, `package.compress`) of Whisper's encoder and decoder
  and of Parakeet's and the cache-aware models' encoders, and of Cohere's encoder segments and decoder; weights below 2,048 values (norms, biases) stay float16. The
  default is `pal6`, except Parakeet realtime EOU's `int8` (6-bit palettes erase its
  end-of-utterance detection: [MODELS-L-0008](../lessons/MODELS-L-0008-palettes-erase-eou.md));
  the default has no package name suffix, the others add theirs and no test covers them:

  | Name | Weights | Suffix (when not the default) |
  |---|---|---|
  | `pal6` | 6-bit palettes: per tensor, 64 float16 values from k-means, 6-bit indices | `-pal6` |
  | `int8` | int8, linear symmetric, one scale per output channel | `-int8` |
  | `fp16` | float16 | `-fp16` |

  The k-means is kmeans1d (vendored in coremltools), exact 1-D k-means over the tensor's
  distinct values weighted by their counts, for every tensor (`force_kmeans1d`: coremltools
  picks it itself only from 10,000 float16 values, and below runs scikit-learn's threaded
  k-means, whose palettes differ from run to run:
  [MODELS-L-0009](../lessons/MODELS-L-0009-kmeans-reproducibility.md)), called through a
  custom `lut_function` that caches results by tensor contents
  (`package.KMeansPalettes`): coremltools can't palettize a multifunction model,
  and per-tensor k-means doesn't use its worker processes, so each length's function is
  compressed separately and the cache clusters the shared weights once. Identical
  compressed weights are then stored once in the multifunction model. Per-channel scales
  (more accurate palettes) are not used: they made the Parakeet encoder 14× slower on the
  Neural Engine ([MODELS-L-0004](../lessons/MODELS-L-0004-palette-channel-scale.md)).

- **Reproducibility:** the same checkpoint, code, dependencies and macOS give byte-identical
  packages (`test_exports_are_reproducible`, and `whisper-tiny.en`, `parakeet-tdt-0.6b-v3`
  and `nemotron-3.5-asr-0.6b` exported twice), so a package's hashes identify its build; the
  manifest's `exporter` records the commit (`-dirty` with uncommitted changes, which
  `transcribe-publish` refuses). Besides
  the palettes, `package.write` compiles every model from a canonical spec
  (`package.canonicalize`): without coremltools' user-defined metadata, which carries the
  conversion date and which Core ML's compiler writes in random order, and with map entries
  sorted, because the compiled model records the spec's SHA-256
  ([MODELS-L-0010](../lessons/MODELS-L-0010-compile-reproducibility.md)).

- **Lengths** after k stride-2 stages are computed in one expression from the input length
  (`ceil(n / 2^k)`): the Neural Engine can drop chained stages
  ([MODELS-L-0007](../lessons/MODELS-L-0007-ane-chained-floor.md)).
- **Attention** is written out (matmul, softmax): the Neural Engine fails to compile
  `scaled_dot_product_attention` with a mask that reads a model state
  ([MODELS-L-0003](../lessons/MODELS-L-0003-ane-sdpa-state.md)). Masks add −10000.
- **States** (Whisper decoder) are float16 buffers; the self-attention caches are written
  by blending at `offset`, which compiles for the Neural Engine.

## Verification

1. The PyTorch modules against the reference in float32: Parakeet's features within 2e-3
   and encoder output within 1e-3 of its largest value (NeMo); Whisper's log-mel within
   1e-3 and cross keys within 1e-4 (openai-whisper, run in a child process).
2. The package, run by the Python twin on its recorded compute units, against the
   reference's transcripts by word error rate (at most 10 %; the Neural Engine computes in
   float16, so token-for-token equality isn't expected): JFK, and for Parakeet and the
   cache-aware models the long-form clip; the cache-aware models' streams too, on JFK at
   each stream context. Their ports are checked against NeMo's offline encoding: encoder
   output within 1e-3 of its largest value (offline windows) and equal tokens and frames
   (offline windows on JFK and the long-form clip; streams at each context on JFK, pushed
   1,000 samples at a time, against NeMo with that context), up to NeMo's first utterance
   end (NeMo doesn't restart after one). Cohere's ports against transformers (features, encoder
   output, JFK tokens), then the Core ML encoder's cross keys against the port's (mean
   relative difference below 0.15, the last frame below 0.25).
3. `reference.json`: the twin's transcripts, which the Rust decoder reproduces token for
   token (for the transducers, with the native decoder step both compute to the bit).
   Whisper: JFK without and with timestamps in 30 s windows and, where the package
   has the short lengths, short windows; the long-form clip with timestamps in the last of
   those modes. Parakeet: JFK without and with timestamps; the long-form clip with and
   without timestamps (chunked). Cache-aware models: JFK in English without and with
   timestamps and detected with timestamps; the long-form clip in English with timestamps
   and detected without; streams of JFK and the long-form clip
   ([nemotron-package.md](../../../../docs/spec/nemotron-package.md)). Cohere: JFK in English and with the default language; the long-form clip. `transcribe-export references` rewrites the file from the package's models.

Every export finishes within 10 minutes on an M4 (Parakeet v3: 173 s; Nemotron: 469 s, of
which 273 s converting its seven encoder functions and 145 s checking its streams; Parakeet
realtime EOU: about 2 minutes;
Cohere: 485 s;
Whisper large-v3: 385 s; medium and large-v3-turbo about 220 s; verification included). The first load of a
package's Neural Engine models compiles them (10–67 s),
[REC-L-0004](../../../../docs/lessons/REC-L-0004-ane-compile-cache.md).
