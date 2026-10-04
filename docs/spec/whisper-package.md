# Whisper packages (architecture `whisper`)

The contract between `transcribe_models.whisper` (writer, `transcribe-export whisper`) and
`transcribe_model_darwin::Whisper` (reader) on top of the
[model package format](model-package.md): three Core ML models
([REC-0017](../decisions/REC-0017-coreml-only.md)). The decoding the readers implement is
in [`whisper-decoding.md`](../../packages/model-darwin/docs/spec/whisper-decoding.md);
encoder lengths: [REC-0016](../decisions/REC-0016-short-window-models.md).

- **Vocabulary:** `tiktoken` (`<base64 token bytes> <rank>` per line).
- **Config:**
  - `sample_rate`, `chunk_samples` (30 s);
  - `coreml_version`: the model signatures below are version 2; readers also run version
    1 (no `decoder_positions`: caches of `n_text_ctx` positions) and reject other versions;
  - `decoder_positions` (version 2): positions of the decoder's self-attention caches, 256:
    the longest prompt (4 tokens) and `max_tokens` (224)
    ([REC-0029](../decisions/REC-0029-decoder-caches.md));
  - `audio_buckets`: encoder input lengths in samples, ascending, ending with
    `chunk_samples`: 10, 20 and 30 s for large-v3 and large-v3-turbo, 30 s alone for the
    other checkpoints;
  - `dims` (OpenAI `ModelDimensions`), `multilingual`;
  - special `tokens`, `languages` (code → token);
  - `suppress_tokens`, `suppress_blank`, `max_tokens`.
- **Models** (functions `audio_<n>` for every bucket `n`):
  - `frontend` (float32, `cpu`): `audio [n] f32 -> mel [1, n_mels, n / 160] f32`,
    `whisper.log_mel_spectrogram` of the zero-padded window (the STFT as a convolution with
    the windowed Fourier basis).
  - `encoder` (float16, `ane`): `mel -> (cross_k, cross_v)`, each
    `[n_text_layer, n / 320, n_text_state]` float16: every decoder layer's cross-attention
    keys and values. Inputs shorter than 30 s use the first `n / 320` positional
    embeddings, like whisper.cpp's `audio_ctx`.
  - `decoder` (float16, `ane`), stateful, one token per call: `(token [1, 1] i32, offset [1] i32,
    cross_mask [1, 1, 1, n_audio_ctx] f16) -> logits [1, n_vocab] f16`. States (float16):
    - `k_cache`, `v_cache` `[n_text_layer, decoder_positions, n_text_state]`:
      self-attention keys and values, the token's row written in place at `offset`
      (version 1 blended the whole cache with a one-hot mask); attention is causal over
      `position <= offset`;
    - `cross_k`, `cross_v` `[n_text_layer, n_audio_ctx, n_text_state]`, which the caller
      fills from the encoder (the first `n / 320` frames) before decoding a window.

    `cross_mask` is added to the cross-attention scores: 0 for the window's frames, −10000
    for the rest. Attention is written out (matmul, softmax), not as one fused operation
    ([MODELS-L-0003](../../packages/models/docs/lessons/MODELS-L-0003-ane-sdpa-state.md)).
- **Weights** of the encoder and decoder: 6-bit palettes per tensor, or int8 per output
  channel in `-int8` packages, or float16 in `-fp16` packages (the manifest's
  `compression`).
- No sampler model: Whisper's rules run on the host
  ([whisper-decoding.md](../../packages/model-darwin/docs/spec/whisper-decoding.md#one-window)).
- **Exporter tests:** the exporter writes a `reference.json` next to the package, which is
  not part of it ([REC-0017](../decisions/REC-0017-coreml-only.md)). Its cases have
  `"device": "coreml"` (the package's compute units), for 30 s windows and, if the package
  has the short lengths, short windows: the reference clip without and with timestamps;
  the long-form clip with timestamps in the last of those modes. The Rust and Python
  decoders must reproduce them token for token.
