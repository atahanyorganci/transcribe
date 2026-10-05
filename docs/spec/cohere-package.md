# Cohere Transcribe packages (architecture `cohere-asr`)

The contract between `transcribe_models.cohere` (writer, `transcribe-export cohere`) and
`transcribe_model_darwin::Cohere` (reader) on top of the
[model package format](model-package.md), for Cohere Transcribe
(`CohereLabs/cohere-transcribe-03-2026`, Apache-2.0, 14 languages): a front end, the encoder
in four segment models and a stateful decoder, on Core ML
([REC-0020](../decisions/REC-0020-cohere-transcribe.md)). The decoding the readers implement
is in [`cohere-decoding.md`](../../packages/model-darwin/docs/spec/cohere-decoding.md).

- **Vocabulary:** `sentencepiece`, the tokenizer's 16,384 pieces in id order, one per line:
  `▁` for spaces, 256 byte-fallback pieces (`<0xE3>`), and special tokens (`<|en|>`, …).
- **Config:**
  - `sample_rate` (16,000), `hop_length` (160), `subsampling` (8);
  - `coreml_version`: the model signatures below are version 2; readers also run version
    1 (no `prompt` model, no `prompt_tokens`: the prompt goes through the decoder token by
    token) and reject other versions;
  - `dims`: the encoder's `n_mels`, `d_model`, `n_layers`, `n_heads`, `ff_dim`,
    `conv_kernel`, `subsampling_channels`, the decoder's `dec_model`, `dec_layers`,
    `dec_heads`, `dec_ff_dim`, `dec_positions` (1,024) and `vocab_size`;
  - `audio_buckets` (35 s; shorter clips are padded to it: one length, so the encoder
    segments' and prompt's weights are on the Neural Engine once and fit Core ML's compile
    cache, [REC-0032](../decisions/REC-0032-one-length.md); earlier packages had 10, 20 and
    35 s, which readers still run), `max_frames` (encoder frames of the largest bucket,
    438), `encoder_segments` (4);
  - the reference's chunking: `max_clip` (35 s), `search` (5 s), `energy_window` (1,600
    samples);
  - `eos` (3), `special_tokens` (skipped in text), `prompts` (language → the 10-token
    decoder prompt, with punctuation), `languages`, `default_language` (`en`: the model has
    no language detection), `no_space_languages` (`ja`, `zh`);
  - `prompt_tokens` (version 2): the length of every prompt (10), the `prompt` model's
    input.
- **Models** (functions `audio_<n>` for every bucket `n`):
  - `frontend` (float32, `cpu`): `(audio [n] f32, length [1] i32) -> (mel [1, n_mels,
    n / 160 + 1] f32, mel_length [1] i32)`: pre-emphasis, centered STFT, the reference's
    mel filters (librosa, Slaney), `log(mel + 2⁻²⁴)`, per-feature normalization over the
    valid frames (NeMo's `FilterbankFeatures`, as Parakeet's with Cohere's window and
    filters).
  - `encoder_0` … `encoder_3` (6-bit palettes, `ane`): the FastConformer in segments of 12
    layers, masked to the valid length. `encoder_0`: `(mel, mel_length) -> hidden_out
    [1, T, d_model] f16` (subsampling and layers 0–11); `encoder_1`, `encoder_2`: `(hidden
    f16, mel_length) -> hidden_out`; `encoder_3`: `(hidden, mel_length) -> (cross_k, cross_v
    [dec_layers, T, dec_model] f16)`, the decoder's projection of the encoder and every
    decoder layer's cross-attention keys and values. T is the bucket's encoder frames;
    every stage's valid length is computed from `mel_length` in one expression
    ([MODELS-L-0007](../../packages/models/docs/lessons/MODELS-L-0007-ane-chained-floor.md)).
  - `prompt` (6-bit palettes, `ane`; version 2): the decoder over a whole prompt in one
    call, `(tokens [1, prompt_tokens] i32, cross_k, cross_v [dec_layers, T, dec_model] f16
    (`encoder_3`'s outputs), cross_mask [1, 1, 1, T] f16) -> (logits [1, vocab] f16, k, v
    [dec_layers, prompt_tokens, dec_model] f16)`: the logits after the last prompt token and
    every layer's self-attention keys and values at offsets 0 to `prompt_tokens − 1`, which
    the caller writes into the decoder's `k_cache` and `v_cache` before stepping on
    ([REC-0029](../decisions/REC-0029-decoder-caches.md)).
  - `decoder` (6-bit palettes, `ane`), stateful, one token per call: `(token [1, 1] i32,
    offset [1] i32, cross_mask [1, 1, 1, max_frames] f16) -> logits [1, vocab] f16`. States
    (float16): `k_cache`, `v_cache` `[dec_layers, dec_positions, dec_model]` (the token's row
    written in place at `offset`, attention causal over `position <= offset`); `cross_k`, `cross_v`
    `[dec_layers, max_frames, dec_model]`, which the caller fills from `encoder_3` before
    decoding a chunk. `cross_mask` is 0 for the chunk's valid encoder frames, −10000 for the
    rest. Attention is written out.
- **Weights:** 6-bit palettes per tensor (encoder segments, prompt and decoder), or int8 / float16
  in `-int8` / `-fp16` packages.
- **Exporter tests:** `reference.json` next to the package (not part of it) holds the Python
  decoder's transcripts with the package's models on their compute units (`"device":
  "coreml"`): JFK in English and with no language (the default), and the long-form clip
  (two chunks). Cases record `requested_language`. The Rust decoder must reproduce them
  token for token.
