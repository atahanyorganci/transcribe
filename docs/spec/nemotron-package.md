# Nemotron packages (architecture `nemotron-rnnt`)

The contract between `transcribe_models.nemotron` (writer, `transcribe-export nemotron`) and
`transcribe_model_darwin::Nemotron` (reader) on top of the
[model package format](model-package.md), for NVIDIA Nemotron 3.5 ASR
(`nvidia/nemotron-3.5-asr-streaming-0.6b`, 40 locales, 28 languages ready for
transcription) offline: three Core ML models
([REC-0019](../decisions/REC-0019-nemotron-offline.md)). The decoding the readers implement
is in [`nemotron-decoding.md`](../../packages/model-darwin/docs/spec/nemotron-decoding.md).

- **License:** `LicenseRef-OpenMDW-1.1` (SPDX lists OpenMDW-1.0 only). The license requires a
  copy with the weights: the package lists `LICENSE` (the OpenMDW-1.1 text) in `notices`.
- **Vocabulary:** `sentencepiece`, one piece per line in id order (`\n`-terminated), from
  the checkpoint's `tokenizer.model`. Token `dims.vocab_size` is blank and has no piece.
  Language tags (`<de-DE>`) are ordinary pieces; there are no byte-fallback pieces.
- **Config:**
  - `sample_rate` (16,000), `hop_length` (160 samples per feature frame), `n_fft` (512),
    `subsampling` (8: an encoder frame is 1,280 samples, 80 ms);
  - `coreml_version`: the model signatures below are version 1; readers reject other
    versions;
  - `dims`: `n_mels`, `d_model`, `n_layers`, `n_heads`, `ff_dim`, `conv_kernel`,
    `subsampling_channels`, `pred_hidden`, `pred_layers`, `joint_hidden`, `vocab_size`,
    `num_prompts`, `prompt_hidden`;
  - `blank` (= `vocab_size`), `max_symbols` (10), `decoder_frames` (K = 8: frames of the
    joint per decoder call);
  - the encoder's windows: `attention_context` (`[56, 13]`: 56 frames of left context,
    chunks of 14 frames), `mel_cache` (9), `lead` (16), `drop` (2), `windows` (window sizes
    in encoder frames, ascending: 98, 196 and 392, 7.84 to 31.36 s);
  - `prompts`: language → prompt slot: NeMo's prompt dictionary (bare codes, locales and
    `auto`, which lets the model detect the language) plus the bare codes it lacks (`ja`,
    `zh`, `vi`, …) for their first locale;
  - `language_tags`: token id (a string) → language code of the tags the model emits;
  - `languages`: ISO 639-1 codes ready for transcription (the model card's
    transcription-ready and broad-coverage tiers);
  - `punctuation`: punctuation characters of the vocabulary.
- **Models** (functions `window_<N>` for every window size N, F = 8 N + 9 mel frames):
  - `frontend` (float32, `cpu`): `(audio [160 (F - 1) + 513] f32, end [1] i32, mel_valid [1]
    i32) -> mel [1, n_mels, F] f32`: NeMo's `FilterbankFeatures` without normalization
    (`normalize: NA`) over a slice of audio holding the frames' centered STFT windows and one
    sample before them for the pre-emphasis. Pre-emphasized samples from slice index `end`
    on (past the audio) are zero, and mel frames from `mel_valid` on are zero.
  - `encoder` (6-bit palettes, `ane`): `(mel, lead [1] i32, mel_valid [1] i32, prompt
    [1, num_prompts] f32, attn_cache [layers, 56, d_model] f16, conv_cache [layers, d_model,
    kernel - 1] f16) -> (enc [1, N, joint_hidden] f32, attn_cache_out, conv_cache_out)`: one
    window of the cache-aware encoder. The causal dw-striding subsampling masks every
    layer's input to `[lead, mel_valid)` (halving at each stride) and drops its first
    `drop` output frames; the conformer layers attend to the 56 cached and the window's
    frames in chunks of 14 frames, keys from the valid length on masked; the caches hold
    each layer's attention input (normalized, last 56 frames) and convolution input (last
    8 frames), and are ignored when `lead` > 0 (the first window). Then the prompt fusion
    (`prompt_kernel` on the frames concatenated with the one-hot `prompt`) and the joint's
    encoder projection.
  - `decoder` (float16, `ane`): `(enc [K, joint_hidden] f32, label [1] i32, h, c [layers, 1,
    pred_hidden] f32) -> (tokens [K] i32, h_out, c_out)`: the prediction network on `label`
    with state `(h, c)` and the joint on each of K encoder frames, the best token of each
    (blank included).
- **Exporter tests:** `reference.json` next to the package (not part of it) holds the
  Python decoder's transcripts with the package's models on their compute units
  (`"device": "coreml"`): JFK in English without and with timestamps and detected with
  timestamps; the long-form clip (two windows) in English with timestamps and detected
  without. Cases record `requested_language`. The Rust decoder must reproduce them token for
  token.
