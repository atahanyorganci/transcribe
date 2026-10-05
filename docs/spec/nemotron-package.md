# Nemotron packages (architecture `nemotron-rnnt`)

The contract between `transcribe_models.nemotron` (writer, `transcribe-export nemotron`) and
`transcribe_model_darwin::Nemotron` (reader) on top of the
[model package format](model-package.md), for NVIDIA's cache-aware streaming RNN-T
checkpoints, offline and streamed: two Core ML models
([REC-0019](../decisions/REC-0019-nemotron-offline.md),
[REC-0021](../decisions/REC-0021-cache-aware-streams.md)) and the decoder step's weights,
which the readers run natively ([REC-0030](../decisions/REC-0030-native-decoder.md)). The decoding the readers implement
is in [`nemotron-decoding.md`](../../packages/model-darwin/docs/spec/nemotron-decoding.md).

| Package | Checkpoint | Languages | Attention contexts (offline; streams) | Encoder | License |
| --- | --- | --- | --- | --- | --- |
| `nemotron-3.5-asr-0.6b` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | 28 ready (40 locales), punctuated | `[56, 13]`; right 13: 1,120 ms chunks (trained also: 80, 320, 560 ms) | 6-bit palettes | `LicenseRef-OpenMDW-1.1` |
| `parakeet-realtime-eou-120m` | `nvidia/parakeet_realtime_eou_120m-v1` | English, lowercase, `<EOU>` and `<EOB>` | `[70, 1]`; right 1: 160 ms chunks | int8 | `LicenseRef-NVIDIA-Open-Model-License` |

- **Notices:** both licenses require a copy with the weights: the package lists `LICENSE`
  (the license text) in `notices`; NVIDIA's also requires a `NOTICE` file with "Licensed by
  NVIDIA Corporation under the NVIDIA Open Model License". SPDX lists neither license
  (OpenMDW-1.0 only).
- **Vocabulary:** `sentencepiece`, one piece per line in id order (`\n`-terminated), from
  the checkpoint's `tokenizer.model`. Token `dims.vocab_size` is blank and has no piece.
  Language tags (`<de-DE>`), `<EOU>` and `<EOB>` are ordinary pieces; there are no
  byte-fallback pieces.
- **Config:**
  - `sample_rate` (16,000), `hop_length` (160 samples per feature frame), `n_fft` (512),
    `subsampling` (8: an encoder frame is 1,280 samples, 80 ms);
  - `coreml_version`: 3, the models and weights below. Readers also run version 2, which
    has a Core ML `decoder` instead of `weights.decoder` (float16, `ane`: `(enc [K,
    joint_hidden] f32, label [1] i32, h, c [layers, 1, pred_hidden] f32) -> (tokens [K]
    i32, h_out, c_out)`, the prediction network on `label` with state `(h, c)` and the
    joint on each of K encoder frames, the best token of each, blank included); they reject
    other versions;
  - `dims`: `n_mels`, `d_model`, `n_layers`, `n_heads`, `ff_dim`, `conv_kernel`,
    `subsampling_channels`, `pred_hidden`, `pred_layers`, `joint_hidden`, `vocab_size`,
    `num_prompts` (0 without a language prompt), `prompt_hidden`;
  - `blank` (= `vocab_size`), `max_symbols` (10), `decoder_frames` (K = 8: frames of the
    joint per decoder call in version 2);
  - the encoder's windows: `attention_context` (`[left, right]` of offline windows: left
    frames of context, chunks of right + 1 frames), `mel_cache` (9), `lead` (16), `drop`
    (2), `windows` (offline window sizes in encoder frames, ascending: one chunk of the
    offline context, 14 frames (1.12 s) for Nemotron and 2 (160 ms) for Parakeet realtime
    EOU; version 2 packages had 98, 196 and 392, multiples of the offline chunk);
  - `streams` (right contexts a stream can use, ascending: the offline one, so files and
    streams share the window, [REC-0032](../decisions/REC-0032-one-length.md)) and
    `stream_default`;
  - `prompts`: language → prompt slot: NeMo's prompt dictionary (bare codes, locales and
    `auto`, which lets the model detect the language) plus the bare codes it lacks (`ja`,
    `zh`, `vi`, …) for their first locale; empty without a prompt;
  - `language_tags`: token id (a string) → language code of the tags the model emits;
  - `eou`, `eob`: token ids of `<EOU>` (end of utterance) and `<EOB>` (end of a
    backchannel), or `null`;
  - `languages`: ISO 639-1 codes ready for transcription (Nemotron: the model card's
    transcription-ready and broad-coverage tiers);
  - `punctuation`: punctuation characters of the vocabulary.
- **Models** (functions `window_<N>_chunk_<C>`: windows of N encoder frames with attention
  chunks of C frames, F = 8 N + 9 mel frames: one, `window_<C>_chunk_<C>` with C = the
  offline right context + 1, which encodes files window after window and streams; its
  weights are on the Neural Engine once. Readers run any `windows` and `streams` the config
  lists, as version 2 packages had):
  - `frontend` (float32, `cpu`): `(audio [160 (F - 1) + 513] f32, end [1] i32, mel_valid [1]
    i32) -> mel [1, n_mels, F] f32`: NeMo's `FilterbankFeatures` without normalization
    (`normalize: NA`) over a slice of audio holding the frames' centered STFT windows and one
    sample before them for the pre-emphasis. Pre-emphasized samples from slice index `end`
    on (past the audio) are zero, and mel frames from `mel_valid` on are zero.
  - `encoder` (`ane`; weights per the table): `(mel, lead [1] i32, mel_valid [1] i32, cached
    [1] i32, attn_cache [layers, left, d_model] f16, conv_cache [layers, d_model, kernel - 1]
    f16[, prompt [1, num_prompts] f32]) -> (enc [1, N, joint_hidden] f32, attn_cache_out,
    conv_cache_out)`: one window of the cache-aware encoder. The causal dw-striding
    subsampling masks every layer's input to `[lead, mel_valid)` (halving at each stride;
    `lead` is the slice's frames before the audio) and drops its first `drop` output frames.
    The conformer layers attend in chunks of C frames to the chunks within the left context
    (NeMo's `chunked_limited`): the window's frames, keys from the valid length on masked,
    and the last `cached` frames of the attention cache (0 to `left`). The caches hold each
    layer's attention input (normalized, last `left` frames) and convolution input (last 8
    frames); both are ignored when `cached` is 0 (a window that starts an utterance). Then
    the prompt fusion (`prompt_kernel` on the frames concatenated with the one-hot `prompt`;
    models with a prompt only) and the joint's encoder projection.
- **Weights** (`weights.decoder`, kind `transducer-int8`, `weights/decoder.safetensors`):
  the prediction network and the joint for one greedy RNN-T step, in the
  [native decoder](native-decoder.md) format (no float32 rows: `joint.exact` is empty); the
  logits are the tokens' with blank last.
- **Exporter tests:** `reference.json` next to the package (not part of it) holds the
  Python decoder's output with the package's models on their compute units
  (`"device": "coreml"`) and its native decoder step:
  - `cases`: JFK in English without and with timestamps and detected with timestamps; the
    long-form clip (several windows) in English with timestamps and detected without. Cases
    record `requested_language`.
  - `streams`: JFK at the default context in pushes of 1,000 samples; the long-form clip at
    the largest context in pushes of 4,000 and at the smallest in pushes of 333 (English
    for Parakeet realtime EOU, detected for Nemotron's 333). Each records
    `right_context`, `push`, `requested_language`, `updates` (every push that committed
    segments or ended an utterance: its index, `committed` segments, `end_of_utterance`,
    `language`), the final `language`, `text` and `segments`, and `windows` (encoder
    windows run).

  The Rust decoder must reproduce them token for token.
