# Parakeet TDT packages (architecture `parakeet-tdt`)

The contract between `transcribe_models.parakeet` (writer, `transcribe-export parakeet`) and
`transcribe_model_darwin::Parakeet` (reader) on top of the
[model package format](model-package.md), for NVIDIA Parakeet TDT 0.6B v2 (English) and v3
(25 European languages): two Core ML models
([REC-0017](../decisions/REC-0017-coreml-only.md)) and the decoder step's weights, which
the readers run natively ([REC-0030](../decisions/REC-0030-native-decoder.md)). The decoding
the readers implement is in
[`parakeet-decoding.md`](../../packages/model-darwin/docs/spec/parakeet-decoding.md).

- **Vocabulary:** `sentencepiece`, one piece per line in id order (`\n`-terminated), from
  the checkpoint's `tokenizer.vocab`. Token `dims.vocab_size` is blank and has no piece.
- **Config:**
  - `sample_rate` (16,000), `hop_length` (160 samples per feature frame), `subsampling` (8:
    an encoder frame is 1,280 samples, 80 ms);
  - `coreml_version`: 3, the models and weights below. Readers also run version 2, which
    has a Core ML `decoder` instead of `weights.decoder` (float16, `ane`, planned on the
    CPU: `(enc [1, joint_hidden] f32, label [1] i32, h, c [layers, 1, pred_hidden] f32) ->
    (logits [1, vocab_size + 1 + num_durations] f16, h_out, c_out)`,
    [REC-0028](../decisions/REC-0028-dictation-buckets.md)), and version 1, whose decoder
    returns the best token and its duration in frames (`token [1] i32, duration [1] i32`
    instead of `logits`); they reject other versions;
  - `dims`: `n_mels`, `d_model`, `n_layers`, `n_heads`, `ff_dim`, `conv_kernel`,
    `subsampling_channels`, `pred_hidden`, `pred_layers`, `joint_hidden`, `vocab_size`,
    `num_durations`;
  - `blank` (= `vocab_size`), `durations` (frames by duration index, `[0, 1, 2, 3, 4]`),
    `max_symbols` (10);
  - `audio_buckets`: encoder input lengths in samples, ascending (5, 10, 15 and 30 s;
    the short ones for dictation, [REC-0028](../decisions/REC-0028-dictation-buckets.md)).
    The Neural Engine runs attention over longer inputs poorly, so longer audio is chunked;
    a 15 s bucket alone switched a Spanish clip to English;
  - `chunk_overlap`: samples by which chunks of long audio overlap (7.5 s, a quarter of
    30 s);
  - `languages`: ISO 639-1 codes of the training languages;
  - `punctuation`: punctuation characters of the vocabulary (Unicode category P* in
    non-special pieces, as NeMo's `extract_punctuation_from_vocab`).
- **Models** (functions `audio_<n>` for every bucket `n`, `T` the encoder frames of `n`):
  - `frontend` (float32, `cpu`): `(audio [n] f32, length [1] i32) -> (mel [1, n_mels,
    n / 160 + 1] f32, mel_length [1] i32)`. The first `length` samples are audio, the rest
    padding: pre-emphasis masked to `length`, centered STFT with zero padding (as a
    convolution with the windowed Fourier basis), `log(mel + 2⁻²⁴)`, per-feature
    normalization over the `length // 160` valid frames; zero past `mel_length`.
  - `encoder` (float16, `ane`): `(mel, mel_length) -> (enc [1, T, joint_hidden] f32,
    enc_length [1] i32)`: dw-striding subsampling masked to the valid length after every
    stage, the conformer layers with attention and convolution masked to `enc_length`, and
    the joint's encoder projection. Frames past `enc_length` are undefined. The attention's
    relative-position scores take the form fastest on the Neural Engine for `T` (one 1-D
    slice up to 160 frames, NeMo's `rel_shift` below 300, a rotation without a shift from
    300; equal in real arithmetic,
    [MODELS-0003](../../packages/models/docs/decisions/MODELS-0003-encoder-attention.md)).
- **Weights** (`weights.decoder`, kind `transducer-int8`, `weights/decoder.safetensors`):
  the prediction network and the joint for one greedy TDT step, in the
  [native decoder](native-decoder.md) format, with the joint's last `num_durations` rows
  (the duration logits) in float32 (`joint.exact`). The step's logits are the tokens' (blank
  last) then the durations'; the host chooses the best token and the best duration
  independently and keeps the loop state.
- **Compression** of the encoder: 6-bit palettes per tensor, or int8 per output channel in
  `-int8` packages, or float16 in `-fp16` packages (the manifest's `compression`).
- **Exporter tests:** `reference.json` next to the package (not part of it) holds the
  Python decoder's transcripts with the package's models on their compute units
  (`"device": "coreml"`) and its native decoder step: JFK without and with timestamps, and
  the long-form clip with and without timestamps (chunked). The Rust decoder must reproduce
  them token for token (the native step is specified to the bit).
