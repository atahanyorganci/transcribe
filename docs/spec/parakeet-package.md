# Parakeet TDT packages (architecture `parakeet-tdt`)

The contract between `transcribe_model_mlx.export.parakeet` (writer) and
`transcribe_model_darwin::Parakeet` (reader) on top of the
[model package format](model-package.md), for NVIDIA Parakeet TDT 0.6B v2 (English) and v3
(25 European languages). The decoding the readers implement is in
[`parakeet-decoding.md`](../../packages/model-darwin/docs/spec/parakeet-decoding.md); why the
graphs look like this: [REC-0013](../decisions/REC-0013-parakeet-graphs.md).

MLX packages have **GPU graphs only** ([REC-0014](../decisions/REC-0014-parakeet-precisions.md)).
[Core ML packages](#core-ml-packages) (`parakeet-tdt-0.6b-v3-coreml`, written by
`transcribe_model_mlx.coreml.parakeet`) share the vocabulary and most of the config.

- **Vocabulary:** `sentencepiece`, one piece per line in id order (`\n`-terminated), from
  the checkpoint's `tokenizer.vocab`. Token `dims.vocab_size` is blank and has no piece.
- **Config:**
  - `sample_rate` (16,000), `hop_length` (160 samples per feature frame), `subsampling` (8:
    an encoder frame is 1,280 samples, 80 ms);
  - `dtype`: compute dtype, in which callers create the prediction network's state;
  - `graph_version`: the signatures below are version 1; readers reject other versions;
  - `dims`: `n_mels`, `d_model`, `n_layers`, `n_heads`, `ff_dim`, `conv_kernel`,
    `subsampling_channels`, `pred_hidden`, `pred_layers`, `joint_hidden`, `vocab_size`,
    `num_durations`;
  - `blank` (= `vocab_size`), `durations` (frames by duration index, `[0, 1, 2, 3, 4]`),
    `max_symbols` (10);
  - `decode_steps`: greedy steps per `decoder` call (8);
  - `audio_buckets`: encoder input lengths in samples, ascending (5, 10, 15, 20, 30, 45,
    60, 90 and 120 s); `warmup_samples`: buckets up to this length are warmed up at load
    (30 s);
  - `chunk_overlap`: samples by which chunks of long audio overlap (15 s);
  - `languages`: ISO 639-1 codes of the training languages;
  - `punctuation`: punctuation characters of the vocabulary (Unicode category P* in
    non-special pieces, as NeMo's `extract_punctuation_from_vocab`).
- **Weights** (NeMo state-dict names unless noted):
  - `frontend.window` `[512]` (the 400-sample periodic=False Hann window zero-padded to the
    FFT size, centered, as `torch.stft` does) and `frontend.mel_filters` `[n_mels, 257]`,
    always float32;
  - `encoder.pre_encode.conv.{0,2,5}.weight` as MLX `[out, kh, kw, in]` (0 is a full 3×3
    convolution, 2 and 5 depthwise); `conv.{3,6}.weight` as `[out, in]` (1×1);
    `encoder.pre_encode.out.weight` with its columns reordered from (channel, frequency) to
    (frequency, channel);
  - per conformer layer: layer norms, `feed_forward{1,2}.linear{1,2}`,
    `self_attn.linear_{q,k,v,out,pos}`, `self_attn.pos_bias_{u,v}` `[heads, d_k]`,
    `conv.pointwise_conv{1,2}` as `[out, in]`, `conv.depthwise_conv.weight` as
    `[d_model, kernel, 1]`, and the batch norm folded into `conv.bn_scale` and
    `conv.bn_shift` (`scale = γ / √(var + ε)`, `shift = β − mean · scale`). The encoder has
    no linear biases;
  - `decoder.prediction.embed.weight` `[vocab + 1, pred_hidden]` (the blank row is zero);
    `lstm.<l>.weight` `[4H, 2H]` (input and recurrent matrices side by side, gates
    i, f, g, o) and `lstm.<l>.bias` (the two biases summed);
  - `joint.enc`, `joint.pred`, `joint.joint_net.2` (output `[vocab + 1 + num_durations]`);
  - every tensor except the front end in `weights.dtype`; when quantized, the encoder's
    linear layers (`feed_forward*`, `linear_{q,k,v,out,pos}`, `pointwise_conv*`,
    `pre_encode.out`) become `<name>.weight`/`.scales`/`.biases` (`mx.quantize`, affine);
    the prediction network and the joint are never quantized.
- **Graphs** (each traced for every `audio_buckets` length `n`, `T = encoder frames of n`):
  - `encoder(audio [n] f32, length [1] i32) -> (enc [T, joint_hidden], enc_length [1] i32)`:
    the first `length` samples are audio, the rest padding. Log-mel features (pre-emphasis
    masked to `length`, centered STFT with zero padding, `log(mel + 2⁻²⁴)`, per-feature
    normalization over the `length // 160` valid frames), dw-striding subsampling masked to
    the valid length after every stage, the conformer layers with attention and convolution
    masked to `enc_length`, and the joint's encoder projection. Frames past `enc_length` are
    undefined; frames before it equal NeMo's unpadded output.
  - `decoder(enc [T, joint_hidden], enc_length [1] i32, t [1] i32, label [1] i32,
    h [layers, 1, H], c [layers, 1, H], count [1] i32, last_t [1] i32) -> (tokens [K] i32,
    frames [K] i32, durations [K] i32, t, label, h, c, count, last_t)`: `K = decode_steps`
    greedy TDT steps. The state is the current frame, the last emitted label (blank
    initially), the LSTM state, and the number of emissions at the last emission frame and
    that frame. `tokens[i]` is the token emitted by step `i` or −1, `frames[i]` the frame it
    was evaluated at, `durations[i]` the predicted duration. Steps once `t >= enc_length`
    change nothing.
- **Exporter tests:** `reference.json` next to the package (not part of it) holds the
  Python decoder's transcripts of the GPU graphs (compiled): JFK without and with
  timestamps; the long-form clip with timestamps, whole and in 30 s chunks, and without
  timestamps in 30 s chunks. The Rust decoder must reproduce them token for token.

## Core ML packages

A [Core ML package](model-package.md#core-ml-packages) with three models, written by
`transcribe-export parakeet --coreml` ([REC-0011](../decisions/REC-0011-coreml-route.md)):

- **Config:** as above, without `graph_version`, `decode_steps` and `warmup_samples`, and
  with `coreml_version` (1). `dtype` is `float16`. `audio_buckets` are 15 and 30 s: the
  Neural Engine runs attention over longer inputs poorly, so longer audio is chunked in 30 s
  windows (`chunk_overlap` 7.5 s, a quarter).
- **Models** (functions `audio_<n>` for every bucket `n`, `T` the encoder frames of `n`):
  - `frontend` (float32, `cpu`): `(audio [n] f32, length [1] i32) -> (mel [1, n_mels,
    n / 160 + 1] f32, mel_length [1] i32)`: the log-mel features of the MLX encoder graph
    (the STFT as a convolution with the windowed Fourier basis), zero past `mel_length`.
  - `encoder` (float16, `ane`): `(mel, mel_length) -> (enc [1, T, joint_hidden] f32,
    enc_length [1] i32)`: subsampling, conformer layers and the joint's encoder projection,
    masked to the valid length like the MLX graph. Weights are 6-bit palettes per tensor,
    or int8 per output channel in `-int8` packages, or float16 in `-fp16` packages (the
    manifest's `compression`).
  - `decoder` (float16, `ane`): one greedy TDT step, `(enc [1, joint_hidden] f32,
    label [1] i32, h, c [layers, 1, pred_hidden] f32) -> (token [1] i32, duration [1] i32,
    h_out, c_out)`: the prediction network on `label` with state `(h, c)`, the joint on one
    encoder frame; the best token (blank included) and the best duration (in frames, from
    `durations`) chosen independently. The host keeps the loop state.
- **Exporter tests:** `reference.json` cases have `"device": "coreml"` (the package's
  compute units): JFK without and with timestamps, and the long-form clip with and without
  timestamps (chunked).
