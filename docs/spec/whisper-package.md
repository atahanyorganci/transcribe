# Whisper packages (architecture `whisper`)

The contract between `transcribe_model_mlx.export.whisper` (writer) and
`transcribe_model_darwin::Whisper` (reader) on top of the
[model package format](model-package.md). The decoding the readers implement is in
[`whisper-decoding.md`](../../packages/model-darwin/docs/spec/whisper-decoding.md); why the
graphs look like this: [REC-0007](../decisions/REC-0007-timestamp-sampler.md) (sampler),
[REC-0008](../decisions/REC-0008-whisper-graphs-v2.md) (graph version 2),
[REC-0009](../decisions/REC-0009-short-windows.md) (encoder lengths).

- **Vocabulary:** `tiktoken` (`<base64 token bytes> <rank>` per line).
- **Config:**
  - `sample_rate`, `chunk_samples` (30 s);
  - `dtype`: compute dtype, in which callers create the self-attention caches;
  - `graph_version`: the graph signatures below are version 2, and readers reject other
    versions;
  - `prompt_tokens`: the decoder's prompt trace (4);
  - `audio_buckets`: encoder input lengths in samples, ascending, ending with
    `chunk_samples` (10, 20 and 30 s);
  - `dims` (OpenAI `ModelDimensions`), `multilingual`;
  - special `tokens`, `languages` (code → token);
  - `suppress_tokens`, `suppress_blank`, `max_tokens`.
- **Weights:**
  - the OpenAI state dict, with conv kernels transposed to `[out, kernel, in]` and fused
    projections: every attention block's query/key/value become `attn.qkv` (`[3D, D]`, and
    the key's bias is zero), and the decoder's cross-attention key/value become
    `cross_attn.kv` (`[2D, D]`);
  - `frontend.mel_filters` `[n_mels, 201]`, always float32; the other tensors are in
    `weights.dtype`;
  - when quantized (`weights.quantization`), the `qkv`/`kv`/`query`/`out` and MLP linear
    weights and the token embedding become `<name>.weight` (packed `uint32`),
    `<name>.scales` and `<name>.biases`, the layout `mlx.nn.QuantizedLinear` uses.
- **Graphs:**
  - `encoder(audio [n] f32) -> (cross_k, cross_v)`, each
    `[n_text_layer, 1, n / 320, n_text_state]` in the compute dtype, traced for every
    `audio_buckets` length.
    - The log-mel front end is part of the graph and runs in float32.
    - Inputs shorter than 30 s use the first `n / 320` positional embeddings, like
      whisper.cpp's `audio_ctx`.
  - `decoder(tokens [1, T] i32, offset [1] i32, cross_k, cross_v, k_0, v_0, …, k_L-1,
    v_L-1) -> (logits [1, T, n_vocab] f32, k_0, v_0, …)`:
    - traced for T = 1 and T = `prompt_tokens`, for every encoder length;
    - one self-attention cache `[1, n_text_ctx, n_text_state]` per layer for keys and for
      values;
    - the tokens are written at `offset` with `slice_update`, so a caller that gives up its
      references lets MLX update the caches in place;
    - attention is causal over `position <= offset + t`, so prompts may be padded with any
      token.
  - `sampler(logits [1, 1, n_vocab] f32, bias [n_vocab] f32, timestamps [1] bool, n, last,
    penultimate, last_timestamp) -> (token [1, 1] i32, logprob [1] f32, n, last, penultimate,
    last_timestamp)`. It picks the next token greedily under Whisper's rules:
    - `bias` carries `SuppressTokens`, plus `SuppressBlank` at the first step;
    - `ApplyTimestampRules` applies when `timestamps` is set.

    The state (`[1]` i32 each) is the number of tokens sampled so far, the last and
    penultimate tokens, and the last timestamp token, each `-1` if there is none. It stays
    on the device, so a decoder can schedule the next step before reading the token. The
    sampler uses no weights.
- **Exporter tests:** the exporter writes a `reference.json` next to the package, which is
  not part of it ([REC-0004](../decisions/REC-0004-reference-chain.md)). It holds transcripts of the exported graphs, per device (compiled on the
  GPU, uncompiled on the CPU) and per encoder mode (30 s, short windows):
  - the reference clip without and with timestamps;
  - the long-form clip, when it is present (GPU).

  The Rust and Python decoders must reproduce them token for token.
