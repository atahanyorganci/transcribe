# Whisper export

How `transcribe-export whisper` turns an OpenAI checkpoint into a
[Whisper package](../../../../docs/spec/whisper-package.md) and checks it.

## Conversion

1. `whisper.load_model(name)` in float32 on the CPU: the PyTorch model is also the
   reference.
2. Weights: the state dict, with `conv1`/`conv2` kernels transposed from `[out, in, k]` to
   MLX's `[out, k, in]`, the encoder's sinusoidal positional embedding, and
   `frontend.mel_filters` from openai-whisper's assets (80 or 128 bins).
3. `fuse_weights`: every attention block's query/key/value into `attn.qkv` (the key has no
   bias; zeros are used) and the decoder's cross-attention key/value into `cross_attn.kv`.
4. Precision (`convert`):
   - every tensor except `frontend.*` is cast to the compute dtype;
   - with `--bits`, the `attn.qkv`, `cross_attn.kv`, `cross_attn.query`, `*.out` and MLP
     weights, and the token embedding unless `--keep-embedding`, are quantized with
     `mx.quantize` (affine, `--group-size`, default 64). Conv kernels, norms, biases and
     positional embeddings never are.
5. Graphs: `encoder` traced for each of `AUDIO_BUCKETS` (10, 20, 30 s); `decoder` traced for
   1 and `PROMPT_TOKENS` (4) tokens for each encoder length; `sampler` once. The sampler's
   token ids come from the tokenizer, so checkpoints with shifted special tokens
   (large-v3) work.
6. `config.json`: sample rate, window, compute dtype, `graph_version` 2, `prompt_tokens`,
   `audio_buckets`, dimensions, special tokens, languages, and the suppression rules
   `whisper.decode` uses (`SuppressTokens` "-1" set, `SuppressBlank`, `max_tokens` =
   `n_text_ctx / 2`).

## Package names

`whisper-<checkpoint>` for float32, plus a suffix for other precisions: `-f16`, `-bf16`,
`-q8`, `-q4` (quantized packages imply float16; another dtype is appended, `-q4-bf16`), then
`-g32`/`-g128` for a non-default group size and `-emb` when the embedding is kept.

## Verification

Run on the GPU graphs after writing the package, on the reference clip (`testdata/jfk.wav`,
11 s, padded to 30 s):

| Check | float32 | Other precisions |
|---|---|---|
| Log-mel against `whisper.log_mel_spectrogram` | max abs. difference < 1e-3 | same |
| Encoder (cross-attention keys) against PyTorch | max difference < 1e-3 of the largest value | reported only (max, mean, cosine) |
| Detected language | `en` | `en` |
| Greedy transcript without timestamps, against `whisper.decode` | token for token; a difference is accepted only where the top two logits are within 1e-3 (a near-tie) | WER ≤ 10 % against PyTorch float32 |
| Greedy transcript with timestamps | same | same |

Accuracy of reduced-precision packages is measured with `transcribe-eval`, not here
([REC-0006](../../../../docs/decisions/REC-0006-quantization.md)).

## `reference.json`

After verification, the exporter writes the transcripts of the exported graphs by the Python
decoder ([REC-0004](../../../../docs/decisions/REC-0004-reference-chain.md)):

- one set of cases per device with graphs for the installed MLX, decoded as Rust runs them:
  compiled on the GPU, uncompiled on the CPU
  ([REC-L-0002](../../../../docs/lessons/REC-L-0002-fused-rounding.md));
- for each device and each encoder mode (30 s, short windows): the reference clip without
  and with timestamps;
- on the GPU with short windows: the long-form clip (`testdata/librispeech-long.wav`, 62 s)
  with timestamps, when it exists.

Each case records the device, encoder mode, audio, timestamps flag, language, text and every
segment (start, end, text, tokens). `transcribe-export references` rewrites the file for
existing packages.
