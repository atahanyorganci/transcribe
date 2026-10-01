# Model package format (format 2)

This is how `transcribe-model-darwin` distributes models for MLX. A package is a directory,
or the files of one hosted under a common URL prefix. It keeps four kinds of files apart,
because each changes for a different reason:

| Component | Files | Changes when |
|---|---|---|
| Configuration | `config.json` | the architecture's hyperparameters or decoding rules change |
| Vocabulary | `vocab.<kind>` | the tokenizer changes (it is often shared by many models) |
| Weights | `weights.safetensors` or shards | the checkpoint or quantization changes |
| Graphs | `graphs/mlx-<major.minor>/<device>/<name>.mlxfn` | MLX is upgraded, or the architecture code changes |

`manifest.json` ties them together and is the only file a loader or downloader needs to know
about in advance.

Readers: `transcribe_model_darwin::package` (Rust) and `transcribe_model_mlx.package`
(Python, `packages/model-mlx`). Writer: `transcribe_model_mlx.package.write`, called by the
per-architecture exporters (`transcribe-export <architecture> …`).

## Layout

```
whisper-tiny.en/
├── manifest.json
├── config.json
├── vocab.tiktoken
├── weights.safetensors
└── graphs/
    └── mlx-0.32/
        ├── gpu/
        │   ├── encoder.mlxfn
        │   └── decoder.mlxfn
        └── cpu/
            ├── encoder.mlxfn
            └── decoder.mlxfn
```

File names other than `manifest.json` are conventions. Readers use the paths listed in the
manifest. Files that the manifest does not list (e.g. the exporter's `reference.json`) are
not part of the package.

## `manifest.json`

```json
{
  "format": 2,
  "name": "whisper-tiny.en",
  "architecture": "whisper",
  "license": "MIT",
  "source": "https://openaipublic.azureedge.net/main/whisper/models/…/tiny.en.pt",
  "config": { "path": "config.json", "bytes": 1562, "sha256": "7cd3…" },
  "vocabulary": { "kind": "tiktoken", "path": "vocab.tiktoken", "bytes": 835554, "sha256": "306c…" },
  "weights": {
    "dtype": "float32",
    "quantization": null,
    "files": [{ "path": "weights.safetensors", "bytes": 151122352, "sha256": "45f1…" }]
  },
  "graphs": [
    {
      "mlx": "0.32.3",
      "device": "gpu",
      "files": {
        "encoder": { "path": "graphs/mlx-0.32/gpu/encoder.mlxfn", "bytes": 43641, "sha256": "59e7…" },
        "decoder": { "path": "graphs/mlx-0.32/gpu/decoder.mlxfn", "bytes": 50971, "sha256": "7c31…" }
      }
    },
    { "mlx": "0.32.3", "device": "cpu", "files": { "…": "…" } }
  ]
}
```

| Field | Meaning |
|---|---|
| `format` | `2`. Readers reject other values. Incompatible changes increase it. Readers ignore unknown fields, so optional fields can be added without a new format. |
| `name` | Package name, e.g. `whisper-tiny.en`. |
| `architecture` | Selects the loader. It defines the contents of `config.json`, the vocabulary kind, the graph names and their signatures. |
| `license` | SPDX license expression of the weights. |
| `source` | Where the weights come from (a checkpoint URL or name). |
| `config` | The configuration file. |
| `vocabulary` | The vocabulary file and its `kind` (e.g. `tiktoken`; `sentencepiece` for Parakeet and Nemotron, later). |
| `weights.dtype` | Floating-point dtype of the tensors: `float32`, `float16` or `bfloat16`. |
| `weights.quantization` | `null`, or `{ "bits": 4 \| 8, "group_size": 32 \| 64 \| 128, "mode": "affine" }` for `mx.quantize`d weights (scales and biases are stored as extra tensors). |
| `weights.files` | One or more safetensors files. Tensor names must be unique across files. |
| `graphs` | Graph sets. Each one has the MLX version that exported it (`mlx`), its `device` (`gpu` or `cpu`), and its graphs by name. |

Every file entry has:

- `path`: relative to the package, `/`-separated. Every component must be a normal name:
  no `..`, `.`, leading `/` or `\`.
- `bytes`: the file size.
- `sha256`: lowercase hex.

Paths must be unique, and no entry may name `manifest.json`.

## Weights

Weights are [safetensors](https://github.com/huggingface/safetensors) files written by
`mx.save_safetensors`:

- **Contents:** every tensor the model needs. That includes trained parameters and also
  data tables such as Whisper's mel filter bank (`frontend.mel_filters`).
- **Names:** use letters, digits, `_`, `.` and `-`.
- **Layout:** tensors are stored in the layout the graphs expect (e.g. MLX's
  `[out, kernel, in]` for convolutions).
- **Sharding:** files are split into shards of at most 2 GB (GitHub's release-asset limit)
  named `weights-00001-of-00003.safetensors`, …

## Graphs

A graph is an MLX function exported with `mx.export_function`. Its arguments are:

- **positional:** the runtime inputs (audio, tokens, caches), as the architecture defines
  them;
- **keyword:** every tensor of the weights, by name: `fn(*inputs, **weights)`.

So graphs hold no tensors. Constants a graph captures are stored in the `.mlxfn` file, and
the exporter rejects graphs above 1 MiB. Whisper tiny's four graphs total 219 KiB.

To load a graph, read the weights, evaluate them, and bind them to it as keyword arguments
(`ImportedFunction::bind`). Compiling a bound graph treats the weights as constants. MLX
checks every call against the exported signature: names, shapes and dtypes must match, so
weights that don't belong to the graph are rejected.

Graphs are specific to:

- **The MLX version.** `.mlxfn` stores each operation's parameters positionally, with no
  schema. MLX records its version in the file but does not check it. Readers use a graph
  set only if its `mlx` version has the same major.minor as the linked MLX (`0.32.x`). The
  directory is named after that series (`mlx-0.32`).
- **The device.** A graph records the stream (GPU or CPU) it was traced on, so each device
  has its own graph set.
- **The weights' names, shapes, dtypes and quantization**, but not their values. A
  fine-tuned checkpoint with the same shapes can reuse the graphs.

A manifest may list graph sets for several MLX versions and devices. A package is
*installed* for a device when its config, vocabulary, weights, and the graphs of one
compatible graph set for that device are present. Other listed files may be missing.

## Distribution

Typical flow for an app that downloads models:

1. Fetch `manifest.json` (from a catalog, a Hugging Face repository, or a release).
2. Pick the graph set for the app's MLX series and device (usually only `gpu` on Apple
   silicon).
3. Download the config, vocabulary, weights and those graphs. Write each to a temporary
   name, check its size and SHA-256, then rename it into place. `Package::verify(device)`
   re-checks an installed package.
4. Load with `Package::load` (or an architecture loader such as `Whisper::load`). This
   checks the size of every file it uses, and reads all weights into memory, so files can
   be replaced afterwards.

When the app moves to a new MLX minor version, only the graphs (a few hundred KiB) need to
be re-exported and re-downloaded. The weights, vocabulary and config stay as they are.

## Architectures

### `whisper`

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
  not part of it. It holds transcripts of the exported graphs, per device (compiled on the
  GPU, uncompiled on the CPU) and per encoder mode (30 s, short windows):
  - the reference clip without and with timestamps;
  - the long-form clip, when it is present (GPU).

  The Rust and Python decoders must reproduce them token for token.

## Changes from format 1

Format 1 (the first Whisper exports) had no manifest. `config.json` held the format,
architecture, name, MLX version and device list. Each `<device>/` directory held graphs
with the weights embedded, so every device had a full copy of the weights: whisper tiny was
289 MiB, and is now 145 MiB of weights plus 219 KiB of graphs. Format 1 directories have no
`manifest.json` and fail to load; re-export them.
