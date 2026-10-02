# Model package format (format 2)

The contract between the exporters that write model packages (`transcribe-model-mlx`) and
the runtimes that read them (`transcribe-model-darwin`). Why the format looks like this:
[REC-0002](../decisions/REC-0002-model-package.md). A package is a directory, or the files of
one hosted under a common URL prefix. It keeps four kinds of files apart,
because each changes for a different reason:

| Component | Files | Changes when |
|---|---|---|
| Configuration | `config.json` | the architecture's hyperparameters or decoding rules change |
| Vocabulary | `vocab.<kind>` | the tokenizer changes (it is often shared by many models) |
| Weights | `weights.safetensors` or shards | the checkpoint or quantization changes |
| Graphs | `graphs/mlx-<major.minor>/<device>/<name>.mlxfn` | MLX is upgraded, or the architecture code changes |

`manifest.json` ties them together and is the only file a loader or downloader needs to know
about in advance.

A **Core ML package** replaces the weights and graphs with compiled Core ML models
([Core ML packages](#core-ml-packages), [REC-0015](../decisions/REC-0015-coreml-packages.md)):
the same manifest, config and vocabulary, run by Core ML instead of MLX.

Readers: `transcribe_model_darwin::package` (Rust) and `transcribe_model_mlx.package`
(Python, `packages/model-mlx`). Writers: `transcribe_model_mlx.package.write` (MLX) and
`transcribe_model_mlx.coreml.package.write` (Core ML), called by the per-architecture
exporters (`transcribe-export <architecture> [--coreml] …`).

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
        │   ├── decoder.mlxfn
        │   └── sampler.mlxfn
        └── cpu/
            └── …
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
| `vocabulary` | The vocabulary file and its `kind` (`tiktoken` for Whisper, `sentencepiece` for Parakeet). |
| `weights.dtype` | Floating-point dtype of the tensors: `float32`, `float16` or `bfloat16`. |
| `weights.quantization` | `null`, or `{ "bits": 4 \| 8, "group_size": 32 \| 64 \| 128, "mode": "affine" }` for `mx.quantize`d weights (scales and biases are stored as extra tensors). |
| `weights.files` | One or more safetensors files. Tensor names must be unique across files. |
| `graphs` | Graph sets. Each one has the MLX version that exported it (`mlx`), its `device` (`gpu` or `cpu`), and its graphs by name. Empty or absent in Core ML packages. |
| `coreml` | Core ML packages only (then `weights` is `null`): the [Core ML models](#core-ml-packages). |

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

A graph is an MLX function exported with `mx.exporter`, possibly with several traces (one
per input shape the architecture needs; an imported graph picks the trace matching its
arguments). Its arguments are:

- **positional:** the runtime inputs (audio, tokens, caches), as the architecture defines
  them;
- **keyword:** every tensor of the weights, by name: `fn(*inputs, **weights)`.

So graphs hold no tensors. Constants a graph captures are stored in the `.mlxfn` file, and
the exporter rejects files above 1 MiB per trace. Whisper's graph sets are 0.3–2.6 MiB per
package, against 0.4–5.9 GiB of weights.

To load a graph, read the weights, evaluate them, and bind them to it as keyword arguments
(`ImportedFunction::bind`). Compiling a bound graph treats the weights as constants. MLX
checks every call against the exported signature: names, shapes and dtypes must match, so
weights that don't belong to the graph are rejected.

Graphs are specific to:

- **The MLX version.** `.mlxfn` stores each operation's parameters positionally, with no
  schema. MLX records its version in the file but does not check it
  ([REC-L-0001](../lessons/REC-L-0001-mlxfn-version.md)). Readers use a graph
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

## Core ML packages

A Core ML package has `"weights": null`, no graph sets, and a `coreml` section; a manifest
with both MLX weights and Core ML models is invalid. Readers pick the runtime from it
(`Package::runtime`).

```
whisper-large-v3-coreml/
├── manifest.json
├── config.json
├── vocab.tiktoken
└── coreml/
    ├── frontend.mlmodelc/…   (model.mil, coremldata.bin, weights/weight.bin, …)
    ├── encoder.mlmodelc/…
    └── decoder.mlmodelc/…
```

```json
"weights": null,
"graphs": [],
"coreml": {
  "coremltools": "9.0",
  "minimum_macos": "15.0",
  "models": {
    "encoder": {
      "path": "coreml/encoder.mlmodelc",
      "compute_units": "ane",
      "functions": ["audio_160000", "audio_320000", "audio_480000"],
      "compression": "6-bit k-means palettes per tensor",
      "files": [{ "path": "coreml/encoder.mlmodelc/model.mil", "bytes": 1234, "sha256": "…" }, "…"]
    }
  }
}
```

| Field | Meaning |
|---|---|
| `coremltools` | Version that converted the models. |
| `minimum_macos` | Oldest macOS that runs them: `15.0` (stateful and multifunction models). |
| `models` | Model name (defined by the architecture) → a compiled model (`.mlmodelc` directory). |
| `models.*.path` | The `.mlmodelc` directory. |
| `models.*.compute_units` | What the exporter chose and verified: `cpu`, `gpu` (CPU and GPU), `ane` (CPU and Neural Engine) or `all`. Runtimes may override it. |
| `models.*.functions` | Functions of a multifunction model (one per input shape, weights stored once), the default first; empty for a single function. |
| `models.*.compression` | Weight compression, e.g. `int8 linear symmetric per-channel`, or `null`. |
| `models.*.files` | Every file of the directory, each inside `path`. |

Models embed their weights, so there is nothing to bind, and they don't depend on the MLX
version. On first use on a machine, Core ML compiles each Neural Engine model (seconds per
model) and caches the result per executable, in a cache of limited size
([REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)). The config carries
`coreml_version` (the models' signatures) instead of `graph_version`.

## Architectures

Each architecture defines its config, vocabulary kind, weight names and graph signatures:

- [`whisper`](whisper-package.md): OpenAI Whisper (encoder, decoder and sampler graphs; or
  Core ML front end, encoder and stateful decoder).
- [`parakeet-tdt`](parakeet-package.md): NVIDIA Parakeet TDT (bucketed encoder, on-device
  greedy decoder; GPU graphs only; or Core ML front end, encoder and one-step decoder).
