# Model package format (format 2)

The contract between the exporters that write model packages (`transcribe-models`) and
the runtimes that read them (`transcribe-model-darwin`). Why the format looks like this:
[REC-0002](../decisions/REC-0002-model-package.md) and
[REC-0015](../decisions/REC-0015-coreml-packages.md). A package is a directory, or the
files of one hosted under a common URL prefix. It keeps three kinds of files apart, because
each changes for a different reason:

| Component | Files | Changes when |
|---|---|---|
| Configuration | `config.json` | the architecture's hyperparameters or decoding rules change |
| Vocabulary | `vocab.<kind>` | the tokenizer changes (it is often shared by many models) |
| Models | `coreml/<name>.mlmodelc/…` | the checkpoint, the compression or the architecture code changes |

`manifest.json` ties them together and is the only file a loader or downloader needs to know
about in advance.

Readers: `transcribe_model_darwin::package` (Rust) and `transcribe_models.package`
(Python, `packages/models`). Writer: `transcribe_models.package.write`, called by the
per-architecture exporters (`transcribe-export <architecture> …`).

## Layout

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

File names other than `manifest.json` are conventions. Readers use the paths listed in the
manifest. Files that the manifest does not list (e.g. the exporter's `reference.json`) are
not part of the package.

## `manifest.json`

```json
{
  "format": 2,
  "name": "whisper-large-v3-coreml",
  "architecture": "whisper",
  "license": "MIT",
  "source": "https://openaipublic.azureedge.net/main/whisper/models/…/large-v3.pt",
  "config": { "path": "config.json", "bytes": 1562, "sha256": "7cd3…" },
  "vocabulary": { "kind": "tiktoken", "path": "vocab.tiktoken", "bytes": 835554, "sha256": "306c…" },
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
}
```

| Field | Meaning |
|---|---|
| `format` | `2`. Readers reject other values. Incompatible changes increase it. Readers ignore unknown fields, so optional fields can be added without a new format. |
| `name` | Package name, e.g. `whisper-large-v3-coreml`. |
| `architecture` | Selects the loader. It defines the contents of `config.json`, the vocabulary kind, the model names and their signatures. |
| `license` | SPDX license expression of the weights. |
| `source` | Where the weights come from (a checkpoint URL or name). |
| `config` | The configuration file. |
| `vocabulary` | The vocabulary file and its `kind` (`tiktoken` for Whisper, `sentencepiece` for Parakeet). |
| `weights`, `graphs` | `null` and `[]`: left from MLX packages, which readers no longer accept ([REC-0015](../decisions/REC-0015-coreml-packages.md)). |
| `coreml.coremltools` | Version that converted the models. |
| `coreml.minimum_macos` | Oldest macOS that runs them: `15.0` (stateful and multifunction models). |
| `coreml.models` | Model name (defined by the architecture) → a compiled model (`.mlmodelc` directory). |
| `models.*.path` | The `.mlmodelc` directory. |
| `models.*.compute_units` | What the exporter chose and verified: `cpu`, `gpu` (CPU and GPU), `ane` (CPU and Neural Engine) or `all`. Runtimes may override it. |
| `models.*.functions` | Functions of a multifunction model (one per input shape, weights stored once), the default first; empty for a single function. |
| `models.*.compression` | Weight compression, e.g. `int8 linear symmetric per-channel`, or `null`. |
| `models.*.files` | Every file of the directory, each inside `path`. |

Every file entry has:

- `path`: relative to the package, `/`-separated. Every component must be a normal name:
  no `..`, `.`, leading `/` or `\`.
- `bytes`: the file size.
- `sha256`: lowercase hex.

Paths must be unique, and no entry may name `manifest.json`.

## Models

Models embed their weights, so a package is self-contained. On first use on a machine,
Core ML compiles each Neural Engine model (seconds per model) and caches the result per
executable, in a cache of limited size
([REC-L-0004](../lessons/REC-L-0004-ane-compile-cache.md)). The config carries
`coreml_version`, the version of the models' signatures, which the readers check.

## Distribution

Typical flow for an app that downloads models:

1. Fetch `manifest.json` (from a catalog, a Hugging Face repository, or a release).
2. Download every file it lists. Write each to a temporary name, check its size and
   SHA-256, then rename it into place. `Package::verify()` re-checks an installed package.
3. Load with an architecture loader such as `Whisper::load` (or `AnyModel::load`). This
   checks the size of every file it uses.

## Architectures

Each architecture defines its config, vocabulary kind, model names and signatures:

- [`whisper`](whisper-package.md): OpenAI Whisper (front end, encoder and stateful
  decoder).
- [`parakeet-tdt`](parakeet-package.md): NVIDIA Parakeet TDT (front end, encoder and
  one-step decoder).
