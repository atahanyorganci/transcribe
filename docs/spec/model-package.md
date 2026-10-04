# Model package format (format 3)

The contract between the exporters that write model packages (`transcribe-models`) and
the runtimes that read them (`transcribe-model-darwin`). Why the format looks like this:
[REC-0018](../decisions/REC-0018-package-format-3.md). A package is a directory, or the
files of one hosted under a common URL prefix. It keeps three kinds of files apart, because
each changes for a different reason:

| Component | Files | Changes when |
|---|---|---|
| Configuration | `config.json` | the architecture's hyperparameters or decoding rules change |
| Vocabulary | `vocab.<kind>` | the tokenizer changes (it is often shared by many models) |
| Models | `coreml/<name>.mlmodelc/…` | the checkpoint, the compression or the architecture code changes |
| Weights (optional) | `weights/<file>` | the same; files the runtime reads itself, not Core ML |

`manifest.json` ties them together and is the only file a loader or downloader needs to know
about in advance.

Readers: `transcribe_model_darwin::package` (Rust) and `transcribe_models.manifest`
(Python, `packages/models`). Writer: `transcribe_models.package.write`, called by the
per-architecture exporters (`transcribe-export <architecture> …`).

## Layout

```
whisper-large-v3/
├── manifest.json
├── config.json
├── vocab.tiktoken
├── LICENSE                   (the weights' license text)
├── NOTICE                    (attribution, source, changes)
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
  "format": 3,
  "name": "whisper-large-v3",
  "architecture": "whisper",
  "license": "MIT",
  "source": "https://openaipublic.azureedge.net/main/whisper/models/…/large-v3.pt",
  "exporter": { "name": "transcribe-models", "version": "0.0.1", "commit": "bb74c86…" },
  "config": { "path": "config.json", "bytes": 1562, "sha256": "7cd3…" },
  "vocabulary": { "kind": "tiktoken", "path": "vocab.tiktoken", "bytes": 835554, "sha256": "306c…" },
  "coremltools": "9.0",
  "minimum_macos": "15.0",
  "models": {
    "encoder": {
      "path": "coreml/encoder.mlmodelc",
      "compute_units": "ane",
      "functions": ["audio_160000", "audio_320000", "audio_480000"],
      "compression": "6-bit k-means palettes per tensor",
      "files": [{ "path": "coreml/encoder.mlmodelc/model.mil", "bytes": 1234, "sha256": "…" }, "…"]
    },
    "…": "…"
  },
  "notices": [{ "path": "LICENSE", "bytes": 1063, "sha256": "…" }, { "path": "NOTICE", "…": "…" }]
}
```

| Field | Meaning |
|---|---|
| `format` | `3`. Readers reject other values (format 2 packages must be re-exported). Incompatible changes increase it. Readers ignore unknown fields, so optional fields can be added without a new format. |
| `name` | Package name: the family and checkpoint (`whisper-large-v3`, `parakeet-tdt-0.6b-v3`, `nemotron-3.5-asr-0.6b`, `parakeet-realtime-eou-120m`, `cohere-transcribe-03-2026`), with `-pal6`, `-int8` or `-fp16` for a non-default weight compression. |
| `architecture` | Selects the loader. It defines the contents of `config.json`, the vocabulary kind, the model names and their signatures. |
| `license` | SPDX license expression of the weights. |
| `source` | Where the weights come from (a checkpoint URL or name). |
| `config` | The configuration file. |
| `exporter` | Optional: what wrote the package, `{name, version, commit}`; `commit` is the repository's commit (`-dirty` with uncommitted changes, `null` outside a checkout), so a package can be rebuilt byte for byte ([export.md](../../packages/models/docs/spec/export.md)). |
| `vocabulary` | The vocabulary file and its `kind` (`tiktoken` for Whisper, `sentencepiece` for the others). |
| `coremltools` | Version that converted the models. |
| `minimum_macos` | Oldest macOS that runs them: `15.0` (stateful and multifunction models). |
| `models` | Model name (defined by the architecture) → a compiled model (`.mlmodelc` directory); at least one. |
| `models.*.path` | The `.mlmodelc` directory. |
| `models.*.compute_units` | What the exporter chose and verified: `cpu`, `gpu` (CPU and GPU), `ane` (CPU and Neural Engine) or `all`. Runtimes may override it. |
| `models.*.functions` | Functions of a multifunction model (one per input shape, weights stored once), the default first; empty for a single function. |
| `models.*.compression` | Weight compression, e.g. `int8 linear symmetric per-channel`, or `null`. |
| `models.*.files` | Every file of the directory, each inside `path`. |
| `weights` | Optional: weights name (defined by the architecture) → a file the runtime reads itself instead of a Core ML model, with its `kind` (the file format, e.g. `transducer-int8`, [native-decoder.md](native-decoder.md)) and `path`, `bytes`, `sha256`. Downloaders and `verify` treat it as every other file. |
| `notices` | Optional for readers: files whose terms require a copy with the weights, at the package root, verified with the other files ([REC-0019](../decisions/REC-0019-nemotron-offline.md)). `transcribe-models` writes two in every package: `LICENSE`, the weights' license text, and `NOTICE`, the attribution the license asks for, the source and how the package changed the weights; packages without them aren't published ([REC-0022](../decisions/REC-0022-hugging-face.md)). |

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

Published packages are Hugging Face repositories, one per package, under `yorganci`
([REC-0022](../decisions/REC-0022-hugging-face.md)); the catalog
([catalog.md](catalog.md), in the dataset repository `yorganci/transcribe-catalog`,
[REC-0025](../decisions/REC-0025-catalog-repository.md)) lists each model's variants with
the commit each is pinned to and its manifest's hash. Typical flow for an app that
downloads models:

1. Fetch `manifest.json` from the variant's `url` (`https://huggingface.co/<repo>/
   resolve/<commit>/`) and check it against the variant's `manifest` hash.
2. Download every file it lists from the same prefix, following redirects (the Hub
   answers with redirects to its CDN). Write each to a temporary name, check its size and
   SHA-256, then rename it into place. `Package::verify()` re-checks an installed package.
3. Load with an architecture loader such as `Whisper::load` (or `AnyModel::load`). This
   checks the size of every file it uses.

`transcribe-publish check` does steps 1 and 2 in Python.

## Architectures

Each architecture defines its config, vocabulary kind, model names and signatures:

- [`whisper`](whisper-package.md): OpenAI Whisper (front end, encoder and stateful
  decoder).
- [`parakeet-tdt`](parakeet-package.md): NVIDIA Parakeet TDT (front end, encoder and
  one-step decoder).
- [`nemotron-rnnt`](nemotron-package.md): NVIDIA's cache-aware RNN-T models, Nemotron 3.5
  ASR and Parakeet realtime EOU, offline and streamed (front end, cache-aware windowed
  encoder and block RNN-T decoder).
- [`cohere-asr`](cohere-package.md): Cohere Transcribe (front end, encoder segments and
  stateful decoder).
