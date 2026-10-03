# Catalog (format 2)

The contract between the publisher (`transcribe-publish`, `packages/models`) and every
reader: `transcribe` on each platform, and apps that download
[model packages](model-package.md). Why it looks like this:
[REC-0025](../decisions/REC-0025-catalog-repository.md); package hosting:
[REC-0022](../decisions/REC-0022-hugging-face.md).

The catalog lists every model with its capabilities and its variants: one package per
runtime and quantization, each pinned to its latest release. Users name models
(`whisper-large-v3`); each reader installs the variant it can run on its platform.

## Location

`catalog.json` in the public dataset repository
[`yorganci/transcribe-catalog`](https://huggingface.co/datasets/yorganci/transcribe-catalog):

```
https://huggingface.co/datasets/yorganci/transcribe-catalog/resolve/main/catalog.json
```

Each commit of that repository is a release; its history is the catalog's. The repository
also holds a generated card (`README.md`). This repository's `catalog.json` is a snapshot of
the latest release, embedded in binaries for use without the network.

## Example

```json
{
    "format": 2,
    "updated": "2026-10-04T10:00:00Z",
    "models": [
        {
            "id": "whisper-large-v3",
            "architecture": "whisper",
            "source": "https://huggingface.co/openai/whisper-large-v3",
            "license": "MIT",
            "languages": ["af", "am", "ar", "…", "yue", "zh"],
            "streaming": "retranscription",
            "translate": true,
            "variants": [
                {
                    "runtime": "coreml",
                    "quantization": "6bit",
                    "platforms": ["macos-aarch64"],
                    "requires": { "format": 3, "graph": 1 },
                    "package": "whisper-large-v3",
                    "repository": "yorganci/whisper-large-v3-6bit-coreml",
                    "revision": "e6c34b0875f9e199f6516062611bef81cf16402d",
                    "url": "https://huggingface.co/yorganci/whisper-large-v3-6bit-coreml/resolve/e6c34b0875f9e199f6516062611bef81cf16402d/",
                    "manifest": { "bytes": 6262, "sha256": "9a0e…" },
                    "bytes": 1165093741
                }
            ]
        }
    ]
}
```

## Fields

| Field     | Meaning                                                                                                      |
| --------- | ------------------------------------------------------------------------------------------------------------ |
| `format`  | `2`. Readers reject other values. Readers ignore unknown fields, so optional fields don't need a new format. |
| `updated` | When the release was written (ISO 8601, UTC).                                                                |
| `models`  | Every model, sorted by `id`; ids are unique.                                                                 |

A model:

| Field          | Meaning                                                                                                                                                                     |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`           | The name users give it, the same on every platform: `whisper-large-v3`, `parakeet-tdt-0.6b-v3`, `nemotron-3.5-asr-0.6b`.                                                    |
| `architecture` | The packages' architecture ([model-package.md](model-package.md#architectures)).                                                                                            |
| `source`       | Where the weights come from (the source model's page or checkpoint).                                                                                                        |
| `license`      | SPDX license expression of the weights.                                                                                                                                     |
| `languages`    | The model's language codes: ISO 639-1, or ISO 639-3 where Whisper uses it (`haw`, `yue`) ([REC-0023](../decisions/REC-0023-catalog-capabilities.md)).                       |
| `streaming`    | `native` (streams as audio arrives: the cache-aware RNN-T models) or `retranscription` (streams by transcribing again, [REC-0012](../decisions/REC-0012-streaming-api.md)). |
| `translate`    | Whether it translates to English (multilingual Whisper).                                                                                                                    |
| `variants`     | At least one, in the publisher's order of preference. `runtime` and `quantization` together are unique within a model.                                                      |

A variant:

| Field          | Meaning                                                                                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `runtime`      | What runs the package: `coreml`. Other runtimes add their identifiers (e.g. `onnx`).                                                                                                   |
| `quantization` | The weights' compression: `6bit`, `int8`, `fp16`.                                                                                                                                      |
| `platforms`    | Where it runs, as `<os>-<arch>` with Rust's `std::env::consts` names: `macos-aarch64`, `linux-x86_64`.                                                                                 |
| `accelerators` | Optional: what the runtime can use, for runtimes that choose at run time (e.g. `cuda`, `cpu`). Core ML's compute units are in the manifest.                                            |
| `requires`     | What a reader must support: `format`, the package format; `graph`, the architecture's version of the models' signatures for this runtime (for Core ML, the config's `coreml_version`). |
| `package`      | The package's manifest `name`.                                                                                                                                                         |
| `repository`   | Its Hugging Face repository (REC-0022): `yorganci/<source model>-<quantization>-<runtime>`. Unique across the catalog.                                                                 |
| `revision`     | The repository's commit holding the package's latest release.                                                                                                                          |
| `url`          | Prefix of the package's files at that commit (`https://huggingface.co/<repository>/resolve/<revision>/`); a file's URL is the prefix and its manifest path.                            |
| `manifest`     | Size and SHA-256 of the package's `manifest.json`.                                                                                                                                     |
| `bytes`        | Size of the package: every file its manifest lists and the manifest.                                                                                                                   |

## Readers

- **Fetching:** a `GET` of `catalog.json` with the cached copy's ETag (`If-None-Match`; 304
  when unchanged). When the Hub can't be reached: the cached copy, then the embedded
  snapshot, and the reader says how old it is.
- **Usable variants:** a reader uses a variant when it implements its `runtime`, the host is
  one of its `platforms`, and it supports its `requires`. Among several:
  [REC-0026](../decisions/REC-0026-variant-selection.md) (open; until it is decided, the
  first in order).
- **Latest only:** a variant is always its package's latest release. When a reader can't
  satisfy it, the model needs a newer reader; a package already installed stays usable.
- **Status:** an installed package is current when its manifest's SHA-256 equals the
  variant's `manifest.sha256`; otherwise an update is available.
- **Downloads:** the [distribution flow](model-package.md#distribution): the manifest is
  checked against the variant, every file against the manifest. Public repositories need no
  token.

## Publishing

- The packages first; then one commit of the catalog repository that adds or replaces their
  variants, made against the commit it was read from (`parent_commit`), so concurrent
  publishes can't overwrite each other.
- Before that commit, every new or changed variant is verified: its manifest is downloaded
  from `url` and matches `manifest`.
- The same commit regenerates the card; this repository's `catalog.json` snapshot is updated
  to match.
- Capabilities come from the packages: `languages` from the config, `streaming` from the
  architecture, `translate` from Whisper's `multilingual`; `requires` from the manifest's
  `format` and the config's `coreml_version`.
- No signature (REC-0025): a release is trusted through HTTPS, the Hub and write access to
  `yorganci`; the catalog pins manifest hashes and manifests pin every file.
