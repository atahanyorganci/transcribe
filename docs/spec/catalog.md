# Catalog (format 1)

The contract between the publisher (`transcribe-publish`, `packages/models`) and the apps
that download [model packages](model-package.md) (the downloader of issue #2). Why packages
are hosted this way: [REC-0022](../decisions/REC-0022-hugging-face.md).

`catalog.json` at the repository root lists every published package, pinned to the commit
of its Hugging Face repository. An app ships a copy of the catalog (or fetches it), and
downloads a package from its entry alone: the entry fixes the manifest by hash, and the
manifest fixes every other file by hash, so a catalog entry identifies the package's bytes.

```json
{
  "format": 1,
  "packages": [
    {
      "name": "whisper-large-v3",
      "repository": "yorganci/whisper-large-v3-6bit-coreml",
      "revision": "3f1c…",
      "url": "https://huggingface.co/yorganci/whisper-large-v3-6bit-coreml/resolve/3f1c…/",
      "manifest": { "bytes": 6262, "sha256": "9a0e…" },
      "bytes": 1165093741,
      "architecture": "whisper",
      "license": "MIT"
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `format` | `1`. Readers reject other values. Readers ignore unknown fields, so optional fields don't need a new format. |
| `packages` | One entry per package, sorted by `name`; names are unique. |
| `name` | The package's name (its manifest's `name`), e.g. what an app shows and stores it under. |
| `repository` | The Hugging Face repository: `yorganci/<source model>-<6bit\|int8\|fp16>-coreml`. |
| `revision` | The repository's commit holding this package. |
| `url` | Prefix of the package's files at that commit (`https://huggingface.co/<repository>/resolve/<revision>/`); a file's URL is the prefix and its manifest path. |
| `manifest` | Size and SHA-256 of the package's `manifest.json`. |
| `bytes` | Size of the package: every file its manifest lists and the manifest. |
| `architecture`, `license` | The manifest's, so an app can list packages without downloading them. |

## Rules

- An entry changes only by re-publishing its package (`transcribe-publish upload`), which
  pins the new commit. Older commits stay downloadable: an app keeps working with the
  catalog it shipped with.
- Repositories also hold a model card (`README.md`) and Hugging Face's `.gitattributes`,
  which are not part of the package.
- Downloads follow the [distribution flow](model-package.md#distribution): the manifest is
  checked against the entry, every file against the manifest. Public repositories need no
  token.
