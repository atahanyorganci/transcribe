---
id: REC-0002
status: superseded
provenance:
    - commit c8dfc41 (feat: model package format 2)
    - docs/model-format.md "Changes from format 1" (now docs/spec/model-package.md)
supersedes: []
superseded-by: [REC-0018]
---

# REC-0002: Distribute models as packages of separate config, vocabulary, weights and per-MLX-version, per-device graphs

## Question

The first Whisper exports put the weights inside each `.mlxfn`, one directory per device,
with the MLX version in `config.json`. Apps should be able to download models instead of
bundling them, and an `.mlxfn` only works with the MLX minor version that wrote it and the
device it was traced on ([REC-L-0001](../lessons/REC-L-0001-mlxfn-version.md)). How are
models laid out so that downloads are small, verifiable, and survive MLX upgrades?

## Options

- **Format 1 (status quo):** `config.json`, `vocab.tiktoken`, and per device a directory of
  graphs with the weights embedded. Every device holds a full copy of the weights; an MLX
  upgrade means downloading the whole model again; nothing to verify a download against.
- **Format 2:** a `manifest.json` listing size and SHA-256 of a `config.json`, a
  vocabulary, safetensors weights (sharded at 2 GB) and graph sets per MLX minor version and
  device. Graphs take every weight as a keyword argument, so they hold no tensors.
- **Bundle everything in the app:** no download path; the app grows with every model and
  must be re-released for every MLX upgrade.

## Decision

Format 2, specified in [docs/spec/model-package.md](../spec/model-package.md). Weights are
stored once; graphs are small and the only part that changes with MLX; the manifest makes
downloads checkable and maps directly onto any URL prefix (a Hugging Face repository,
a release). Apps may still bundle a default package.

## Consequences

- Readers check the format, pick the graph set for the linked MLX major.minor and device,
  check sizes on every load and hashes after a download (`Package::verify`).
- The exporter rejects graphs that captured weights (over 1 MiB per trace).
- Format 1 directories fail to load and must be re-exported. Incompatible format changes
  bump `format`; optional fields don't.
- An MLX upgrade adds a graph set (`graphs/mlx-<major.minor>/…`) to existing packages;
  weights, vocabulary and config stay.
- Hosting the weights is redistribution: packages carry the weights' license
  (`license` in the manifest), and a published repository needs the license notice.

## Evidence

Whisper tiny, format 1 against format 2, Apple M4 (10-core GPU), 16 GB, compiled GPU graphs:

|                                     | Format 1                                | Format 2                               |
| ----------------------------------- | --------------------------------------- | -------------------------------------- |
| Package size (GPU + CPU graphs)     | 289 MiB (145 MiB of weights per device) | 145 MiB of weights + 219 KiB of graphs |
| GPU load (warm file cache)          | ~60 ms                                  | ~66 ms (all weights read at load)      |
| GPU transcription, JFK (11 s)       | 89–92 ms                                | 88–92 ms                               |
| CPU transcription, JFK (uncompiled) | 289 ms                                  | 298 ms (weights passed on every call)  |

Transcripts were identical token for token. With graph version 2
([REC-0008](REC-0008-whisper-graphs-v2.md)) and several traces per graph, Whisper graph sets
are 0.3–2.6 MiB per package against 0.4–5.9 GiB of weights.
