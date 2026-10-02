---
id: REC-0015
status: proposed
provenance:
  - branch feat/coreml, commits ed39837 (format), 1311010 (tests)
  - REC-0002 (model package format), REC-0011 (Core ML route)
supersedes: []
superseded-by: []
---

# REC-0015: Core ML models live in format 2 packages, as a `coreml` manifest section that replaces the weights and graphs

## Question

[REC-0011](REC-0011-coreml-route.md) runs whole models on Core ML. Core ML models
(`.mlmodelc` directories) embed their weights, aren't specific to an MLX version, and are
several files each, while format 2 ([REC-0002](REC-0002-model-package.md)) keeps
weights apart from `.mlxfn` graphs per MLX version and device. How do Core ML models fit the
package format that downloaders, verifiers and loaders already use?

## Options

- **A. A separate format** (format 3, or a different manifest file): clean, but readers,
  downloaders and the test harness grow a second path for config, vocabulary and hashes.
- **B. Core ML graph sets inside `graphs`** (a `runtime` field per set): one list of graph
  sets, but a set's `files` maps graph names to single files, and an `.mlmodelc` is a
  directory; the meaning of `files` would depend on the runtime, and `weights` would still
  be required.
- **C. A `coreml` section next to `graphs`, with `weights: null`:** the same manifest
  (format 2, which ignores unknown fields), config, vocabulary and file entries; each model
  lists its directory, chosen compute units, multifunction functions and every file.
- **D. Ship `.mlpackage` and compile on the user's machine:** one directory per model too,
  plus a compile step at run time (`MLModel.compileModel`) and a cache to manage.

## Decision

C. A package is either MLX (weights and graphs) or Core ML (`coreml`); both is invalid. It
keeps one manifest reader, one verifier (sizes and SHA-256 of every file) and one
architecture config per model family, with `coreml_version` beside `graph_version`. Compiled
models (`.mlmodelc`) ship, so loading is `MLModel(contentsOf:)` and Core ML's own Neural
Engine compilation; the exporter compiles with coremltools.

## Consequences

- `Package::runtime()` picks the runtime; `Whisper`/`Parakeet` and `AnyModel` load either
  kind. MLX-only methods (`files(device)`, `load`) fail on Core ML packages with
  `PackageError::Runtime`.
- Readers older than this change reject Core ML packages: `weights: null` fails their
  parsing (a JSON error, not silently wrong behavior).
- Core ML packages are bigger than 4-bit MLX packages and carry the compute units the
  exporter verified; models are listed file by file (4–5 files each), and a downloader
  fetches every listed file.
- Package names end in `-coreml` (and a suffix for non-default weight compression).

## Evidence

Package contents (Apple M4 exports, coremltools 9.0):

| Package | Models (compute units, functions) | Size |
|---|---|---|
| `parakeet-tdt-0.6b-v3-coreml` | frontend (cpu, 15/30 s), encoder (ane, 15/30 s), decoder (ane) | 1,204 MiB |
| `parakeet-tdt-0.6b-v3-coreml-int8` / `-pal6` | the same, encoder int8 / 6-bit palettes | 622 / 475 MiB |
| `whisper-large-v3-coreml` | frontend (cpu, 10/20/30 s), encoder (ane, 10/20/30 s), decoder (ane); encoder and decoder int8 | 1,480 MiB |
| `whisper-large-v3-coreml-pal6` | the same, 6-bit palettes | 1,111 MiB |
| `whisper-tiny-coreml` | as `whisper-large-v3-coreml` (exported before the encoder was compressed: float16 encoder) | 47 MiB |

Multifunction models store shared weights once: Parakeet's encoder with 15, 30 and 60 s
functions took 1.3 GB on disk against 1.2 GB for one function.
