---
id: REC-0018
status: accepted
provenance:
  - branch refactor/coreml-only (format 3, package names without `-coreml`)
  - commits f751f4b and 468bc14 (MLX removed from Python, Rust and Nix)
  - REC-0002 (model package format 2), REC-0015 (Core ML models in format 2)
  - accepted by the user, 2026-10-03 (branch feat/publish), before the first publication (REC-0022)
supersedes: [REC-0002, REC-0015]
superseded-by: []
---

# REC-0018: Packages are format 3, a manifest of config, vocabulary and compiled Core ML models, and readers reject format 2

## Question

Format 2 ([REC-0002](REC-0002-model-package.md)) was designed around MLX: weights in
safetensors, `.mlxfn` graph sets per MLX version and device. Core ML packages fit it as a
`coreml` section with `"weights": null` and `"graphs": []`
([REC-0015](REC-0015-coreml-packages.md)), and their names end in `-coreml` to tell them
from MLX packages. With MLX removed from the exporters and readers, every package is a
Core ML package: the two dead fields, the `coreml` wrapper and the name suffix only describe
a choice that no longer exists. No package has been published, so this is the last cheap
moment to change the format. What do manifests and package names look like now?

## Options

- **A. Keep format 2:** no re-export, but `weights` and `graphs` stay in every manifest
  forever, `coreml` nests the only content, and names keep a suffix that distinguishes
  nothing.
- **B. Format 3, flat:** `coremltools`, `minimum_macos` and `models` move to the top level;
  `weights`, `graphs` and `coreml` go. Readers accept format 3 only, and every package is
  re-exported. Names drop `-coreml`.
- **C. Format 3, and readers also read format 2 Core ML packages:** no re-export, at the
  cost of two manifest parsers in Rust and Python for packages that exist only on
  developer machines.

## Decision

B. Re-exporting takes minutes per checkpoint and produces the same transcripts, and there
are no users with format 2 downloads, so a compatibility path (C) buys nothing.

What carries over from format 2 unchanged: `manifest.json` is the only file a reader or
downloader needs to know in advance; config, vocabulary and models are separate files
because each changes for a different reason; every file is listed with its size and
SHA-256, under a relative `/`-separated path, once; loaders check sizes, `verify` checks
hashes; readers ignore unknown fields, so optional fields don't need a new format. From
REC-0015: compiled `.mlmodelc` directories ship (no compile step on the user's machine
beyond Core ML's own), each model lists its compute units, functions, compression and every
file.

Also dropped: the config's `dtype` (always `float16`, read by nothing); `coreml_version`
remains, the version of the models' signatures.

## Consequences

- `manifest.json`: `{format: 3, name, architecture, license, source, config, vocabulary,
  coremltools, minimum_macos, models}` ([model-package.md](../spec/model-package.md)).
  Readers reject other formats with a message to re-export: Rust `Package::open`
  (`PackageError::UnsupportedFormat`), Python `transcribe_models.manifest.read`.
- Rust `Package`: `open`, `config`, `vocabulary`, `model(name)`, `load_model`, `files`,
  `verify`; no runtime enum, no `CoreMl` section type.
- Package names are `whisper-<checkpoint>` and `parakeet-<checkpoint>`, with `-int8` or
  `-fp16` for non-default weight compression. Evaluation results and benchmark tables
  written before this name the old packages (`…-coreml`).
- Every package on disk is re-exported; format 2 packages fail to open.
- A second runtime would need its own models section: an optional field if old readers
  can ignore it, otherwise format 4.

## Evidence

Re-exports with format 3 (Apple M4, coremltools 9.0); `reference.json` byte-identical to
the format 2 package's, and the Rust tests reproduce it:

| Package | Size | Export (conversion, verification, references) |
|---|---|---|
| `whisper-tiny.en` | 28 MiB | 25 s |
| `parakeet-tdt-0.6b-v3` | 475 MiB | 2 min 51 s |

Manifest fields, format 2 Core ML package against format 3:

| Format 2 | Format 3 |
|---|---|
| `weights: null`, `graphs: []` | — |
| `coreml.coremltools`, `coreml.minimum_macos` | `coremltools`, `minimum_macos` |
| `coreml.models` | `models` |
