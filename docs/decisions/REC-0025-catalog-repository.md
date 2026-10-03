---
id: REC-0025
status: proposed
provenance:
  - user, 2026-10-03: a Hugging Face repository `transcribe-catalog` with the latest version of
    every model for every platform, so builds for other platforms (e.g. CUDA on x86_64 Linux)
    use the same catalog; index only, a dataset repository, models with platform-neutral
    ids and variants, latest only, capabilities in the catalog, no signatures for now
  - REC-0022 (one repository per package, catalog format 1), REC-0024 (update checks, option C)
  - PLAN-cli.md (branch feat/cli)
supersedes: [REC-0024]
superseded-by: []
---

# REC-0025: The catalog is a dataset repository on the Hub, `yorganci/transcribe-catalog`: models with platform-neutral ids and one variant per runtime, each pinned to its package's latest release

## Question

REC-0022 keeps `catalog.json` in this repository and embeds it in binaries, so new and
updated packages reach users only with a new binary. REC-0024 had the CLI ask the Hub
repository by repository instead, which has no release step, pins no hashes and can't tell
which repositories are packages. Packages for other runtimes are coming (ONNX on CUDA for
Linux), and every build of `transcribe` should read one catalog. Where does the catalog live,
what does an entry describe, and how do readers and the publisher use it?

## Options

Where:

- **A. In this repository, embedded in binaries** (REC-0022): updates with new binaries only.
- **B. Each package repository's `main`** (REC-0024, B and C): no index to publish, but no
  release step, no pinned hashes, and package repositories have to be told apart from others.
- **C. A catalog repository on the Hub:** one file that the publisher updates after the
  packages; readers fetch it with one conditional request.

What the repository holds:

- **Index only:** `catalog.json` points to the per-package repositories at pinned commits.
- **The files too:** one repository with every package, rejected by REC-0022 (one license
  field and card for five licenses).

Its type: a **dataset** repository (outside the organization's models) or a model repository.

Its shape:

- **Flat:** one entry per package with a `runtime` field; users name packages, which differ
  per platform.
- **Models with variants:** one entry per model with a platform-neutral id
  (`whisper-large-v3`) and its variants (one per runtime and quantization); users name
  models, and each build picks the variant it can run.

Integrity: HTTPS, the Hub and write access to `yorganci`, or also a signature of
`catalog.json` checked with a key built into binaries.

## Decision

C, index only, a dataset repository, models with variants (user, 2026-10-03):

- **Location:** `https://huggingface.co/datasets/yorganci/transcribe-catalog`, public and
  ungated, holding `catalog.json` and a generated card (`README.md`). Its git history is the
  release history: each commit is a release.
- **Format 2** ([catalog.md](../spec/catalog.md)): models with a platform-neutral `id`, their
  architecture, source, license and capabilities (`languages`, `streaming`, `translate`;
  REC-0023), and variants: `runtime`, `quantization`, `platforms`, `requires` (the package
  `format` and the architecture's `graph` version a reader must support), and the package's
  repository, commit, URL prefix, manifest size and SHA-256, and size.
- **Latest only:** each variant is its package's latest release. A reader that can't satisfy a
  variant's `requires` keeps what it installed and reports that the model needs a newer
  version.
- **Readers** fetch `catalog.json` with a conditional request (the cached ETag; 304 when
  unchanged), cache it, and fall back to the cached copy, then to a snapshot embedded at
  build time. A package is current when its installed manifest's SHA-256 equals the
  variant's.
- **Publishing:** the packages first, then one commit of the catalog repository (checked
  against `parent_commit`) whose new entries were verified (each manifest reachable at its
  pinned commit with its pinned hash); the repository's `catalog.json` snapshot is updated to
  match.
- **No signature** for now.
- **Choosing among variants:** open, [REC-0026](REC-0026-variant-selection.md).

## Consequences

- REC-0022's hosting stands (one repository per package, names, ungated, `LICENSE` and
  `NOTICE`, pinning); its catalog (format 1, sourced from this repository) is replaced by
  format 2 sourced from the catalog repository. This repository's `catalog.json` becomes the
  embedded snapshot.
- `transcribe-publish` writes format 2: model capabilities from each package's config and
  architecture, `requires` from its manifest and config, the catalog commit and card. It
  needs a token with write access to the dataset repository (the publishing token's
  `repo.write` on `yorganci` covers repositories of every type).
- The CLI's `models` and `pull` read the catalog repository; `transcribe` uses the cached
  copy without the network. Model names are the models' ids (today's package names of the
  Core ML variants); installed packages are directories named after their repositories.
- A build for another platform (e.g. `onnx` on `linux-x86_64`) reads the same file and
  installs the variants it can run; a model without one is reported as unavailable there.
- Trust: a release is as trustworthy as write access to `yorganci` and the Hub's HTTPS; the
  catalog pins manifest hashes and manifests pin every file, so bytes can't change under a
  release.
- Format 1 has no readers yet (no binary has shipped), so format 2 replaces it without a
  transition.

## Evidence

- Anonymous requests to the Hub (2026-10-03, REC-0024's evidence): a conditional `GET` with
  `If-None-Match` answers 304 without a body; `resolve` requests count against the resolvers
  limit (3,000 per 5 minutes per IP).
- Capabilities available from the 14 packages' configs: `languages` (a list, or Whisper's
  code-to-token map: ISO 639-1 codes, and ISO 639-3 `haw` and `yue`), `multilingual`
  (Whisper: translation), `coreml_version` (1, Nemotron's architecture 2); streaming is native
  for `nemotron-rnnt`.
- A catalog commit is small: format 1 with 14 packages is 6 KB.

**First release** (2026-10-03, `transcribe-publish release models/*`): the dataset repository
`yorganci/transcribe-catalog` created public, ungated, viewer off; release
`2026-10-03T15:35:44Z` at commit `ecf48c9`: 14 models with one Core ML variant each, pinned
to the commits of REC-0022's publication (each manifest downloaded anonymously and matched
before the commit). `catalog.json` is 22,455 bytes (languages included); an anonymous `GET`
equals the snapshot, a conditional `GET` with its ETag answers 304, `transcribe-publish check
whisper-tiny.en --remote --anonymous` downloads and verifies the package through it, and
releasing again commits nothing.
