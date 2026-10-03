---
id: REC-0022
status: proposed
provenance:
  - branch feat/publish (transcribe-publish, catalog.json, LICENSE and NOTICE in every package)
  - user decisions, 2026-10-03: namespace `yorganci`, repository names, Cohere ungated, format 3 (REC-0018 accepted)
  - REC-0018 (package format 3 and its distribution flow), PR #32 (byte-reproducible exports)
supersedes: []
superseded-by: []
---

# REC-0022: Packages are published as Hugging Face repositories, one per package under `yorganci`, ungated, pinned by commit in a catalog

## Question

The model set is complete bar Apple Speech (REC-0010), exports are byte-reproducible (PR
#32), and format 3 is accepted (REC-0018). Apps need to download packages: where are they
hosted, under which names, how does an app find a package and know it has the right bytes,
and what has to ship with the weights for their licenses?

## Options

Hosting:

- **A. Hugging Face, one repository per package.** A package's files keep their paths under
  `https://huggingface.co/<repo>/resolve/<commit>/` (the format's "files under a common URL
  prefix"); large files are served from a CDN; commits pin a package; each repository has
  its own card, license metadata and visibility.
- **B. Hugging Face, one repository with a folder per package.** One place to browse, but
  one license field and card for weights under five licenses, and every package's commit
  history interleaved.
- **C. Our own object storage (S3 or R2 behind a CDN).** Full control and no third-party
  limits, at the cost of running, paying for and securing it, and no model pages.
- **D. GitHub Releases.** Assets are flat: a package's nested paths
  (`coreml/<model>.mlmodelc/weights/weight.bin`) need an archive, losing per-file
  checks and resumption; the repository is private.

Gating: gated repositories need every downloader to have a Hugging Face account and token,
which an app's users don't have; ungated repositories need none.

## Decision

A, under the `yorganci` organization:

- **Names:** `yorganci/<source model name>-<quantization>-coreml`, the source model's
  Hugging Face name in lowercase with hyphens, then the weights' compression (`6bit`,
  `int8`, `fp16`), e.g. `whisper-large-v3-6bit-coreml`,
  `nemotron-3.5-asr-streaming-0.6b-6bit-coreml`, `parakeet-realtime-eou-120m-v1-int8-coreml`.
  Package names (manifests, `models/`, tests) don't change; the catalog maps them.
- **Ungated,** Cohere Transcribe included: its gate asks only for contact details, its
  license is Apache-2.0, and the package ships the license and the changes.
- **Every package ships its terms:** `LICENSE` (the license text, from its publisher) and
  `NOTICE` (the attribution the license asks for, the source and the changes), written by
  `package.write` for every export. CC BY 4.0, Apache-2.0, OpenMDW-1.1 and the NVIDIA
  Open Model License ask for this; MIT asks for the copyright notice.
- **Pinned by commit in a catalog:** `catalog.json` ([catalog.md](../spec/catalog.md))
  lists each package's repository, commit, URL prefix and manifest hash. The manifest
  hashes every file, so an entry identifies the package's bytes; old commits stay
  downloadable for apps that shipped an older catalog.
- **Published by `transcribe-publish`** from packages exported at a clean commit (the
  manifest's `exporter`): one commit per repository with exactly the package's files, its
  manifest and a model card; private first, verified by downloading as an app does, then
  public.
- **New package formats** are new commits in the same repositories; apps pinned to older
  commits keep their packages.

## Consequences

- The downloader (#2) reads `catalog.json`, downloads over plain HTTPS following redirects,
  and checks the manifest against the catalog and every file against the manifest
  ([model-package.md](../spec/model-package.md#distribution)).
- Re-exporting a package changes its commit only if its bytes change (PR #32): a changed
  catalog entry means changed bytes.
- Repository names follow the source models, so renaming a source upstream doesn't rename
  ours; renaming ours would break pinned URLs, so names are final once published.
- The cards and NOTICEs link to this repository, which is private: the runtime they name
  isn't public yet.
- Hugging Face Collections need a token permission the publishing token doesn't have; none
  is created.

## Evidence

**Hub behaviour** (2026-10-03, requests to `FluidInference/parakeet-tdt-0.6b-v3-coreml`, a
repository of compiled Core ML models): a large file's `resolve` URL answers 302 to the
CDN with `x-linked-etag` its SHA-256 and `x-linked-size`; a small file's answers 307 with a
relative location and a git SHA-1 as `x-linked-etag` (so files are checked against the
manifest, not the ETag); range requests return 206 (resumable). Every response carries
`x-repo-commit`.

**Limits** (Hugging Face documentation, read 2026-10-03): anonymous downloads 3,000
`resolve` requests per 5 minutes per IP (a package is 17–29 files); public storage on a
free organization is "best effort", private 100 GB; files up to 500 GB (our largest is
575 MiB).

**Packages:** 14, 6.20 GiB in total (29 MiB to 1,490 MiB); 17 to 29 files each with
`LICENSE` and `NOTICE`.

**Licenses of the source models** (their Hugging Face metadata; Whisper's packages come
from OpenAI's `.pt` checkpoints, MIT, while the transformers conversions on the Hub say
Apache-2.0 except large-v3-turbo):

| Source | License | Gated |
|---|---|---|
| OpenAI Whisper (`.pt` checkpoints) | MIT | no |
| `nvidia/parakeet-tdt-0.6b-v2`, `-v3` | CC-BY-4.0 | no |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | OpenMDW-1.1 | no |
| `nvidia/parakeet_realtime_eou_120m-v1` | NVIDIA Open Model License | no |
| `CohereLabs/cohere-transcribe-03-2026` | Apache-2.0 (no NOTICE file) | automatic approval, no extra terms |

**Publishing token** (fine-grained, `repo.write` on `yorganci`), tried on a private
throwaway repository and deleted: create, upload, read, delete a file, change visibility,
tag, delete the repository all succeed; creating a collection in `yorganci` answers 403.

**First publication, 2026-10-03** (Apple M4; every package exported at f2d171f, a clean
commit; `cargo test` with every package passes, references reproduced token for token):

| Package | Repository | Commit | Size |
|---|---|---|---|
| `cohere-transcribe-03-2026` | `yorganci/cohere-transcribe-03-2026-6bit-coreml` | `5b0a7be` | 1,490 MiB |
| `nemotron-3.5-asr-0.6b` | `yorganci/nemotron-3.5-asr-streaming-0.6b-6bit-coreml` | `e18ab41` | 514 MiB |
| `parakeet-realtime-eou-120m` | `yorganci/parakeet-realtime-eou-120m-v1-int8-coreml` | `9e98de4` | 132 MiB |
| `parakeet-tdt-0.6b-v2` | `yorganci/parakeet-tdt-0.6b-v2-6bit-coreml` | `b68a271` | 457 MiB |
| `parakeet-tdt-0.6b-v3` | `yorganci/parakeet-tdt-0.6b-v3-6bit-coreml` | `965c3a0` | 475 MiB |
| `whisper-base` | `yorganci/whisper-base-6bit-coreml` | `465278d` | 54 MiB |
| `whisper-base.en` | `yorganci/whisper-base.en-6bit-coreml` | `bf5facf` | 54 MiB |
| `whisper-large-v3` | `yorganci/whisper-large-v3-6bit-coreml` | `e6c34b0` | 1,111 MiB |
| `whisper-large-v3-turbo` | `yorganci/whisper-large-v3-turbo-6bit-coreml` | `7d6a90f` | 583 MiB |
| `whisper-medium` | `yorganci/whisper-medium-6bit-coreml` | `6df3be8` | 550 MiB |
| `whisper-medium.en` | `yorganci/whisper-medium.en-6bit-coreml` | `279ce93` | 550 MiB |
| `whisper-small` | `yorganci/whisper-small-6bit-coreml` | `4119b17` | 175 MiB |
| `whisper-small.en` | `yorganci/whisper-small.en-6bit-coreml` | `757a1fc` | 175 MiB |
| `whisper-tiny.en` | `yorganci/whisper-tiny.en-6bit-coreml` | `9982052` | 29 MiB |

- Upload, private, smallest first: 18 minutes for the 14 packages (5.9 MB/s on average;
  Whisper large-v3 154 s, Cohere 143 s).
- `transcribe-publish check`, with the token while private: 14 of 14 downloaded through the
  `resolve` URLs at their commits (13–130 s each), every file verified, each manifest
  byte-identical to the local build's, and JFK transcribed from every download.
- Made public by publishing again without `--private`: no new commit, catalog unchanged.
  Without a token: 14 of 14 manifests match the catalog; `whisper-tiny.en` downloaded,
  verified and transcribed end to end.
- The Hub reads the cards' metadata: licenses (`other` with `nvidia-open-model-license` and
  `openmdw-1.1`), languages, and `base_model:quantized:<source>`, which lists each package
  among its source model's quantizations.
